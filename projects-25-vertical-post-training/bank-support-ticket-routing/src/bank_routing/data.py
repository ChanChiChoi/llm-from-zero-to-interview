from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = PROJECT_ROOT / "configs" / "banking77-source.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "manifest.json"
VALIDATION_ROWS = 1000
SPLIT_SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source_config() -> dict:
    return json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))


def download_source_file(name: str, metadata: dict, config: dict) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / name
    expected_hash = metadata["sha256"]

    if target.exists():
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"{target} exists but has SHA-256 {actual_hash}; expected "
                f"{expected_hash}. Move the file aside before downloading again."
            )
        return target

    repository = config["upstream_repository"].removeprefix("https://github.com/")
    url = (
        f"https://raw.githubusercontent.com/{repository}/"
        f"{config['upstream_revision']}/{metadata['path']}"
    )
    request = Request(url, headers={"User-Agent": "book25-banking77-project/0.1"})
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{name}.", suffix=".part", dir=RAW_DIR
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as output, urlopen(request, timeout=60) as response:
            while block := response.read(1024 * 1024):
                output.write(block)
        actual_hash = sha256_file(temporary_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Downloaded {name} has SHA-256 {actual_hash}; expected {expected_hash}."
            )
        temporary_path.replace(target)
    finally:
        temporary_path.unlink(missing_ok=True)
    return target


def read_source_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["text", "category"]:
            raise ValueError(
                f"Unexpected columns in {path}: {reader.fieldnames}; "
                "expected ['text', 'category']."
            )
        rows = []
        for row_number, row in enumerate(reader, start=2):
            text = row.get("text")
            category = row.get("category")
            if not text or not text.strip():
                raise ValueError(f"Empty text in {path} at CSV row {row_number}.")
            if not category or not category.strip():
                raise ValueError(f"Empty category in {path} at CSV row {row_number}.")
            rows.append({"text": text, "category": category})
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)


def duplicate_excess(rows: list[dict[str, str]]) -> int:
    counts = Counter(row["text"] for row in rows)
    return sum(count - 1 for count in counts.values() if count > 1)


def split_summary(rows: list[dict[str, str]]) -> dict:
    return {
        "rows": len(rows),
        "intent_count": len({row["category"] for row in rows}),
        "class_counts": dict(sorted(Counter(row["category"] for row in rows).items())),
        "exact_duplicate_text_excess": duplicate_excess(rows),
    }


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def prepare_data() -> dict:
    config = load_source_config()
    source_files = {}
    raw_rows = {}

    for name, metadata in config["files"].items():
        path = download_source_file(name, metadata, config)
        rows = read_source_csv(path)
        actual_hash = sha256_file(path)
        if len(rows) != metadata["rows"]:
            raise ValueError(
                f"{name} has {len(rows)} rows; expected {metadata['rows']}."
            )
        source_files[name] = {
            "repository_path": metadata["path"],
            "sha256": actual_hash,
            "rows": len(rows),
            "columns": ["text", "category"],
        }
        raw_rows[name] = rows

    train_rows = raw_rows["train.csv"]
    test_rows = raw_rows["test.csv"]
    train_labels = {row["category"] for row in train_rows}
    test_labels = {row["category"] for row in test_rows}
    if len(train_labels) != config["expected_intent_count"]:
        raise ValueError(f"Train split has {len(train_labels)} intents, expected 77.")
    if train_labels != test_labels:
        raise ValueError("Train and official test splits have different intent sets.")
    if VALIDATION_ROWS >= len(train_rows):
        raise ValueError("Validation size must be smaller than the official train split.")

    fit_rows, validation_rows = train_test_split(
        train_rows,
        test_size=VALIDATION_ROWS,
        random_state=SPLIT_SEED,
        stratify=[row["category"] for row in train_rows],
    )
    fit_rows = list(fit_rows)
    validation_rows = list(validation_rows)
    write_csv(SPLIT_DIR / "train.csv", fit_rows)
    write_csv(SPLIT_DIR / "validation.csv", validation_rows)

    split_summaries = {
        "official_train_raw": split_summary(train_rows),
        "train": split_summary(fit_rows),
        "validation": split_summary(validation_rows),
        "official_test": split_summary(test_rows),
    }
    fit_texts = {row["text"] for row in fit_rows}
    validation_texts = {row["text"] for row in validation_rows}
    official_train_texts = {row["text"] for row in train_rows}
    official_test_texts = {row["text"] for row in test_rows}
    split_hashes = {
        "train.csv": sha256_file(SPLIT_DIR / "train.csv"),
        "validation.csv": sha256_file(SPLIT_DIR / "validation.csv"),
    }
    manifest = {
        "schema_version": 1,
        "dataset": config["dataset"],
        "project_version": "0.1.0",
        "publisher": config["publisher"],
        "license": config["license"],
        "license_url": config["license_url"],
        "dataset_card_url": config["dataset_card_url"],
        "citation": config["citation"],
        "upstream_repository": config["upstream_repository"],
        "upstream_revision": config["upstream_revision"],
        "manifest_validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": source_files,
        "generated_splits": {
            "policy": (
                "stratified split from official train; official test is read only for "
                "integrity audit and excluded from model training, selection, and metrics"
            ),
            "validation_rows": VALIDATION_ROWS,
            "random_state": SPLIT_SEED,
            "scikit_learn_version": __import__("sklearn").__version__,
            "files": split_hashes,
        },
        "implementation": {
            "data_script_sha256": sha256_file(Path(__file__)),
            "source_config_sha256": sha256_file(SOURCE_CONFIG),
            "pyproject_sha256": sha256_file(PROJECT_ROOT / "pyproject.toml"),
            "uv_lock_sha256": sha256_file(PROJECT_ROOT / "uv.lock"),
        },
        "audit": {
            "expected_intent_count": config["expected_intent_count"],
            "intent_count": len(train_labels),
            "official_test_read_for_integrity_audit": True,
            "exact_text_overlap_fit_validation": len(fit_texts & validation_texts),
            "exact_text_overlap_fit_official_test": len(fit_texts & official_test_texts),
            "exact_text_overlap_validation_official_test": len(
                validation_texts & official_test_texts
            ),
            "exact_text_overlap_official_train_test": len(
                official_train_texts & official_test_texts
            ),
            "splits": split_summaries,
            "automatic_row_removal": False,
        },
    }
    write_json(MANIFEST_PATH, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, verify, audit, and split the pinned BANKING77 source files."
    )
    parser.parse_args()
    manifest = prepare_data()
    print(f"Dataset: {manifest['dataset']} @ {manifest['upstream_revision']}")
    for name, split in manifest["audit"]["splits"].items():
        print(
            f"{name}: rows={split['rows']}, intents={split['intent_count']}, "
            f"exact_duplicate_excess={split['exact_duplicate_text_excess']}"
        )
    print(
        "Exact text overlap between the original train and official test: "
        f"{manifest['audit']['exact_text_overlap_official_train_test']}"
    )
    print(
        "Exact text overlap between generated fit and validation splits: "
        f"{manifest['audit']['exact_text_overlap_fit_validation']}"
    )
    print(f"Manifest: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
