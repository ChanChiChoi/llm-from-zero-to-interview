#!/usr/bin/env python3
"""Audit a local DAPT JSONL corpus without emitting dialogue text."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_ARTIFACT = "book25-abcd-causal-lm-corpus"
EXPECTED_SCHEMA = "1.1.0"
SPLITS = ("train", "validation")
EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
LONG_NUMBER_RE = re.compile(r"(?<!\w)\d{5,}(?!\w)")
TURN_RE = re.compile(r"^<(customer|agent)> ", re.MULTILINE)
TAG_RE = re.compile(r"<([A-Za-z][A-Za-z0-9_-]*)>")
SPEAKER_TAGS = {"customer", "agent"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def percentile(values: list[int], probability: float) -> int:
    ordered = sorted(values)
    rank = max(1, math.ceil(probability * len(ordered)))
    return ordered[rank - 1]


def summarize_lengths(values: list[int]) -> dict[str, int | float]:
    return {
        "min": min(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
        "mean": round(statistics.mean(values), 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check DAPT corpus lineage and report length/identifier-pattern "
            "counts without printing dialogue contents."
        )
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        required=True,
        help="Directory containing train.jsonl, validation.jsonl, and manifest.json",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        help="Optional new JSON report path outside the repository",
    )
    return parser.parse_args()


def load_manifest(corpus_dir: Path) -> tuple[dict[str, Any], str]:
    manifest_path = corpus_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("artifact") != EXPECTED_ARTIFACT:
        raise ValueError(f"Unexpected artifact: {manifest.get('artifact')!r}")
    if manifest.get("schema_version") != EXPECTED_SCHEMA:
        raise ValueError(f"Expected manifest schema {EXPECTED_SCHEMA}")
    if manifest.get("test_split_requested") is not False:
        raise ValueError("The DAPT manifest must explicitly show test_split_requested=false")
    if not isinstance(manifest.get("splits"), dict):
        raise ValueError("Manifest is missing split records")
    return manifest, manifest_hash


def audit_split(
    corpus_dir: Path,
    split: str,
    split_manifest: dict[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    expected_name = "train.jsonl" if split == "train" else "validation.jsonl"
    if split_manifest.get("output_file") != expected_name:
        raise ValueError(f"{split}: unexpected output filename in manifest")
    path = (corpus_dir / expected_name).resolve()
    if not path.is_relative_to(corpus_dir):
        raise ValueError(f"{split}: output path escapes the corpus directory")
    if not path.is_file():
        raise FileNotFoundError(path)

    actual_bytes = path.stat().st_size
    actual_hash = sha256_file(path)
    if actual_bytes != split_manifest.get("output_bytes"):
        raise ValueError(f"{split}: byte size does not match manifest")
    if actual_hash != split_manifest.get("output_sha256"):
        raise ValueError(f"{split}: SHA-256 does not match manifest")

    document_ids: set[str] = set()
    document_hashes: set[str] = set()
    duplicate_documents = 0
    empty_documents = 0
    character_lengths: list[int] = []
    whitespace_token_lengths: list[int] = []
    turn_lengths: list[int] = []
    speaker_turns: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    email_matches = email_documents = 0
    long_number_matches = long_number_documents = 0
    line_count = 0

    with path.open(encoding="utf-8") as stream:
        for line_count, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{split}:{line_count}: invalid JSON") from error
            if not isinstance(row, dict) or set(row) != {"document_id", "text"}:
                raise ValueError(f"{split}:{line_count}: unexpected JSONL fields")
            document_id, text = row["document_id"], row["text"]
            if not isinstance(document_id, str) or not document_id:
                raise ValueError(f"{split}:{line_count}: invalid document_id")
            if document_id in document_ids:
                raise ValueError(f"{split}:{line_count}: duplicate document_id")
            document_ids.add(document_id)
            if not isinstance(text, str):
                raise ValueError(f"{split}:{line_count}: text is not a string")
            if not text.strip():
                empty_documents += 1

            text_hash = sha256_text(text)
            if text_hash in document_hashes:
                duplicate_documents += 1
            document_hashes.add(text_hash)

            character_lengths.append(len(text))
            whitespace_token_lengths.append(len(text.split()))
            roles = TURN_RE.findall(text)
            turn_lengths.append(len(roles))
            speaker_turns.update(roles)
            tag_counts.update(
                tag for tag in TAG_RE.findall(text) if tag not in SPEAKER_TAGS
            )

            found_emails = len(EMAIL_RE.findall(text))
            email_matches += found_emails
            email_documents += int(found_emails > 0)
            found_numbers = len(LONG_NUMBER_RE.findall(text))
            long_number_matches += found_numbers
            long_number_documents += int(found_numbers > 0)

    expected_rows = split_manifest.get("exported_conversations")
    if line_count != expected_rows:
        raise ValueError(
            f"{split}: found {line_count} rows, manifest declares {expected_rows}"
        )
    declared_roles = split_manifest.get("speaker_turn_counts", {})
    if dict(sorted(speaker_turns.items())) != declared_roles:
        raise ValueError(f"{split}: speaker counts do not match manifest")
    declared_turns = split_manifest.get("exported_customer_agent_turns")
    if sum(speaker_turns.values()) != declared_turns:
        raise ValueError(f"{split}: turn count does not match manifest")

    return (
        {
            "file": expected_name,
            "rows": line_count,
            "bytes": actual_bytes,
            "sha256": actual_hash,
            "unique_document_ids": len(document_ids),
            "empty_documents": empty_documents,
            "within_split_exact_duplicate_documents": duplicate_documents,
            "speaker_turns": dict(sorted(speaker_turns.items())),
            "characters_per_document": summarize_lengths(character_lengths),
            "whitespace_tokens_per_document_proxy": summarize_lengths(
                whitespace_token_lengths
            ),
            "turns_per_document": summarize_lengths(turn_lengths),
            "identifier_like_patterns": {
                "email_shape": {
                    "matches": email_matches,
                    "documents_with_match": email_documents,
                },
                "standalone_digit_run_5plus": {
                    "matches": long_number_matches,
                    "documents_with_match": long_number_documents,
                },
            },
            "non_speaker_angle_tags_top_20": [
                {"tag": tag, "count": count}
                for tag, count in tag_counts.most_common(20)
            ],
        },
        document_hashes,
    )


def main() -> int:
    args = parse_args()
    corpus_dir = args.corpus_dir.expanduser().resolve()
    if corpus_dir.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Dialogue-bearing corpus input must remain outside the repository")

    manifest, manifest_hash = load_manifest(corpus_dir)
    split_reports: dict[str, Any] = {}
    split_hashes: dict[str, set[str]] = {}
    for split in SPLITS:
        record = manifest["splits"].get(split)
        if not isinstance(record, dict):
            raise ValueError(f"Manifest is missing {split!r}")
        split_reports[split], split_hashes[split] = audit_split(
            corpus_dir, split, record
        )

    report = {
        "audit": "book25-dapt-corpus-profile",
        "audit_version": "0.1.0",
        "audit_script_sha256": sha256_file(Path(__file__).resolve()),
        "python_version": sys.version.split()[0],
        "corpus_manifest_sha256": manifest_hash,
        "source_revision": manifest["source"]["revision"],
        "source_sha256": manifest["source"]["sha256"],
        "test_split_requested": manifest["test_split_requested"],
        "splits": split_reports,
        "train_validation_exact_document_hash_overlap": len(
            split_hashes["train"] & split_hashes["validation"]
        ),
        "limitations": [
            "Whitespace token counts are a rough length proxy, not model-tokenizer counts.",
            "Identifier-like regex matches are screening signals, not confirmed personal data.",
            "No dialogue text or matched values are emitted in this report.",
            "This audit does not check semantic duplicates, policy correctness, or memorization.",
        ],
    }

    if args.output_report is not None:
        report_path = args.output_report.expanduser().resolve()
        if report_path.is_relative_to(REPOSITORY_ROOT):
            raise ValueError("The audit report must be written outside the repository")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if report_path.exists():
            raise FileExistsError(report_path)
        report["report_file"] = report_path.name
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
