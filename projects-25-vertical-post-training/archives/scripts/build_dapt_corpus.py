#!/usr/bin/env python3
"""Build local-only causal-LM text corpora from the pinned ABCD train/dev splits.

Only delexed customer/agent text is exported. Action events, target labels,
scenario metadata, and the upstream test split are not used. Dialogue-bearing
outputs must remain outside the repository.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import ijson


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
EXPECTED_CONVERSATIONS = {"train": 8_034, "dev": 1_004}
ALLOWED_SPEAKERS = {"customer", "agent"}
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-dapt.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def preparation_provenance() -> dict[str, str]:
    return {
        "builder_file": Path(__file__).name,
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "requirements_file": REQUIREMENTS_PATH.name,
        "requirements_sha256": sha256_file(REQUIREMENTS_PATH),
    }


def iter_split(path: Path, split: str) -> Iterator[dict[str, Any]]:
    """Stream one top-level split; callers only request train and dev."""
    with gzip.open(path, "rb") as stream:
        for row in ijson.items(stream, f"{split}.item"):
            if not isinstance(row, dict):
                raise ValueError(f"{split}: expected each conversation to be an object")
            yield row


def render_conversation(row: dict[str, Any], split: str) -> tuple[str, Counter[str]]:
    turns = row.get("delexed")
    if not isinstance(turns, list):
        raise ValueError(f"{split}: conversation has no delexed turn list")

    segments: list[str] = []
    speakers: Counter[str] = Counter()
    for turn_index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"{split}: turn {turn_index} is not an object")
        speaker = turn.get("speaker")
        if speaker not in ALLOWED_SPEAKERS:
            continue
        text = turn.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{split}: {speaker} turn {turn_index} has non-text content")
        text = text.strip()
        if not text:
            continue
        segments.append(f"<{speaker}> {text}")
        speakers[str(speaker)] += 1

    return "\n".join(segments), speakers


def write_split(
    source_path: Path,
    split: str,
    destination: Path,
    train_text_hashes: set[str] | None = None,
) -> dict[str, Any]:
    temporary = destination.with_name(destination.name + ".tmp")
    source_conversations = 0
    exported_conversations = 0
    exported_turns = 0
    empty_conversations = 0
    duplicate_texts_seen = 0
    cross_split_duplicates_skipped = 0
    speaker_counts: Counter[str] = Counter()
    within_split_text_hashes: set[str] = set()

    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            for source_conversations, row in enumerate(
                iter_split(source_path, split), start=1
            ):
                convo_id = row.get("convo_id")
                if convo_id is None:
                    raise ValueError(f"{split}:{source_conversations}: missing convo_id")
                text, turn_counts = render_conversation(row, split)
                if not text:
                    empty_conversations += 1
                    continue

                text_hash = sha256_text(text)
                if text_hash in within_split_text_hashes:
                    duplicate_texts_seen += 1
                within_split_text_hashes.add(text_hash)
                if train_text_hashes is not None and text_hash in train_text_hashes:
                    cross_split_duplicates_skipped += 1
                    continue

                document_id = sha256_text(
                    f"{SOURCE_COMMIT}\0{split}\0{convo_id}"
                )
                output.write(
                    json.dumps(
                        {"document_id": document_id, "text": text},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
                exported_conversations += 1
                exported_turns += sum(turn_counts.values())
                speaker_counts.update(turn_counts)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    if source_conversations != EXPECTED_CONVERSATIONS[split]:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"{split}: expected {EXPECTED_CONVERSATIONS[split]} conversations, "
            f"found {source_conversations}; verify the pinned source revision"
        )

    os.replace(temporary, destination)
    if split == "train":
        train_text_hashes = within_split_text_hashes

    return {
        "source_split": split,
        "source_conversations": source_conversations,
        "exported_conversations": exported_conversations,
        "exported_customer_agent_turns": exported_turns,
        "empty_conversations_skipped": empty_conversations,
        "exact_duplicate_texts_seen_within_split": duplicate_texts_seen,
        "exact_train_duplicates_skipped_from_validation": cross_split_duplicates_skipped,
        "speaker_turn_counts": dict(sorted(speaker_counts.items())),
        "output_file": destination.name,
        "output_bytes": destination.stat().st_size,
        "output_sha256": sha256_file(destination),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream the pinned ABCD source and export local-only train and "
            "validation text for a causal-LM continuation-pretraining run."
        )
    )
    parser.add_argument("--data", type=Path, required=True, help="Pinned ABCD .json.gz file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Local output directory outside the Git repository",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing train.jsonl, validation.jsonl, and manifest.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.data.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_dir.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            "Dialogue-bearing corpus outputs must stay outside the repository; "
            "use /tmp or a local data volume."
        )

    source_sha256 = sha256_file(source_path)
    if source_sha256 != SOURCE_SHA256:
        raise ValueError(
            f"Source SHA-256 {source_sha256} does not match pinned ABCD "
            f"revision {SOURCE_COMMIT} ({SOURCE_SHA256})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [
        output_dir / "train.jsonl",
        output_dir / "validation.jsonl",
        output_dir / "manifest.json",
    ]
    existing = [path.name for path in output_paths if path.exists()]
    if existing and not args.force:
        raise FileExistsError(
            f"Outputs already exist: {', '.join(existing)}; pass --force to replace them."
        )

    train_report = write_split(
        source_path,
        "train",
        output_paths[0],
    )
    train_text_hashes = {
        sha256_text(text)
        for row in iter_split(source_path, "train")
        for text, _ in [render_conversation(row, "train")]
        if text
    }
    validation_report = write_split(
        source_path,
        "dev",
        output_paths[1],
        train_text_hashes=train_text_hashes,
    )

    manifest = {
        "artifact": "book25-abcd-causal-lm-corpus",
        "schema_version": "1.1.0",
        "preparation_provenance": preparation_provenance(),
        "source": {
            "repository": "https://github.com/asappresearch/abcd",
            "revision": SOURCE_COMMIT,
            "file_name": source_path.name,
            "sha256": source_sha256,
            "license_scope_status": "upstream README does not confirm the license scope for each data asset",
            "project_use": "personal local learning; do not redistribute or commit dialogue-bearing outputs",
        },
        "selection": {
            "source_field": "delexed",
            "included_speakers": sorted(ALLOWED_SPEAKERS),
            "included_value": "turn.text only",
            "excluded": ["action events", "targets", "scenario", "flow/subflow", "test split"],
            "train_split": "train",
            "validation_split": "dev",
        },
        "splits": {"train": train_report, "validation": validation_report},
        "limitations": [
            "This corpus can test support-language continuation, not prove policy reasoning or business readiness.",
            "ABCD is a public benchmark with generated scenarios, not enterprise production traffic.",
            "Shared FAQ and response templates occur across source splits; validation loss is not a blind task score.",
            "No synthetic policy drafts are included because their labels and review gates remain pending.",
        ],
        "test_split_requested": False,
    }
    output_paths[2].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "built",
                "output_dir": str(output_dir),
                "train_documents": train_report["exported_conversations"],
                "validation_documents": validation_report["exported_conversations"],
                "train_sha256": train_report["output_sha256"],
                "validation_sha256": validation_report["output_sha256"],
                "manifest": str(output_paths[2]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
