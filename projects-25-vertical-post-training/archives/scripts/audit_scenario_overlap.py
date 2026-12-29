#!/usr/bin/env python3
"""Compare source scenario fixtures across ABCD train and dev without exporting values."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (dict, list, str)):
        return bool(value)
    return True


def overlap_counts(train_values: list[Any], dev_values: list[Any]) -> dict[str, int]:
    train_support = Counter(
        canonical_hash(value) for value in train_values if has_content(value)
    )
    comparable_dev = [value for value in dev_values if has_content(value)]
    matched_dev = sum(canonical_hash(value) in train_support for value in comparable_dev)
    matching_pairs = sum(
        train_support.get(canonical_hash(value), 0) for value in comparable_dev
    )
    return {
        "train_nonempty_records": sum(has_content(value) for value in train_values),
        "dev_nonempty_records": len(comparable_dev),
        "dev_records_with_exact_train_match": matched_dev,
        "cross_split_matching_pairs": matching_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("sample manifest has an unexpected ABCD source commit")

    source_hash = sha256_file(args.data)
    if source_hash != manifest.get("source_sha256"):
        raise ValueError("source data hash does not match the sample manifest")
    source_size = args.data.stat().st_size
    if source_size != manifest.get("source_bytes"):
        raise ValueError("source data size does not match the sample manifest")

    # The fixed ABCD source is one JSON object. json.load materializes that object,
    # while the audit calculations below access only train and dev keys.
    with gzip.open(args.data, "rt", encoding="utf-8") as stream:
        dataset = json.load(stream)
    train = dataset.get("train")
    dev = dataset.get("dev")
    if not isinstance(train, list) or not isinstance(dev, list):
        raise ValueError("source data must contain train and dev conversation lists")

    for split_name, conversations in (("train", train), ("dev", dev)):
        ids = [conversation.get("convo_id") for conversation in conversations]
        if any(convo_id is None for convo_id in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{split_name} convo_id values must be present and unique")
        if any(not isinstance(conversation.get("scenario"), dict) for conversation in conversations):
            raise ValueError(f"every {split_name} conversation must have a scenario object")

    train_ids = {conversation["convo_id"] for conversation in train}
    dev_ids = {conversation["convo_id"] for conversation in dev}
    if train_ids & dev_ids:
        raise ValueError("train and dev share convo_id values")

    components = {}
    for component in ("scenario", "personal", "order", "product"):
        train_values = [
            conversation["scenario"]
            if component == "scenario"
            else conversation["scenario"].get(component)
            for conversation in train
        ]
        dev_values = [
            conversation["scenario"]
            if component == "scenario"
            else conversation["scenario"].get(component)
            for conversation in dev
        ]
        components[component] = overlap_counts(train_values, dev_values)

    report = {
        "source_commit": SOURCE_COMMIT,
        "source_sha256": source_hash,
        "source_bytes": source_size,
        "split_conversation_counts": {"train": len(train), "dev": len(dev)},
        "cross_split_exact_component_matches": components,
        "method": "SHA-256 of canonical JSON values with sorted keys and compact separators; empty values are excluded",
        "method_limits": [
            "An exact scenario match is a source-fixture equality check, not a semantic template or parent-case detector.",
            "Repeated personal, order, or product components do not by themselves establish a duplicated conversation or leakage.",
            "ABCD stores no stable parent-case identifier in the scenario structure documented by the fixed README.",
            "The source is one JSON object; json.load materializes it, including its test key, but this audit accesses and compares only train and dev.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
