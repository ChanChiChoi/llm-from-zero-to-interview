#!/usr/bin/env python3
"""Select a deterministic, stratified sample of dev errors without exporting text."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def read_gzip_jsonl(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def context_band(turn_count: int, cutoffs: list[int]) -> str:
    if turn_count == 0:
        return "q0_empty"
    lower = 1
    for index, cutoff in enumerate(cutoffs, start=1):
        if turn_count <= cutoff:
            return f"q{index}_{lower}_to_{cutoff}"
        lower = cutoff + 1
    return f"q{len(cutoffs) + 1}_{lower}_plus"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", required=True, type=Path, help="dev.jsonl.gz")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--cutoffs", default="5,11,17", help="train-derived context turn cutoffs"
    )
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--feature-view", default="role_tagged")
    args = parser.parse_args()

    cutoffs = [int(value) for value in args.cutoffs.split(",")]
    if not cutoffs or cutoffs != sorted(set(cutoffs)) or cutoffs[0] < 0:
        raise ValueError("--cutoffs must be unique, increasing, non-negative integers")
    if args.per_stratum < 1:
        raise ValueError("--per-stratum must be at least 1")

    repo_root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    if output == repo_root or repo_root in output.parents:
        raise ValueError("Review output must be written outside the repository")

    predictions = {}
    for row in read_jsonl(args.predictions):
        sample_id = row["sample_id"]
        if sample_id in predictions:
            raise ValueError(f"Duplicate prediction sample_id: {sample_id}")
        predictions[sample_id] = row

    strata = defaultdict(list)
    seen = set()
    for sample in read_gzip_jsonl(args.dev):
        sample_id = sample["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate dev sample_id: {sample_id}")
        seen.add(sample_id)
        if sample_id not in predictions:
            raise ValueError(f"Missing prediction for dev sample_id: {sample_id}")

        row = predictions[sample_id]
        gold = row["gold"]
        predicted = row["predictions"][args.feature_view]
        if predicted == gold:
            continue
        band = context_band(int(sample["context_turn_count"]), cutoffs)
        stratum = (gold, predicted, band)
        order_key = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
        strata[stratum].append((order_key, sample, row))

    if seen != set(predictions):
        extra = set(predictions) - seen
        raise ValueError(f"Predictions include non-dev or missing dev rows: {len(extra)}")

    selected = []
    for stratum in sorted(strata):
        for order_key, sample, row in sorted(strata[stratum])[: args.per_stratum]:
            selected.append(
                {
                    "sample_id": sample["sample_id"],
                    "gold": row["gold"],
                    "predicted": row["predictions"][args.feature_view],
                    "feature_view": args.feature_view,
                    "context_turn_count": int(sample["context_turn_count"]),
                    "context_band": stratum[2],
                    "last_context_speaker": sample["last_context_speaker"],
                    "selection_sha256": order_key,
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(selected, start=1):
            stream.write(json.dumps({"review_index": index, **row}, sort_keys=True) + "\n")

    print(
        json.dumps(
            {
                "dev_rows": len(seen),
                "error_strata": len(strata),
                "selected_rows": len(selected),
                "feature_view": args.feature_view,
                "train_derived_cutoffs": cutoffs,
                "per_stratum": args.per_stratum,
                "output": str(output),
                "dialogue_text_exported": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
