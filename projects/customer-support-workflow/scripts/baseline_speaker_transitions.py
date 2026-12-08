#!/usr/bin/env python3
"""Evaluate a train-derived suffix lookup over prior dialogue speaker roles."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import sklearn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


LABELS = ("retrieve_utterance", "take_action")
SPEAKERS = ("customer", "agent", "action")
SPEAKER_LINE = re.compile(r"^<(customer|agent|action)>", re.MULTILINE)


def iter_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def read_rows(path: Path) -> list[tuple[tuple[str, ...], str]]:
    rows = []
    for record in iter_records(path):
        speakers = tuple(SPEAKER_LINE.findall(record["role_tagged"]))
        if any(speaker not in SPEAKERS for speaker in speakers):
            raise ValueError("Unexpected speaker in role-tagged context")
        if len(speakers) != int(record["context_turn_count"]):
            raise ValueError(
                f"Speaker/context mismatch for sample_id={record['sample_id']}"
            )
        label = record["gold_next_step"]
        if label not in LABELS:
            raise ValueError(f"Unexpected next_step label: {label}")
        rows.append((speakers, label))
    return rows


def summarize(y_true: list[str], y_pred: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return {
        "rows": len(y_true),
        "accuracy": round(sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true), 6),
        "macro_f1": round(float(sum(f1) / len(LABELS)), 6),
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(
            y_true, y_pred, labels=LABELS
        ).tolist(),
        "labels_in_order": list(LABELS),
        "per_class": {
            label: {
                "precision": round(float(precision[index]), 6),
                "recall": round(float(recall[index]), 6),
                "f1": round(float(f1[index]), 6),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="train.jsonl.gz")
    parser.add_argument("--dev", required=True, type=Path, help="dev.jsonl.gz")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--max-context-speakers", type=int, default=8)
    args = parser.parse_args()
    if args.max_context_speakers < 1:
        raise ValueError("--max-context-speakers must be at least 1")

    train = read_rows(args.train)
    dev = read_rows(args.dev)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("included_splits") != ["train", "dev"]:
        raise ValueError("Manifest must describe train/dev-only decision samples")
    expected_rows = {
        split: int(manifest["split_reports"][split]["rows"])
        for split in ("train", "dev")
    }
    if expected_rows != {"train": len(train), "dev": len(dev)}:
        raise ValueError("Manifest row counts do not match train/dev samples")
    train_labels = [label for _, label in train]
    dev_labels = [label for _, label in dev]
    label_counts = Counter(train_labels)
    fallback = sorted(label_counts, key=lambda label: (-label_counts[label], label))[0]
    majority_metrics = summarize(dev_labels, [fallback] * len(dev_labels))

    result_by_suffix_length = {}
    for max_length in range(1, args.max_context_speakers + 1):
        state_counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for speakers, label in train:
            for length in range(1, min(max_length, len(speakers)) + 1):
                state_counts[speakers[-length:]][label] += 1

        predictions = []
        used_state_lengths: Counter = Counter()
        for speakers, _ in dev:
            chosen_state = None
            for length in range(min(max_length, len(speakers)), 0, -1):
                candidate = speakers[-length:]
                if candidate in state_counts:
                    chosen_state = candidate
                    break
            if chosen_state is None:
                predictions.append(fallback)
                used_state_lengths[0] += 1
                continue

            counts = state_counts[chosen_state]
            prediction = sorted(counts, key=lambda label: (-counts[label], label))[0]
            predictions.append(prediction)
            used_state_lengths[len(chosen_state)] += 1

        result_by_suffix_length[str(max_length)] = {
            "train_state_count": len(state_counts),
            "dev_prediction_state_lengths": {
                str(length): count for length, count in sorted(used_state_lengths.items())
            },
            "dev_metrics": summarize(dev_labels, predictions),
        }

    report = {
        "status": "local_demo",
        "source_commit": manifest["source_commit"],
        "source_sha256": manifest["source_sha256"],
        "task": "predict raw next_step from prior speaker-role sequence only",
        "sample_unit": "one raw agent/action decision event",
        "input_boundary": "speaker roles from prior turns only; no utterance text, scenario, guideline, or current target",
        "algorithm": {
            "type": "empirical suffix-state lookup with backoff",
            "max_context_speakers_sweep": list(
                range(1, args.max_context_speakers + 1)
            ),
            "state": "the last 1..K prior speaker roles",
            "prediction": "most frequent train label for the longest suffix observed in train",
            "unseen_or_empty_fallback": fallback,
            "tie_break": "lexicographic label order",
            "train_majority_label": fallback,
        },
        "python": __import__("platform").python_version(),
        "scikit_learn": sklearn.__version__,
        "train_rows": len(train),
        "dev_rows": len(dev),
        "train_label_counts": dict(sorted(label_counts.items())),
        "dev_label_counts": dict(sorted(Counter(dev_labels).items())),
        "train_majority_baseline_dev_metrics": majority_metrics,
        "suffix_length_sweep": result_by_suffix_length,
        "test_policy": "test not read or used",
        "interpretation_boundary": "structural transition diagnostic only; not a policy-aware business rule or production result",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "train_rows": len(train),
                "dev_rows": len(dev),
                "fallback": fallback,
                "max_context_speakers": args.max_context_speakers,
                "report": str(args.report),
                "test_read": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
