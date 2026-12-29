#!/usr/bin/env python3
"""Compare text-only and role-tagged TF-IDF + LinearSVC on train/dev only."""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.svm import LinearSVC


LABELS = ("retrieve_utterance", "take_action")
FEATURE_VIEWS = ("text_only", "role_tagged")


def iter_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def iter_features(path: Path, feature: str):
    for record in iter_records(path):
        yield record[feature]


def read_metadata(path: Path) -> list[dict]:
    return [
        {
            "sample_id": record["sample_id"],
            "gold": record["gold_next_step"],
            "last_context_speaker": record["last_context_speaker"],
            "context_turn_count": record["context_turn_count"],
        }
        for record in iter_records(path)
    ]


def summarize(y_true: list[str], y_pred: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    per_class = {
        label: {
            "precision": round(float(precision[index]), 6),
            "recall": round(float(recall[index]), 6),
            "f1": round(float(f1[index]), 6),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "rows": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(sum(f1) / len(LABELS)), 6),
        "weighted_f1": round(
            float(sum(f1[index] * support[index] for index in range(len(LABELS))) / len(y_true)),
            6,
        ),
        "labels_in_order": list(LABELS),
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
        "per_class": per_class,
    }


def summarize_slices(
    metadata: list[dict],
    y_true: list[str],
    predictions: dict[str, list[str]],
    train_context_lengths: list[int],
) -> dict:
    slices: dict[str, object] = {}
    for field in ("last_context_speaker",):
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(metadata):
            groups.setdefault(str(row[field]), []).append(index)
        slices[field] = {
            value: {
                "rows": len(indexes),
                "feature_views": {
                    feature: summarize(
                        [y_true[index] for index in indexes],
                        [predictions[feature][index] for index in indexes],
                    )
                    for feature in FEATURE_VIEWS
                },
            }
            for value, indexes in sorted(groups.items())
        }

    cutoffs = [
        int(value)
        for value in np.quantile(train_context_lengths, [0.25, 0.5, 0.75], method="higher")
    ]

    def context_band(length: int) -> str:
        for index, cutoff in enumerate(cutoffs, start=1):
            if length <= cutoff:
                return f"q{index}_up_to_{cutoff}_prior_turns"
        return f"q4_over_{cutoffs[-1]}_prior_turns"

    context_groups: dict[str, list[int]] = {}
    for index, row in enumerate(metadata):
        context_groups.setdefault(context_band(int(row["context_turn_count"])), []).append(index)
    slices["context_turn_count_quartiles"] = {
        "cutoffs_from_train": cutoffs,
        "groups": {
            name: {
                "rows": len(indexes),
                "feature_views": {
                    feature: summarize(
                        [y_true[index] for index in indexes],
                        [predictions[feature][index] for index in indexes],
                    )
                    for feature in FEATURE_VIEWS
                },
            }
            for name, indexes in sorted(context_groups.items())
        },
    }
    return slices


def write_errors(path: Path, metadata: list[dict], predictions: dict[str, list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, sample in enumerate(metadata):
            row = {
                "sample_id": sample["sample_id"],
                "gold": sample["gold"],
                "last_context_speaker": sample["last_context_speaker"],
                "context_turn_count": sample["context_turn_count"],
                "predictions": {
                    feature: predictions[feature][index] for feature in FEATURE_VIEWS
                },
            }
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="train.jsonl.gz")
    parser.add_argument("--dev", required=True, type=Path, help="dev.jsonl.gz")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--errors-output", type=Path, help="Optional dev IDs/predictions JSONL")
    args = parser.parse_args()

    train_metadata = read_metadata(args.train)
    dev_metadata = read_metadata(args.dev)
    y_train = [row["gold"] for row in train_metadata]
    y_dev = [row["gold"] for row in dev_metadata]
    if set(y_train) - set(LABELS) or set(y_dev) - set(LABELS):
        raise ValueError("Unexpected next_step label in generated samples")

    label_counts = Counter(y_train)
    majority_label = sorted(label_counts, key=lambda label: (-label_counts[label], label))[0]
    majority_predictions = [majority_label] * len(y_dev)
    role_predictions = [
        "take_action" if row["last_context_speaker"] == "agent" else "retrieve_utterance"
        for row in dev_metadata
    ]
    prediction_sets: dict[str, list[str]] = {}
    feature_results = {}

    for feature in FEATURE_VIEWS:
        vectorizer = TfidfVectorizer(
            dtype=np.float32,
            ngram_range=(1, 2),
            min_df=2,
            max_features=200_000,
            sublinear_tf=True,
        )
        fit_start = time.perf_counter()
        x_train = vectorizer.fit_transform(iter_features(args.train, feature))
        vectorization_fit_seconds = time.perf_counter() - fit_start
        if x_train.shape[0] != len(y_train):
            raise ValueError(f"{feature}: train feature/label row count mismatch")

        model = LinearSVC(C=1.0, class_weight=None, max_iter=5_000, random_state=0)
        model_start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - model_start

        dev_start = time.perf_counter()
        x_dev = vectorizer.transform(iter_features(args.dev, feature))
        y_pred = model.predict(x_dev).tolist()
        predict_seconds = time.perf_counter() - dev_start
        if len(y_pred) != len(y_dev):
            raise ValueError(f"{feature}: dev prediction/label row count mismatch")

        prediction_sets[feature] = y_pred
        feature_results[feature] = {
            "vectorizer": {
                "class": "TfidfVectorizer",
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_features": 200_000,
                "sublinear_tf": True,
                "dtype": "float32",
                "fit_vocabulary_size": len(vectorizer.vocabulary_),
            },
            "classifier": {
                "class": "LinearSVC",
                "C": 1.0,
                "class_weight": None,
                "max_iter": 5_000,
                "random_state": 0,
            },
            "dev_metrics": summarize(y_dev, y_pred),
            "local_runtime_seconds": {
                "vectorizer_fit_transform_train": round(vectorization_fit_seconds, 3),
                "classifier_fit": round(fit_seconds, 3),
                "dev_transform_and_predict": round(predict_seconds, 3),
            },
        }
        del x_train, x_dev, vectorizer, model

    train_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    report = {
        "status": "local_demo",
        "source_commit": train_manifest["source_commit"],
        "source_sha256": train_manifest["source_sha256"],
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "task": "predict raw next_step for agent/action decision events",
        "sample_unit": "one raw agent/action event; no CDS value expansion or terminal-derived rows",
        "input_boundary": "prior delexed turns only; current decision turn and target excluded",
        "train_rows": len(y_train),
        "dev_rows": len(y_dev),
        "train_label_counts": dict(sorted(label_counts.items())),
        "dev_label_counts": dict(sorted(Counter(y_dev).items())),
        "label_counts_by_decision_speaker": {
            split: train_manifest["split_reports"][split]["label_counts_by_decision_speaker"]
            for split in ("train", "dev")
        },
        "test_policy": "test was not exported, fitted, scored, or used for feature/model selection",
        "train_majority_baseline": {
            "chosen_label": majority_label,
            "dev_metrics": summarize(y_dev, majority_predictions),
        },
        "last_context_speaker_rule": {
            "rule": "agent -> take_action; all other/empty speakers -> retrieve_utterance",
            "dev_metrics": summarize(y_dev, role_predictions),
            "input_caveat": "uses speaker metadata; not a text-only comparison",
        },
        "feature_views": feature_results,
        "dev_slices": summarize_slices(
            dev_metadata,
            y_dev,
            prediction_sets,
            [int(row["context_turn_count"]) for row in train_metadata],
        ),
        "limitations": [
            "This is a first lexical baseline, not the official ABCD CDS model reproduction.",
            "Full prior history is used without a token limit; no tokenizer parity is claimed.",
            "The dev comparison is for iteration; the dataset test split is not a blind holdout.",
            "Runtime is local wall-clock time and is not a production latency estimate.",
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered, encoding="utf-8")
    if args.errors_output:
        write_errors(args.errors_output, dev_metadata, prediction_sets)
    print(
        json.dumps(
            {
                "report": str(args.report),
                "train_rows": len(y_train),
                "dev_rows": len(y_dev),
                "dev_metrics": {
                    feature: {
                        "accuracy": feature_results[feature]["dev_metrics"]["accuracy"],
                        "macro_f1": feature_results[feature]["dev_metrics"]["macro_f1"],
                    }
                    for feature in FEATURE_VIEWS
                },
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
