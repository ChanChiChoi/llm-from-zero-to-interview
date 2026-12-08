#!/usr/bin/env python3
"""Fit a global raw-action event classifier on train and score dev only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.svm import LinearSVC


FEATURE_VIEWS = ("text_only", "role_tagged")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def is_eligible(record: dict) -> bool:
    return (
        int(record["prior_customer_turn_count"]) > 0
        and record["gold_next_step"] == "take_action"
    )


def iter_features(path: Path, feature: str):
    for record in iter_records(path):
        if is_eligible(record):
            yield record[feature]


def read_metadata(path: Path) -> list[dict]:
    return [
        {
            "sample_id": record["sample_id"],
            "gold": record["gold_action_label"],
            "gold_subflow": record["gold_subflow"],
            "last_context_speaker": record["last_context_speaker"],
            "context_turn_count": int(record["context_turn_count"]),
        }
        for record in iter_records(path)
        if is_eligible(record)
    ]


def summarize(y_true: list[str], y_pred: list[str], labels: tuple[str, ...]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        label: {
            "precision": round(float(precision[index]), 6),
            "recall": round(float(recall[index]), 6),
            "f1": round(float(f1[index]), 6),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "rows": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(np.mean(f1)), 6),
        "weighted_f1": round(float(np.average(f1, weights=support)), 6),
        "labels_in_order": list(labels),
        "confusion_matrix_rows_true_columns_predicted": matrix.tolist(),
        "per_class": per_class,
    }


def top_confusions(
    y_true: list[str], y_pred: list[str], limit: int = 25
) -> list[dict]:
    counts = Counter(
        (gold, predicted)
        for gold, predicted in zip(y_true, y_pred)
        if gold != predicted
    )
    return [
        {"gold": gold, "predicted": predicted, "count": count}
        for (gold, predicted), count in counts.most_common(limit)
    ]


def write_errors(
    path: Path,
    metadata: list[dict],
    predictions: dict[str, list[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(metadata):
            stream.write(
                json.dumps(
                    {
                        "sample_id": row["sample_id"],
                        "gold_action_label": row["gold"],
                        "gold_subflow_for_oracle_slicing_only": row["gold_subflow"],
                        "last_context_speaker": row["last_context_speaker"],
                        "context_turn_count": row["context_turn_count"],
                        "predictions": {
                            feature: predictions[feature][index]
                            for feature in FEATURE_VIEWS
                        },
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--errors-output", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["source_commit"] != "6b8700ce67c6b37b062dd7a60abc76d7ef832a97":
        raise ValueError("Decision samples use an unexpected ABCD revision")
    dev_metadata_from_manifest = manifest["split_reports"]["dev"]
    train_metadata_from_manifest = manifest["split_reports"]["train"]
    if args.train.name != train_metadata_from_manifest["file"]:
        raise ValueError("The supplied samples are not the manifest's train file")
    if args.train.stat().st_size != train_metadata_from_manifest["file_bytes"]:
        raise ValueError("The supplied train sample file size does not match the manifest")
    if args.dev.name != dev_metadata_from_manifest["file"]:
        raise ValueError("The supplied samples are not the manifest's dev file")
    if args.dev.stat().st_size != dev_metadata_from_manifest["file_bytes"]:
        raise ValueError("The supplied dev sample file size does not match the manifest")

    ontology = json.loads(args.ontology.read_text(encoding="utf-8"))
    ontology_actions = {
        label
        for action_map in ontology["actions"].values()
        for label in action_map
    }
    train_metadata = read_metadata(args.train)
    dev_metadata = read_metadata(args.dev)
    y_train = [row["gold"] for row in train_metadata]
    y_dev = [row["gold"] for row in dev_metadata]
    labels = tuple(sorted(set(y_train)))
    if not labels or set(y_dev) - set(labels):
        raise ValueError("Dev action labels are missing from the train label set")
    if set(labels) - ontology_actions:
        raise ValueError("A train action label is absent from the pinned ontology")
    if len(labels) != 30:
        raise ValueError(f"Expected the 30 observed ontology action labels, got {len(labels)}")

    train_counts = Counter(y_train)
    majority_label = sorted(train_counts, key=lambda label: (-train_counts[label], label))[0]
    majority_predictions = [majority_label] * len(y_dev)
    predictions: dict[str, list[str]] = {}
    feature_results: dict[str, dict] = {}

    for feature in FEATURE_VIEWS:
        vectorizer = TfidfVectorizer(
            dtype=np.float32,
            ngram_range=(1, 2),
            min_df=2,
            max_features=200_000,
            sublinear_tf=True,
        )
        vector_start = time.perf_counter()
        x_train = vectorizer.fit_transform(iter_features(args.train, feature))
        vector_seconds = time.perf_counter() - vector_start
        if x_train.shape[0] != len(y_train):
            raise ValueError(f"{feature}: train feature/label row count mismatch")

        model = LinearSVC(C=1.0, class_weight=None, max_iter=5_000, random_state=0)
        fit_start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        if set(model.classes_) != set(labels):
            raise ValueError("Classifier classes differ from the train action label set")

        predict_start = time.perf_counter()
        x_dev = vectorizer.transform(iter_features(args.dev, feature))
        y_pred = model.predict(x_dev).tolist()
        predict_seconds = time.perf_counter() - predict_start
        if len(y_pred) != len(y_dev):
            raise ValueError(f"{feature}: dev prediction/label row count mismatch")

        predictions[feature] = y_pred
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
            "dev_metrics": summarize(y_dev, y_pred, labels),
            "top_confusions": top_confusions(y_dev, y_pred),
            "local_runtime_seconds": {
                "vectorizer_fit_transform_train": round(vector_seconds, 3),
                "classifier_fit": round(fit_seconds, 3),
                "dev_transform_and_predict": round(predict_seconds, 3),
            },
        }
        del x_train, x_dev, vectorizer, model

    if args.errors_output:
        write_errors(args.errors_output, dev_metadata, predictions)

    report = {
        "status": "local_demo",
        "source_commit": manifest["source_commit"],
        "source_sha256": manifest["source_sha256"],
        "dev_samples_sha256": sha256_file(args.dev),
        "train_samples_sha256": sha256_file(args.train),
        "manifest_sha256": sha256_file(args.manifest),
        "ontology_sha256": sha256_file(args.ontology),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "task": "predict the recorded targets[2] action label on action-event decision rows",
        "sample_unit": "one customer-context raw action decision; a conversation may contribute multiple rows",
        "input_boundary": "prior delexed turns only; current event text and target labels are excluded",
        "feature_views": list(FEATURE_VIEWS),
        "eligibility_rule": "gold_next_step=take_action and prior_customer_turn_count>0; conditional action-name diagnostic, not end-to-end next-step prediction",
        "excluded_inputs": [
            "gold_subflow is kept only as error-analysis metadata and is not an input feature",
            "current target action and action-turn text are not input features",
            "per-intent KB menus do not mask the global action label set",
        ],
        "action_label_set": list(labels),
        "train_rows": len(y_train),
        "dev_rows": len(y_dev),
        "train_label_counts": dict(sorted(train_counts.items())),
        "dev_label_counts": dict(sorted(Counter(y_dev).items())),
        "train_majority_baseline": {
            "chosen_label": majority_label,
            "dev_metrics": summarize(y_dev, majority_predictions, labels),
        },
        "feature_results": feature_results,
        "test_policy": "test was not exported, fitted, scored, or used for feature/model selection",
        "interpretation_limit": "Scores measure recorded action-label agreement on gold action rows. They do not measure policy compliance, menu recommendation quality, value accuracy, or end-to-end task success.",
        "runtime_environment": {
            "cpu_count": os.cpu_count(),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(args.report),
                "train_rows": len(y_train),
                "dev_rows": len(y_dev),
                "label_count": len(labels),
                "majority_label": majority_label,
                "feature_metrics": {
                    feature: {
                        "accuracy": feature_results[feature]["dev_metrics"]["accuracy"],
                        "macro_f1": feature_results[feature]["dev_metrics"]["macro_f1"],
                        "runtime": feature_results[feature]["local_runtime_seconds"],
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
