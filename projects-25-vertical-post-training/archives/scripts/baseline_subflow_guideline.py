#!/usr/bin/env python3
"""Train a 55-way subflow classifier and resolve each prediction to a guideline."""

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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC


FEATURE_VIEWS = ("text_only", "role_tagged")
TOP_K = 3


def iter_records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def iter_features(path: Path, feature: str):
    for record in iter_records(path):
        if int(record["prior_customer_turn_count"]) > 0:
            yield record[feature]


def read_metadata(path: Path) -> list[dict]:
    return [
        {
            "sample_id": record["sample_id"],
            "convo_id": record["convo_id"],
            "gold": record["gold_subflow"],
            "context_turn_count": int(record["context_turn_count"]),
            "prior_customer_turn_count": int(record["prior_customer_turn_count"]),
        }
        for record in iter_records(path)
    ]


def first_per_conversation(metadata: list[dict]) -> list[int]:
    seen: set[object] = set()
    indexes: list[int] = []
    for index, row in enumerate(metadata):
        convo_id = row["convo_id"]
        if convo_id not in seen:
            seen.add(convo_id)
            indexes.append(index)
    return indexes


def summarize(
    y_true: list[str],
    y_pred: list[str],
    topk_predictions: list[list[str]],
    labels: tuple[str, ...],
) -> dict:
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
    return {
        "rows": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1_over_all_55_labels": round(float(np.mean(f1)), 6),
        "weighted_f1": round(
            float(sum(f1[index] * support[index] for index in range(len(labels))) / len(y_true)),
            6,
        ),
        "top3_intent_accuracy": round(
            sum(y_true[index] in topk_predictions[index] for index in range(len(y_true)))
            / len(y_true),
            6,
        ),
        "per_class": per_class,
    }


def top_confusions(
    y_true: list[str], y_pred: list[str], limit: int = 20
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


def context_slices(
    metadata: list[dict],
    y_true: list[str],
    predictions: dict[str, list[str]],
    topk: dict[str, list[list[str]]],
    labels: tuple[str, ...],
    train_lengths: list[int],
) -> dict:
    cutoffs = [
        int(value)
        for value in np.quantile(train_lengths, [0.25, 0.5, 0.75], method="higher")
    ]

    def band(length: int) -> str:
        for index, cutoff in enumerate(cutoffs, start=1):
            if length <= cutoff:
                return f"q{index}_up_to_{cutoff}_prior_turns"
        return f"q4_over_{cutoffs[-1]}_prior_turns"

    groups: dict[str, list[int]] = {}
    for index, row in enumerate(metadata):
        groups.setdefault(band(row["context_turn_count"]), []).append(index)
    return {
        "cutoffs_from_train": cutoffs,
        "groups": {
            name: {
                "rows": len(indexes),
                "feature_views": {
                    feature: summarize(
                        [y_true[index] for index in indexes],
                        [predictions[feature][index] for index in indexes],
                        [topk[feature][index] for index in indexes],
                        labels,
                    )
                    for feature in FEATURE_VIEWS
                },
            }
            for name, indexes in sorted(groups.items())
        },
    }


def write_errors(
    path: Path,
    metadata: list[dict],
    predictions: dict[str, list[str]],
    topk: dict[str, list[list[str]]],
    mapping: dict[str, dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, sample in enumerate(metadata):
            row = {
                "sample_id": sample["sample_id"],
                "gold_subflow": sample["gold"],
                "predictions": {},
            }
            for feature in FEATURE_VIEWS:
                predicted = predictions[feature][index]
                choices = topk[feature][index]
                row["predictions"][feature] = {
                    "top1_intent": predicted,
                    "top1_guideline": {
                        "flow": mapping[predicted]["guideline_flow"],
                        "subflow": mapping[predicted]["guideline_subflow"],
                    },
                    "top3_intents": choices,
                    "top3_guidelines": [
                        {
                            "flow": mapping[label]["guideline_flow"],
                            "subflow": mapping[label]["guideline_subflow"],
                        }
                        for label in choices
                    ],
                }
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--errors-output", type=Path)
    args = parser.parse_args()

    mapping_doc = json.loads(args.mapping.read_text(encoding="utf-8"))
    mapping = {row["intent"]: row for row in mapping_doc["mappings"]}
    if len(mapping) != 55:
        raise ValueError("The pinned policy catalog must map exactly 55 intent labels")

    all_train_metadata = read_metadata(args.train)
    all_dev_metadata = read_metadata(args.dev)
    train_metadata = [
        row for row in all_train_metadata if row["prior_customer_turn_count"] > 0
    ]
    dev_metadata = [
        row for row in all_dev_metadata if row["prior_customer_turn_count"] > 0
    ]
    if not train_metadata or not dev_metadata:
        raise ValueError("No decision rows have a prior customer turn")
    y_train = [row["gold"] for row in train_metadata]
    y_dev = [row["gold"] for row in dev_metadata]
    labels = tuple(sorted(mapping))
    if set(y_train) - set(labels) or set(y_dev) - set(labels):
        raise ValueError("Sample target includes a label without a guideline mapping")
    if set(y_train) != set(labels):
        raise ValueError("Train split does not contain all 55 mapped intent labels")

    train_label_counts = Counter(y_train)
    majority_label = sorted(
        train_label_counts, key=lambda label: (-train_label_counts[label], label)
    )[0]
    majority_predictions = [majority_label] * len(y_dev)
    majority_topk = [[majority_label] for _ in y_dev]
    predictions: dict[str, list[str]] = {}
    topk_predictions: dict[str, list[list[str]]] = {}
    feature_results: dict[str, dict] = {}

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
        vectorizer_seconds = time.perf_counter() - fit_start
        if x_train.shape[0] != len(y_train):
            raise ValueError(f"{feature}: train feature/label row count mismatch")

        model = LinearSVC(C=1.0, class_weight=None, max_iter=5_000, random_state=0)
        model_start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - model_start
        if set(model.classes_) != set(labels):
            raise ValueError("Classifier classes differ from the pinned 55-label catalog")

        predict_start = time.perf_counter()
        x_dev = vectorizer.transform(iter_features(args.dev, feature))
        decision_scores = model.decision_function(x_dev)
        y_pred = model.predict(x_dev).tolist()
        predict_seconds = time.perf_counter() - predict_start
        ranked = np.argsort(-decision_scores, axis=1)[:, :TOP_K]
        topk = [[str(model.classes_[column]) for column in row] for row in ranked]
        if len(y_pred) != len(y_dev):
            raise ValueError(f"{feature}: dev prediction/label row count mismatch")

        predictions[feature] = y_pred
        topk_predictions[feature] = topk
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
            "dev_metrics_by_decision_turn": summarize(y_dev, y_pred, topk, labels),
            "dev_metrics_on_first_eligible_decision_per_conversation": summarize(
                [y_dev[index] for index in first_per_conversation(dev_metadata)],
                [y_pred[index] for index in first_per_conversation(dev_metadata)],
                [topk[index] for index in first_per_conversation(dev_metadata)],
                labels,
            ),
            "top_confusions": top_confusions(y_dev, y_pred),
            "local_runtime_seconds": {
                "vectorizer_fit_transform_train": round(vectorizer_seconds, 3),
                "classifier_fit": round(fit_seconds, 3),
                "dev_transform_predict_and_rank": round(predict_seconds, 3),
            },
        }
        del x_train, x_dev, vectorizer, model

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_first = first_per_conversation(train_metadata)
    dev_first = first_per_conversation(dev_metadata)
    report = {
        "status": "local_demo",
        "source_commit": manifest["source_commit"],
        "source_sha256": manifest["source_sha256"],
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "task": "predict targets[0] from prior delexed turns, then resolve top intent candidates to fixed guideline leaves",
        "sample_unit": "one raw agent/action decision prefix after at least one prior customer turn; each conversation can contribute multiple turns",
        "input_boundary": "all delexed turns strictly before the current agent/action event, with optional explicit role markers",
        "eligibility_rule": "exclude decision rows with no prior customer turn; they have no customer request for a recommendation to act on",
        "excluded_inputs": [
            "scenario.flow and scenario.subflow",
            "current decision turn and all target fields",
            "current or future action values",
        ],
        "train_decision_rows_total": len(all_train_metadata),
        "dev_decision_rows_total": len(all_dev_metadata),
        "train_rows_after_customer_context_gate": len(y_train),
        "dev_rows_after_customer_context_gate": len(y_dev),
        "train_rows_without_prior_customer_excluded": len(all_train_metadata) - len(train_metadata),
        "dev_rows_without_prior_customer_excluded": len(all_dev_metadata) - len(dev_metadata),
        "train_conversations_with_eligible_decision": len(train_first),
        "dev_conversations_with_eligible_decision": len(dev_first),
        "label_count": len(labels),
        "train_label_counts": dict(sorted(train_label_counts.items())),
        "dev_label_counts": dict(sorted(Counter(y_dev).items())),
        "guideline_catalog": {
            "crosswalk_entries": len(mapping),
            "predicted_label_to_guideline_resolution_coverage": 1.0,
            "note": "Catalog lookup is deterministic after label prediction. Textual policy compliance and action recommendation are not evaluated.",
        },
        "test_policy": "test split was not iterated for this experiment",
        "train_majority_baseline": {
            "chosen_label": majority_label,
            "dev_metrics_by_decision_turn": summarize(
                y_dev, majority_predictions, majority_topk, labels
            ),
        },
        "feature_views": feature_results,
        "dev_context_length_slices": context_slices(
            dev_metadata,
            y_dev,
            predictions,
            topk_predictions,
            labels,
            [row["context_turn_count"] for row in train_metadata],
        ),
        "limitations": [
            "The crosswalk only locates a fixed guideline leaf; it does not infer the next action, verify action preconditions, or produce a policy-compliant answer.",
            "targets[0] is constant within each conversation in the audited train/dev data, but each decision-turn row remains a repeated observation of that conversation label.",
            "Eligible decision-turn scores weight longer conversations more heavily; first eligible decision per conversation is reported as a companion view.",
            "Rows before the first customer message are excluded from model fit and scoring; this experiment does not determine a greeting policy.",
            "This is one fixed train/dev lexical baseline, not a production estimate or the official ABCD model reproduction.",
            "No threshold, confidence calibration, human review cost, or policy owner approval is included.",
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered, encoding="utf-8")
    if args.errors_output:
        write_errors(args.errors_output, dev_metadata, predictions, topk_predictions, mapping)
    print(
        json.dumps(
            {
                "report": str(args.report),
                "train_rows": len(y_train),
                "dev_rows": len(y_dev),
                "train_conversations": len(train_first),
                "dev_conversations": len(dev_first),
                "dev_metrics": {
                    feature: {
                        "turn_accuracy": feature_results[feature][
                            "dev_metrics_by_decision_turn"
                        ]["accuracy"],
                        "turn_macro_f1": feature_results[feature][
                            "dev_metrics_by_decision_turn"
                        ]["macro_f1_over_all_55_labels"],
                        "first_eligible_decision_accuracy": feature_results[feature][
                            "dev_metrics_on_first_eligible_decision_per_conversation"
                        ]["accuracy"],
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
