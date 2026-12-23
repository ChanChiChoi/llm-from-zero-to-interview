from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from bank_routing.data import MANIFEST_PATH, PROJECT_ROOT, SPLIT_DIR, read_source_csv


REPORT_DIR = PROJECT_ROOT / "reports"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(path: Path) -> tuple[list[str], list[str]]:
    rows = read_source_csv(path)
    return [row["text"] for row in rows], [row["category"] for row in rows]


def score(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, labels=labels, average="weighted"),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
    }


def top_confusions(
    y_true: list[str], y_pred: list[str], limit: int = 20
) -> dict:
    pair_counts = Counter(
        (actual, predicted)
        for actual, predicted in zip(y_true, y_pred, strict=True)
        if actual != predicted
    )
    support_by_intent = Counter(y_true)
    error_count = sum(pair_counts.values())
    pairs = []
    for (actual, predicted), count in sorted(
        pair_counts.items(), key=lambda item: (-item[1], item[0])
    )[:limit]:
        pairs.append(
            {
                "true_intent": actual,
                "predicted_intent": predicted,
                "count": count,
                "true_intent_support": support_by_intent[actual],
                "share_of_true_intent": count / support_by_intent[actual],
                "share_of_all_errors": count / error_count,
            }
        )
    return {"error_count": error_count, "top_pairs": pairs}


def write_per_class(path: Path, results: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["method", "intent", "precision", "recall", "f1", "support"],
        )
        writer.writeheader()
        for method, result in results.items():
            for label, values in result["per_class"].items():
                writer.writerow({"method": method, "intent": label, **values})


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_path = SPLIT_DIR / "train.csv"
    validation_path = SPLIT_DIR / "validation.csv"
    x_train, y_train = load_split(train_path)
    x_validation, y_validation = load_split(validation_path)
    labels = sorted(set(y_train) | set(y_validation))
    if set(y_train) != set(y_validation):
        raise ValueError("Fit and validation splits must contain the same intent set.")

    class_counts = Counter(y_train)
    majority_count = max(class_counts.values())
    majority_label = min(label for label, count in class_counts.items() if count == majority_count)
    majority_predictions = [majority_label] * len(y_validation)
    results = {
        "majority_class": score(y_validation, majority_predictions, labels),
    }

    classifier = make_pipeline(
        TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        ),
        LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=42),
    )
    fit_started = time.perf_counter()
    classifier.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    tfidf_predictions = classifier.predict(x_validation).tolist()
    predict_seconds = time.perf_counter() - predict_started
    results["tfidf_linear_svc"] = score(y_validation, tfidf_predictions, labels)
    confusion_analysis = top_confusions(y_validation, tfidf_predictions)

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": manifest["dataset"],
        "upstream_revision": manifest["upstream_revision"],
        "dataset_manifest_sha256": sha256_file(MANIFEST_PATH),
        "evaluation_split": "validation",
        "official_test_evaluated": False,
        "official_test_used_for_training_or_model_selection": False,
        "official_test_read_for_integrity_audit": True,
        "counts": {
            "fit_train_rows": len(x_train),
            "validation_rows": len(x_validation),
            "intent_count": len(labels),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
        },
        "models": {
            "majority_class": {
                "selected_label_from_fit_split": majority_label,
                "metrics": {k: v for k, v in results["majority_class"].items() if k != "per_class"},
            },
            "tfidf_linear_svc": {
                "vectorizer": {
                    "lowercase": True,
                    "strip_accents": "unicode",
                    "ngram_range": [1, 2],
                    "min_df": 1,
                    "sublinear_tf": True,
                },
                "classifier": {
                    "class": "sklearn.svm.LinearSVC",
                    "C": 1.0,
                    "dual": "auto",
                    "max_iter": 5000,
                    "random_state": 42,
                },
                "fit_seconds": fit_seconds,
                "batch_predict_seconds": predict_seconds,
                "batch_predict_ms_per_example": predict_seconds * 1000 / len(x_validation),
                "metrics": {k: v for k, v in results["tfidf_linear_svc"].items() if k != "per_class"},
                "score_note": "LinearSVC scores are not calibrated probabilities; no review threshold is inferred.",
            },
        },
        "per_class": {
            method: values["per_class"] for method, values in results.items()
        },
        "confusion_analysis": {
            "tfidf_linear_svc": confusion_analysis,
            "definition": (
                "Pairs are ordered by descending count. share_of_true_intent is the "
                "fraction of validation examples with that true label sent to this "
                "predicted label; share_of_all_errors is the pair's fraction of all "
                "TF-IDF/LinearSVC validation mistakes."
            ),
        },
        "method_boundary": (
            "This is an initial validation run. Use the validation split for iteration. "
            "The official test split was read only for integrity checks (hash, schema, "
            "row and class counts, duplicate counts, and exact-text overlap); it was "
            "not used for training, feature/parameter/threshold selection, or model "
            "metrics. Report that audit exposure when publishing a later official-test "
            "result."
        ),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "baseline-validation.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_per_class(REPORT_DIR / "baseline-validation-per-class.csv", results)

    for method, values in results.items():
        print(
            f"{method}: accuracy={values['accuracy']:.4f}, "
            f"macro_f1={values['macro_f1']:.4f}, weighted_f1={values['weighted_f1']:.4f}"
        )
    print(f"Fit seconds: {fit_seconds:.3f}")
    print(f"Validation batch prediction seconds: {predict_seconds:.3f}")
    print(f"Report: {report_path.relative_to(PROJECT_ROOT)}")
    print("Official test split was not used.")


if __name__ == "__main__":
    main()
