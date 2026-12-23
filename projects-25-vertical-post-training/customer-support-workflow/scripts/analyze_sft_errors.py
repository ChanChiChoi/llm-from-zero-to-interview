#!/usr/bin/env python3
"""Slice full-dev raw-action SFT predictions and produce a privacy-safe review queue."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
INVALID_LABEL = "__INVALID_JSON__"
HISTORY_PREFIX = "目标之前的历史：\n"
ROLE_MARKER = re.compile(r"(?m)^<([^>\r\n]+)> ")
ANALYZER_VERSION = "raw-action-sft-error-analysis-v0.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must stay outside the Git repository: {resolved}")
    return resolved


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(item)
    return rows


def safe_child(directory: Path, filename: Any, label: str) -> Path:
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Missing {label} filename in manifest")
    path = (directory / filename).resolve()
    if path.parent != directory.resolve():
        raise ValueError(f"{label} must be a direct child of the input directory")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def history_content(data_row: dict[str, Any]) -> str:
    prompt = data_row.get("prompt")
    if not isinstance(prompt, list):
        raise ValueError("SFT row is missing its prompt message list")
    user_messages = [
        message
        for message in prompt
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if len(user_messages) != 1 or not isinstance(user_messages[0].get("content"), str):
        raise ValueError("Expected exactly one user message containing the history")
    content = user_messages[0]["content"]
    return content[len(HISTORY_PREFIX) :] if content.startswith(HISTORY_PREFIX) else content


def action_target(data_row: dict[str, Any]) -> str:
    completion = data_row.get("completion")
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("SFT row must contain one assistant completion")
    message = completion[0]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("SFT completion must be an assistant message")
    try:
        target = json.loads(message.get("content", ""))
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("SFT assistant target is not valid JSON") from error
    action_name = target.get("action_name") if isinstance(target, dict) else None
    if not isinstance(action_name, str) or not action_name:
        raise ValueError("SFT assistant target has no non-empty action_name")
    return action_name


def nonnegative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def context_bin(turn_count: int) -> str:
    if turn_count == 0:
        return "0"
    if turn_count <= 5:
        return "1-5"
    if turn_count <= 10:
        return "6-10"
    if turn_count <= 20:
        return "11-20"
    return "21+"


def customer_turn_bin(turn_count: int) -> str:
    if turn_count == 0:
        return "0"
    if turn_count == 1:
        return "1"
    if turn_count <= 3:
        return "2-3"
    return "4+"


def load_dev_cohort(input_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("target_mode") != "raw_action_event":
        raise ValueError("Expected target_mode=raw_action_event")
    if manifest.get("included_splits") != ["train", "dev"]:
        raise ValueError("Input manifest must contain only train and dev")
    if manifest.get("test_policy") != "test was not exported":
        raise ValueError("Input manifest does not confirm that test was excluded")
    split_report = manifest.get("split_reports", {}).get("dev")
    if not isinstance(split_report, dict):
        raise ValueError("Input manifest has no dev split report")

    data_path = safe_child(input_dir, split_report.get("data_file"), "dev data")
    lineage_path = safe_child(input_dir, split_report.get("lineage_file"), "dev lineage")
    if sha256_file(data_path) != split_report.get("data_sha256"):
        raise ValueError("Dev data hash does not match the input manifest")
    if sha256_file(lineage_path) != split_report.get("lineage_sha256"):
        raise ValueError("Dev lineage hash does not match the input manifest")

    data_rows = read_jsonl(data_path)
    lineage_rows = read_jsonl(lineage_path)
    expected_rows = split_report.get("rows")
    if not isinstance(expected_rows, int) or len(data_rows) != expected_rows:
        raise ValueError("Dev data row count does not match the manifest")
    if len(lineage_rows) != expected_rows:
        raise ValueError("Dev lineage row count does not match the manifest")

    cohort: dict[str, dict[str, Any]] = {}
    for index, (data_row, lineage) in enumerate(zip(data_rows, lineage_rows, strict=True)):
        sample_id = lineage.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in cohort:
            raise ValueError(f"dev:{index}: missing or duplicate sample_id")
        if lineage.get("row_index") != index or lineage.get("split") != "dev":
            raise ValueError(f"dev:{index}: row index or split mismatch")
        if lineage.get("target_mode") != "raw_action_event":
            raise ValueError(f"dev:{index}: unexpected target mode")

        history = history_content(data_row)
        role_markers = ROLE_MARKER.findall(history)
        context_turns = nonnegative_int(lineage.get("context_turn_count"))
        context_turn_source = "source_lineage"
        if context_turns is None:
            context_turns = len(role_markers)
            context_turn_source = "derived_from_role_markers"
        customer_turns = nonnegative_int(lineage.get("prior_customer_turn_count"))
        if customer_turns is None:
            customer_turns = sum(speaker == "customer" for speaker in role_markers)
        last_speaker = lineage.get("last_context_speaker")
        if not isinstance(last_speaker, str) or not last_speaker:
            last_speaker = role_markers[-1] if role_markers else "empty_context"

        cohort[sample_id] = {
            "row_index": index,
            "gold_action_name": action_target(data_row),
            "conversation_cluster_id": hashlib.sha256(
                str(lineage.get("convo_id", "missing-convo-id")).encode("utf-8")
            ).hexdigest(),
            "context_turn_count": context_turns,
            "context_turn_source": context_turn_source,
            "context_turn_bin": context_bin(context_turns),
            "prior_customer_turn_count": customer_turns,
            "prior_customer_turn_bin": customer_turn_bin(customer_turns),
            "last_context_speaker": last_speaker,
            "history_character_count": len(history),
            "source_turn_index": lineage.get("source_turn_index"),
        }

    manifest["_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    manifest["_dev_rows"] = expected_rows
    manifest["_dev_data_path"] = str(data_path)
    manifest["_dev_lineage_path"] = str(lineage_path)
    return manifest, cohort


def parse_report_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"Expected LABEL=PATH, got {value!r}")
    label, path_text = value.split("=", 1)
    if not label or not path_text:
        raise ValueError(f"Expected LABEL=PATH, got {value!r}")
    return label, Path(path_text).expanduser().resolve()


def generation_metrics(report: dict[str, Any]) -> dict[str, Any]:
    metrics = report.get("training", {}).get("task_generation_metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Run report has no task_generation_metrics")
    return metrics


def comparison_contract(report: dict[str, Any]) -> dict[str, Any]:
    model = report.get("model", {})
    data = report.get("data", {})
    metrics = generation_metrics(report)
    return {
        "target_mode": report.get("target_mode"),
        "task_boundary": report.get("task_boundary"),
        "base_model": model.get("base_model_name_or_path") or model.get("id_or_path"),
        "base_revision": model.get("base_revision") or model.get("revision"),
        "input_manifest_sha256": data.get("input_manifest_sha256"),
        "eval_jsonl_sha256": data.get("eval_jsonl_sha256"),
        "eval_lineage_sha256": data.get("eval_lineage_sha256"),
        "eval_rows": data.get("eval_rows"),
        "eval_subset_policy": data.get("eval_subset_policy"),
        "max_seq_length": data.get("max_seq_length"),
        "eval_input_tokens": data.get("eval_input_tokens"),
        "eval_truncated_examples": data.get("eval_truncated_examples"),
        "assistant_end_token": model.get("assistant_end_token"),
        "max_new_tokens": metrics.get("max_new_tokens"),
        "decoding": metrics.get("decoding"),
    }


def load_predictions(
    label: str,
    report_path: Path,
    input_manifest: dict[str, Any],
    cohort: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") not in {"scored", "trained_and_scored"}:
        raise ValueError(f"{label}: run report is not a scored run")
    if report.get("target_mode") != "raw_action_event":
        raise ValueError(f"{label}: unexpected target mode")
    data = report.get("data", {})
    expected_split = input_manifest["split_reports"]["dev"]
    if data.get("input_manifest_sha256") != input_manifest["_sha256"]:
        raise ValueError(f"{label}: SFT input manifest hash mismatch")
    if data.get("eval_jsonl_sha256") != expected_split.get("data_sha256"):
        raise ValueError(f"{label}: dev data hash mismatch")
    if data.get("eval_lineage_sha256") != expected_split.get("lineage_sha256"):
        raise ValueError(f"{label}: dev lineage hash mismatch")
    if data.get("eval_rows") != input_manifest["_dev_rows"]:
        raise ValueError(f"{label}: run report is not for the full dev set")
    if data.get("eval_subset_policy") != "all dev rows":
        raise ValueError(f"{label}: report does not confirm full-dev evaluation")
    if data.get("test_used") is not False:
        raise ValueError(f"{label}: test must not be used for this comparison")

    metrics = generation_metrics(report)
    prediction_name = metrics.get("predictions_file") or report.get("artifacts", {}).get(
        "predictions_file"
    )
    if not isinstance(prediction_name, str) or not prediction_name:
        raise ValueError(f"{label}: report has no predictions file path")
    predictions_path = outside_repo(Path(prediction_name), f"{label} predictions")
    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)
    prediction_hash = sha256_file(predictions_path)
    if prediction_hash != metrics.get("predictions_sha256"):
        raise ValueError(f"{label}: predictions hash does not match the run report")
    raw_predictions = read_jsonl(predictions_path)
    if len(raw_predictions) != len(cohort):
        raise ValueError(f"{label}: predictions do not cover every dev row")

    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    for output_row in raw_predictions:
        sample_id = output_row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in cohort or sample_id in seen:
            raise ValueError(f"{label}: unknown or duplicate prediction sample_id")
        seen.add(sample_id)
        metadata = cohort[sample_id]
        predicted = output_row.get("predicted_action_name")
        if predicted is not None and (not isinstance(predicted, str) or not predicted):
            raise ValueError(f"{label}:{sample_id}: invalid predicted_action_name type")
        gold = output_row.get("gold_action_name")
        if gold != metadata["gold_action_name"]:
            raise ValueError(f"{label}:{sample_id}: prediction gold label mismatches source")
        if output_row.get("row_index") != metadata["row_index"]:
            raise ValueError(f"{label}:{sample_id}: row_index mismatch")
        if output_row.get("valid_json") is not (predicted is not None):
            raise ValueError(f"{label}:{sample_id}: valid_json flag mismatch")
        truncated = output_row.get("truncated_for_max_seq_length")
        if truncated is not None and not isinstance(truncated, bool):
            raise ValueError(f"{label}:{sample_id}: truncation flag must be boolean")
        exact_match = predicted == gold
        if output_row.get("exact_match") is not exact_match:
            raise ValueError(f"{label}:{sample_id}: exact_match flag mismatch")
        records.append(
            {
                "sample_id": sample_id,
                "row_index": metadata["row_index"],
                "gold": gold,
                "predicted": predicted,
                "valid_json": predicted is not None,
                "exact_match": exact_match,
                "truncated_for_max_seq_length": truncated,
                "truncation_status": (
                    "truncated"
                    if truncated is True
                    else "not_truncated"
                    if truncated is False
                    else "not_recorded"
                ),
                **metadata,
            }
        )
    if seen != set(cohort):
        raise ValueError(f"{label}: predictions are missing dev sample IDs")
    records.sort(key=lambda row: row["row_index"])
    return {
        "label": label,
        "report_path": str(report_path),
        "method": report.get("method", "full_parameter_or_base"),
        "predictions_path": str(predictions_path),
        "predictions_sha256": prediction_hash,
        "report": report,
        "records": records,
    }, records


def score_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"sample_count": 0, "valid_json_rate": None, "exact_action_accuracy": None}
    gold = [row["gold"] for row in records]
    pred = [row["predicted"] if row["predicted"] is not None else INVALID_LABEL for row in records]
    labels = sorted(set(gold) | set(pred))
    per_label: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for expected, predicted in zip(gold, pred, strict=True):
        confusion[expected][predicted] += 1
    for label in labels:
        tp = sum(expected == label and predicted == label for expected, predicted in zip(gold, pred, strict=True))
        fp = sum(expected != label and predicted == label for expected, predicted in zip(gold, pred, strict=True))
        fn = sum(expected == label and predicted != label for expected, predicted in zip(gold, pred, strict=True))
        precision_denominator = tp + fp
        recall_denominator = tp + fn
        f1_denominator = 2 * tp + fp + fn
        precision = tp / precision_denominator if precision_denominator else 0.0
        recall = tp / recall_denominator if recall_denominator else 0.0
        f1 = 2 * tp / f1_denominator if f1_denominator else 0.0
        f1_values.append(f1)
        per_label[label] = {
            "support": sum(expected == label for expected in gold),
            "predicted_count": sum(predicted == label for predicted in pred),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
    count = len(records)
    return {
        "sample_count": count,
        "unique_conversation_count": len(
            {row["conversation_cluster_id"] for row in records}
        ),
        "valid_json_count": sum(row["valid_json"] for row in records),
        "valid_json_rate": round(sum(row["valid_json"] for row in records) / count, 6),
        "exact_action_correct_count": sum(row["exact_match"] for row in records),
        "exact_action_accuracy": round(sum(row["exact_match"] for row in records) / count, 6),
        "macro_f1": round(sum(f1_values) / len(f1_values), 6) if f1_values else None,
        "label_count_in_macro_f1": len(labels),
        "invalid_output_count": sum(not row["valid_json"] for row in records),
        "per_label": per_label,
        "confusion_matrix": {
            expected: dict(sorted(predicted.items()))
            for expected, predicted in sorted(confusion.items())
        },
    }


def grouped_scores(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        value = row[key]
        groups[str(value)].append(row)
    output: dict[str, Any] = {}
    preferred_order = ["0", "1-5", "6-10", "11-20", "21+", "1", "2-3", "4+"]
    for label in preferred_order:
        if label in groups:
            output[label] = score_records(groups.pop(label))
    output.update(
        {
            label: score_records(group)
            for label, group in sorted(groups.items(), key=lambda item: item[0])
        }
    )
    return output


def pairwise_comparison(
    label_a: str, rows_a: list[dict[str, Any]], label_b: str, rows_b: list[dict[str, Any]]
) -> dict[str, Any]:
    by_id_a = {row["sample_id"]: row for row in rows_a}
    by_id_b = {row["sample_id"]: row for row in rows_b}
    if set(by_id_a) != set(by_id_b):
        raise ValueError("Paired comparison requires identical sample IDs")
    both_correct = a_only = b_only = both_wrong = 0
    a_valid_b_invalid = a_invalid_b_valid = 0
    for sample_id in by_id_a:
        a = by_id_a[sample_id]
        b = by_id_b[sample_id]
        if a["exact_match"] and b["exact_match"]:
            both_correct += 1
        elif a["exact_match"]:
            a_only += 1
        elif b["exact_match"]:
            b_only += 1
        else:
            both_wrong += 1
        if a["valid_json"] and not b["valid_json"]:
            a_valid_b_invalid += 1
        elif not a["valid_json"] and b["valid_json"]:
            a_invalid_b_valid += 1
    count = len(by_id_a)
    return {
        "model_a": label_a,
        "model_b": label_b,
        "sample_count": count,
        "unique_conversation_count": len(
            {row["conversation_cluster_id"] for row in rows_a}
        ),
        "both_correct": both_correct,
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "both_wrong": both_wrong,
        "b_minus_a_accuracy_delta": round((b_only - a_only) / count, 6) if count else None,
        "a_valid_b_invalid": a_valid_b_invalid,
        "a_invalid_b_valid": a_invalid_b_valid,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for the Base and each SFT/PEFT full-dev report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = outside_repo(args.input_dir, "input data")
    output_dir = outside_repo(args.output_dir, "analysis output")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest, cohort = load_dev_cohort(input_dir)
    arguments = [parse_report_argument(value) for value in args.report]
    labels = [label for label, _ in arguments]
    if len(set(labels)) != len(labels):
        raise ValueError("Run labels must be unique")

    loaded: list[dict[str, Any]] = []
    contracts: list[dict[str, Any]] = []
    for label, report_path in arguments:
        if not report_path.is_file():
            raise FileNotFoundError(report_path)
        run, records = load_predictions(label, report_path, manifest, cohort)
        loaded.append(run)
        contracts.append(comparison_contract(run["report"]))
    if any(contract != contracts[0] for contract in contracts[1:]):
        raise ValueError(
            "Refusing to compare reports with different base/data/eval contracts:\n"
            + json.dumps(
                [
                    {"label": run["label"], "contract": contract}
                    for run, contract in zip(loaded, contracts, strict=True)
                ],
                ensure_ascii=False,
                indent=2,
            )
        )

    run_summaries = []
    error_rows: list[dict[str, Any]] = []
    for run in loaded:
        records = run["records"]
        summary = {
            "label": run["label"],
            "method": run["method"],
            "loss_scope": run["report"].get("data", {}).get("loss_scope"),
            "max_seq_length": run["report"].get("data", {}).get("max_seq_length"),
            "max_new_tokens": generation_metrics(run["report"]).get("max_new_tokens"),
            "report_path": run["report_path"],
            "predictions_sha256": run["predictions_sha256"],
            "overall": score_records(records),
            "by_gold_action": grouped_scores(records, "gold"),
            "by_context_turn_bin": grouped_scores(records, "context_turn_bin"),
            "by_truncation_status": grouped_scores(records, "truncation_status"),
            "by_prior_customer_turn_bin": grouped_scores(records, "prior_customer_turn_bin"),
            "by_last_context_speaker": grouped_scores(records, "last_context_speaker"),
            "context_turn_count_source": sorted(
                {row["context_turn_source"] for row in records}
            ),
        }
        run_summaries.append(summary)
        for row in records:
            if row["exact_match"]:
                continue
            error_rows.append(
                {
                    "model_label": run["label"],
                    "sample_id": row["sample_id"],
                    "conversation_cluster_id": row["conversation_cluster_id"],
                    "row_index": row["row_index"],
                    "gold_action_name": row["gold"],
                    "predicted_action_name": row["predicted"],
                    "error_type": "invalid_json" if not row["valid_json"] else "wrong_action_name",
                    "context_turn_count": row["context_turn_count"],
                    "context_turn_bin": row["context_turn_bin"],
                    "truncated_for_max_seq_length": row[
                        "truncated_for_max_seq_length"
                    ],
                    "prior_customer_turn_count": row["prior_customer_turn_count"],
                    "last_context_speaker": row["last_context_speaker"],
                    "source_turn_index": row["source_turn_index"],
                }
            )

    pairwise = [
        pairwise_comparison(a["label"], a["records"], b["label"], b["records"])
        for index, a in enumerate(loaded)
        for b in loaded[index + 1 :]
    ]
    report = {
        "analyzer_version": ANALYZER_VERSION,
        "status": "scored",
        "target_mode": "raw_action_event",
        "task_boundary": (
            "Predict the action name recorded in the next ABCD row, conditional on that row "
            "already being an action event; this is not action approval or recommendation."
        ),
        "data": {
            "input_manifest_sha256": manifest["_sha256"],
            "source_commit": manifest.get("source_commit"),
            "source_dataset_sha256": manifest.get("source_dataset_sha256"),
            "eval_rows": manifest["_dev_rows"],
            "eval_jsonl_sha256": manifest["split_reports"]["dev"]["data_sha256"],
            "eval_lineage_sha256": manifest["split_reports"]["dev"]["lineage_sha256"],
            "test_used": False,
        },
        "comparison_contract": contracts[0],
        "runs": run_summaries,
        "paired_comparisons": pairwise,
        "interpretation_boundary": (
            "Slice differences localize where errors cluster; they do not prove root cause or "
            "causality. Error queue entries contain IDs and labels only, not dialogue text. "
            "The dev split has already been used for development and is not a blind final test."
        ),
    }
    report_path = output_dir / "error-analysis-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    queue_path = output_dir / "error-review-queue.jsonl"
    with queue_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in error_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": "scored",
                "runs": [
                    {
                        "label": run["label"],
                        "exact_action_accuracy": summary["overall"]["exact_action_accuracy"],
                        "macro_f1": summary["overall"]["macro_f1"],
                        "valid_json_rate": summary["overall"]["valid_json_rate"],
                    }
                    for run, summary in zip(loaded, run_summaries, strict=True)
                ],
                "error_rows": len(error_rows),
                "report": str(report_path),
                "error_queue": str(queue_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
