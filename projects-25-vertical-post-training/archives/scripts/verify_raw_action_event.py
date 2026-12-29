#!/usr/bin/env python3
"""Audit strict JSON action-event predictions against pinned ABCD observations.

This verifier measures reproduction of a recorded source event. It does not
measure whether a customer-service action was appropriate or policy-compliant.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_DATASET_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
ONTOLOGY_SHA256 = "2e1c1d763518ba084ada7f7bc8b54f0b489c81da3b170875cf9340891e06524c"
SFT_FORMAT_VERSION = "raw-action-event-sft-v0.4"
COMPLETION_CONTRACT_VERSION = "raw-action-event-completion-v0.1"
VERIFIER_VERSION = "raw-action-event-verifier-v0.1"
EXPECTED_ROWS = {"train": 29_186, "dev": 3_684}
ROW_SELECTION_POLICY = (
    "raw action rows with prior_customer_turn_count > 0; matches "
    "baseline_action_event.py eligibility"
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class DuplicateJsonKeyError(ValueError):
    """Raised when a JSON object repeats a key."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must remain outside the Git repository: {resolved}")
    return resolved


def object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJsonKeyError(f"duplicate_json_key:{key}")
        result[key] = value
    return result


def reject_non_json_constant(value: str) -> None:
    raise ValueError(f"non_json_constant:{value}")


def strict_json_loads(value: str) -> Any:
    return json.loads(
        value,
        object_pairs_hook=object_without_duplicate_keys,
        parse_constant=reject_non_json_constant,
    )


def completion_text(completion: Any) -> str | None:
    if isinstance(completion, str):
        return completion
    if (
        isinstance(completion, list)
        and len(completion) == 1
        and isinstance(completion[0], dict)
        and completion[0].get("role") == "assistant"
        and isinstance(completion[0].get("content"), str)
    ):
        return completion[0]["content"]
    return None


def verify_completion(
    completion: Any,
    gold_action_name: Any,
    allowed_actions: set[str],
) -> dict[str, Any]:
    """Return format, outcome, status, reason codes, and the gated reward."""
    reasons: list[str] = []
    text = completion_text(completion)
    predicted: str | None = None
    format_valid = False
    action_in_ontology = False

    if text is None:
        reasons.append("completion_shape_invalid")
    else:
        try:
            decoded = strict_json_loads(text)
        except DuplicateJsonKeyError as error:
            reasons.append(str(error))
        except (json.JSONDecodeError, ValueError, TypeError):
            reasons.append("completion_not_strict_json")
        else:
            if not isinstance(decoded, dict):
                reasons.append("completion_not_object")
            elif set(decoded) != {"action_name"}:
                reasons.append("completion_schema_mismatch")
            elif not isinstance(decoded.get("action_name"), str) or not decoded["action_name"]:
                reasons.append("action_name_missing_or_invalid")
            else:
                format_valid = True
                predicted = decoded["action_name"]
                if predicted not in allowed_actions:
                    reasons.append("predicted_action_not_in_pinned_ontology")
                else:
                    action_in_ontology = True
    output_contract_valid = format_valid and action_in_ontology

    gold_valid = isinstance(gold_action_name, str) and gold_action_name in allowed_actions
    if not gold_valid:
        reasons.append("gold_action_missing_or_outside_pinned_ontology")
        status = "unknown"
        outcome_reward: float | None = None
    elif not output_contract_valid:
        status = "fail"
        outcome_reward = 0.0
    elif predicted == gold_action_name:
        status = "pass"
        outcome_reward = 1.0
    else:
        reasons.append("action_name_mismatch")
        status = "fail"
        outcome_reward = 0.0

    return {
        "format_valid": format_valid,
        "action_in_ontology": action_in_ontology,
        "output_contract_valid": output_contract_valid,
        "outcome_status": status,
        "reason_codes": reasons,
        "predicted_action_name": predicted,
        "gold_action_name": gold_action_name if gold_valid else None,
        "format_reward_for_diagnostics": 1.0 if format_valid else 0.0,
        "ontology_membership_for_diagnostics": 1.0 if action_in_ontology else 0.0,
        "outcome_reward": outcome_reward,
        "reward": outcome_reward,
    }


def build_grpo_reward_func(allowed_actions: set[str]):
    """Build a TRL custom reward callable for prompt-only GRPO rows."""

    def raw_action_event_reward(
        completions: list[Any],
        gold_action_name: list[Any] | str,
        sample_id: list[Any] | str | None = None,
        log_extra: Any = None,
        log_metric: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        if not completions:
            raise ValueError("Verifier received an empty completion batch")
        if isinstance(gold_action_name, str):
            if len(completions) != 1:
                raise ValueError("A scalar gold_action_name requires one completion")
            gold_values = [gold_action_name]
        else:
            gold_values = list(gold_action_name)
        if len(completions) != len(gold_values):
            raise ValueError("Completion/gold batch lengths do not match")

        results = [
            verify_completion(completion, gold, allowed_actions)
            for completion, gold in zip(completions, gold_values, strict=True)
        ]
        if any(result["outcome_status"] == "unknown" for result in results):
            raise ValueError("Verifier received an unknown gold target; reject the data row")

        rewards = [float(result["reward"]) for result in results]
        if callable(log_extra):
            log_extra("verifier_status", [result["outcome_status"] for result in results])
            log_extra(
                "verifier_reason_codes",
                [";".join(result["reason_codes"]) for result in results],
            )
        if callable(log_metric):
            log_metric(
                "verifier/format_valid_rate",
                sum(result["format_valid"] for result in results) / len(results),
            )
            log_metric(
                "verifier/action_in_ontology_rate",
                sum(result["action_in_ontology"] for result in results) / len(results),
            )
            log_metric("verifier/exact_event_reward", sum(rewards) / len(rewards))

        sample_values = (
            [sample_id]
            if isinstance(sample_id, str)
            else list(sample_id) if sample_id is not None else []
        )
        if len(sample_values) == len(rewards):
            grouped: dict[str, list[float]] = defaultdict(list)
            for key, reward in zip(sample_values, rewards, strict=True):
                grouped[str(key)].append(reward)
            variances: list[float] = []
            for values in grouped.values():
                if len(values) < 2:
                    continue
                mean = sum(values) / len(values)
                variances.append(
                    sum((value - mean) ** 2 for value in values) / len(values)
                )
            if variances and callable(log_metric):
                log_metric(
                    "verifier/mean_within_prompt_reward_variance",
                    sum(variances) / len(variances),
                )
                log_metric(
                    "verifier/flat_prompt_group_rate",
                    sum(value == 0 for value in variances) / len(variances),
                )
        return rewards

    return raw_action_event_reward


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = strict_json_loads(line)
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSONL row") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    return rows


def load_allowed_actions(ontology_path: Path) -> set[str]:
    if sha256_file(ontology_path) != ONTOLOGY_SHA256:
        raise ValueError("Action ontology hash does not match the pinned ABCD revision")
    ontology = strict_json_loads(ontology_path.read_text(encoding="utf-8"))
    action_maps = ontology.get("actions") if isinstance(ontology, dict) else None
    if not isinstance(action_maps, dict):
        raise ValueError("Pinned ontology has no actions object")
    labels = {
        label
        for action_map in action_maps.values()
        if isinstance(action_map, dict)
        for label in action_map
        if isinstance(label, str) and label
    }
    if not labels:
        raise ValueError("Pinned ontology contains no action labels")
    return labels


def load_references(
    input_dir: Path,
    split: str,
    allowed_actions: set[str],
) -> tuple[dict[str, str | None], dict[str, str], dict[str, str]]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = strict_json_loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Input manifest must be a JSON object")
    if manifest.get("format_version") != SFT_FORMAT_VERSION:
        raise ValueError("Expected raw-action-event-sft-v0.4 input")
    if manifest.get("target_mode") != "raw_action_event":
        raise ValueError("Expected target_mode=raw_action_event")
    if manifest.get("row_selection") != ROW_SELECTION_POLICY:
        raise ValueError("Unexpected raw-action row-selection policy")
    if manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("Unexpected pinned ABCD source commit")
    if manifest.get("source_dataset_sha256") != SOURCE_DATASET_SHA256:
        raise ValueError("Unexpected pinned ABCD dataset hash")
    if manifest.get("included_splits") != ["train", "dev"]:
        raise ValueError("The verifier accepts only the pinned train/dev export")
    if manifest.get("test_policy") != "test was not exported":
        raise ValueError("The input manifest does not confirm test was excluded")

    reports = manifest.get("split_reports")
    report = reports.get(split) if isinstance(reports, dict) else None
    if not isinstance(report, dict) or report.get("rows") != EXPECTED_ROWS[split]:
        raise ValueError(f"Unexpected {split} reference count")
    data_name = report.get("data_file")
    lineage_name = report.get("lineage_file")
    if (
        not isinstance(data_name, str)
        or Path(data_name).name != data_name
        or not isinstance(lineage_name, str)
        or Path(lineage_name).name != lineage_name
    ):
        raise ValueError("Manifest data and lineage paths must be plain filenames")
    data_path = input_dir / data_name
    lineage_path = input_dir / lineage_name
    if not data_path.is_file() or not lineage_path.is_file():
        raise FileNotFoundError("The manifest-referenced data or lineage file is missing")
    data_hash = sha256_file(data_path)
    lineage_hash = sha256_file(lineage_path)
    if data_hash != report.get("data_sha256") or lineage_hash != report.get("lineage_sha256"):
        raise ValueError("Reference data or lineage hash does not match its manifest")

    data_rows = read_jsonl(data_path)
    lineage_rows = read_jsonl(lineage_path)
    if len(data_rows) != EXPECTED_ROWS[split] or len(lineage_rows) != EXPECTED_ROWS[split]:
        raise ValueError("Reference data/lineage row count does not match the pinned split")

    gold_by_id: dict[str, str | None] = {}
    unknown_reference_reasons: dict[str, str] = {}
    for index, (data_row, lineage) in enumerate(zip(data_rows, lineage_rows, strict=True)):
        sample_id = lineage.get("sample_id")
        if (
            not isinstance(sample_id, str)
            or not sample_id
            or sample_id in gold_by_id
            or lineage.get("row_index") != index
            or lineage.get("split") != split
            or lineage.get("target_mode") != "raw_action_event"
            or lineage.get("source_commit") != SOURCE_COMMIT
            or lineage.get("source_dataset_sha256") != SOURCE_DATASET_SHA256
        ):
            raise ValueError(f"{split}:{index}: invalid or duplicate source lineage")
        if int(lineage.get("prior_customer_turn_count", -1)) <= 0:
            raise ValueError(f"{split}:{index}: reference row lacks prior customer context")
        prompt = data_row.get("prompt")
        completion = data_row.get("completion")
        prompt_valid = not (
            not isinstance(prompt, list)
            or not prompt
            or any(
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
                for message in prompt
            )
        )
        if not prompt_valid:
            gold_by_id[sample_id] = None
            unknown_reference_reasons[sample_id] = "reference_prompt_contract_invalid"
            continue
        if (
            not isinstance(completion, list)
            or len(completion) != 1
            or not isinstance(completion[0], dict)
            or completion[0].get("role") != "assistant"
            or not isinstance(completion[0].get("content"), str)
        ):
            gold_by_id[sample_id] = None
            unknown_reference_reasons[sample_id] = "reference_completion_contract_invalid"
            continue
        try:
            target = strict_json_loads(completion[0]["content"])
        except (json.JSONDecodeError, ValueError, TypeError):
            gold_by_id[sample_id] = None
            unknown_reference_reasons[sample_id] = "reference_target_json_invalid"
            continue
        action_name = target.get("action_name") if isinstance(target, dict) else None
        if (
            not isinstance(target, dict)
            or set(target) != {"action_name"}
            or not isinstance(action_name, str)
        ):
            gold_by_id[sample_id] = None
            unknown_reference_reasons[sample_id] = "reference_target_schema_invalid"
            continue
        if action_name not in allowed_actions:
            gold_by_id[sample_id] = None
            unknown_reference_reasons[sample_id] = "gold_action_not_in_pinned_ontology"
            continue
        gold_by_id[sample_id] = action_name

    artifacts = {
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "data_sha256": data_hash,
        "lineage_sha256": lineage_hash,
    }
    return gold_by_id, unknown_reference_reasons, artifacts


def read_predictions(
    path: Path,
    gold_by_id: dict[str, str | None],
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, row in enumerate(read_jsonl(path), start=1):
        if set(row) != {"sample_id", "completion"}:
            raise ValueError(
                f"{path.name}:{line_number}: prediction rows must contain only sample_id and completion"
            )
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in gold_by_id:
            raise ValueError(f"{path.name}:{line_number}: unknown sample_id")
        if sample_id in seen:
            raise ValueError(f"{path.name}:{line_number}: duplicate sample_id")
        seen.add(sample_id)
        predictions.append(row)
    if not predictions:
        raise ValueError("Prediction file is empty")
    return predictions


def metric_summary(
    gold: list[str],
    predicted: list[str | None],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    labels = sorted(
        set(gold)
        | {value if value is not None else "__INVALID__" for value in predicted}
    )
    per_label: dict[str, dict[str, Any]] = {}
    f1_values: list[float] = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0.0
        per_label[label] = {
            "support": sum(value == label for value in gold),
            "f1": round(f1, 6),
        }
        f1_values.append(f1)
    count = len(gold)
    valid_count = sum(value is not None for value in predicted)
    correct_count = sum(g == p for g, p in zip(gold, predicted, strict=True))
    format_count = sum(result["format_valid"] for result in results)
    ontology_count = sum(result["action_in_ontology"] for result in results)
    return {
        "sample_count": count,
        "format_valid_rate": round(format_count / count, 6) if count else None,
        "action_in_ontology_rate": round(ontology_count / count, 6) if count else None,
        "output_contract_valid_rate": round(valid_count / count, 6) if count else None,
        "exact_event_accuracy": round(correct_count / count, 6) if count else None,
        "macro_f1": round(sum(f1_values) / len(f1_values), 6) if f1_values else None,
        "labels_in_metric": len(labels),
        "per_label": per_label,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("train", "dev"))
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow prediction rows to cover only part of the named source split.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = outside_repository(args.input_dir, "Dialogue-bearing input directory")
    predictions_path = outside_repository(args.predictions, "Prediction file")
    ontology_path = outside_repository(args.ontology, "Pinned ontology file")
    report_path = outside_repository(args.report, "Verifier report")
    allowed_actions = load_allowed_actions(ontology_path)
    gold_by_id, unknown_reference_reasons, reference_artifacts = load_references(
        input_dir, args.split, allowed_actions
    )
    predictions = read_predictions(predictions_path, gold_by_id)
    observed_ids = {row["sample_id"] for row in predictions}
    missing_ids = sorted(set(gold_by_id) - observed_ids)
    if missing_ids and not args.allow_subset:
        raise ValueError(
            f"Predictions cover {len(observed_ids)}/{len(gold_by_id)} rows; pass --allow-subset explicitly"
        )

    results = [
        {
            "sample_id": row["sample_id"],
            **verify_completion(row["completion"], gold_by_id[row["sample_id"]], allowed_actions),
            **(
                {"reference_reason_code": unknown_reference_reasons[row["sample_id"]]}
                if row["sample_id"] in unknown_reference_reasons
                else {}
            ),
        }
        for row in predictions
    ]
    scoreable = [
        (row, result)
        for row, result in zip(predictions, results, strict=True)
        if result["outcome_status"] != "unknown"
    ]
    scoreable_gold: list[str] = []
    for row, _ in scoreable:
        gold = gold_by_id[row["sample_id"]]
        if not isinstance(gold, str):
            raise ValueError("Internal error: unknown reference entered the scored set")
        scoreable_gold.append(gold)
    summary = metric_summary(
        scoreable_gold,
        [
            result["predicted_action_name"]
            if result["output_contract_valid"]
            else None
            for _, result in scoreable
        ],
        [result for _, result in scoreable],
    )
    reason_counts = Counter()
    for result in results:
        reason_counts.update(result["reason_codes"])
        if result.get("reference_reason_code"):
            reason_counts[result["reference_reason_code"]] += 1
    report = {
        "status": "local_demo",
        "verifier_version": VERIFIER_VERSION,
        "completion_contract_version": COMPLETION_CONTRACT_VERSION,
        "target_mode": "raw_action_event",
        "reference_basis_type": "source_event_observation",
        "source_commit": SOURCE_COMMIT,
        "source_dataset_sha256": SOURCE_DATASET_SHA256,
        "split": args.split,
        "reference_rows": len(gold_by_id),
        "scoreable_reference_rows": len(gold_by_id) - len(unknown_reference_reasons),
        "unknown_reference_rows": len(unknown_reference_reasons),
        "scored_prediction_rows": len(scoreable),
        "unknown_prediction_rows": len(results) - len(scoreable),
        "prediction_coverage": round(len(observed_ids) / len(gold_by_id), 6),
        "subset_scoring_allowed": args.allow_subset,
        "metrics": summary,
        "reason_counts": dict(sorted(reason_counts.items())),
        "failures": [result for result in results if result["outcome_status"] != "pass"],
        "artifacts": {
            **reference_artifacts,
            "ontology_sha256": sha256_file(ontology_path),
            "predictions_sha256": sha256_file(predictions_path),
            "verifier_script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "promotion_eligible": False,
        "interpretation_limit": (
            "Measures exact reproduction of a recorded ABCD action event after the task is known "
            "to be an action event; does not measure policy compliance, recommended action quality, "
            "customer outcome, or enterprise readiness."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(report_path),
                "sample_count": summary["sample_count"],
                "format_valid_rate": summary["format_valid_rate"],
                "action_in_ontology_rate": summary["action_in_ontology_rate"],
                "output_contract_valid_rate": summary["output_contract_valid_rate"],
                "exact_event_accuracy": summary["exact_event_accuracy"],
                "macro_f1": summary["macro_f1"],
                "promotion_eligible": False,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
