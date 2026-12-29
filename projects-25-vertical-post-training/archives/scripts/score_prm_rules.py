#!/usr/bin/env python3
"""Apply the explicit synthetic rule contract as a deterministic process-score baseline."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from prepare_prm_data import (
    KNOWLEDGE_PATH,
    SCENARIO_PATH,
    active_version,
    handling_for,
    outside_repository,
    parse_utc,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def threshold_hours(version: dict[str, Any] | None) -> int | None:
    if version is None:
        return None
    below = version["rule"]["elapsed_since_last_update_hours"]
    above = version["rule"]["elapsed_since_last_update_hours_at_or_above"]
    if below.get("operator") != "<" or above.get("operator") != ">=":
        raise ValueError("Unsupported synthetic threshold operators")
    if below.get("threshold") != above.get("threshold"):
        raise ValueError("Synthetic threshold branches disagree")
    return int(below["threshold"])


def expected_step_values(case: dict[str, Any], knowledge: dict[str, Any]) -> dict[str, dict[str, Any]]:
    as_of = parse_utc(case.get("as_of"))
    last_update = parse_utc(case.get("last_update_at"))
    version = active_version(knowledge, as_of)
    elapsed = (
        int((as_of - last_update).total_seconds())
        if as_of and last_update and last_update <= as_of
        else None
    )
    threshold = threshold_hours(version)
    candidate = handling_for(elapsed, threshold)
    facts = {"as_of": case["as_of"], "last_update_at": case["last_update_at"]}
    if knowledge.get("asset_ref") == "synthetic-support-knowledge-v0.2":
        facts["selected_timestamp_source"] = (
            "carrier_field" if last_update is not None else "unknown_no_carrier_field"
        )
        if "customer_claimed_last_update_at" in case:
            facts["customer_claimed_last_update_at"] = case.get("customer_claimed_last_update_at")
    return {
        "facts": facts,
        "version": {"selected_version": version.get("version") if version else None},
        "elapsed": {"elapsed_seconds": elapsed},
        "rule": {
            "effective_version": version.get("version") if version else None,
            "threshold_hours": threshold,
            "candidate_handling": candidate,
        },
        "decision": {"candidate_handling": candidate},
    }


def metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    records = [row for row in records if row.get("gold_label") is not None]
    if not records:
        return {"examples": 0}
    tp = tn = fp = fn = 0
    for row in records:
        gold, predicted = int(row["gold_label"]), int(row["predicted_label"])
        tp += int(gold == 1 and predicted == 1)
        tn += int(gold == 0 and predicted == 0)
        fp += int(gold == 0 and predicted == 1)
        fn += int(gold == 1 and predicted == 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    recall_negative = tn / max(1, tn + fp)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "examples": len(records),
        "accuracy": (tp + tn) / len(records),
        "precision_correct": precision,
        "recall_correct": recall,
        "recall_incorrect": recall_negative,
        "f1_correct": f1,
        "balanced_accuracy": (recall + recall_negative) / 2,
        "confusion": {"tp_correct": tp, "tn_incorrect": tn, "fp": fp, "fn": fn},
    }


def run(args: argparse.Namespace) -> int:
    data_dir = outside_repository(args.data_dir, "approved PRM data")
    prediction_path = outside_repository(args.predictions, "rule-score predictions")
    report_path = outside_repository(args.report, "rule-score report")
    if args.split == "holdout" and not args.confirm_holdout_frozen:
        raise ValueError("Pass --confirm-holdout-frozen only after model, rules, and thresholds are frozen")
    if prediction_path.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite rule-score outputs")
    manifest = read_json(data_dir / "dataset-manifest.json")
    if manifest.get("schema_version") != "prm-training-data-v0.1" or manifest.get("promotion_eligible") is not False:
        raise ValueError("Expected the approved, non-promotable synthetic pilot manifest")
    key = f"process_eval_{args.split}"
    split_report = manifest.get("split_reports", {}).get(key)
    if not isinstance(split_report, dict):
        raise ValueError(f"Manifest has no {key} split")
    data_path = data_dir / split_report["data_file"]
    if sha256_file(data_path) != split_report.get("sha256"):
        raise ValueError("Process split hash differs from the approved manifest")
    rows = read_jsonl(data_path)
    if len(rows) != split_report.get("rows") or not rows:
        raise ValueError("Process split is empty or has the wrong row count")
    scenario_path = args.scenario_config.expanduser().resolve()
    knowledge_path = args.knowledge.expanduser().resolve()
    scenarios = read_json(scenario_path)
    knowledge = read_json(knowledge_path)
    expected_sources = manifest.get("source_hashes")
    actual_sources = {
        "scenario_config_sha256": sha256_file(scenario_path),
        "synthetic_knowledge_sha256": sha256_file(knowledge_path),
    }
    if expected_sources != actual_sources:
        raise ValueError("Current synthetic scenario/knowledge files differ from the approved training data lineage")
    cases = {row["case_id"]: row for row in scenarios["cases"]}

    scored_steps: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        case = cases.get(row.get("case_id"))
        if case is None:
            raise ValueError(f"Unknown synthetic case_id: {row.get('case_id')}")
        expected = expected_step_values(case, knowledge)[row["step_id"]]
        observed = row.get("structured_value")
        is_correct = isinstance(observed, dict) and observed == expected
        scored = {
            "trajectory_id": row["trajectory_id"],
            "candidate_group_id": row["candidate_group_id"],
            "challenge_family_id": row["challenge_family_id"],
            "case_id": row["case_id"],
            "step_id": row["step_id"],
            "step_index": int(row["step_index"]),
            "gold_label": (1 if int(row["rating"]) == 1 else 0) if int(row["rating"]) != 0 else None,
            "predicted_label": 1 if is_correct else 0,
            "rule_correct": is_correct,
            "rating": int(row["rating"]),
            "expected_structured_value": expected,
            "observed_structured_value": observed,
            "outcome_label": int(row["outcome_label"]),
            "trace_variant": row["trace_variant"],
        }
        scored_steps.append(scored)
        grouped[row["trajectory_id"]].append(scored)

    trajectories = []
    for trajectory_id, steps in sorted(grouped.items()):
        steps.sort(key=lambda item: item["step_index"])
        first_gold_error = next((row["step_index"] for row in steps if row["gold_label"] == 0), -1)
        first_rule_error = next((row["step_index"] for row in steps if row["predicted_label"] == 0), -1)
        has_neutral = any(row["gold_label"] is None for row in steps)
        product_score = 1.0 if all(row["rule_correct"] for row in steps) else 0.0
        decision_step = next(row for row in steps if row["step_id"] == "decision")
        expected_action = expected_step_values(cases[decision_step["case_id"]], knowledge)["decision"]["candidate_handling"]
        observed_action = decision_step["observed_structured_value"].get("candidate_handling")
        outcome_verifier_score = float(observed_action == expected_action)
        trajectories.append(
            {
                "trajectory_id": trajectory_id,
                "candidate_group_id": steps[0]["candidate_group_id"],
                "challenge_family_id": steps[0]["challenge_family_id"],
                "trace_variant": steps[0]["trace_variant"],
                "outcome_label": steps[0]["outcome_label"],
                "step_count": len(steps),
                "neutral_step_count": sum(row["gold_label"] is None for row in steps),
                "rule_product_score": product_score,
                "outcome_verifier_score": outcome_verifier_score,
                "first_gold_error_index": first_gold_error,
                "first_rule_error_index": first_rule_error,
                "earliest_error_exact": None if has_neutral else first_gold_error == first_rule_error,
                "steps": steps,
            }
        )
    candidate_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories:
        candidate_groups[row["candidate_group_id"]].append(row)
    group_results = []
    outcome_group_results = []
    for group_id, members in sorted(candidate_groups.items()):
        winner = sorted(members, key=lambda item: (-item["rule_product_score"], item["trajectory_id"]))[0]
        outcome_winner = sorted(members, key=lambda item: (-item["outcome_verifier_score"], item["trajectory_id"]))[0]
        group_results.append(
            {
                "candidate_group_id": group_id,
                "winner_trajectory_id": winner["trajectory_id"],
                "winner_variant": winner["trace_variant"],
                "winner_outcome_label": winner["outcome_label"],
                "candidates": len(members),
            }
        )
        outcome_group_results.append(
            {
                "candidate_group_id": group_id,
                "winner_trajectory_id": outcome_winner["trajectory_id"],
                "winner_variant": outcome_winner["trace_variant"],
                "winner_outcome_label": outcome_winner["outcome_label"],
                "candidates": len(members),
            }
        )
    top1 = sum(item["winner_outcome_label"] == 1 for item in group_results) / max(1, len(group_results))
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(prediction_path, trajectories)
    report = {
        "schema_version": "prm-rule-score-report-v0.1",
        "status": "scored_by_explicit_synthetic_contract",
        "split": args.split,
        "dataset_manifest_sha256": sha256_file(data_dir / "dataset-manifest.json"),
        "split_data_sha256": sha256_file(data_path),
        "source_scenario_sha256": sha256_file(scenario_path),
        "source_knowledge_sha256": sha256_file(knowledge_path),
        "step_metrics": metrics(scored_steps),
        "earliest_error_exact_accuracy": sum(
            row["earliest_error_exact"] for row in trajectories if row["earliest_error_exact"] is not None
        ) / max(1, sum(row["earliest_error_exact"] is not None for row in trajectories)),
        "earliest_error_scored_trajectories": sum(row["earliest_error_exact"] is not None for row in trajectories),
        "trajectory_groups": len(group_results),
        "candidate_top1_outcome_correct": top1,
        "outcome_verifier_top1_correct": sum(item["winner_outcome_label"] == 1 for item in outcome_group_results) / max(1, len(outcome_group_results)),
        "group_results": group_results,
        "outcome_verifier_group_results": outcome_group_results,
        "predictions_path": str(prediction_path),
        "predictions_sha256": sha256_file(prediction_path),
        "promotion_eligible": False,
        "scope_note": "This deterministic baseline only checks the structured fields against the fictional rule contract used to generate the pilot; it cannot judge free-form reasoning or real business policy.",
    }
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "holdout"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scenario-config", type=Path, default=SCENARIO_PATH)
    parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE_PATH)
    parser.add_argument("--confirm-holdout-frozen", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
