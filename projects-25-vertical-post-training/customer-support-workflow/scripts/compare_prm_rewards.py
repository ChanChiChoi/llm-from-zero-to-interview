#!/usr/bin/env python3
"""Compare matched ORM/PRM, deterministic-verifier, and combined candidate scores."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from prepare_prm_data import outside_repository, read_json, read_jsonl, sha256_file, write_json, write_jsonl


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def group_top1(rows: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["candidate_group_id"]].append(row)
    details = []
    for group_id, members in sorted(groups.items()):
        ranked = sorted(members, key=lambda item: (-float(item[score_key]), item["trajectory_id"]))
        winner = ranked[0]
        details.append(
            {
                "candidate_group_id": group_id,
                "winner_trajectory_id": winner["trajectory_id"],
                "winner_variant": winner["trace_variant"],
                "winner_score": float(winner[score_key]),
                "winner_outcome_label": int(winner["outcome_label"]),
                "candidate_count": len(members),
                "top_score_tie_count": sum(float(item[score_key]) == float(winner[score_key]) for item in members),
            }
        )
    return {
        "candidate_groups": len(details),
        "top1_outcome_correct": sum(item["winner_outcome_label"] == 1 for item in details) / max(1, len(details)),
        "tie_groups": sum(item["top_score_tie_count"] > 1 for item in details),
        "groups": details,
    }


def run(args: argparse.Namespace) -> int:
    prm_predictions = outside_repository(args.prm_predictions, "PRM predictions")
    prm_report_path = outside_repository(args.prm_report, "PRM score report")
    outcome_predictions = outside_repository(args.outcome_predictions, "outcome-model predictions")
    outcome_report_path = outside_repository(args.outcome_report, "outcome-model score report")
    rule_predictions = outside_repository(args.rule_predictions, "rule predictions")
    rule_report_path = outside_repository(args.rule_report, "rule score report")
    predictions_path = outside_repository(args.predictions, "combined reward predictions")
    report_path = outside_repository(args.report, "combined reward report")
    if predictions_path.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite combined reward outputs")
    prm_report = read_json(prm_report_path)
    outcome_report = read_json(outcome_report_path)
    rule_report = read_json(rule_report_path)
    if prm_report.get("schema_version") != "prm-score-report-v0.1" or prm_report.get("supervision") != "process":
        raise ValueError("Expected a process-supervised PRM score report")
    if outcome_report.get("schema_version") != "prm-score-report-v0.1" or outcome_report.get("supervision") != "outcome":
        raise ValueError("Expected an outcome-supervised ORM score report")
    if rule_report.get("schema_version") != "prm-rule-score-report-v0.1":
        raise ValueError("Expected the synthetic rule score report")
    if prm_report.get("split") != outcome_report.get("split") or prm_report.get("split") != rule_report.get("split"):
        raise ValueError("PRM, ORM, and rule reports must use the same split")
    for report_name, report in (("ORM", outcome_report), ("rule", rule_report)):
        if prm_report.get("dataset_manifest_sha256") != report.get("dataset_manifest_sha256"):
            raise ValueError(f"PRM and {report_name} reports do not share the same dataset manifest")
    if prm_report.get("split_data_sha256") != rule_report.get("split_data_sha256"):
        raise ValueError("PRM and rule reports must score the exact same process-evaluation file")
    if prm_report.get("split") == "holdout" and not args.confirm_holdout_frozen:
        raise ValueError("Pass --confirm-holdout-frozen only after all scorer and threshold choices are frozen")
    if sha256_file(prm_predictions) != prm_report.get("predictions_sha256"):
        raise ValueError("PRM predictions hash differs from its report")
    if sha256_file(outcome_predictions) != outcome_report.get("predictions_sha256"):
        raise ValueError("ORM predictions hash differs from its report")
    if sha256_file(rule_predictions) != rule_report.get("predictions_sha256"):
        raise ValueError("Rule predictions hash differs from its report")
    prm_rows = read_jsonl(prm_predictions)
    outcome_rows = read_jsonl(outcome_predictions)
    rule_rows = read_jsonl(rule_predictions)
    prm_map = {row["trajectory_id"]: row for row in prm_rows}
    outcome_map = {row["trajectory_id"]: row for row in outcome_rows}
    rule_map = {row["trajectory_id"]: row for row in rule_rows}
    if (
        len(prm_map) != len(prm_rows)
        or len(outcome_map) != len(outcome_rows)
        or len(rule_map) != len(rule_rows)
        or set(prm_map) != set(outcome_map)
        or set(prm_map) != set(rule_map)
    ):
        raise ValueError("PRM, ORM, and rule prediction trajectory IDs must be unique and identical")
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be in (0,1)")

    joined = []
    for trajectory_id in sorted(prm_map):
        prm = prm_map[trajectory_id]
        outcome = outcome_map[trajectory_id]
        rule = rule_map[trajectory_id]
        for source_name, source in (("ORM", outcome), ("rule", rule)):
            if (
                prm.get("candidate_group_id") != source.get("candidate_group_id")
                or prm.get("challenge_family_id") != source.get("challenge_family_id")
                or int(prm.get("outcome_label")) != int(source.get("outcome_label"))
            ):
                raise ValueError(f"PRM and {source_name} metadata differ for {trajectory_id}")
        outcome_score = float(rule["outcome_verifier_score"])
        outcome_model_score = float(outcome["p_correct"])
        process_score = float(prm["prm_product_score"])
        minimum_step_score = float(prm["prm_min_step_probability"])
        joined.append(
            {
                "trajectory_id": trajectory_id,
                "candidate_group_id": prm["candidate_group_id"],
                "challenge_family_id": prm["challenge_family_id"],
                "trace_variant": prm.get("trace_variant"),
                "outcome_label": int(prm["outcome_label"]),
                "outcome_verifier_score": outcome_score,
                "outcome_model_probability": outcome_model_score,
                "prm_product_score": process_score,
                "prm_min_step_probability": minimum_step_score,
                "rule_outcome_only_score": outcome_score,
                "orm_outcome_only_score": outcome_model_score,
                "process_only_score": process_score,
                "critical_step_hard_gate_score": outcome_score if minimum_step_score >= args.threshold else 0.0,
                "rule_outcome_times_process_score": outcome_score * process_score,
                "orm_outcome_times_process_product_score": outcome_model_score * process_score,
            }
        )

    strategy_keys = {
        "rule_outcome_only": "rule_outcome_only_score",
        "learned_orm_outcome_only": "orm_outcome_only_score",
        "process_only": "process_only_score",
        "critical_step_hard_gate": "critical_step_hard_gate_score",
        "rule_outcome_times_process": "rule_outcome_times_process_score",
        "learned_orm_times_process_product": "orm_outcome_times_process_product_score",
    }
    summary = {name: group_top1(joined, score_key) for name, score_key in strategy_keys.items()}
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(predictions_path, joined)
    report = {
        "schema_version": "prm-reward-comparison-v0.1",
        "status": "compared_non_promotable_synthetic_pilot",
        "split": prm_report["split"],
        "threshold": args.threshold,
        "dataset_manifest_sha256": prm_report["dataset_manifest_sha256"],
        "prm_split_data_sha256": prm_report["split_data_sha256"],
        "orm_split_data_sha256": outcome_report["split_data_sha256"],
        "rule_split_data_sha256": rule_report["split_data_sha256"],
        "prm_score_report_sha256": sha256_file(prm_report_path),
        "orm_score_report_sha256": sha256_file(outcome_report_path),
        "rule_score_report_sha256": sha256_file(rule_report_path),
        "summary": summary,
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "promotion_eligible": False,
        "scope_note": "The candidate rewards are offline selection comparisons on author-created fictional traces; no policy-gradient update or enterprise validity is implied.",
    }
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prm-predictions", type=Path, required=True)
    parser.add_argument("--prm-report", type=Path, required=True)
    parser.add_argument("--outcome-predictions", type=Path, required=True)
    parser.add_argument("--outcome-report", type=Path, required=True)
    parser.add_argument("--rule-predictions", type=Path, required=True)
    parser.add_argument("--rule-report", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--confirm-holdout-frozen", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
