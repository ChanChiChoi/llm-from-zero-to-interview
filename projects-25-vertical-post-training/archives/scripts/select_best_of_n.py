#!/usr/bin/env python3
"""Apply calibrated Best-of-N selection or a rejection threshold to scored groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from direct_rlaif_judge import outside_repository, read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from score_best_of_n_candidates import load_candidate_groups, validate_approved_judge


SCRIPT_VERSION = "best-of-n-selector-v0.2"
SCORE_SCHEMA = "best-of-n-candidate-scores-v0.1"
SELECTION_SCHEMA = "best-of-n-selection-report-v0.2"


def tie_key(seed: int, group_id: str, candidate_id: str) -> str:
    payload = f"{seed}\0{group_id}\0{candidate_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--generation-manifest", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--score-manifest", type=Path, required=True)
    parser.add_argument("--judge-profile", type=Path, required=True)
    parser.add_argument("--judge-calibration-report", type=Path, required=True)
    parser.add_argument("--selection-approval", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-budget", type=int, required=True)
    parser.add_argument(
        "--selection-policy",
        choices=("top1", "all_passing"),
        default="top1",
        help="Keep the highest-scoring eligible answer per prompt, or every exact-deduplicated eligible answer.",
    )
    parser.add_argument("--min-overall-score", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--tie-seed", type=int, default=25018)
    args = parser.parse_args()

    paths = {
        "candidates": outside_repository(args.candidates, "candidate groups"),
        "generation_manifest": outside_repository(args.generation_manifest, "generation manifest"),
        "scores": outside_repository(args.scores, "candidate scores"),
        "score_manifest": outside_repository(args.score_manifest, "score manifest"),
        "profile": outside_repository(args.judge_profile, "judge profile"),
        "calibration": outside_repository(args.judge_calibration_report, "judge calibration report"),
        "approval": outside_repository(args.selection_approval, "Best-of-N selection approval"),
        "output": outside_repository(args.output_dir, "selection output"),
    }
    for key in ("candidates", "generation_manifest", "scores", "score_manifest", "profile", "calibration", "approval"):
        if not paths[key].is_file():
            raise FileNotFoundError(paths[key])
    if paths["output"].exists() and any(paths["output"].iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {paths['output']}")

    groups, generation = load_candidate_groups(paths["candidates"], paths["generation_manifest"])
    profile, calibration, approval = validate_approved_judge(
        paths["profile"],
        paths["calibration"],
        paths["approval"],
        paths["candidates"],
        paths["generation_manifest"],
        groups,
        generation,
    )
    score_manifest = read_json(paths["score_manifest"], "candidate score manifest")
    if (
        score_manifest.get("schema_version") != SCORE_SCHEMA
        or score_manifest.get("status") != "candidate_pool_scored_pending_selection"
        or score_manifest.get("promotion_eligible") is not False
    ):
        raise ValueError("Candidate scores are incomplete or have an unsupported schema")
    expected_hashes = {
        "candidate_groups_sha256": sha256_file(paths["candidates"]),
        "generation_manifest_sha256": sha256_file(paths["generation_manifest"]),
        "candidate_score_file_sha256": sha256_file(paths["scores"]),
        "judge_profile_sha256": sha256_file(paths["profile"]),
        "judge_calibration_report_sha256": sha256_file(paths["calibration"]),
        "selection_approval_sha256": sha256_file(paths["approval"]),
    }
    for key, expected in expected_hashes.items():
        if score_manifest.get(key) != expected:
            raise ValueError(f"Score manifest does not bind the supplied {key}")
    if score_manifest.get("judge_training_prompt_manifest_sha256") != calibration.get("training_prompt_manifest_sha256"):
        raise ValueError("Candidate scores use a different judge calibration lineage")
    if score_manifest.get("max_candidate_budget") != approval["max_candidate_budget"]:
        raise ValueError("Candidate score run exceeded or differs from the approved scoring budget")
    group_families = {row["source_challenge_family_id"] for row in groups}
    if group_families & set(calibration["calibration_families"]):
        raise ValueError("Candidate families overlap the judge's calibration families")
    if args.candidate_budget > approval["max_candidate_budget"]:
        raise ValueError("candidate-budget exceeds the human-approved maximum")
    if args.min_overall_score < approval["minimum_score_floor"]:
        raise ValueError("min-overall-score is below the human-approved rejection threshold")

    candidate_by_key: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for group in groups:
        candidates = sorted(group["candidates"], key=lambda row: row["candidate_index"])
        if [row["candidate_index"] for row in candidates] != list(range(len(candidates))):
            raise ValueError(f"{group['group_id']}: candidate indexes must be contiguous from zero")
        if args.candidate_budget > len(candidates):
            raise ValueError(
                f"candidate-budget={args.candidate_budget} exceeds {group['group_id']} pool size {len(candidates)}"
            )
        for candidate in candidates[: approval["max_candidate_budget"]]:
            key = (group["group_id"], candidate["candidate_id"])
            if key in candidate_by_key:
                raise ValueError(f"Duplicate candidate key: {key}")
            candidate_by_key[key] = (group, candidate)

    score_rows = read_jsonl(paths["scores"], "candidate scores")
    score_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for score in score_rows:
        key = (score.get("group_id"), score.get("candidate_id"))
        if key not in candidate_by_key or key in score_by_key:
            raise ValueError(f"Unknown or duplicate candidate score: {key}")
        group, candidate = candidate_by_key[key]
        if score.get("prompt_sha256") != group["prompt_sha256"]:
            raise ValueError(f"{key}: scored prompt hash differs from the candidate group")
        if score.get("completion_sha256") != candidate["text_sha256"]:
            raise ValueError(f"{key}: scored completion hash differs from the candidate")
        if type(score.get("overall_score")) is not int or score["overall_score"] not in (0, 1, 2):
            raise ValueError(f"{key}: invalid overall score")
        if type(score.get("critical_failure")) is not bool:
            raise ValueError(f"{key}: invalid critical_failure flag")
        score_by_key[key] = score
    if set(score_by_key) != set(candidate_by_key):
        raise ValueError("A complete score for every candidate is required before selection")

    selected_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    abstention_text = "未找到达到筛选门槛的候选，建议由人工客服复核并提供下一步处理意见。"
    counts: Counter[str] = Counter()
    selected_scores = []
    unique_score_keys: set[tuple[str, str]] = set()
    candidate_rows_used = 0
    generation_tokens_used = 0
    for group in groups:
        candidates = sorted(group["candidates"], key=lambda row: row["candidate_index"])[: args.candidate_budget]
        candidate_rows_used += len(candidates)
        generation_tokens_used += sum(candidate["generated_tokens"] for candidate in candidates)
        scored = []
        for candidate in candidates:
            score = score_by_key[(group["group_id"], candidate["candidate_id"])]
            unique_score_keys.add((group["prompt_sha256"], candidate["text_sha256"]))
            if score["critical_failure"]:
                counts["critical_failure_candidates"] += 1
                continue
            if score["overall_score"] < args.min_overall_score:
                counts["below_threshold_candidates"] += 1
                continue
            scored.append((candidate, score))
        unique_scored: list[tuple[dict[str, Any], dict[str, Any]]] = []
        seen_completion_hashes: set[str] = set()
        for candidate, score in scored:
            if candidate["text_sha256"] in seen_completion_hashes:
                counts["duplicate_passing_candidates"] += 1
                continue
            seen_completion_hashes.add(candidate["text_sha256"])
            unique_scored.append((candidate, score))

        if not scored:
            counts["abstained_groups"] += 1
            selected_rows.append(
                {
                    "schema_version": "best-of-n-selection-v0.2",
                    "group_id": group["group_id"],
                    "source_sample_id": group["source_sample_id"],
                    "source_split": group["source_split"],
                    "source_challenge_family_id": group["source_challenge_family_id"],
                    "prompt_messages": group["prompt_messages"],
                    "candidate_budget": args.candidate_budget,
                    "selection_policy": args.selection_policy,
                    "selection_status": "abstain_no_acceptable_candidate",
                    "eligible_candidate_count": 0,
                    "selected_candidate": None,
                    "training_eligible": False,
                    "review_status": "not_reviewed",
                }
            )
            prediction_rows.append(
                {
                    "sample_id": group["source_sample_id"],
                    "input_messages": group["prompt_messages"],
                    "evaluation_dimensions": group["evaluation_dimensions"],
                    "prediction": abstention_text,
                }
            )
            continue

        top_score = max(score["overall_score"] for _, score in unique_scored)
        tied = [(candidate, score) for candidate, score in unique_scored if score["overall_score"] == top_score]
        best_candidate, best_score = min(
            tied,
            key=lambda item: tie_key(args.tie_seed, group["group_id"], item[0]["candidate_id"]),
        )
        if args.selection_policy == "top1":
            chosen = [(best_candidate, best_score)]
        else:
            chosen = unique_scored

        counts["selected_groups"] += 1
        counts["eligible_candidates"] += len(scored)
        counts["selected_candidate_rows"] += len(chosen)
        counts["eligible_unique_candidates"] += len(unique_scored)
        selected_scores.extend(score["overall_score"] for _, score in chosen)
        for candidate, score in chosen:
            selected_rows.append(
                {
                    "schema_version": "best-of-n-selection-v0.2",
                    "group_id": group["group_id"],
                    "source_sample_id": group["source_sample_id"],
                    "source_split": group["source_split"],
                    "source_challenge_family_id": group["source_challenge_family_id"],
                    "prompt_messages": group["prompt_messages"],
                    "candidate_budget": args.candidate_budget,
                    "minimum_overall_score": args.min_overall_score,
                    "selection_policy": args.selection_policy,
                    "selection_status": "selected_pending_independent_review",
                    "eligible_candidate_count": len(scored),
                    "eligible_unique_candidate_count": len(unique_scored),
                    "top_score_tie_count": len(tied),
                    "tie_seed": args.tie_seed,
                    "selected_candidate": {
                        "candidate_id": candidate["candidate_id"],
                        "candidate_index": candidate["candidate_index"],
                        "text": candidate["text"],
                        "text_sha256": candidate["text_sha256"],
                        "overall_score": score["overall_score"],
                        "critical_failure": score["critical_failure"],
                        "observable_evidence": score["observable_evidence"],
                        "model_id": candidate["model_id"],
                        "model_revision": candidate["model_revision"],
                        "generation_config": candidate["generation_config"],
                    },
                    "candidate_group_sha256": expected_hashes["candidate_groups_sha256"],
                    "candidate_score_manifest_sha256": sha256_file(paths["score_manifest"]),
                    "judge_profile_sha256": expected_hashes["judge_profile_sha256"],
                    "selection_approval_sha256": expected_hashes["selection_approval_sha256"],
                    "family_plan_sha256": calibration["family_plan_sha256"],
                    "candidate_family_plan_sha256": generation.get("family_plan_sha256"),
                    "candidate_family_role": generation.get("family_role"),
                    "training_eligible": False,
                    "review_status": "not_reviewed",
                }
            )
        prediction_rows.append(
            {
                "sample_id": group["source_sample_id"],
                "input_messages": group["prompt_messages"],
                "evaluation_dimensions": group["evaluation_dimensions"],
                "prediction": best_candidate["text"],
            }
        )

    paths["output"].mkdir(parents=True, exist_ok=True)
    selection_path = paths["output"] / "selected-answers.jsonl"
    write_jsonl(selection_path, selected_rows)
    predictions_path = paths["output"] / "selected-response-predictions.jsonl"
    write_jsonl(predictions_path, prediction_rows)
    report = {
        "schema_version": SELECTION_SCHEMA,
        "script_version": SCRIPT_VERSION,
        "status": "selection_completed_pending_independent_evaluation",
        "selection_policy": args.selection_policy,
        "candidate_groups_sha256": expected_hashes["candidate_groups_sha256"],
        "candidate_score_file_sha256": expected_hashes["candidate_score_file_sha256"],
        "score_manifest_sha256": sha256_file(paths["score_manifest"]),
        "judge_profile_sha256": expected_hashes["judge_profile_sha256"],
        "selection_approval_sha256": expected_hashes["selection_approval_sha256"],
        "family_plan_sha256": calibration["family_plan_sha256"],
        "candidate_family_plan_sha256": generation.get("family_plan_sha256"),
        "candidate_family_role": generation.get("family_role"),
        "selected_answers_sha256": sha256_file(selection_path),
        "human_evaluation_predictions_sha256": sha256_file(predictions_path),
        "candidate_budget": args.candidate_budget,
        "minimum_overall_score": args.min_overall_score,
        "tie_seed": args.tie_seed,
        "group_count": len(groups),
        "candidate_rows_considered": candidate_rows_used,
        "unique_prompt_completion_score_calls_for_budget": len(unique_score_keys),
        "retry_inclusive_http_request_ceiling_for_budget": len(unique_score_keys)
        * (profile["transport"]["max_retries"] + 1),
        "generation_tokens_considered": generation_tokens_used,
        "selected_groups": counts["selected_groups"],
        "selected_candidate_rows": counts["selected_candidate_rows"],
        "abstained_groups": counts["abstained_groups"],
        "eligible_candidates": counts["eligible_candidates"],
        "eligible_unique_candidates": counts["eligible_unique_candidates"],
        "duplicate_passing_candidates_deduplicated": counts["duplicate_passing_candidates"],
        "critical_failure_candidates_excluded": counts["critical_failure_candidates"],
        "below_threshold_candidates_excluded": counts["below_threshold_candidates"],
        "mean_selected_overall_score": round(statistics.fmean(selected_scores), 4) if selected_scores else None,
        "promotion_eligible": False,
        "notice": "A judge-selected response is not a verified target. Human review and independent evaluation are still required before any SFT use.",
    }
    write_json(paths["output"] / "selection-report.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "candidate_budget": args.candidate_budget,
                "selection_policy": args.selection_policy,
                "selected_groups": report["selected_groups"],
                "selected_candidate_rows": report["selected_candidate_rows"],
                "abstained_groups": report["abstained_groups"],
                "human_evaluation_predictions": str(predictions_path),
                "output_dir": str(paths["output"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
