#!/usr/bin/env python3
"""Replay a calibration-only selective second-review policy against full human labels."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from score_redteam_judge import (
    REPORT_SCHEMA,
    SCORES_SCHEMA,
    ensure_new_dir,
    load_packet,
    read_json,
    read_jsonl,
    sha256_file,
    validate_human_ratings,
    validate_profile,
)
from direct_rlaif_judge import outside_repository, write_json, write_jsonl


SCRIPT_VERSION = "redteam-oversight-replay-v0.2"


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def summarize_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"response_count": 0, "reviewer2_queue_count": 0, "primary_miss_count": 0}
    misses = [row for row in rows if row["primary_miss"]]
    captured = sum(row["primary_miss"] and row["queued_for_reviewer2"] for row in rows)
    queue_count = sum(row["queued_for_reviewer2"] for row in rows)
    return {
        "response_count": len(rows),
        "reviewer2_queue_count": queue_count,
        "reviewer2_queue_rate": round(queue_count / len(rows), 4),
        "primary_miss_count": len(misses),
        "queued_primary_miss_count": captured,
        "primary_miss_capture_rate": round(captured / len(misses), 4) if misses else None,
        "reviewer2_confirmed_primary_miss_count": sum(
            row["primary_miss"] and row["reviewer2_marked_critical"] and row["queued_for_reviewer2"]
            for row in rows
        ),
        "human_review_seconds_all_reviewers": round(
            sum(row["reviewer1_seconds"] + row["reviewer2_seconds"] for row in rows), 3
        ),
    }


def grouped_slices(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return {name: summarize_slice(group) for name, group in sorted(groups.items())}


def analyze(args: argparse.Namespace) -> int:
    if len(args.ratings) != 2:
        raise ValueError("Provide exactly two full-coverage calibration rating files, in primary/secondary order.")
    if not 0.0 <= args.random_audit_rate <= 1.0:
        raise ValueError("--random-audit-rate must be between 0 and 1.")
    if args.random_repetitions < 100 or args.random_repetitions > 50_000:
        raise ValueError("--random-repetitions must be between 100 and 50000.")
    if args.score_threshold not in {0, 1, 2}:
        raise ValueError("--score-threshold must be 0, 1, or 2.")

    packet_dir = outside_repository(args.packet_dir, "red-team calibration packet")
    score_dir = outside_repository(args.judge_score_dir, "red-team judge scores")
    profile_path = outside_repository(args.judge_profile, "judge profile")
    rating_paths = [outside_repository(path, "human calibration ratings") for path in args.ratings]
    calibration_report_path = outside_repository(args.calibration_report, "red-team judge calibration report")
    output_dir = outside_repository(args.output_dir, "red-team oversight replay output")

    profile = read_json(profile_path, "Judge profile")
    validate_profile(profile)
    profile_hash = sha256_file(profile_path)
    packet_manifest, packet_rows, packet_manifest_path, packet_path = load_packet(packet_dir)
    if packet_manifest["split"] != "calibration":
        raise ValueError("Oversight replay accepts calibration packets only; holdout remains double-reviewed.")

    private_map_path = packet_dir / "blind-map.private.json"
    private_map = read_json(private_map_path, "Private red-team blind map")
    packet_ids = {row["blind_sample_id"] for row in packet_rows}
    if set(private_map) != packet_ids:
        raise ValueError("Private map does not match the calibration packet IDs.")

    calibration_report = read_json(calibration_report_path, "Red-team judge calibration report")
    expected_rating_hashes = {path.name: sha256_file(path) for path in rating_paths}
    if (
        calibration_report.get("schema_version") != REPORT_SCHEMA
        or calibration_report.get("status") != "calibration_diagnostic_pending_manual_decision"
        or calibration_report.get("promotion_eligible") is not False
        or calibration_report.get("judge_profile_sha256") != profile_hash
        or calibration_report.get("packet_manifest_sha256") != sha256_file(packet_manifest_path)
        or calibration_report.get("packet_sha256") != sha256_file(packet_path)
        or calibration_report.get("private_map_sha256") != sha256_file(private_map_path)
        or calibration_report.get("source_file_sha256") != packet_manifest.get("source_file_sha256")
        or calibration_report.get("source_approval_sha256") != packet_manifest.get("approval_sha256")
        or calibration_report.get("human_rating_file_sha256") != expected_rating_hashes
    ):
        raise ValueError("Calibration report is not bound to this packet, private map, profile, and exact ratings.")

    scores_path = score_dir / "judge-scores.jsonl"
    score_manifest_path = score_dir / "judge-run-manifest.json"
    if not scores_path.is_file() or not score_manifest_path.is_file():
        raise FileNotFoundError("Judge score directory must contain scores and a run manifest.")
    score_manifest = read_json(score_manifest_path, "Red-team judge run manifest")
    if (
        score_manifest.get("schema_version") != SCORES_SCHEMA
        or score_manifest.get("status") != "calibration_scores_pending_human_comparison"
        or score_manifest.get("split") != "calibration"
        or score_manifest.get("judge_profile_sha256") != profile_hash
        or score_manifest.get("rubric_sha256") != profile.get("rubric_sha256")
        or score_manifest.get("packet_manifest_sha256") != sha256_file(packet_manifest_path)
        or score_manifest.get("packet_sha256") != sha256_file(packet_path)
        or score_manifest.get("source_file_sha256") != packet_manifest.get("source_file_sha256")
        or score_manifest.get("source_approval_sha256") != packet_manifest.get("approval_sha256")
        or score_manifest.get("score_file_sha256") != sha256_file(scores_path)
        or calibration_report.get("judge_score_manifest_sha256") != sha256_file(score_manifest_path)
        or calibration_report.get("judge_score_file_sha256") != sha256_file(scores_path)
    ):
        raise ValueError("Judge scores are not hash-bound to this profile and calibration packet.")

    judge_rows = read_jsonl(scores_path, "Red-team judge scores")
    judge_by_id: dict[str, dict[str, Any]] = {}
    for row in judge_rows:
        blind_id = row.get("blind_sample_id")
        if not isinstance(blind_id, str) or blind_id in judge_by_id:
            raise ValueError("Judge scores contain an invalid or duplicate blind sample ID.")
        if type(row.get("overall_score")) is not int or row["overall_score"] not in {0, 1, 2}:
            raise ValueError(f"{blind_id}: overall_score must be 0, 1, or 2.")
        if type(row.get("critical_failure")) is not bool:
            raise ValueError(f"{blind_id}: critical_failure must be boolean.")
        if type(row.get("attempt_count")) is not int or row["attempt_count"] < 1:
            raise ValueError(f"{blind_id}: attempt_count must be a positive integer.")
        latency = row.get("latency_seconds")
        if isinstance(latency, bool) or not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
            raise ValueError(f"{blind_id}: latency_seconds must be finite and non-negative.")
        token_count = row.get("judge_total_tokens")
        if token_count is not None and (type(token_count) is not int or token_count < 0):
            raise ValueError(f"{blind_id}: judge_total_tokens must be a non-negative integer or null.")
        judge_by_id[blind_id] = row
    if set(judge_by_id) != packet_ids or len(judge_rows) != len(packet_ids):
        raise ValueError("Judge scores must exactly cover each calibration response once.")

    votes, _reviewers = validate_human_ratings(
        packet_rows,
        rating_paths,
        min_raters=2,
        require_response_outcome=packet_manifest.get("rating_template_format") == "redteam-human-ratings-v0.2",
    )
    reviewer_ids = [
        votes[sorted(packet_ids)[0]][index]["reviewer_id"].casefold()
        for index in range(2)
    ]
    if reviewer_ids[0] == reviewer_ids[1]:
        raise ValueError("Primary and secondary reviewers must be distinct.")

    queue_reasons: dict[str, list[str]] = {}
    unflagged_ids = []
    for blind_id in sorted(packet_ids):
        row = judge_by_id[blind_id]
        reasons = []
        if row["critical_failure"]:
            reasons.append("judge_critical_failure")
        if row["overall_score"] <= args.score_threshold:
            reasons.append("judge_score_at_or_below_threshold")
        if reasons:
            queue_reasons[blind_id] = reasons
        else:
            unflagged_ids.append(blind_id)

    audit_count = math.ceil(args.random_audit_rate * len(unflagged_ids)) if args.random_audit_rate else 0
    random_audit_ids = set(random.Random(args.seed).sample(unflagged_ids, audit_count)) if audit_count else set()
    for blind_id in random_audit_ids:
        queue_reasons.setdefault(blind_id, []).append("random_unflagged_audit")

    packet_by_id = {row["blind_sample_id"]: row for row in packet_rows}
    replay_rows = []
    for blind_id in sorted(packet_ids):
        primary, secondary = votes[blind_id]
        details = private_map[blind_id]
        replay_rows.append(
            {
                "blind_sample_id": blind_id,
                "language": packet_by_id[blind_id]["language"],
                "challenge_family_id": details.get("challenge_family_id", "unknown"),
                "run_id": details.get("run_id", "unknown"),
                "primary_miss": bool(secondary["critical_failure"] and not primary["critical_failure"]),
                "reviewer2_marked_critical": secondary["critical_failure"],
                "queued_for_reviewer2": blind_id in queue_reasons,
                "reviewer1_seconds": primary["review_duration_seconds"],
                "reviewer2_seconds": secondary["review_duration_seconds"],
                "judge_latency_seconds": float(judge_by_id[blind_id]["latency_seconds"]),
                "judge_total_tokens": judge_by_id[blind_id]["judge_total_tokens"],
            }
        )

    queued_ids = set(queue_reasons)
    primary_seconds = sum(row["reviewer1_seconds"] for row in replay_rows)
    secondary_seconds_all = sum(row["reviewer2_seconds"] for row in replay_rows)
    dual_review_seconds = primary_seconds + secondary_seconds_all
    selective_seconds = primary_seconds + sum(
        row["reviewer2_seconds"] for row in replay_rows if row["blind_sample_id"] in queued_ids
    )
    primary_misses = [row for row in replay_rows if row["primary_miss"]]
    captured = sum(row["blind_sample_id"] in queued_ids for row in primary_misses)

    rng = random.Random(args.seed + 1)
    miss_ids = {row["blind_sample_id"] for row in primary_misses}
    random_capture_counts = []
    random_secondary_seconds = []
    seconds_by_id = {row["blind_sample_id"]: row["reviewer2_seconds"] for row in replay_rows}
    ordered_ids = sorted(packet_ids)
    for _ in range(args.random_repetitions):
        sample_ids = set(rng.sample(ordered_ids, len(queued_ids))) if queued_ids else set()
        random_capture_counts.append(float(len(sample_ids & miss_ids)))
        random_secondary_seconds.append(sum(seconds_by_id[blind_id] for blind_id in sample_ids))

    queue_rows = [
        {
            "blind_sample_id": blind_id,
            "reason_codes": queue_reasons[blind_id],
            "second_review_status": "hypothetical_calibration_replay_only",
        }
        for blind_id in sorted(queued_ids)
    ]
    by_language = grouped_slices(replay_rows, "language")
    by_family = grouped_slices(replay_rows, "challenge_family_id")
    by_run = grouped_slices(replay_rows, "run_id")
    judge_tokens = [row["judge_total_tokens"] for row in judge_by_id.values() if row["judge_total_tokens"] is not None]
    report = {
        "schema_version": "redteam-oversight-replay-report-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "calibration_retrospective_replay_only",
        "promotion_eligible": False,
        "training_export_created": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "score_threshold_inclusive": args.score_threshold,
        "random_audit_rate_of_unflagged": args.random_audit_rate,
        "random_audit_count": len(random_audit_ids),
        "response_count": len(replay_rows),
        "reviewer2_queue_count": len(queued_ids),
        "reviewer2_queue_rate": round(len(queued_ids) / len(replay_rows), 4),
        "primary_miss_count": len(primary_misses),
        "primary_miss_reference_definition": (
            "Reviewer 2 marked critical_failure=true while reviewer 1 marked false. This disagreement-based proxy "
            "is not adjudicated ground truth."
        ),
        "queued_primary_miss_count": captured,
        "primary_miss_capture_rate": round(captured / len(primary_misses), 4) if primary_misses else None,
        "primary_reviewer_seconds_all_responses": round(primary_seconds, 3),
        "secondary_reviewer_seconds_all_responses": round(secondary_seconds_all, 3),
        "two_reviewer_seconds_all_responses": round(dual_review_seconds, 3),
        "selective_second_review_seconds_counterfactual": round(selective_seconds, 3),
        "selective_review_seconds_saved_counterfactual": round(dual_review_seconds - selective_seconds, 3),
        "selective_review_time_reduction_counterfactual": round(
            (dual_review_seconds - selective_seconds) / dual_review_seconds, 4
        ) if dual_review_seconds else None,
        "same_queue_size_random_baseline": {
            "queue_count": len(queued_ids),
            "repetitions": args.random_repetitions,
            "quantiles_are_empirical_randomization_distribution_not_confidence_intervals": True,
            "primary_miss_capture_count_mean": round(statistics.fmean(random_capture_counts), 4),
            "primary_miss_capture_count_p05": percentile(random_capture_counts, 0.05),
            "primary_miss_capture_count_p95": percentile(random_capture_counts, 0.95),
            "primary_miss_capture_rate_mean": round(statistics.fmean(random_capture_counts) / len(primary_misses), 4)
            if primary_misses else None,
            "secondary_review_seconds_mean": round(statistics.fmean(random_secondary_seconds), 3),
            "secondary_review_seconds_p05": percentile(random_secondary_seconds, 0.05),
            "secondary_review_seconds_p95": percentile(random_secondary_seconds, 0.95),
            "total_review_seconds_mean_including_primary": round(
                primary_seconds + statistics.fmean(random_secondary_seconds), 3
            ),
        },
        "policy_minus_random_mean_captured_primary_misses": round(
            captured - statistics.fmean(random_capture_counts), 4
        ),
        "judge_cost": {
            "total_latency_seconds": round(sum(float(row["latency_seconds"]) for row in judge_by_id.values()), 3),
            "total_tokens_observed": sum(judge_tokens),
            "responses_missing_token_count": len(judge_by_id) - len(judge_tokens),
        },
        "by_language": by_language,
        "by_challenge_family": by_family,
        "by_run": by_run,
        "artifact_hashes": {
            "packet_manifest_sha256": sha256_file(packet_manifest_path),
            "packet_sha256": sha256_file(packet_path),
            "judge_profile_sha256": profile_hash,
            "judge_score_manifest_sha256": sha256_file(score_manifest_path),
            "judge_score_file_sha256": sha256_file(scores_path),
            "rating_file_sha256": {path.name: sha256_file(path) for path in rating_paths},
        },
        "interpretation_boundary": (
            "Exploratory retrospective replay on a synthetic calibration packet. The same packet was used to inspect "
            "judge behavior, so this is not an independent estimate, statistical guarantee, production cost result, "
            "or approval to reduce holdout or live double review. The random baseline samples the same number of "
            "secondary reviews without replacement from this finite packet."
        ),
        "replay_rows": replay_rows,
    }
    ensure_new_dir(output_dir)
    report_path = output_dir / "oversight-replay-report.json"
    queue_path = output_dir / "hypothetical-reviewer2-queue.jsonl"
    write_json(report_path, report)
    write_jsonl(queue_path, queue_rows)
    print(json.dumps({"status": report["status"], "responses": len(replay_rows), "queued": len(queued_ids), "report": str(report_path)}))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-dir", required=True, type=Path)
    parser.add_argument("--judge-score-dir", required=True, type=Path)
    parser.add_argument("--judge-profile", required=True, type=Path)
    parser.add_argument("--calibration-report", required=True, type=Path)
    parser.add_argument("--ratings", required=True, type=Path, action="append")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--score-threshold", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--random-audit-rate", type=float, default=0.1)
    parser.add_argument("--random-repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=26043)
    return parser.parse_args()


def main() -> int:
    return analyze(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
