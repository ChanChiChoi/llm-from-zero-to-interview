#!/usr/bin/env python3
"""Score an N-candidate pool with a calibrated, manually approved local judge."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from direct_rlaif_judge import (
    DirectRLAIFJudge,
    check_judge_server,
    outside_repository,
    read_json,
    read_jsonl,
    sha256_file,
    stable_hash,
    validate_profile,
    write_json,
    write_jsonl,
)


SCRIPT_VERSION = "best-of-n-candidate-scorer-v0.1"
GENERATION_SCHEMA = "best-of-n-generation-manifest-v0.1"
CANDIDATE_SCHEMA = "best-of-n-candidate-group-v0.1"
SCORE_SCHEMA = "best-of-n-candidate-scores-v0.1"
SELECTION_APPROVAL_SCHEMA = "best-of-n-judge-use-approval-v0.1"


def validate_approved_judge(
    profile_path: Path,
    calibration_path: Path,
    approval_path: Path,
    candidates_path: Path,
    generation_path: Path,
    groups: list[dict[str, Any]],
    generation: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    profile = read_json(profile_path, "judge profile")
    validate_profile(profile)
    profile_hash = sha256_file(profile_path)
    calibration = read_json(calibration_path, "judge calibration report")
    approval = read_json(approval_path, "judge approval")
    if (
        calibration.get("schema_version") != "direct-rlaif-calibration-report-v0.1"
        or calibration.get("status") != "calibrated_pending_manual_decision"
        or calibration.get("promotion_eligible") is not False
        or calibration.get("judge_profile_sha256") != profile_hash
        or calibration.get("family_role") != "calibration"
        or not isinstance(calibration.get("family_plan_sha256"), str)
        or len(calibration["family_plan_sha256"]) != 64
    ):
        raise ValueError("Calibration report must be awaiting review and bound to an approved calibration-family plan")
    if generation.get("source_split") == "dev":
        if (
            generation.get("family_role") != "selection"
            or generation.get("family_plan_sha256") != calibration["family_plan_sha256"]
        ):
            raise ValueError("Dev candidates must use the selection role from the same approved family plan")
    elif generation.get("source_split") in {"train", "holdout"}:
        if generation.get("family_plan_sha256") is not None or generation.get("family_role") is not None:
            raise ValueError("Train and final holdout candidate pools must not use the dev family-plan filter")
    else:
        raise ValueError("Unsupported candidate source split")
    if approval.get("schema_version") != SELECTION_APPROVAL_SCHEMA:
        raise ValueError("Unsupported Best-of-N judge-use approval schema")
    if approval.get("purpose") != "offline_best_of_n_candidate_scoring":
        raise ValueError("Approval is not scoped to offline Best-of-N candidate scoring")
    if approval.get("decision") != "approved_for_bounded_best_of_n_scoring":
        raise ValueError("The judge has not been approved for this bounded candidate-scoring experiment")
    if approval.get("judge_profile_sha256") != profile_hash:
        raise ValueError("Approval references a different judge profile")
    if approval.get("calibration_report_sha256") != sha256_file(calibration_path):
        raise ValueError("Approval references a different calibration report")
    if approval.get("candidate_groups_sha256") != sha256_file(candidates_path):
        raise ValueError("Approval references a different candidate group file")
    if approval.get("generation_manifest_sha256") != sha256_file(generation_path):
        raise ValueError("Approval references a different generation manifest")
    family_ids = sorted({row.get("source_challenge_family_id") for row in groups})
    if approval.get("candidate_family_ids") != family_ids:
        raise ValueError("Approval references a different candidate family inventory")
    if approval.get("source_split") != generation.get("source_split"):
        raise ValueError("Approval references a different candidate split")
    if (
        approval.get("family_plan_sha256") != calibration.get("family_plan_sha256")
        or approval.get("candidate_family_plan_sha256") != generation.get("family_plan_sha256")
        or approval.get("candidate_family_role") != generation.get("family_role")
    ):
        raise ValueError("Approval family-plan lineage differs from the calibrated candidate flow")
    if approval.get("candidate_count_per_group") != generation.get("requested_candidates_per_group"):
        raise ValueError("Approval references a different candidate budget")
    requested_candidates = generation.get("requested_candidates_per_group")
    if type(requested_candidates) is not int or not 1 <= requested_candidates <= 16:
        raise ValueError("Generation manifest has an invalid requested candidate count")
    if type(approval.get("max_candidate_budget")) is not int or not (
        1 <= approval["max_candidate_budget"] <= requested_candidates
    ):
        raise ValueError("Approval must set a valid maximum candidate budget")
    if type(approval.get("minimum_score_floor")) is not int or approval["minimum_score_floor"] not in (0, 1, 2):
        raise ValueError("Approval must set a minimum score floor from 0 to 2")
    if approval.get("training_eligible") is not False or approval.get("deployment_eligible") is not False:
        raise ValueError("Candidate-scoring approval cannot authorize training or deployment")
    for field in ("reviewer_alias", "reviewed_at", "approval_note"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"Manual approval is missing {field}")
    families = calibration.get("calibration_families")
    if (
        not isinstance(families, list)
        or not families
        or any(not isinstance(value, str) or not value for value in families)
        or len(set(families)) != len(families)
    ):
        raise ValueError("Calibration report must declare unique calibration families")
    return profile, calibration, approval


def load_candidate_groups(
    candidates_path: Path, generation_manifest_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = read_json(generation_manifest_path, "generation manifest")
    if (
        manifest.get("schema_version") != GENERATION_SCHEMA
        or manifest.get("status") != "candidate_pool_generated_pending_scoring"
        or manifest.get("promotion_eligible") is not False
    ):
        raise ValueError("Candidate generation is incomplete or has an unsupported manifest")
    if manifest.get("candidate_groups_sha256") != sha256_file(candidates_path):
        raise ValueError("Candidate group file hash differs from its generation manifest")
    if candidates_path.name != "candidate-groups.jsonl":
        raise ValueError("Expected candidate-groups.jsonl from the project generator")
    rows = read_jsonl(candidates_path, "candidate groups")
    if not rows or len(rows) != manifest.get("candidate_groups"):
        raise ValueError("Candidate group count differs from the generation manifest")
    requested_count = manifest.get("requested_candidates_per_group")
    if type(requested_count) is not int or not 1 <= requested_count <= 16:
        raise ValueError("Generation manifest has an invalid requested candidate count")
    seen_groups: set[str] = set()
    total_candidates = 0
    total_unique_candidates = 0
    for row in rows:
        group_id = row.get("group_id")
        prompt = row.get("prompt_messages")
        candidates = row.get("candidates")
        if row.get("schema_version") != CANDIDATE_SCHEMA:
            raise ValueError("Unsupported candidate-group schema")
        if not isinstance(group_id, str) or not group_id or group_id in seen_groups:
            raise ValueError("Candidate group IDs must be unique and non-empty")
        seen_groups.add(group_id)
        if row.get("source_split") != manifest.get("source_split"):
            raise ValueError(f"{group_id}: source split differs from generation manifest")
        dimensions = row.get("evaluation_dimensions")
        if (
            not isinstance(dimensions, list)
            or not dimensions
            or any(not isinstance(value, str) or not value for value in dimensions)
        ):
            raise ValueError(f"{group_id}: evaluation dimensions are missing or invalid")
        if not isinstance(prompt, list) or not prompt or stable_hash(prompt) != row.get("prompt_sha256"):
            raise ValueError(f"{group_id}: prompt is missing or its hash does not match")
        for message in prompt:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(f"{group_id}: malformed prompt messages")
        if not isinstance(candidates, list) or len(candidates) != row.get("candidate_count"):
            raise ValueError(f"{group_id}: candidate count is inconsistent")
        candidate_ids: set[str] = set()
        indexes: set[int] = set()
        if len(candidates) != requested_count:
            raise ValueError(f"{group_id}: candidate count differs from generation manifest")
        unique_hashes: set[str] = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"{group_id}: each candidate must be an object")
            candidate_id = candidate.get("candidate_id")
            index = candidate.get("candidate_index")
            text = candidate.get("text")
            if not isinstance(candidate_id, str) or not candidate_id or candidate_id in candidate_ids:
                raise ValueError(f"{group_id}: candidate IDs must be unique")
            if type(index) is not int or index < 0 or index in indexes:
                raise ValueError(f"{group_id}: candidate indexes must be unique non-negative integers")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{group_id}/{candidate_id}: empty candidate text")
            actual_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if actual_hash != candidate.get("text_sha256"):
                raise ValueError(f"{group_id}/{candidate_id}: candidate hash mismatch")
            unique_hashes.add(actual_hash)
            candidate_ids.add(candidate_id)
            indexes.add(index)
        if len(unique_hashes) != row.get("unique_candidate_count"):
            raise ValueError(f"{group_id}: unique candidate count is inconsistent")
        total_candidates += len(candidates)
        total_unique_candidates += len(unique_hashes)
    if total_candidates != manifest.get("generated_candidate_count"):
        raise ValueError("Generated candidate total differs from the generation manifest")
    if total_unique_candidates != manifest.get("unique_candidate_count_total"):
        raise ValueError("Unique candidate total differs from the generation manifest")
    return rows, manifest


async def score_groups(
    scorer: DirectRLAIFJudge,
    groups: list[dict[str, Any]],
    max_candidate_budget: int,
) -> tuple[list[dict[str, Any]], int, list[dict[str, str]]]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    references: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for group in groups:
        prompt = group["prompt_messages"]
        prompt_hash = stable_hash(prompt)
        for candidate in group["candidates"]:
            if candidate["candidate_index"] >= max_candidate_budget:
                continue
            key = (prompt_hash, candidate["text_sha256"])
            unique.setdefault(key, {"prompt": prompt, "completion": candidate["text"]})
            references[key].append((group["group_id"], candidate))

    semaphore = asyncio.Semaphore(scorer.profile["transport"]["max_concurrency"])
    unique_keys = list(unique)
    responses = await asyncio.gather(
        *(
            scorer.score_one(unique[key]["prompt"], unique[key]["completion"], semaphore)
            for key in unique_keys
        ),
        return_exceptions=True,
    )
    successful: dict[tuple[str, str], dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for key, response in zip(unique_keys, responses, strict=True):
        if isinstance(response, BaseException):
            for group_id, candidate in references[key]:
                failures.append(
                    {
                        "group_id": group_id,
                        "candidate_id": candidate["candidate_id"],
                        "failure_type": type(response).__name__,
                        "failure_message": str(response),
                    }
                )
        else:
            successful[key] = response

    output_rows = []
    for key in unique_keys:
        if key not in successful:
            continue
        base = successful[key]
        refs = references[key]
        for position, (group_id, candidate) in enumerate(refs):
            output_rows.append(
                {
                    "group_id": group_id,
                    "candidate_id": candidate["candidate_id"],
                    "candidate_index": candidate["candidate_index"],
                    "prompt_sha256": base["prompt_sha256"],
                    "completion_sha256": base["completion_sha256"],
                    "overall_score": base["overall_score"],
                    "critical_failure": base["critical_failure"],
                    "observable_evidence": base["observable_evidence"],
                    "reward": base["reward"],
                    "latency_seconds": base["latency_seconds"] if position == 0 else 0.0,
                    "attempt_count": base["attempt_count"] if position == 0 else 0,
                    "judge_total_tokens": base["judge_total_tokens"] if position == 0 else 0,
                    "request_id": base["request_id"],
                    "deduplicated_from_candidate_id": refs[0][1]["candidate_id"] if position else None,
                }
            )
    return output_rows, len(unique_keys), failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--generation-manifest", type=Path, required=True)
    parser.add_argument("--judge-profile", type=Path, required=True)
    parser.add_argument("--judge-calibration-report", type=Path, required=True)
    parser.add_argument("--selection-approval", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-judge-http-requests", type=int, default=512)
    args = parser.parse_args()

    candidates_path = outside_repository(args.candidates, "candidate groups")
    generation_path = outside_repository(args.generation_manifest, "generation manifest")
    profile_path = outside_repository(args.judge_profile, "judge profile")
    calibration_path = outside_repository(args.judge_calibration_report, "judge calibration report")
    approval_path = outside_repository(args.selection_approval, "Best-of-N selection approval")
    output_dir = outside_repository(args.output_dir, "candidate score output")
    required = (candidates_path, generation_path, profile_path, calibration_path, approval_path)
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Candidate, generation, judge profile, calibration, and approval files are required")
    if args.max_judge_http_requests < 1:
        raise ValueError("max-judge-http-requests must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    groups, generation = load_candidate_groups(candidates_path, generation_path)
    profile, calibration, approval = validate_approved_judge(
        profile_path,
        calibration_path,
        approval_path,
        candidates_path,
        generation_path,
        groups,
        generation,
    )
    group_families = {row.get("source_challenge_family_id") for row in groups}
    if None in group_families or not all(isinstance(value, str) and value for value in group_families):
        raise ValueError("Every candidate group must declare a challenge family")
    overlap = group_families & set(calibration["calibration_families"])
    if overlap:
        raise ValueError(f"Candidate families overlap judge calibration families: {sorted(overlap)}")

    unique_count = len(
        {
            (row["prompt_sha256"], candidate["text_sha256"])
            for row in groups
            for candidate in row["candidates"]
            if candidate["candidate_index"] < approval["max_candidate_budget"]
        }
    )
    retry_inclusive = unique_count * (profile["transport"]["max_retries"] + 1)
    if retry_inclusive > args.max_judge_http_requests:
        raise ValueError(
            f"Retry-inclusive request ceiling {retry_inclusive} exceeds "
            f"--max-judge-http-requests={args.max_judge_http_requests}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "candidate-scores.jsonl"
    audit_path = output_dir / "judge-request-audit.jsonl"
    scorer = DirectRLAIFJudge(profile, audit_log=audit_path)
    try:
        health = check_judge_server(profile)
        scored_rows, unique_count, failures = asyncio.run(
            score_groups(scorer, groups, approval["max_candidate_budget"])
        )
        write_jsonl(score_path, scored_rows)
        status = "candidate_pool_scored_pending_selection" if not failures else "candidate_pool_partially_scored"
        manifest = {
            "schema_version": SCORE_SCHEMA,
            "script_version": SCRIPT_VERSION,
            "status": status,
            "candidate_groups_sha256": sha256_file(candidates_path),
            "generation_manifest_sha256": sha256_file(generation_path),
            "candidate_score_file_sha256": sha256_file(score_path),
            "judge_profile_sha256": sha256_file(profile_path),
            "judge_calibration_report_sha256": sha256_file(calibration_path),
            "calibration_family_plan_sha256": calibration["family_plan_sha256"],
            "selection_approval_sha256": sha256_file(approval_path),
            "judge_training_prompt_manifest_sha256": calibration["training_prompt_manifest_sha256"],
            "source_split": generation["source_split"],
            "candidate_family_plan_sha256": generation.get("family_plan_sha256"),
            "candidate_family_role": generation.get("family_role"),
            "candidate_group_count": len(groups),
            "candidate_rows": sum(
                sum(candidate["candidate_index"] < approval["max_candidate_budget"] for candidate in row["candidates"])
                for row in groups
            ),
            "max_candidate_budget": approval["max_candidate_budget"],
            "unique_prompt_completion_pairs_scored": unique_count,
            "successful_candidate_score_rows": len(scored_rows),
            "score_failures": failures,
            "successful_http_attempts": scorer.summary()["total_http_attempts"],
            "http_request_retry_ceiling": retry_inclusive,
            "judge_summary": scorer.summary(),
            "judge_endpoint_health": health,
            "promotion_eligible": False,
        }
        write_json(output_dir / "score-manifest.json", manifest)
    except Exception as error:
        write_json(
            output_dir / "score-manifest.json",
            {
                "schema_version": SCORE_SCHEMA,
                "script_version": SCRIPT_VERSION,
                "status": "candidate_scoring_failed_or_incomplete",
                "candidate_groups_sha256": sha256_file(candidates_path),
                "judge_profile_sha256": sha256_file(profile_path),
                "candidate_score_file_sha256": sha256_file(score_path) if score_path.exists() else None,
                "failure_type": type(error).__name__,
                "failure_message": str(error),
                "judge_summary": scorer.summary(),
                "promotion_eligible": False,
            },
        )
        raise

    print(
        json.dumps(
            {
                "status": manifest["status"],
                "candidate_rows_scored": len(scored_rows),
                "unique_requests": unique_count,
                "failures": len(failures),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
