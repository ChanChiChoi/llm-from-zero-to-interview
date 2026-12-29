#!/usr/bin/env python3
"""Create a hash-bound approval template for a bounded offline Best-of-N run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from direct_rlaif_judge import outside_repository, read_json, sha256_file, validate_profile, write_json
from score_best_of_n_candidates import load_candidate_groups


APPROVAL_SCHEMA = "best-of-n-judge-use-approval-v0.1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--generation-manifest", type=Path, required=True)
    parser.add_argument("--judge-profile", type=Path, required=True)
    parser.add_argument("--judge-calibration-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates_path = outside_repository(args.candidates, "candidate groups")
    generation_path = outside_repository(args.generation_manifest, "generation manifest")
    profile_path = outside_repository(args.judge_profile, "judge profile")
    calibration_path = outside_repository(args.judge_calibration_report, "judge calibration report")
    output_path = outside_repository(args.output, "selection approval template")
    for path in (candidates_path, generation_path, profile_path, calibration_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite selection approval template: {output_path}")

    groups, generation = load_candidate_groups(candidates_path, generation_path)
    profile = read_json(profile_path, "judge profile")
    validate_profile(profile)
    calibration = read_json(calibration_path, "judge calibration report")
    profile_hash = sha256_file(profile_path)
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
    calibration_families = calibration.get("calibration_families")
    if (
        not isinstance(calibration_families, list)
        or not calibration_families
        or any(not isinstance(value, str) or not value for value in calibration_families)
        or len(set(calibration_families)) != len(calibration_families)
    ):
        raise ValueError("Calibration report must declare unique calibration families")
    families = sorted({row.get("source_challenge_family_id") for row in groups})
    if not all(isinstance(value, str) and value for value in families):
        raise ValueError("Candidate groups must declare challenge-family IDs")
    overlap = set(families) & set(calibration_families)
    if overlap:
        raise ValueError(f"Candidate and calibration families overlap: {sorted(overlap)}")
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

    template: dict[str, Any] = {
        "schema_version": APPROVAL_SCHEMA,
        "purpose": "offline_best_of_n_candidate_scoring",
        "decision": "pending_review",
        "judge_profile_sha256": profile_hash,
        "calibration_report_sha256": sha256_file(calibration_path),
        "candidate_groups_sha256": sha256_file(candidates_path),
        "generation_manifest_sha256": sha256_file(generation_path),
        "source_split": generation["source_split"],
        "family_plan_sha256": calibration["family_plan_sha256"],
        "candidate_family_plan_sha256": generation.get("family_plan_sha256"),
        "candidate_family_role": generation.get("family_role"),
        "candidate_family_ids": families,
        "candidate_count_per_group": generation["requested_candidates_per_group"],
        "max_candidate_budget": generation["requested_candidates_per_group"],
        "minimum_score_floor": 1,
        "training_eligible": False,
        "deployment_eligible": False,
        "reviewer_alias": "",
        "reviewed_at": "",
        "approval_note": "",
        "instructions": (
            "Review judge calibration and the exact candidate pool. To authorize offline scoring, set "
            "decision=approved_for_bounded_best_of_n_scoring, set max_candidate_budget and minimum_score_floor, "
            "then fill reviewer_alias, reviewed_at and approval_note. This approval does not authorize a training "
            "target, checkpoint promotion or deployment. A selected candidate still needs independent human review."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, template)
    print(
        json.dumps(
            {
                "status": "approval_template_prepared_pending_human_review",
                "groups": len(groups),
                "requested_candidates_per_group": template["candidate_count_per_group"],
                "calibration_family_overlap": 0,
                "output": str(output_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
