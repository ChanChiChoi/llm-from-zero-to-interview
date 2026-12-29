#!/usr/bin/env python3
"""Prepare and human-approve calibrated AI preference pairs for isolated training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from audit_rlaif_labels import (
    AI_RUN_SCHEMA,
    read_json_object,
    validate_ai_labels,
)
from prepare_preference_review import (
    candidate_lineage,
    path_outside_repository,
    sha256_file,
    validate_candidate_rows,
)


TRAINING_REVIEW_STATUS = "ai_preference_human_calibrated"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def reviewable_rows(
    candidate_path: Path,
    label_path: Path,
    run_manifest_path: Path,
    calibration_report_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_hash = sha256_file(candidate_path)
    label_hash = sha256_file(label_path)
    run_manifest_hash = sha256_file(run_manifest_path)
    calibration_hash = sha256_file(calibration_report_path)
    candidate_rows = validate_candidate_rows(candidate_path)
    labels = validate_ai_labels(read_jsonl(label_path), candidate_rows)
    run_manifest = read_json_object(run_manifest_path, "Training-candidate AI run manifest")
    if run_manifest.get("schema_version") != AI_RUN_SCHEMA:
        raise ValueError("Unsupported training-candidate AI run manifest schema")
    if run_manifest.get("status") != "generated_pending_human_calibration":
        raise ValueError("Training-candidate AI labels are not pending human review")
    if run_manifest.get("feedback_source") != "ai_preference":
        raise ValueError("AI labels must retain feedback_source=ai_preference")
    if run_manifest.get("promotion_eligible") is not False:
        raise ValueError("AI label run must not promote itself")
    if run_manifest.get("candidate_file_sha256") != candidate_hash:
        raise ValueError("Training candidate file hash differs from the AI run manifest")
    output_file = run_manifest.get("output_file")
    if not isinstance(output_file, dict) or output_file.get("sha256") != label_hash:
        raise ValueError("AI label file hash differs from the AI run manifest")
    if run_manifest.get("candidate_pair_count") != len(candidate_rows):
        raise ValueError("AI run candidate count differs from the training candidate file")
    judge_profile = run_manifest.get("judge_profile")
    judge_profile_hash = run_manifest.get("judge_profile_sha256")
    if not isinstance(judge_profile, dict) or stable_hash(judge_profile) != judge_profile_hash:
        raise ValueError("AI run manifest has no valid, hash-bound judge profile")

    calibration = read_json_object(calibration_report_path, "Independent human calibration report")
    if calibration.get("schema_version") != "rlaif-human-calibration-audit-v0.1":
        raise ValueError("Unsupported RLAIF calibration report schema")
    if calibration.get("status") != "calibrated_pending_manual_decision":
        raise ValueError("Calibration report is not awaiting a human training decision")
    if calibration.get("promotion_eligible") is not False:
        raise ValueError("Calibration report must not promote labels automatically")
    if calibration.get("candidate_file_sha256") == candidate_hash:
        raise ValueError("Calibration families must come from a separate candidate file")
    calibration_profile_hash = calibration.get("judge_profile_sha256")
    if calibration_profile_hash != judge_profile_hash:
        raise ValueError("Calibration and training AI runs use different judge profiles")
    calibration_pairs = calibration.get("pair_details")
    if not isinstance(calibration_pairs, list):
        raise ValueError("Calibration report has no pair-level family audit")
    calibration_families: set[str] = set()
    for index, row in enumerate(calibration_pairs, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Calibration pair detail {index} must be an object")
        family_id = row.get("challenge_family_id")
        rating_count = row.get("human_rating_count")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"Calibration pair detail {index} has no challenge family")
        if (
            not isinstance(rating_count, int)
            or isinstance(rating_count, bool)
            or rating_count < 0
        ):
            raise ValueError(f"Calibration pair detail {index} has an invalid human rating count")
        if rating_count > 0:
            calibration_families.add(family_id)
    if not calibration_families or any(not isinstance(value, str) or not value for value in calibration_families):
        raise ValueError("Calibration report has no human-reviewed challenge families")
    training_families = {row["challenge_family_id"] for row in candidate_rows}
    overlap = training_families & calibration_families
    if overlap:
        raise ValueError(
            "AI preference training candidates overlap human calibration families: "
            f"{sorted(overlap)}"
        )

    eligible: list[dict[str, Any]] = []
    for candidate in candidate_rows:
        pair_id = candidate["pair_id"]
        label = labels[pair_id]
        if candidate.get("prompt_approval_status") != "approved":
            continue
        if label.get("label_status") != "stable_preference_pending_human_calibration":
            continue
        if label.get("order_bias_audit", {}).get("same_candidate_preferred") is not True:
            continue
        chosen_id = label.get("chosen_candidate_id")
        candidates = {row["candidate_id"]: row for row in candidate["candidates"]}
        if chosen_id not in candidates:
            raise ValueError(f"{pair_id}: stable AI choice is absent from the candidate pair")
        rejected_id = next(value for value in candidates if value != chosen_id)
        eligible.append(
            {
                "pair_id": pair_id,
                "challenge_family_id": candidate["challenge_family_id"],
                "target_mode": candidate["target_mode"],
                "prompt": candidate["prompt"],
                "chosen_candidate_id": chosen_id,
                "chosen": candidates[chosen_id]["text"],
                "rejected_candidate_id": rejected_id,
                "rejected": candidates[rejected_id]["text"],
                "ai_label_status": label["label_status"],
                "order_bias_audit": label["order_bias_audit"],
                "candidate_origin": candidate["candidate_origin"],
                "prompt_origin": candidate.get("prompt_origin", "unknown"),
                "audit_tags": candidate.get("audit_tags", []),
                "candidate_file_sha256": candidate_hash,
                "ai_label_file_sha256": label_hash,
                "ai_run_manifest_sha256": run_manifest_hash,
                "calibration_report_sha256": calibration_hash,
            }
        )
    if not eligible:
        raise ValueError("No stable, order-consistent AI labels from approved prompts are eligible for review")
    hashes = {
        "candidate_file_sha256": candidate_hash,
        "ai_label_file_sha256": label_hash,
        "ai_run_manifest_sha256": run_manifest_hash,
        "calibration_report_sha256": calibration_hash,
        "judge_profile_sha256": judge_profile_hash,
    }
    return eligible, {
        "candidate_rows": candidate_rows,
        "labels": labels,
        "run_manifest": run_manifest,
        "calibration": calibration,
        "hashes": hashes,
        "calibration_families": sorted(calibration_families),
    }


def prepare_review(args: argparse.Namespace) -> int:
    candidate_path = path_outside_repository(args.candidate_pairs, "training candidate pairs")
    label_path = path_outside_repository(args.ai_labels, "training AI labels")
    run_manifest_path = path_outside_repository(args.ai_run_manifest, "training AI run manifest")
    calibration_path = path_outside_repository(args.calibration_report, "calibration report")
    output_dir = path_outside_repository(args.output_dir, "RLAIF review directory")
    for path in (candidate_path, label_path, run_manifest_path, calibration_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse existing review directory: {output_dir}")

    rows, state = reviewable_rows(candidate_path, label_path, run_manifest_path, calibration_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    packet_path = output_dir / "training-review-packet.jsonl"
    write_jsonl(packet_path, rows)
    calibration = state["calibration"]
    approval_template = {
        "schema_version": "rlaif-training-approval-v0.1",
        **state["hashes"],
        "training_review_packet_sha256": sha256_file(packet_path),
        "decision": "pending_review",
        "reviewer_alias": "",
        "reviewed_at": "",
        "approval_note": "",
        "calibration_summary": {
            "human_reviewed_pair_count": calibration.get("human_reviewed_pair_count"),
            "comparable_pair_count": calibration.get("comparable_pair_count"),
            "human_ai_concordance_rate": calibration.get("human_ai_concordance_rate"),
            "coverage_rate_among_human_reviewed_pairs": calibration.get(
                "coverage_rate_among_human_reviewed_pairs"
            ),
            "position_bias_audit": calibration.get("position_bias_audit"),
            "calibration_families": state["calibration_families"],
        },
        "records": [
            {
                "pair_id": row["pair_id"],
                "approval_status": "pending_review",
                "reviewer_alias": "",
                "reviewed_at": "",
                "approval_note": "",
            }
            for row in rows
        ],
        "instructions": (
            "First decide whether this fixed judge profile is acceptable for the project using the separate "
            "human-calibration summary; there is no automatic concordance threshold. Then review each listed "
            "AI-selected pair. Set the global decision to approved_for_ai_preference_training only after "
            "review. Each record must be approved or rejected with reviewer, timestamp, and a concrete note. "
            "Do not relabel a human disagreement as AI feedback or edit source hashes."
        ),
    }
    approval_path = output_dir / "training-approval-template.json"
    approval_path.write_text(
        json.dumps(approval_template, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "review_packet_prepared_pending_human_decision",
                "eligible_ai_pairs": len(rows),
                "calibration_families": state["calibration_families"],
                "packet": str(packet_path),
                "approval_template": str(approval_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def export_approved(args: argparse.Namespace) -> int:
    candidate_path = path_outside_repository(args.candidate_pairs, "training candidate pairs")
    label_path = path_outside_repository(args.ai_labels, "training AI labels")
    run_manifest_path = path_outside_repository(args.ai_run_manifest, "training AI run manifest")
    calibration_path = path_outside_repository(args.calibration_report, "calibration report")
    packet_path = path_outside_repository(args.review_packet, "AI training review packet")
    approval_path = path_outside_repository(args.approval, "AI training approval")
    output_path = path_outside_repository(args.output, "canonical AI preference output")
    for path in (
        candidate_path,
        label_path,
        run_manifest_path,
        calibration_path,
        packet_path,
        approval_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")

    eligible, state = reviewable_rows(candidate_path, label_path, run_manifest_path, calibration_path)
    if read_jsonl(packet_path) != eligible:
        raise ValueError("Review packet content differs from the current source files")
    approval = read_json_object(approval_path, "RLAIF training approval")
    if approval.get("schema_version") != "rlaif-training-approval-v0.1":
        raise ValueError("Unsupported AI preference training approval schema")
    for field, expected in state["hashes"].items():
        if approval.get(field) != expected:
            raise ValueError(f"AI preference training approval does not bind {field}")
    if approval.get("training_review_packet_sha256") != sha256_file(packet_path):
        raise ValueError("AI preference training approval does not bind the review packet")
    if approval.get("decision") != "approved_for_ai_preference_training":
        raise ValueError("AI preference training requires an explicit global approval")
    for field in ("reviewer_alias", "reviewed_at", "approval_note"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"Global AI-feedback approval requires {field}")
    decisions = approval.get("records")
    expected_ids = {row["pair_id"] for row in eligible}
    if not isinstance(decisions, list):
        raise ValueError("AI training approval records must be a list")
    decision_by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(decisions, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Approval record {index} must be an object")
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or pair_id not in expected_ids or pair_id in decision_by_id:
            raise ValueError(f"Approval record {index} has an unknown or duplicate pair_id")
        if row.get("approval_status") not in {"approved", "rejected"}:
            raise ValueError(f"Approval record {pair_id} must be approved or rejected")
        for field in ("reviewer_alias", "reviewed_at", "approval_note"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Approval record {pair_id} requires {field}")
        decision_by_id[pair_id] = row
    if set(decision_by_id) != expected_ids:
        raise ValueError("Approval must explicitly decide every pair in the review packet")

    source_by_pair = {row["pair_id"]: row for row in state["candidate_rows"]}
    rows_by_pair = {row["pair_id"]: row for row in eligible}
    exported: list[dict[str, Any]] = []
    approval_hash = sha256_file(approval_path)
    for pair_id in sorted(expected_ids):
        decision = decision_by_id[pair_id]
        if decision["approval_status"] != "approved":
            continue
        reviewed = rows_by_pair[pair_id]
        candidate = source_by_pair[pair_id]
        candidate_by_id = {row["candidate_id"]: row for row in candidate["candidates"]}
        chosen_candidate = candidate_by_id[reviewed["chosen_candidate_id"]]
        rejected_candidate = candidate_by_id[reviewed["rejected_candidate_id"]]
        meta = {
            "pair_id": pair_id,
            "challenge_family_id": candidate["challenge_family_id"],
            "target_mode": candidate["target_mode"],
            "input_contract_version": candidate.get("input_contract_version"),
            "rubric_version": candidate.get("rubric_version"),
            "policy_version": candidate.get("policy_version"),
            "feedback_source": "ai_preference",
            "review_status": TRAINING_REVIEW_STATUS,
            "distinct_annotator_count": 1,
            "candidate_origin": candidate["candidate_origin"],
            "candidate_file_sha256": state["hashes"]["candidate_file_sha256"],
            "approval_sidecar_sha256": approval_hash,
            "approval_actor": decision["reviewer_alias"],
            "approval_timestamp": decision["reviewed_at"],
            "approval_note": decision["approval_note"],
            "chosen_candidate_lineage": candidate_lineage(chosen_candidate, candidate),
            "rejected_candidate_lineage": candidate_lineage(rejected_candidate, candidate),
            "candidate_generation": candidate.get("candidate_generation"),
            "prompt_origin": candidate.get("prompt_origin", "unknown"),
            "source_prompt_id": candidate.get("source_prompt_id", pair_id),
            "source_prompt_file_sha256": candidate.get("source_prompt_file_sha256"),
            "prompt_approval_actor": candidate.get("prompt_approval_actor"),
            "prompt_approval_timestamp": candidate.get("prompt_approval_timestamp"),
            "prompt_approval_note": candidate.get("prompt_approval_note", ""),
            "audit_tags": candidate.get("audit_tags", []),
            "reviewer_alias": decision["reviewer_alias"],
            "reviewed_at": decision["reviewed_at"],
            "calibration_approval_actor": approval["reviewer_alias"],
            "calibration_approval_timestamp": approval["reviewed_at"],
            "calibration_approval_note": approval["approval_note"],
            "ai_label_file_sha256": state["hashes"]["ai_label_file_sha256"],
            "ai_run_manifest_sha256": state["hashes"]["ai_run_manifest_sha256"],
            "calibration_report_sha256": state["hashes"]["calibration_report_sha256"],
            "judge_profile_sha256": state["hashes"]["judge_profile_sha256"],
            "ai_label_status": reviewed["ai_label_status"],
            "ai_order_bias_audit": reviewed["order_bias_audit"],
            "source_artifacts": candidate["source_artifacts"],
        }
        exported.append(
            {
                "prompt": candidate["prompt"],
                "chosen": [{"role": "assistant", "content": chosen_candidate["text"]}],
                "rejected": [{"role": "assistant", "content": rejected_candidate["text"]}],
                "source_meta": meta,
            }
        )
    if not exported:
        raise ValueError("The signed review approved no AI preference rows; no training file was written")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, exported)
    print(
        json.dumps(
            {
                "status": "canonical_ai_preferences_exported_after_calibration_and_manual_approval",
                "feedback_source": "ai_preference",
                "approved_rows": len(exported),
                "rejected_rows": len(expected_ids) - len(exported),
                "output_sha256": sha256_file(output_path),
                "output": str(output_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    review_parser = subparsers.add_parser("prepare-review")
    review_parser.add_argument("--candidate-pairs", type=Path, required=True)
    review_parser.add_argument("--ai-labels", type=Path, required=True)
    review_parser.add_argument("--ai-run-manifest", type=Path, required=True)
    review_parser.add_argument("--calibration-report", type=Path, required=True)
    review_parser.add_argument("--output-dir", type=Path, required=True)
    review_parser.set_defaults(handler=prepare_review)

    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--candidate-pairs", type=Path, required=True)
    export_parser.add_argument("--ai-labels", type=Path, required=True)
    export_parser.add_argument("--ai-run-manifest", type=Path, required=True)
    export_parser.add_argument("--calibration-report", type=Path, required=True)
    export_parser.add_argument("--review-packet", type=Path, required=True)
    export_parser.add_argument("--approval", type=Path, required=True)
    export_parser.add_argument("--output", type=Path, required=True)
    export_parser.set_defaults(handler=export_approved)
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
