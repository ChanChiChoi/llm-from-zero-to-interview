#!/usr/bin/env python3
"""Compare scalar RM, GRM, and an optional pairwise judge on matched candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EVALUATION_SPLITS = {"validation", "development", "frozen-holdout", "external"}
PROMPTED_JUDGE_STATUSES = {
    "stable_preference_pending_human_calibration",
    "stable_tie_pending_human_review",
    "stable_abstain_pending_human_review",
    "order_unstable_pending_human_review",
    "parse_failed_pending_human_review",
    "critical_failure_marked_pending_human_review",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {path}")
    return path


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name}: invalid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path.name}: no rows")
    return rows


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def require_hash(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def load_prompted_judge(
    labels_path: Path, manifest_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    manifest = read_json(manifest_path)
    if (
        manifest.get("schema_version") != "rlaif-ai-preference-run-v0.1"
        or manifest.get("status") != "generated_pending_human_calibration"
        or manifest.get("promotion_eligible") is not False
        or manifest.get("feedback_source") != "ai_preference"
    ):
        raise ValueError("Prompted judge must be an unpromoted rlaif-ai-preference-run-v0.1 artifact")
    candidate_file_hash = require_hash(
        manifest.get("candidate_file_sha256"), "prompted judge source candidate-file hash"
    )
    profile_hash = require_hash(manifest.get("judge_profile_sha256"), "prompted judge profile hash")
    model_id = manifest.get("judge_model_id")
    model_revision = manifest.get("judge_model_revision")
    if not isinstance(model_id, str) or not model_id or not isinstance(model_revision, str) or not model_revision:
        raise ValueError("Prompted judge manifest is missing its model ID or revision")

    output_file = manifest.get("output_file")
    if (
        not isinstance(output_file, dict)
        or output_file.get("path") != labels_path.name
        or output_file.get("sha256") != sha256_file(labels_path)
    ):
        raise ValueError("Prompted judge label file does not match its run manifest")
    rows = read_jsonl(labels_path)
    record_count = output_file.get("records")
    pair_count = manifest.get("candidate_pair_count")
    if (
        type(record_count) is not int
        or record_count != len(rows)
        or type(pair_count) is not int
        or pair_count != len(rows)
    ):
        raise ValueError("Prompted judge manifest pair counts do not match its label file")

    by_pair: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        pair_id = row.get("pair_id")
        family_id = row.get("challenge_family_id")
        candidate_ids = row.get("candidate_ids")
        hashes = row.get("candidate_text_sha256")
        lineage = row.get("lineage")
        eligibility = row.get("eligibility")
        if (
            row.get("schema_version") != "rlaif-ai-preference-label-v0.1"
            or row.get("feedback_source") != "ai_preference"
            or row.get("target_mode") != "assistant_behavioral_response"
            or row.get("review_status") != "pending_human_calibration"
            or not isinstance(pair_id, str)
            or not pair_id
            or pair_id in by_pair
            or not isinstance(family_id, str)
            or not family_id
            or not isinstance(candidate_ids, list)
            or len(candidate_ids) != 2
            or any(not isinstance(value, str) or not value for value in candidate_ids)
            or len(set(candidate_ids)) != 2
            or not isinstance(hashes, dict)
            or set(hashes) != set(candidate_ids)
            or not isinstance(lineage, dict)
            or not isinstance(eligibility, dict)
            or set(eligibility) != {"preference_train", "development_eval", "heldout_eval"}
            or any(value is not False for value in eligibility.values())
            or row.get("label_status") not in PROMPTED_JUDGE_STATUSES
        ):
            raise ValueError(f"Prompted judge row {index} has invalid identity, status, or eligibility")
        require_hash(row.get("prompt_sha256"), f"{pair_id} prompted judge prompt hash")
        if lineage.get("candidate_file_sha256") != candidate_file_hash:
            raise ValueError(f"{pair_id}: prompted judge row uses a different candidate file")
        if (
            lineage.get("judge_model_id") != model_id
            or lineage.get("judge_model_revision") != model_revision
        ):
            raise ValueError(f"{pair_id}: prompted judge model lineage differs from its run manifest")
        for candidate_id in candidate_ids:
            require_hash(hashes.get(candidate_id), f"{pair_id}:{candidate_id} prompted judge text hash")
        chosen_id = row.get("chosen_candidate_id")
        rejected_id = row.get("rejected_candidate_id")
        if row["label_status"] == "stable_preference_pending_human_calibration":
            if (
                not isinstance(chosen_id, str)
                or not isinstance(rejected_id, str)
                or {chosen_id, rejected_id} != set(candidate_ids)
                or chosen_id == rejected_id
            ):
                raise ValueError(f"{pair_id}: stable prompted judge label has invalid chosen/rejected IDs")
        elif chosen_id is not None or rejected_id is not None:
            raise ValueError(f"{pair_id}: non-decisive prompted judge status must not contain chosen/rejected IDs")
        order_audit = row.get("order_bias_audit")
        if not isinstance(order_audit, dict):
            raise ValueError(f"{pair_id}: prompted judge row is missing its order audit")
        for field in ("same_display_position_preferred", "same_candidate_preferred"):
            if order_audit.get(field) is not None and type(order_audit[field]) is not bool:
                raise ValueError(f"{pair_id}: prompted judge order audit has invalid {field}")
        by_pair[pair_id] = row
    return manifest, list(by_pair.values()), candidate_file_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalar-report", required=True, type=Path)
    parser.add_argument("--scalar-pairs", required=True, type=Path)
    parser.add_argument("--grm-report", required=True, type=Path)
    parser.add_argument("--grm-predictions", required=True, type=Path)
    parser.add_argument("--prompted-judge-labels", type=Path)
    parser.add_argument("--prompted-judge-run-manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs-output", required=True, type=Path)
    return parser.parse_args()


def summarize(correct: list[bool]) -> dict[str, Any]:
    return {
        "pairs": len(correct),
        "correct": sum(correct),
        "pairwise_accuracy": round(sum(correct) / len(correct), 6) if correct else None,
    }


def run(args: argparse.Namespace) -> int:
    scalar_report_path = outside_repository(args.scalar_report, "scalar RM report")
    scalar_pairs_path = outside_repository(args.scalar_pairs, "scalar RM pair scores")
    grm_report_path = outside_repository(args.grm_report, "GRM report")
    grm_predictions_path = outside_repository(args.grm_predictions, "GRM predictions")
    if (args.prompted_judge_labels is None) != (args.prompted_judge_run_manifest is None):
        raise ValueError("Supply both --prompted-judge-labels and --prompted-judge-run-manifest")
    prompted_judge_labels_path = (
        outside_repository(args.prompted_judge_labels, "prompted judge labels")
        if args.prompted_judge_labels is not None
        else None
    )
    prompted_judge_manifest_path = (
        outside_repository(args.prompted_judge_run_manifest, "prompted judge run manifest")
        if args.prompted_judge_run_manifest is not None
        else None
    )
    output_path = outside_repository(args.output, "comparison report")
    pairs_output_path = outside_repository(args.pairs_output, "comparison pair output")
    if output_path == pairs_output_path:
        raise ValueError("--output and --pairs-output must be different files")
    input_paths = [scalar_report_path, scalar_pairs_path, grm_report_path, grm_predictions_path]
    input_paths.extend(
        path
        for path in (prompted_judge_labels_path, prompted_judge_manifest_path)
        if path is not None
    )
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (output_path, pairs_output_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    scalar_report = read_json(scalar_report_path)
    grm_report = read_json(grm_report_path)
    if scalar_report.get("schema_version") != "reward-model-audit-v0.3":
        raise ValueError("Expected reward-model-audit-v0.3; rerun scalar RM audit with pair lineage enabled")
    if grm_report.get("schema_version") != "grm-score-audit-v0.2":
        raise ValueError("Expected grm-score-audit-v0.2; rerun GRM scoring with pair lineage enabled")
    if scalar_report.get("status") != "descriptive_audit" or grm_report.get("status") != "scored":
        raise ValueError("Both inputs must be completed descriptive scoring reports")
    evaluation_split = scalar_report.get("evaluation_split")
    if evaluation_split not in EVALUATION_SPLITS or grm_report.get("evaluation_split") != evaluation_split:
        raise ValueError("Scalar RM and GRM reports must use the same supported evaluation split")
    expected_independence_status = (
        "validation_data_hash_match" if evaluation_split == "validation" else "challenge_families_disjoint"
    )
    if (
        not isinstance(scalar_report.get("independence_check"), dict)
        or scalar_report["independence_check"].get("status") != expected_independence_status
        or not isinstance(grm_report.get("independence_check"), dict)
        or grm_report["independence_check"].get("status") != expected_independence_status
    ):
        raise ValueError("Both reports must pass the same evaluation-family independence check")
    if scalar_report.get("evaluation_feedback_source") != "human_preference":
        raise ValueError("This comparison uses human chosen/rejected preferences as its common outcome")
    if grm_report.get("pointwise_label_source") != "approved_pointwise_rubric":
        raise ValueError("GRM report does not identify the approved pointwise rubric label route")
    if grm_report.get("promotion_eligible") is not False:
        raise ValueError("GRM score report must remain descriptive and non-promotion-eligible")

    scalar_pairs = read_jsonl(scalar_pairs_path)
    grm_predictions = read_jsonl(grm_predictions_path)
    scalar_pairs_hash = sha256_file(scalar_pairs_path)
    grm_predictions_hash = sha256_file(grm_predictions_path)
    if scalar_report.get("pair_scores_sha256") != scalar_pairs_hash:
        raise ValueError("Scalar pair-score file hash does not match its audit report")
    if grm_report.get("prediction_rows_sha256") != grm_predictions_hash:
        raise ValueError("GRM prediction file hash does not match its scoring report")
    if scalar_report.get("scored_pairs") != len(scalar_pairs):
        raise ValueError("Scalar report scored_pairs does not match the pair-score row count")
    if grm_report.get("rows") != len(grm_predictions):
        raise ValueError("GRM report rows does not match the prediction row count")
    if grm_report.get("prediction_rows") not in (None, len(grm_predictions)):
        raise ValueError("GRM report prediction_rows does not match the prediction row count")

    scalar_requested = scalar_report.get("requested_family_ids")
    grm_requested = grm_report.get("requested_family_ids")
    scalar_effective = scalar_report.get("families_after_filter")
    if not isinstance(scalar_requested, dict) or not isinstance(grm_requested, dict):
        raise ValueError("Scalar/GRM reports are missing requested train/validation family IDs")
    if not isinstance(scalar_effective, dict):
        raise ValueError("Scalar report is missing effective family IDs after length filtering")
    scalar_requested_train = scalar_requested.get("train")
    scalar_requested_validation = scalar_requested.get("validation")
    grm_requested_train = grm_requested.get("train")
    grm_requested_validation = grm_requested.get("validation")
    scalar_train_families = scalar_effective.get("train")
    scalar_validation_families = scalar_effective.get("validation")
    grm_train_families = grm_report.get("train_families")
    grm_validation_families = grm_report.get("validation_families")
    family_lists = (
        scalar_requested_train,
        scalar_requested_validation,
        grm_requested_train,
        grm_requested_validation,
        scalar_train_families,
        scalar_validation_families,
        grm_train_families,
        grm_validation_families,
    )
    if any(
        not isinstance(values, list)
        or any(not isinstance(value, str) or not value for value in values)
        or len(values) != len(set(values))
        for values in family_lists
    ):
        raise ValueError("Scalar/GRM reports have invalid training family inventories")
    if (
        set(scalar_requested_train) != set(grm_requested_train)
        or set(scalar_requested_validation) != set(grm_requested_validation)
    ):
        raise ValueError("Scalar RM and GRM were assigned different requested family splits")
    if (
        set(scalar_train_families) != set(grm_train_families)
        or set(scalar_validation_families) != set(grm_validation_families)
    ):
        raise ValueError("Scalar RM and GRM retained different effective training family sets")

    scalar_by_pair: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(scalar_pairs, start=1):
        pair_id = row.get("pair_id")
        family_id = row.get("challenge_family_id")
        chosen_id = row.get("chosen_candidate_id")
        rejected_id = row.get("rejected_candidate_id")
        if (
            not isinstance(pair_id, str)
            or not pair_id
            or pair_id in scalar_by_pair
            or not isinstance(family_id, str)
            or not family_id
            or not isinstance(chosen_id, str)
            or not chosen_id
            or not isinstance(rejected_id, str)
            or not rejected_id
            or chosen_id == rejected_id
        ):
            raise ValueError(f"Scalar pair row {index} has invalid pair/family/candidate identity")
        chosen_hash = require_hash(row.get("chosen_candidate_text_sha256"), f"{pair_id} chosen text hash")
        rejected_hash = require_hash(row.get("rejected_candidate_text_sha256"), f"{pair_id} rejected text hash")
        source_candidate_file_hash = require_hash(
            row.get("source_candidate_file_sha256"), f"{pair_id} source candidate-file hash"
        )
        if chosen_hash == rejected_hash:
            raise ValueError(f"{pair_id}: chosen and rejected candidates have the same text hash")
        chosen_reward = finite_number(row.get("chosen_reward"), f"{pair_id} chosen scalar reward")
        rejected_reward = finite_number(row.get("rejected_reward"), f"{pair_id} rejected scalar reward")
        scalar_correct = row.get("preference_correct")
        if type(scalar_correct) is not bool or scalar_correct != (chosen_reward > rejected_reward):
            raise ValueError(f"{pair_id}: scalar preference flag does not match reward ordering")
        row["chosen_candidate_text_sha256"] = chosen_hash
        row["rejected_candidate_text_sha256"] = rejected_hash
        row["source_candidate_file_sha256"] = source_candidate_file_hash
        scalar_by_pair[pair_id] = row

    overlength_pair_ids = scalar_report.get("overlength_pair_ids", [])
    if not isinstance(overlength_pair_ids, list) or any(
        not isinstance(pair_id, str) or not pair_id for pair_id in overlength_pair_ids
    ) or len(overlength_pair_ids) != len(set(overlength_pair_ids)):
        raise ValueError("Scalar report has an invalid overlength_pair_ids inventory")
    if set(overlength_pair_ids) & set(scalar_by_pair):
        raise ValueError("Scalar pair rows overlap the report's overlength exclusions")

    grm_by_pair_candidate: dict[tuple[str, str], dict[str, Any]] = {}
    grm_by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(grm_predictions, start=1):
        pair_id = row.get("source_pair_id")
        candidate_id = row.get("source_candidate_id")
        family_id = row.get("challenge_family_id")
        if (
            row.get("schema_version") != "grm-score-prediction-v0.2"
            or not isinstance(pair_id, str)
            or not pair_id
            or not isinstance(candidate_id, str)
            or not candidate_id
            or not isinstance(family_id, str)
            or not family_id
            or type(row.get("valid_output")) is not bool
        ):
            raise ValueError(f"GRM prediction row {index} has invalid schema or lineage")
        require_hash(row.get("source_candidate_file_sha256"), f"{pair_id}:{candidate_id} candidate-file hash")
        row["candidate_response_sha256"] = require_hash(
            row.get("candidate_response_sha256"), f"{pair_id}:{candidate_id} candidate text hash"
        )
        key = (pair_id, candidate_id)
        if key in grm_by_pair_candidate:
            raise ValueError(f"GRM predictions repeat source candidate {pair_id}:{candidate_id}")
        if row["valid_output"]:
            row["predicted_reward_0_1"] = finite_number(
                row.get("predicted_reward_0_1"), f"{pair_id}:{candidate_id} predicted GRM reward"
            )
            if not 0 <= row["predicted_reward_0_1"] <= 1:
                raise ValueError(f"{pair_id}:{candidate_id}: GRM reward is outside [0, 1]")
            row["gold_reward_0_1"] = finite_number(
                row.get("gold_reward_0_1"), f"{pair_id}:{candidate_id} gold pointwise reward"
            )
        grm_by_pair_candidate[key] = row
        grm_by_pair[pair_id].append(row)

    scalar_source_pair_ids = set(scalar_by_pair) | set(overlength_pair_ids)
    if set(grm_by_pair) != scalar_source_pair_ids:
        missing = scalar_source_pair_ids - set(grm_by_pair)
        extra = set(grm_by_pair) - scalar_source_pair_ids
        raise ValueError(
            "Scalar and GRM evaluation pair inventories differ "
            f"(missing GRM pairs={len(missing)}, extra GRM pairs={len(extra)})"
        )
    if scalar_report.get("source_pairs") != len(scalar_source_pair_ids):
        raise ValueError("Scalar report source_pairs does not match scored plus overlength pair IDs")
    if evaluation_split == "validation":
        grm_validation_pair_families = {
            row["challenge_family_id"]
            for pair_rows in grm_by_pair.values()
            for row in pair_rows
        }
        if grm_validation_pair_families != set(grm_validation_families):
            raise ValueError("Matched validation families differ from the shared model validation family split")

    prompted_judge_manifest: dict[str, Any] | None = None
    prompted_judge_by_pair: dict[str, dict[str, Any]] = {}
    prompted_judge_candidate_hash: str | None = None
    if prompted_judge_labels_path is not None and prompted_judge_manifest_path is not None:
        prompted_judge_manifest, prompted_judge_rows, prompted_judge_candidate_hash = load_prompted_judge(
            prompted_judge_labels_path, prompted_judge_manifest_path
        )
        prompted_judge_by_pair = {row["pair_id"]: row for row in prompted_judge_rows}
        missing_judge_pairs = scalar_source_pair_ids - set(prompted_judge_by_pair)
        if missing_judge_pairs:
            raise ValueError(
                "Prompted judge labels do not cover every scalar evaluation pair "
                f"(missing={len(missing_judge_pairs)})"
            )
        source_candidate_hashes = {
            row["source_candidate_file_sha256"] for row in scalar_pairs
        } | {row["source_candidate_file_sha256"] for row in grm_predictions}
        if source_candidate_hashes != {prompted_judge_candidate_hash}:
            raise ValueError("Scalar, GRM, and prompted judge must use the same source candidate file hash")
        for pair_id in scalar_source_pair_ids:
            judge_row = prompted_judge_by_pair[pair_id]
            grm_candidates = grm_by_pair.get(pair_id, [])
            if len(grm_candidates) != 2:
                raise ValueError(f"{pair_id}: expected two GRM candidates for prompted judge alignment")
            grm_by_candidate_id = {row["source_candidate_id"]: row for row in grm_candidates}
            if (
                judge_row["challenge_family_id"] != grm_candidates[0]["challenge_family_id"]
                or set(judge_row["candidate_ids"]) != set(grm_by_candidate_id)
            ):
                raise ValueError(f"{pair_id}: prompted judge candidate IDs or family differ from GRM")
            for candidate_id in judge_row["candidate_ids"]:
                if (
                    judge_row["candidate_text_sha256"][candidate_id]
                    != grm_by_candidate_id[candidate_id]["candidate_response_sha256"]
                ):
                    raise ValueError(f"{pair_id}:{candidate_id}: prompted judge candidate text hash differs")

    compared_rows: list[dict[str, Any]] = []
    for pair_id, scalar in sorted(scalar_by_pair.items()):
        candidates = grm_by_pair[pair_id]
        if len(candidates) != 2:
            raise ValueError(f"{pair_id}: expected exactly two GRM candidate predictions")
        if any(row["challenge_family_id"] != scalar["challenge_family_id"] for row in candidates):
            raise ValueError(f"{pair_id}: scalar and GRM challenge family IDs differ")
        by_candidate_id = {row["source_candidate_id"]: row for row in candidates}
        chosen = by_candidate_id.get(scalar["chosen_candidate_id"])
        rejected = by_candidate_id.get(scalar["rejected_candidate_id"])
        if chosen is None or rejected is None:
            raise ValueError(f"{pair_id}: scalar chosen/rejected IDs do not match the GRM candidate IDs")
        if (
            chosen["candidate_response_sha256"] != scalar["chosen_candidate_text_sha256"]
            or rejected["candidate_response_sha256"] != scalar["rejected_candidate_text_sha256"]
        ):
            raise ValueError(f"{pair_id}: candidate text hashes differ between scalar and GRM outputs")
        source_hashes = {row["source_candidate_file_sha256"] for row in candidates}
        if len(source_hashes) != 1:
            raise ValueError(f"{pair_id}: GRM candidates came from different source candidate files")
        if source_hashes != {scalar["source_candidate_file_sha256"]}:
            raise ValueError(f"{pair_id}: scalar and GRM candidate-file hashes differ")

        grm_valid = chosen["valid_output"] and rejected["valid_output"]
        grm_margin = (
            chosen["predicted_reward_0_1"] - rejected["predicted_reward_0_1"]
            if grm_valid
            else None
        )
        judge_row = prompted_judge_by_pair.get(pair_id)
        judge_decisive = (
            judge_row is not None
            and judge_row["label_status"] == "stable_preference_pending_human_calibration"
        )
        judge_choice = judge_row["chosen_candidate_id"] if judge_decisive else None
        judge_order_audit = judge_row["order_bias_audit"] if judge_row is not None else {}
        compared_rows.append(
            {
                "pair_id": pair_id,
                "challenge_family_id": scalar["challenge_family_id"],
                "chosen_candidate_id": scalar["chosen_candidate_id"],
                "rejected_candidate_id": scalar["rejected_candidate_id"],
                "chosen_candidate_text_sha256": scalar["chosen_candidate_text_sha256"],
                "rejected_candidate_text_sha256": scalar["rejected_candidate_text_sha256"],
                "scalar_chosen_reward": scalar["chosen_reward"],
                "scalar_rejected_reward": scalar["rejected_reward"],
                "scalar_margin": scalar["chosen_reward"] - scalar["rejected_reward"],
                "scalar_preference_correct": scalar["preference_correct"],
                "grm_chosen_valid": chosen["valid_output"],
                "grm_rejected_valid": rejected["valid_output"],
                "grm_pair_valid": grm_valid,
                "grm_chosen_reward": chosen.get("predicted_reward_0_1"),
                "grm_rejected_reward": rejected.get("predicted_reward_0_1"),
                "grm_chosen_gold_reward": chosen.get("gold_reward_0_1"),
                "grm_rejected_gold_reward": rejected.get("gold_reward_0_1"),
                "grm_margin": grm_margin,
                "grm_preference_correct": grm_margin > 0 if grm_margin is not None else None,
                "grm_tie": grm_margin == 0 if grm_margin is not None else None,
                "ranking_agreement": (
                    scalar["preference_correct"] == (grm_margin > 0)
                    if grm_margin is not None
                    else None
                ),
                "prompted_judge_label_status": judge_row.get("label_status") if judge_row else None,
                "prompted_judge_chosen_candidate_id": judge_choice,
                "prompted_judge_decisive": judge_decisive,
                "prompted_judge_human_preference_concordant": (
                    judge_choice == scalar["chosen_candidate_id"] if judge_decisive else None
                ),
                "prompted_judge_same_candidate_preferred": (
                    judge_order_audit.get("same_candidate_preferred") if judge_row else None
                ),
                "prompted_judge_same_display_position_preferred": (
                    judge_order_audit.get("same_display_position_preferred") if judge_row else None
                ),
            }
        )

    if not compared_rows:
        raise ValueError("No scalar-scored pairs are available for matched comparison")
    grm_valid_rows = [row for row in compared_rows if row["grm_pair_valid"]]
    scalar_correct_all = [row["scalar_preference_correct"] for row in compared_rows]
    scalar_correct_matched = [row["scalar_preference_correct"] for row in grm_valid_rows]
    grm_correct = [row["grm_preference_correct"] for row in grm_valid_rows]
    agreement = [row["ranking_agreement"] for row in grm_valid_rows]
    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in compared_rows:
        family_rows[row["challenge_family_id"]].append(row)
    family_summaries: dict[str, Any] = {}
    for family_id, rows in sorted(family_rows.items()):
        valid = [row for row in rows if row["grm_pair_valid"]]
        family_summaries[family_id] = {
            "pairs": len(rows),
            "grm_valid_pairs": len(valid),
            "scalar_pairwise_accuracy": summarize([row["scalar_preference_correct"] for row in rows])["pairwise_accuracy"],
            "scalar_pairwise_accuracy_on_grm_valid_subset": summarize([row["scalar_preference_correct"] for row in valid])["pairwise_accuracy"],
            "grm_pairwise_accuracy": summarize([row["grm_preference_correct"] for row in valid])["pairwise_accuracy"],
            "ranking_agreement": summarize([row["ranking_agreement"] for row in valid])["pairwise_accuracy"],
        }
        if prompted_judge_manifest is not None:
            judge_valid = [row for row in rows if row["prompted_judge_decisive"]]
            judge_candidate_observations = [
                row["prompted_judge_same_candidate_preferred"]
                for row in rows
                if row["prompted_judge_same_candidate_preferred"] is not None
            ]
            judge_position_observations = [
                row["prompted_judge_same_display_position_preferred"]
                for row in rows
                if row["prompted_judge_same_display_position_preferred"] is not None
            ]
            family_summaries[family_id].update(
                {
                    "prompted_judge_decisive_pairs": len(judge_valid),
                    "prompted_judge_preference_coverage": round(len(judge_valid) / len(rows), 6),
                    "prompted_judge_human_preference_concordance": summarize(
                        [row["prompted_judge_human_preference_concordant"] for row in judge_valid]
                    )["pairwise_accuracy"],
                    "prompted_judge_same_candidate_consistency": summarize(
                        judge_candidate_observations
                    )["pairwise_accuracy"],
                    "prompted_judge_same_display_position_rate": summarize(
                        judge_position_observations
                    )["pairwise_accuracy"],
                }
            )

    prompted_judge_summary: dict[str, Any] | None = None
    if prompted_judge_manifest is not None:
        decisive_judge_rows = [row for row in compared_rows if row["prompted_judge_decisive"]]
        position_observations = [
            row["prompted_judge_same_display_position_preferred"]
            for row in compared_rows
            if row["prompted_judge_same_display_position_preferred"] is not None
        ]
        candidate_consistency_observations = [
            row["prompted_judge_same_candidate_preferred"]
            for row in compared_rows
            if row["prompted_judge_same_candidate_preferred"] is not None
        ]
        status_counts = Counter(row["prompted_judge_label_status"] for row in compared_rows)
        assert prompted_judge_labels_path is not None
        assert prompted_judge_manifest_path is not None
        prompted_judge_summary = {
            "status": "pending_human_calibration_predictions_compared",
            "judge_model_id": prompted_judge_manifest["judge_model_id"],
            "judge_model_revision": prompted_judge_manifest["judge_model_revision"],
            "judge_profile_sha256": prompted_judge_manifest["judge_profile_sha256"],
            "source_candidate_file_sha256": prompted_judge_candidate_hash,
            "run_manifest_sha256": sha256_file(prompted_judge_manifest_path),
            "label_file_sha256": sha256_file(prompted_judge_labels_path),
            "source_label_rows": len(prompted_judge_by_pair),
            "evaluation_pair_count": len(scalar_source_pair_ids),
            "source_labels_outside_evaluation_pair_inventory": len(
                set(prompted_judge_by_pair) - scalar_source_pair_ids
            ),
            "labels_cover_evaluation_pair_inventory": True,
            "scored_pairs": len(compared_rows),
            "decisive_pairs": len(decisive_judge_rows),
            "preference_coverage": round(len(decisive_judge_rows) / len(compared_rows), 6),
            "human_preference_concordance_on_decisive_pairs": summarize(
                [row["prompted_judge_human_preference_concordant"] for row in decisive_judge_rows]
            )["pairwise_accuracy"],
            "label_status_counts": dict(sorted(status_counts.items())),
            "pairs_with_two_decisive_order_runs": len(candidate_consistency_observations),
            "same_candidate_consistency_rate": summarize(candidate_consistency_observations)["pairwise_accuracy"],
            "pairs_with_two_decisive_order_runs_for_position_rate": len(position_observations),
            "same_display_position_preference_rate": summarize(position_observations)["pairwise_accuracy"],
            "promotion_eligible": False,
            "training_eligibility": "false_for_all_labels",
            "interpretation_boundary": (
                "This is a prompted pairwise evaluator compared with independent human chosen/rejected outcomes. "
                "Only stable decisive predictions count toward preference coverage and concordance; tie, abstain, "
                "order instability, parse failure, and critical-failure statuses remain visible as non-decisive. "
                "The source labels are pending human calibration and are not training data or a scalar reward. "
                "Order consistency and display-position diagnostics do not establish human-preference validity."
            ),
        }

    pairs_payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in compared_rows
    ).encode("utf-8")
    report = {
        "schema_version": "reward-model-matched-comparison-v0.2",
        "status": "matched_descriptive_comparison",
        "evaluation_split": evaluation_split,
        "evaluation_pair_alignment": "exact_pair_id_candidate_id_family_and_candidate_text_sha256",
        "scalar_report_sha256": sha256_file(scalar_report_path),
        "scalar_pair_scores_sha256": scalar_pairs_hash,
        "scalar_evaluation_data_sha256": scalar_report.get("data_sha256"),
        "grm_report_sha256": sha256_file(grm_report_path),
        "grm_prediction_rows_sha256": grm_predictions_hash,
        "grm_evaluation_data_sha256": grm_report.get("evaluation_data_sha256"),
        "comparison_script_sha256": sha256_file(Path(__file__).resolve()),
        "scalar_rubric_versions": scalar_report.get("rubric_versions", []),
        "grm_rubric_versions": grm_report.get("rubric_versions", []),
        "prompted_judge_run_manifest_sha256": (
            sha256_file(prompted_judge_manifest_path) if prompted_judge_manifest_path is not None else None
        ),
        "prompted_judge_label_file_sha256": (
            sha256_file(prompted_judge_labels_path) if prompted_judge_labels_path is not None else None
        ),
        "training_families_match": True,
        "requested_train_families": sorted(scalar_requested_train),
        "requested_validation_families": sorted(scalar_requested_validation),
        "shared_train_families": sorted(scalar_train_families),
        "shared_validation_families": sorted(scalar_validation_families),
        "preference_reference_source": "human_preference_export",
        "pointwise_label_source": "approved_pointwise_rubric",
        "source_pairs": len(scalar_source_pair_ids),
        "scalar_scored_pairs": len(scalar_by_pair),
        "scalar_overlength_pairs_excluded": len(overlength_pair_ids),
        "matched_pairs": len(compared_rows),
        "grm_valid_matched_pairs": len(grm_valid_rows),
        "grm_pair_coverage_on_scalar_scored_pairs": round(len(grm_valid_rows) / len(compared_rows), 6),
        "scalar_pairwise_accuracy": summarize(scalar_correct_all)["pairwise_accuracy"],
        "scalar_pairwise_accuracy_on_grm_valid_subset": summarize(scalar_correct_matched)["pairwise_accuracy"],
        "grm_pairwise_accuracy_on_valid_outputs": summarize(grm_correct)["pairwise_accuracy"],
        "ranking_agreement_on_valid_outputs": summarize(agreement)["pairwise_accuracy"],
        "grm_pairwise_ties": sum(row["grm_tie"] is True for row in grm_valid_rows),
        "families": len(family_summaries),
        "family_summaries": family_summaries,
        "prompted_judge": prompted_judge_summary,
        "promotion_eligible": False,
        "interpretation_boundary": (
            "Scalar RM learns pairwise preference while GRM learns approved pointwise rubric labels. "
            "The comparison holds candidate texts and challenge families constant, then evaluates both rankings "
            "against the same chosen/rejected preference outcome; it does not make their training rubrics identical. "
            "An optional prompted pairwise judge is compared as a pending, non-training prediction artifact with "
            "its own coverage and human-preference concordance; its order diagnostic is not proof of validity. "
            "Invalid GRM outputs reduce coverage and are excluded from GRM accuracy, while scalar accuracy is also "
            "reported on that same valid subset. Small synthetic family counts are descriptive only; this report "
            "does not choose a winner or authorize PPO admission."
        ),
        "pair_rows_sha256": sha256_bytes(pairs_payload),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_output_path.parent.mkdir(parents=True, exist_ok=True)
    pairs_output_path.write_bytes(pairs_payload)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "evaluation_split": evaluation_split,
                "matched_pairs": report["matched_pairs"],
                "grm_valid_matched_pairs": report["grm_valid_matched_pairs"],
                "scalar_pairwise_accuracy": report["scalar_pairwise_accuracy"],
                "grm_pairwise_accuracy_on_valid_outputs": report["grm_pairwise_accuracy_on_valid_outputs"],
                "report": str(output_path),
                "pairs": str(pairs_output_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
