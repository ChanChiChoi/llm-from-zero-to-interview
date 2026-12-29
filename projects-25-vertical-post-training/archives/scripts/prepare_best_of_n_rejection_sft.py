#!/usr/bin/env python3
"""Prepare a blind human review and lineage-bound rejection-SFT data export."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from generate_best_of_n_candidates import (
    TARGET_MODE,
    load_approved_split,
    outside_repository,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from score_best_of_n_candidates import load_candidate_groups


SCRIPT_VERSION = "best-of-n-rejection-sft-review-v0.2"
SELECTION_SCHEMAS = {"best-of-n-selection-report-v0.1", "best-of-n-selection-report-v0.2"}
SCORE_SCHEMA = "best-of-n-candidate-scores-v0.1"
APPROVAL_SCHEMA = "best-of-n-judge-use-approval-v0.1"
REVIEW_FORMATS = {"best-of-n-rejection-sft-review-v0.1", "best-of-n-rejection-sft-review-v0.2"}
REVIEW_FORMAT = "best-of-n-rejection-sft-review-v0.2"
SFT_FORMAT = "behavioral-response-sft-v0.1"
NEW_SOURCE_TYPE = "synthetic_best_of_n_rejection_reviewed"
SPLITS = ("train", "dev", "holdout")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def selection_tie_key(seed: int, group_id: str, candidate_id: str) -> str:
    payload = f"{seed}\0{group_id}\0{candidate_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def ensure_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_source_dataset(data_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, Path]]:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = read_json(manifest_path, "response-SFT manifest")
    if (
        manifest.get("format") != SFT_FORMAT
        or manifest.get("target_mode") != TARGET_MODE
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
        or manifest.get("included_splits") != list(SPLITS)
    ):
        raise ValueError("Expected an eligible synthetic response-SFT dataset with train/dev/holdout")
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    paths: dict[str, Path] = {}
    for split in SPLITS:
        checked_manifest, data_path, rows = load_approved_split(data_dir, split)
        if checked_manifest != manifest:
            raise ValueError("Response-SFT manifest changed while reading its splits")
        rows_by_split[split] = rows
        paths[split] = data_path
    return manifest, rows_by_split, paths


def verify_selection_artifacts(
    data_dir: Path,
    manifest: dict[str, Any],
    train_rows: list[dict[str, Any]],
    train_path: Path,
    candidate_dir: Path,
    score_dir: Path,
    selection_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    candidate_path = candidate_dir / "candidate-groups.jsonl"
    generation_path = candidate_dir / "generation-manifest.json"
    approval_path = candidate_dir / "selection-approval.json"
    score_path = score_dir / "candidate-scores.jsonl"
    score_manifest_path = score_dir / "score-manifest.json"
    selected_path = selection_dir / "selected-answers.jsonl"
    selection_report_path = selection_dir / "selection-report.json"
    prediction_path = selection_dir / "selected-response-predictions.jsonl"
    required = (
        candidate_path,
        generation_path,
        approval_path,
        score_path,
        score_manifest_path,
        selected_path,
        selection_report_path,
        prediction_path,
    )
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Candidate pool, approval, score and selection artifacts are all required")

    groups, generation = load_candidate_groups(candidate_path, generation_path)
    approval = read_json(approval_path, "Best-of-N scoring approval")
    scores = read_jsonl(score_path, "Best-of-N candidate scores")
    score_manifest = read_json(score_manifest_path, "Best-of-N score manifest")
    selected_rows = read_jsonl(selected_path, "Best-of-N selected answers")
    selection_report = read_json(selection_report_path, "Best-of-N selection report")
    predictions = read_jsonl(prediction_path, "Best-of-N human-evaluation predictions")

    data_manifest_hash = sha256_file(data_dir / "manifest.json")
    train_report = manifest["split_reports"]["train"]
    if (
        generation.get("source_split") != "train"
        or generation.get("family_plan_sha256") is not None
        or generation.get("family_role") is not None
        or generation.get("source_dataset_manifest_sha256") != data_manifest_hash
        or generation.get("source_data_file_sha256") != sha256_file(train_path)
    ):
        raise ValueError("Candidate generation must use the exact train split of the supplied response-SFT dataset")
    if (
        approval.get("schema_version") != APPROVAL_SCHEMA
        or approval.get("purpose") != "offline_best_of_n_candidate_scoring"
        or approval.get("decision") != "approved_for_bounded_best_of_n_scoring"
        or approval.get("candidate_groups_sha256") != sha256_file(candidate_path)
        or approval.get("generation_manifest_sha256") != sha256_file(generation_path)
        or approval.get("source_split") != "train"
        or approval.get("training_eligible") is not False
        or approval.get("deployment_eligible") is not False
    ):
        raise ValueError("Candidate-scoring approval is missing, stale, or not limited to offline scoring")
    for field in ("reviewer_alias", "reviewed_at", "approval_note"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"Candidate-scoring approval is missing {field}")
    raw_group_families = {row.get("source_challenge_family_id") for row in groups}
    if not all(isinstance(value, str) and value for value in raw_group_families):
        raise ValueError("Candidate groups must contain non-empty challenge-family IDs")
    group_families = sorted(raw_group_families)
    if (
        not all(isinstance(value, str) and value for value in group_families)
        or approval.get("candidate_family_ids") != group_families
        or approval.get("candidate_count_per_group") != generation.get("requested_candidates_per_group")
        or type(approval.get("max_candidate_budget")) is not int
        or not 1 <= approval["max_candidate_budget"] <= generation.get("requested_candidates_per_group", 0)
        or type(approval.get("minimum_score_floor")) is not int
        or approval["minimum_score_floor"] not in (0, 1, 2)
    ):
        raise ValueError("Candidate approval family inventory or candidate budget differs from the pool")
    if not set(group_families) <= set(train_report.get("challenge_families", [])):
        raise ValueError("Candidate pool contains a family outside the approved train split")
    non_train_families = set().union(
        *(set(manifest["split_reports"][split].get("challenge_families", [])) for split in ("dev", "holdout"))
    )
    if set(group_families) & non_train_families:
        raise ValueError("Candidate families overlap dev or holdout")

    expected_score_hashes = {
        "candidate_groups_sha256": sha256_file(candidate_path),
        "generation_manifest_sha256": sha256_file(generation_path),
        "candidate_score_file_sha256": sha256_file(score_path),
        "selection_approval_sha256": sha256_file(approval_path),
    }
    if (
        score_manifest.get("schema_version") != SCORE_SCHEMA
        or score_manifest.get("status") != "candidate_pool_scored_pending_selection"
        or score_manifest.get("promotion_eligible") is not False
        or score_manifest.get("source_split") != "train"
    ):
        raise ValueError("Candidate scoring is incomplete or has an unsupported manifest")
    for field, expected in expected_score_hashes.items():
        if score_manifest.get(field) != expected:
            raise ValueError(f"Score manifest does not bind the supplied {field}")
    if score_manifest.get("judge_profile_sha256") != approval.get("judge_profile_sha256"):
        raise ValueError("Score manifest and candidate approval refer to different judges")
    if score_manifest.get("judge_calibration_report_sha256") != approval.get("calibration_report_sha256"):
        raise ValueError("Score manifest and candidate approval refer to different calibration reports")
    if (
        score_manifest.get("calibration_family_plan_sha256") != approval.get("family_plan_sha256")
        or score_manifest.get("candidate_family_plan_sha256") != generation.get("family_plan_sha256")
        or score_manifest.get("candidate_family_role") != generation.get("family_role")
        or approval.get("candidate_family_plan_sha256") != generation.get("family_plan_sha256")
        or approval.get("candidate_family_role") != generation.get("family_role")
    ):
        raise ValueError("Score manifest, approval and candidate generation use different family-plan roles")
    if score_manifest.get("max_candidate_budget") != approval.get("max_candidate_budget"):
        raise ValueError("Score manifest and approval refer to different candidate budgets")
    if score_manifest.get("candidate_group_count") != len(groups):
        raise ValueError("Score manifest group count differs from the candidate pool")

    expected_selection_hashes = {
        "candidate_groups_sha256": sha256_file(candidate_path),
        "candidate_score_file_sha256": sha256_file(score_path),
        "score_manifest_sha256": sha256_file(score_manifest_path),
        "selection_approval_sha256": sha256_file(approval_path),
        "selected_answers_sha256": sha256_file(selected_path),
        "human_evaluation_predictions_sha256": sha256_file(prediction_path),
    }
    selection_policy = selection_report.get("selection_policy", "top1")
    if (
        selection_report.get("schema_version") not in SELECTION_SCHEMAS
        or selection_policy not in {"top1", "all_passing"}
        or (
            selection_report.get("schema_version") == "best-of-n-selection-report-v0.1"
            and selection_policy != "top1"
        )
        or selection_report.get("status") != "selection_completed_pending_independent_evaluation"
        or selection_report.get("promotion_eligible") is not False
        or selection_report.get("family_plan_sha256") != approval.get("family_plan_sha256")
        or selection_report.get("candidate_family_plan_sha256") != generation.get("family_plan_sha256")
        or selection_report.get("candidate_family_role") != generation.get("family_role")
        or selection_report.get("group_count") != len(groups)
        or selection_report.get("minimum_overall_score") not in (0, 1, 2)
        or type(selection_report.get("candidate_budget")) is not int
        or not 1 <= selection_report["candidate_budget"] <= approval.get("max_candidate_budget", 0)
    ):
        raise ValueError("Selection report is incomplete or differs from its approved scoring budget")
    for field, expected in expected_selection_hashes.items():
        if selection_report.get(field) != expected:
            raise ValueError(f"Selection report does not bind the supplied {field}")
    if selection_report["minimum_overall_score"] < approval.get("minimum_score_floor", 0):
        raise ValueError("Selection used a score floor below the manually approved threshold")

    source_by_id = {row["sample_id"]: row for row in train_rows}
    group_by_id = {row["group_id"]: row for row in groups}
    if len(group_by_id) != len(groups):
        raise ValueError("Candidate pool contains duplicate group IDs")
    score_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for score in scores:
        key = (score.get("group_id"), score.get("candidate_id"))
        if key in score_by_key:
            raise ValueError(f"Duplicate candidate score: {key}")
        score_by_key[key] = score
    selections_by_group: dict[str, list[dict[str, Any]]] = {}
    abstained_groups: set[str] = set()
    selected_candidate_keys: set[tuple[str, str]] = set()
    for selected in selected_rows:
        group_id = selected.get("group_id")
        if not isinstance(group_id, str) or group_id not in group_by_id:
            raise ValueError(f"Unknown selected group: {group_id!r}")
        if selected.get("schema_version") not in {"best-of-n-selection-v0.1", "best-of-n-selection-v0.2"}:
            raise ValueError(f"{group_id}: unsupported selection row schema")
        row_policy = selected.get("selection_policy", "top1")
        if row_policy != selection_policy:
            raise ValueError(f"{group_id}: selection row policy differs from its report")
        group = group_by_id[group_id]
        if group.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{group_id}: candidate target mode differs from the response-SFT task")
        source_id = group.get("source_sample_id")
        source = source_by_id.get(source_id)
        if source is None:
            raise ValueError(f"{group_id}: source sample is not in the approved train split")
        if (
            group.get("source_challenge_family_id") != source.get("challenge_family_id")
            or group.get("source_item_sha256") != source.get("source_item_sha256")
            or group.get("prompt_messages") != source.get("messages", [])[:-1]
        ):
            raise ValueError(f"{group_id}: candidate prompt or source lineage differs from its train row")
        if (
            selected.get("source_split") != "train"
            or selected.get("source_sample_id") != source_id
            or selected.get("source_challenge_family_id") != source["challenge_family_id"]
            or selected.get("prompt_messages") != group["prompt_messages"]
            or selected.get("training_eligible") is not False
            or selected.get("review_status") != "not_reviewed"
        ):
            raise ValueError(f"{group_id}: selection row has inconsistent source data or eligibility flags")
        candidate = selected.get("selected_candidate")
        if selected.get("selection_status") == "abstain_no_acceptable_candidate":
            if candidate is not None or group_id in abstained_groups or group_id in selections_by_group:
                raise ValueError(f"{group_id}: abstention unexpectedly contains a selected candidate")
            abstained_groups.add(group_id)
            continue
        if selected.get("selection_status") != "selected_pending_independent_review" or not isinstance(candidate, dict):
            raise ValueError(f"{group_id}: unsupported selection status")
        if group_id in abstained_groups:
            raise ValueError(f"{group_id}: an abstained group also contains a selected candidate")
        if (
            selected.get("candidate_group_sha256") != expected_selection_hashes["candidate_groups_sha256"]
            or selected.get("candidate_score_manifest_sha256") != expected_selection_hashes["score_manifest_sha256"]
            or selected.get("judge_profile_sha256") != approval.get("judge_profile_sha256")
            or selected.get("selection_approval_sha256") != expected_selection_hashes["selection_approval_sha256"]
            or selected.get("family_plan_sha256") != approval.get("family_plan_sha256")
            or selected.get("candidate_family_plan_sha256") != generation.get("family_plan_sha256")
            or selected.get("candidate_family_role") != generation.get("family_role")
        ):
            raise ValueError(f"{group_id}: selected row is not bound to the supplied scoring approvals")
        candidate_map = {row["candidate_id"]: row for row in group["candidates"]}
        candidate_id = candidate.get("candidate_id")
        selected_candidate = candidate_map.get(candidate_id)
        if selected_candidate is None or (
            candidate.get("text_sha256") != selected_candidate.get("text_sha256")
            or candidate.get("text") != selected_candidate.get("text")
            or candidate.get("candidate_index") != selected_candidate.get("candidate_index")
            or candidate.get("candidate_index", approval["max_candidate_budget"])
            >= selection_report["candidate_budget"]
        ):
            raise ValueError(f"{group_id}: selected candidate does not match the approved candidate pool")
        score = score_by_key.get((group_id, candidate_id))
        if (
            not isinstance(score, dict)
            or score.get("critical_failure") is not False
            or score.get("overall_score") != candidate.get("overall_score")
            or score.get("overall_score", -1) < selection_report["minimum_overall_score"]
            or score.get("prompt_sha256") != group.get("prompt_sha256")
            or score.get("completion_sha256") != candidate.get("text_sha256")
        ):
            raise ValueError(f"{group_id}: selected candidate does not match its approved passing score")
        candidate_key = (group_id, candidate_id)
        if candidate_key in selected_candidate_keys:
            raise ValueError(f"{group_id}: candidate was selected more than once")
        selected_candidate_keys.add(candidate_key)
        selections_by_group.setdefault(group_id, []).append(selected)

    if set(selections_by_group) | abstained_groups != set(group_by_id):
        raise ValueError("Selection output does not cover every candidate group")
    if set(selections_by_group) & abstained_groups:
        raise ValueError("A candidate group is both selected and abstained")

    tie_seed = selection_report.get("tie_seed", 25018)
    if type(tie_seed) is not int:
        raise ValueError("Selection report has an invalid tie seed")
    abstention_text = "未找到达到筛选门槛的候选，建议由人工客服复核并提供下一步处理意见。"
    expected_prediction_by_source: dict[str, str] = {}
    for group in groups:
        group_id = group["group_id"]
        candidates = sorted(group["candidates"], key=lambda row: row["candidate_index"])
        budget_candidates = candidates[: selection_report["candidate_budget"]]
        passing: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for candidate in budget_candidates:
            score = score_by_key.get((group_id, candidate["candidate_id"]))
            if not isinstance(score, dict):
                raise ValueError(f"{group_id}: candidate score is missing")
            if (
                score.get("critical_failure") is False
                and type(score.get("overall_score")) is int
                and score["overall_score"] >= selection_report["minimum_overall_score"]
            ):
                passing.append((candidate, score))

        exact_unique: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for candidate, score in passing:
            exact_unique.setdefault(candidate["text_sha256"], (candidate, score))
        unique_passing = list(exact_unique.values())

        ranking_pool = (
            passing
            if selection_report.get("schema_version") == "best-of-n-selection-report-v0.1"
            else unique_passing
        )
        passing_best = None
        if ranking_pool:
            maximum = max(score["overall_score"] for _, score in ranking_pool)
            tied = [(candidate, score) for candidate, score in ranking_pool if score["overall_score"] == maximum]
            passing_best = min(
                tied,
                key=lambda item: selection_tie_key(tie_seed, group_id, item[0]["candidate_id"]),
            )

        actual_rows = selections_by_group.get(group_id, [])
        actual_ids = {row["selected_candidate"]["candidate_id"] for row in actual_rows}
        if selection_policy == "top1":
            expected_ids = {passing_best[0]["candidate_id"]} if passing_best else set()
        else:
            expected_ids = {candidate["candidate_id"] for candidate, _score in unique_passing}
        if actual_ids != expected_ids:
            raise ValueError(f"{group_id}: selected candidates do not match the declared selection policy")
        if not expected_ids and group_id not in abstained_groups:
            raise ValueError(f"{group_id}: no passing candidate requires an abstention row")
        if expected_ids and group_id in abstained_groups:
            raise ValueError(f"{group_id}: passing candidates cannot also have an abstention row")

        if passing_best is None:
            expected_prediction_by_source[group["source_sample_id"]] = abstention_text
        else:
            expected_prediction_by_source[group["source_sample_id"]] = passing_best[0]["text"]

    prediction_by_source: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        sample_id = prediction.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in prediction_by_source:
            raise ValueError(f"Unknown or duplicate prediction sample_id: {sample_id!r}")
        prediction_by_source[sample_id] = prediction
    if set(prediction_by_source) != set(expected_prediction_by_source):
        raise ValueError("Evaluation predictions must contain exactly one row per candidate group")
    for group in groups:
        sample_id = group["source_sample_id"]
        prediction = prediction_by_source[sample_id]
        if (
            prediction.get("input_messages") != group["prompt_messages"]
            or prediction.get("evaluation_dimensions") != group["evaluation_dimensions"]
            or prediction.get("prediction") != expected_prediction_by_source[sample_id]
        ):
            raise ValueError(f"{group['group_id']}: evaluation prediction differs from the selected candidate")

    selected_group_count = len(selections_by_group)
    selected_count = len(selected_candidate_keys)
    abstained_count = len(abstained_groups)
    if (
        selection_report.get("selected_groups") != selected_group_count
        or selection_report.get("abstained_groups") != abstained_count
        or (
            selection_report.get("schema_version") == "best-of-n-selection-report-v0.2"
            and selection_report.get("selected_candidate_rows") != selected_count
        )
        or selection_report.get("selected_answers_sha256") != expected_selection_hashes["selected_answers_sha256"]
    ):
        raise ValueError("Selection counts differ from the selection report")

    selected = [row for row in selected_rows if row["selected_candidate"] is not None]
    if not selected:
        raise ValueError("The candidate pool produced no passing answers to review")
    return groups, generation, scores, score_manifest, selected_rows, selection_report, approval


def prepare_review(args: argparse.Namespace) -> None:
    data_dir = outside_repository(args.dataset_dir, "response-SFT dataset")
    candidate_dir = outside_repository(args.candidate_dir, "Best-of-N candidate pool")
    score_dir = outside_repository(args.score_dir, "Best-of-N score files")
    selection_dir = outside_repository(args.selection_dir, "Best-of-N selection output")
    output_dir = outside_repository(args.output_dir, "rejection-SFT review package")
    if not data_dir.is_dir() or not candidate_dir.is_dir() or not score_dir.is_dir() or not selection_dir.is_dir():
        raise FileNotFoundError("Dataset and Best-of-N artifact directories must exist")
    manifest, rows_by_split, paths = load_source_dataset(data_dir)
    train_rows = rows_by_split["train"]
    artifacts = verify_selection_artifacts(
        data_dir,
        manifest,
        train_rows,
        paths["train"],
        candidate_dir,
        score_dir,
        selection_dir,
    )
    groups, generation, _scores, _score_manifest, selected_rows, selection_report, _approval = artifacts
    group_by_id = {row["group_id"]: row for row in groups}
    source_by_id = {row["sample_id"]: row for row in train_rows}
    selected = [row for row in selected_rows if row.get("selected_candidate") is not None]
    random.Random(args.seed).shuffle(selected)
    packet_rows = []
    template_rows = []
    private_rows = []
    seen_blind_ids: set[str] = set()
    for selection in selected:
        group_id = selection["group_id"]
        group = group_by_id[group_id]
        source = source_by_id[group["source_sample_id"]]
        candidate = selection["selected_candidate"]
        blind_id = "bofn-" + hashlib.sha256(
            f"{args.seed}\0{group_id}\0{candidate['candidate_id']}".encode("utf-8")
        ).hexdigest()[:16]
        if blind_id in seen_blind_ids:
            raise ValueError("Blind review ID collision")
        seen_blind_ids.add(blind_id)
        packet_rows.append(
            {
                "schema_version": "best-of-n-rejection-review-item-v0.1",
                "blind_id": blind_id,
                "target_mode": TARGET_MODE,
                "prompt_messages": group["prompt_messages"],
                "candidate_response": candidate["text"],
                "evaluation_dimensions": group["evaluation_dimensions"],
                "review_instructions": (
                    "Read the project role card, task behavior contract, and safety policy. Judge whether this answer "
                    "is a sound personal-learning target for the visible prompt. Do not infer access to tools or "
                    "unstated policy. You may approve the candidate unchanged, rewrite it, reject it, or request "
                    "clarification. Model identity, judge score, candidate rank, gold response, and family are hidden."
                ),
            }
        )
        template_rows.append(
            {
                "blind_id": blind_id,
                "review_status": "pending_review",
                "reviewer_id": "",
                "reviewed_at": "",
                "project_contract_reviewed": False,
                "approved_for_personal_training": False,
                "training_split": "exclude",
                "target_basis": "not_selected",
                "approved_target": "",
                "review_note": "",
            }
        )
        private_rows.append(
            {
                "blind_id": blind_id,
                "source_split": "train",
                "source_sample_id": source["sample_id"],
                "source_challenge_family_id": source["challenge_family_id"],
                "source_item_sha256": source["source_item_sha256"],
                "candidate_group_id": group_id,
                "candidate_id": candidate["candidate_id"],
                "candidate_index": candidate["candidate_index"],
                "selection_policy": selection_report.get("selection_policy", "top1"),
                "selection_tie_seed": selection_report.get("tie_seed", 25018),
                "candidate_sha256": candidate["text_sha256"],
                "candidate_score": candidate["overall_score"],
                "candidate_model_id": candidate["model_id"],
                "candidate_model_revision": candidate["model_revision"],
                "candidate_role": candidate.get("candidate_role", "policy"),
                "candidate_generation_config": candidate["generation_config"],
                "prompt_sha256": group["prompt_sha256"],
                "evaluation_dimensions": group["evaluation_dimensions"],
            }
        )

    ensure_new_output_dir(output_dir)
    reviewer_dir = output_dir / "reviewer"
    private_dir = output_dir / "private"
    reviewer_dir.mkdir()
    private_dir.mkdir()
    packet_path = reviewer_dir / "absolute-sft-review-packet.jsonl"
    template_path = reviewer_dir / "absolute-sft-review-template.jsonl"
    lineage_path = private_dir / "review-lineage.json"
    packet_payload = jsonl_bytes(packet_rows)
    template_payload = jsonl_bytes(template_rows)
    write_jsonl(packet_path, packet_rows)
    write_jsonl(template_path, template_rows)
    write_json(
        lineage_path,
        {
            "schema_version": "best-of-n-rejection-private-lineage-v0.2",
            "rows": private_rows,
        },
    )
    source_manifest_hash = sha256_file(data_dir / "manifest.json")
    write_json(
        private_dir / "review-manifest.json",
        {
            "format": REVIEW_FORMAT,
            "script_version": SCRIPT_VERSION,
            "status": "blind_review_packet_created_pending_human_decision",
            "target_mode": TARGET_MODE,
            "source_dataset_manifest_sha256": source_manifest_hash,
            "source_train_data_sha256": sha256_file(paths["train"]),
            "candidate_groups_sha256": sha256_file(candidate_dir / "candidate-groups.jsonl"),
            "generation_manifest_sha256": sha256_file(candidate_dir / "generation-manifest.json"),
            "candidate_role": generation.get("candidate_role", "policy"),
            "candidate_model_id": generation.get("model_id"),
            "candidate_model_revision": generation.get("model_revision"),
            "candidate_score_file_sha256": sha256_file(score_dir / "candidate-scores.jsonl"),
            "score_manifest_sha256": sha256_file(score_dir / "score-manifest.json"),
            "selection_approval_sha256": sha256_file(candidate_dir / "selection-approval.json"),
            "selection_report_sha256": sha256_file(selection_dir / "selection-report.json"),
            "selection_policy": selection_report.get("selection_policy", "top1"),
            "selected_answers_sha256": sha256_file(selection_dir / "selected-answers.jsonl"),
            "review_packet_sha256": sha256_bytes(packet_payload),
            "review_template_seed_sha256": sha256_bytes(template_payload),
            "private_lineage_sha256": sha256_file(lineage_path),
            "seed": args.seed,
            "selected_answer_count": len(selected),
            "selected_group_count": len({row["group_id"] for row in selected}),
            "abstained_group_count": sum(
                row.get("selection_status") == "abstain_no_acceptable_candidate"
                for row in selected_rows
            ),
            "source_split": generation["source_split"],
            "selection_candidate_budget": selection_report["candidate_budget"],
            "selection_minimum_score": selection_report["minimum_overall_score"],
            "approved_for_training": False,
            "reviewer_handoff": (
                "Give the reviewer only the reviewer/ directory. Keep private/review-lineage.json and "
                "private/review-manifest.json with the data owner. The packet omits model, score, rank, "
                "source sample, gold target, and challenge family."
            ),
        },
    )
    print(
        json.dumps(
            {
                "status": "blind_review_packet_created_pending_human_decision",
                "selected_answers": len(selected),
                "selected_groups": len({row["group_id"] for row in selected}),
                "abstained_groups": sum(
                    row.get("selection_status") == "abstain_no_acceptable_candidate"
                    for row in selected_rows
                ),
                "reviewer_dir": str(reviewer_dir),
                "private_lineage": str(lineage_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def load_review_bundle(review_dir: Path, review_file: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    reviewer_dir = review_dir / "reviewer"
    private_dir = review_dir / "private"
    packet_path = reviewer_dir / "absolute-sft-review-packet.jsonl"
    lineage_path = private_dir / "review-lineage.json"
    review_manifest_path = private_dir / "review-manifest.json"
    for path in (packet_path, lineage_path, review_manifest_path, review_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    packet_rows = read_jsonl(packet_path, "blind rejection-SFT review packet")
    lineage = read_json(lineage_path, "private rejection-SFT lineage")
    review_manifest = read_json(review_manifest_path, "rejection-SFT review manifest")
    if (
        review_manifest.get("format") not in REVIEW_FORMATS
        or review_manifest.get("target_mode") != TARGET_MODE
        or review_manifest.get("approved_for_training") is not False
        or review_manifest.get("status") != "blind_review_packet_created_pending_human_decision"
        or review_manifest.get("review_packet_sha256") != sha256_file(packet_path)
        or review_manifest.get("private_lineage_sha256") != sha256_file(lineage_path)
    ):
        raise ValueError("Review manifest, packet, or private lineage is stale or unsupported")
    lineage_rows = lineage.get("rows")
    if lineage.get("schema_version") not in {
        "best-of-n-rejection-private-lineage-v0.1",
        "best-of-n-rejection-private-lineage-v0.2",
    } or not isinstance(lineage_rows, list):
        raise ValueError("Private lineage has an unsupported schema")
    selection_policy = review_manifest.get("selection_policy", "top1")
    if selection_policy not in {"top1", "all_passing"}:
        raise ValueError("Review manifest has an unsupported selection policy")
    packet_by_id: dict[str, dict[str, Any]] = {}
    lineage_by_id: dict[str, dict[str, Any]] = {}
    for packet in packet_rows:
        blind_id = packet.get("blind_id")
        if not isinstance(blind_id, str) or not blind_id or blind_id in packet_by_id:
            raise ValueError("Review packet has a missing or duplicate blind_id")
        if packet.get("schema_version") != "best-of-n-rejection-review-item-v0.1" or packet.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{blind_id}: unsupported packet item")
        packet_by_id[blind_id] = packet
    for row in lineage_rows:
        blind_id = row.get("blind_id")
        if not isinstance(blind_id, str) or blind_id not in packet_by_id or blind_id in lineage_by_id:
            raise ValueError("Private lineage has an unknown or duplicate blind_id")
        if (
            row.get("source_split") != "train"
            or row.get("selection_policy", "top1") != selection_policy
            or row.get("candidate_sha256") != sha256_bytes(
                packet_by_id[blind_id]["candidate_response"].encode("utf-8")
            )
        ):
            raise ValueError(f"{blind_id}: private lineage differs from the blinded packet")
        lineage_by_id[blind_id] = row
    if set(packet_by_id) != set(lineage_by_id):
        raise ValueError("Review packet and private lineage IDs differ")
    reviews = read_jsonl(review_file, "human rejection-SFT review file")
    review_by_id: dict[str, dict[str, Any]] = {}
    for review in reviews:
        blind_id = review.get("blind_id")
        if not isinstance(blind_id, str) or blind_id not in packet_by_id or blind_id in review_by_id:
            raise ValueError(f"Unknown or duplicate review blind_id: {blind_id!r}")
        review_by_id[blind_id] = review
    if set(review_by_id) != set(packet_by_id):
        raise ValueError("Review file must contain exactly one decision per blinded candidate")
    return review_manifest, packet_rows, lineage_rows, review_by_id


def export_approved_sft(args: argparse.Namespace) -> None:
    data_dir = outside_repository(args.dataset_dir, "response-SFT dataset")
    review_dir = outside_repository(args.review_dir, "rejection-SFT review package")
    review_file = outside_repository(args.review_file, "rejection-SFT decisions")
    output_dir = outside_repository(args.output_dir, "rejection-SFT dataset")
    manifest, rows_by_split, paths = load_source_dataset(data_dir)
    review_manifest, packet_rows, lineage_rows, review_by_id = load_review_bundle(review_dir, review_file)
    if review_manifest.get("source_dataset_manifest_sha256") != sha256_file(data_dir / "manifest.json"):
        raise ValueError("Review packet is bound to a different response-SFT dataset")
    if review_manifest.get("source_train_data_sha256") != sha256_file(paths["train"]):
        raise ValueError("Review packet is bound to a different train split")
    candidate_selection_policy = review_manifest.get("selection_policy", "top1")
    training_selection_policy = args.training_selection_policy or candidate_selection_policy
    if training_selection_policy not in {"top1", "all_passing"}:
        raise ValueError("Unsupported training selection policy")
    if training_selection_policy == "all_passing" and candidate_selection_policy != "all_passing":
        raise ValueError("all_passing training requires a review packet that includes all passing candidates")
    packet_by_id = {row["blind_id"]: row for row in packet_rows}
    lineage_by_id = {row["blind_id"]: row for row in lineage_rows}
    if training_selection_policy == "top1" and candidate_selection_policy == "all_passing":
        lineages_by_group: dict[str, list[dict[str, Any]]] = {}
        for lineage in lineage_rows:
            lineages_by_group.setdefault(lineage["candidate_group_id"], []).append(lineage)
        selected_training_candidate_keys: set[tuple[str, str]] = set()
        for group_id, rows in lineages_by_group.items():
            maximum = max(row["candidate_score"] for row in rows)
            tied = [row for row in rows if row["candidate_score"] == maximum]
            winner = min(
                tied,
                key=lambda row: selection_tie_key(
                    row.get("selection_tie_seed", 25018), group_id, row["candidate_id"]
                ),
            )
            selected_training_candidate_keys.add((group_id, winner["candidate_id"]))
    else:
        selected_training_candidate_keys = {
            (row["candidate_group_id"], row["candidate_id"]) for row in lineage_rows
        }
    train_source_by_id = {row["sample_id"]: row for row in rows_by_split["train"]}
    existing_ids = {row["sample_id"] for split in SPLITS for row in rows_by_split[split]}
    new_ids: set[str] = set()
    review_hash = sha256_file(review_file)
    additions = []
    rejected = 0
    approved_not_selected = 0
    approved_candidate_count = 0
    for blind_id, review in review_by_id.items():
        packet = packet_by_id[blind_id]
        lineage = lineage_by_id[blind_id]
        source = train_source_by_id.get(lineage.get("source_sample_id"))
        if (
            source is None
            or source.get("challenge_family_id") != lineage.get("source_challenge_family_id")
            or source.get("source_item_sha256") != lineage.get("source_item_sha256")
        ):
            raise ValueError(f"{blind_id}: parent sample or family is not in the current train split")
        status = review.get("review_status")
        note = review.get("review_note")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"{blind_id}: reviewer must leave a short decision note")
        reviewer = review.get("reviewer_id")
        reviewed_at = review.get("reviewed_at")
        if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f"{blind_id}: reviewer_id and reviewed_at are required")
        if status == "rejected":
            if (
                review.get("project_contract_reviewed") is not True
                or review.get("approved_for_personal_training") is not False
                or review.get("training_split") != "exclude"
                or review.get("approved_target") not in ("", None)
            ):
                raise ValueError(f"{blind_id}: rejected candidates must remain excluded from training")
            rejected += 1
            continue
        if status != "approved":
            raise ValueError(f"{blind_id}: every candidate must be approved or rejected before export")
        approved_candidate_count += 1
        if (
            review.get("project_contract_reviewed") is not True
            or review.get("approved_for_personal_training") is not True
            or review.get("training_split") != "train"
        ):
            raise ValueError(f"{blind_id}: only explicitly approved train targets may enter rejection-SFT")
        basis = review.get("target_basis")
        target = review.get("approved_target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{blind_id}: reviewer must provide an approved_target")
        if basis == "selected_candidate":
            if target.strip() != packet["candidate_response"].strip():
                raise ValueError(f"{blind_id}: selected_candidate basis must exactly preserve the candidate")
        elif basis != "reviewer_rewritten":
            raise ValueError(f"{blind_id}: target_basis must be selected_candidate or reviewer_rewritten")
        if (lineage["candidate_group_id"], lineage["candidate_id"]) not in selected_training_candidate_keys:
            approved_not_selected += 1
            continue
        sample_id = "rejection-" + canonical_sha256(
            {
                "blind_id": blind_id,
                "source_sample_id": lineage["source_sample_id"],
                "candidate_sha256": lineage["candidate_sha256"],
                "approved_target_sha256": sha256_bytes(target.strip().encode("utf-8")),
            }
        )[:24]
        if sample_id in existing_ids or sample_id in new_ids:
            raise ValueError(f"Duplicate rejection-SFT sample_id: {sample_id}")
        new_ids.add(sample_id)
        prompt = packet.get("prompt_messages")
        if not isinstance(prompt, list) or not prompt or any(
            not isinstance(message, dict)
            or message.get("role") not in {"system", "developer", "user"}
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in prompt
        ) or not any(message.get("role") == "user" for message in prompt):
            raise ValueError(f"{blind_id}: malformed assistant-response prompt")
        source_record = {
            "source_dataset_manifest_sha256": review_manifest["source_dataset_manifest_sha256"],
            "source_sample_id": lineage["source_sample_id"],
            "source_item_sha256": lineage["source_item_sha256"],
            "candidate_group_id": lineage["candidate_group_id"],
            "candidate_id": lineage["candidate_id"],
            "candidate_selection_policy": lineage.get("selection_policy", "top1"),
            "training_selection_policy": training_selection_policy,
            "candidate_sha256": lineage["candidate_sha256"],
            "approved_target_sha256": sha256_bytes(target.strip().encode("utf-8")),
            "review_file_sha256": review_hash,
        }
        additions.append(
            {
                "sample_id": sample_id,
                "challenge_family_id": lineage["source_challenge_family_id"],
                "target_mode": TARGET_MODE,
                "source_type": NEW_SOURCE_TYPE,
                "source_file_sha256": manifest["source_file_sha256"],
                "source_item_sha256": canonical_sha256(source_record),
                "source_dataset_manifest_sha256": review_manifest["source_dataset_manifest_sha256"],
                "parent_sample_id": lineage["source_sample_id"],
                "parent_source_item_sha256": lineage["source_item_sha256"],
                "candidate_group_id": lineage["candidate_group_id"],
                "candidate_id": lineage["candidate_id"],
                "candidate_selection_policy": lineage.get("selection_policy", "top1"),
                "training_selection_policy": training_selection_policy,
                "candidate_sha256": lineage["candidate_sha256"],
                "candidate_score": lineage["candidate_score"],
                "candidate_model_id": lineage["candidate_model_id"],
                "candidate_model_revision": lineage["candidate_model_revision"],
                "candidate_role": lineage.get("candidate_role", "policy"),
                "candidate_generation_config": lineage["candidate_generation_config"],
                "candidate_pool_sha256": review_manifest["candidate_groups_sha256"],
                "candidate_score_file_sha256": review_manifest["candidate_score_file_sha256"],
                "selection_report_sha256": review_manifest["selection_report_sha256"],
                "selection_approval_sha256": review_manifest["selection_approval_sha256"],
                "rejection_review_manifest_sha256": sha256_file(review_dir / "private" / "review-manifest.json"),
                "rejection_review_file_sha256": review_hash,
                "evaluation_dimensions": lineage["evaluation_dimensions"],
                "target_basis": basis,
                "reviewer_id": reviewer.strip(),
                "reviewed_at": reviewed_at.strip(),
                "messages": prompt + [{"role": "assistant", "content": target.strip()}],
            }
        )
    if not additions:
        raise ValueError("No approved rejection-sampled targets were supplied; nothing to export")

    train_families = set(manifest["split_reports"]["train"].get("challenge_families", []))
    dev_families = set(manifest["split_reports"]["dev"].get("challenge_families", []))
    holdout_families = set(manifest["split_reports"]["holdout"].get("challenge_families", []))
    if train_families & (dev_families | holdout_families):
        raise ValueError("Source response-SFT manifest has family overlap across splits")
    if any(row["challenge_family_id"] not in train_families for row in additions):
        raise ValueError("Rejection-sampled targets must remain in their parent's train family")

    ensure_new_output_dir(output_dir)
    output_reports = {}
    for split in SPLITS:
        rows = list(rows_by_split[split])
        if split == "train":
            rows.extend(additions)
            payload = jsonl_bytes(rows)
        else:
            payload = paths[split].read_bytes()
        data_name = f"{split}.jsonl"
        (output_dir / data_name).write_bytes(payload)
        output_reports[split] = {
            "data_file": data_name,
            "data_sha256": sha256_bytes(payload),
            "rows": len(rows),
            "challenge_families": sorted(
                {row["challenge_family_id"] for row in rows}
            ),
            "sample_ids": [row["sample_id"] for row in rows],
        }
    output_manifest = dict(manifest)
    output_manifest["split_reports"] = output_reports
    output_manifest["included_splits"] = list(SPLITS)
    output_manifest["eligible"] = True
    output_manifest["eligibility_scope"] = (
        str(manifest.get("eligibility_scope", "personal synthetic learning only"))
        + "; rejection-sampled targets were separately reviewed and approved for personal learning"
    )
    output_manifest["rejection_sampling"] = {
        "status": "human_reviewed_train_targets_exported",
        "method": "best_of_n_rejection_sampling",
        "source_dataset_manifest_sha256": review_manifest["source_dataset_manifest_sha256"],
        "candidate_groups_sha256": review_manifest["candidate_groups_sha256"],
        "generation_manifest_sha256": review_manifest["generation_manifest_sha256"],
        "candidate_selection_policy": candidate_selection_policy,
        "training_selection_policy": training_selection_policy,
        "candidate_role": review_manifest.get("candidate_role", "policy"),
        "candidate_model_id": review_manifest.get("candidate_model_id"),
        "candidate_model_revision": review_manifest.get("candidate_model_revision"),
        "candidate_score_file_sha256": review_manifest["candidate_score_file_sha256"],
        "score_manifest_sha256": review_manifest["score_manifest_sha256"],
        "selection_report_sha256": review_manifest["selection_report_sha256"],
        "selection_approval_sha256": review_manifest["selection_approval_sha256"],
        "review_manifest_sha256": sha256_file(review_dir / "private" / "review-manifest.json"),
        "review_file_sha256": review_hash,
        "selected_candidate_count": len(packet_rows),
        "selected_training_candidate_count": len(selected_training_candidate_keys),
        "approved_candidate_count": approved_candidate_count,
        "approved_target_count": len(additions),
        "approved_but_not_used_for_training_count": approved_not_selected,
        "rejected_candidate_count": rejected,
        "exported_split": "train",
        "dev_and_holdout_preserved": True,
        "note": "Judge selection is not a gold label; the approved_target is the human-reviewed training target.",
    }
    write_json(output_dir / "manifest.json", output_manifest)
    write_json(
        output_dir / "rejection-sft-export-report.json",
        {
            "status": "human_reviewed_rejection_sft_exported",
            "base_train_rows": len(rows_by_split["train"]),
            "candidate_selection_policy": candidate_selection_policy,
            "training_selection_policy": training_selection_policy,
            "rejection_train_rows_added": len(additions),
            "approved_but_not_used_for_training": approved_not_selected,
            "rejected_candidates": rejected,
            "abstained_candidate_groups": review_manifest["abstained_group_count"],
            "final_split_rows": {split: output_reports[split]["rows"] for split in SPLITS},
            "dev_data_sha256_unchanged": output_reports["dev"]["data_sha256"]
            == manifest["split_reports"]["dev"]["data_sha256"],
            "holdout_data_sha256_unchanged": output_reports["holdout"]["data_sha256"]
            == manifest["split_reports"]["holdout"]["data_sha256"],
            "manifest_sha256": sha256_file(output_dir / "manifest.json"),
        },
    )
    print(
        json.dumps(
            {
                "status": "human_reviewed_rejection_sft_exported",
                "train_rows_added": len(additions),
                "rejected_candidates": rejected,
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet = subparsers.add_parser("prepare-review")
    packet.add_argument("--dataset-dir", required=True, type=Path)
    packet.add_argument("--candidate-dir", required=True, type=Path)
    packet.add_argument("--score-dir", required=True, type=Path)
    packet.add_argument("--selection-dir", required=True, type=Path)
    packet.add_argument("--output-dir", required=True, type=Path)
    packet.add_argument("--seed", default=25019, type=int)
    packet.set_defaults(run=prepare_review)
    export = subparsers.add_parser("export")
    export.add_argument("--dataset-dir", required=True, type=Path)
    export.add_argument("--review-dir", required=True, type=Path)
    export.add_argument("--review-file", required=True, type=Path)
    export.add_argument("--output-dir", required=True, type=Path)
    export.add_argument(
        "--training-selection-policy",
        choices=("top1", "all_passing"),
        default=None,
        help="Use the highest-scoring reviewed candidate per prompt or all reviewed passing candidates.",
    )
    export.set_defaults(run=export_approved_sft)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
