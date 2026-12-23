#!/usr/bin/env python3
"""Score audited preference pairs and report descriptive reward-model slices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from prepare_preference_review import (
    candidate_lineage,
    load_approval_sidecar,
    validate_candidate_rows,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
AI_REVIEW_STATUS = "ai_preference_human_calibrated"
VALID_REVIEW_STATUSES = {"single_rater_preference", "unanimous_preference"}
FEEDBACK_SOURCES = {"human_preference", "ai_preference"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def outside_repository(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {path}")
    return path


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
    return rows


def verify_human_evaluation_provenance(
    rows: list[dict[str, Any]],
    evaluation_split: str,
    evaluation_data_sha256: str,
    source_candidate_path: Path,
    approval_sidecar_path: Path,
    review_report_path: Path,
) -> dict[str, Any]:
    source_candidates = outside_repository(source_candidate_path, "source candidate file")
    approval_sidecar = outside_repository(approval_sidecar_path, "approval sidecar")
    review_report_file = outside_repository(review_report_path, "preference review report")
    for label, path in (
        ("source candidate file", source_candidates),
        ("approval sidecar", approval_sidecar),
        ("preference review report", review_report_file),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    candidate_sha256_before = sha256_file(source_candidates)
    candidate_rows = validate_candidate_rows(source_candidates)
    candidate_sha256 = sha256_file(source_candidates)
    if candidate_sha256 != candidate_sha256_before:
        raise ValueError("Source candidate file changed while it was being validated")
    approval_sidecar_sha256_before = sha256_file(approval_sidecar)
    approval_rows, approval_sidecar_sha256 = load_approval_sidecar(
        approval_sidecar, source_candidates, candidate_rows
    )
    if (
        approval_sidecar_sha256 != approval_sidecar_sha256_before
        or sha256_file(approval_sidecar) != approval_sidecar_sha256
        or sha256_file(source_candidates) != candidate_sha256
    ):
        raise ValueError("Candidate or approval sidecar changed while provenance was being validated")
    review_report_bytes = review_report_file.read_bytes()
    review_report_sha256 = hashlib.sha256(review_report_bytes).hexdigest()
    try:
        review_report = json.loads(review_report_bytes)
    except json.JSONDecodeError as error:
        raise ValueError("Preference review report is not valid JSON") from error
    if not isinstance(review_report, dict):
        raise ValueError("Preference review report must be a JSON object")
    if (
        review_report.get("schema_version") != "preference-review-audit-v0.2"
        or review_report.get("status") != "audited"
    ):
        raise ValueError("Unsupported or incomplete preference review report")
    review_evidence = review_report.get("review_evidence")
    if not isinstance(review_evidence, dict):
        raise ValueError("Preference review report has no hash-bound review_evidence")
    review_evidence_sha256 = sha256_json(review_evidence)
    if review_report.get("review_evidence_sha256") != review_evidence_sha256:
        raise ValueError("Preference review evidence hash does not match its report payload")
    if (
        review_evidence.get("schema_version") != "preference-review-evidence-v0.1"
        or review_evidence.get("candidate_file_sha256") != candidate_sha256
        or review_evidence.get("approval_sidecar_sha256") != approval_sidecar_sha256
        or review_report.get("candidate_file_sha256") != candidate_sha256
        or review_report.get("approval_sidecar_sha256") != approval_sidecar_sha256
    ):
        raise ValueError("Candidate, approval sidecar, and review report do not share the same source hashes")
    evaluation_outputs = review_report.get("evaluation_outputs")
    if not isinstance(evaluation_outputs, dict):
        raise ValueError("Preference review report has no evaluation output inventory")
    output_record = evaluation_outputs.get(evaluation_split)
    if not isinstance(output_record, dict):
        raise ValueError("Preference review report has no matching evaluation output record")
    evaluation_family_count = len({row.get("challenge_family_id") for row in rows})
    output_rows = output_record.get("rows")
    output_families = output_record.get("challenge_families")
    if (
        output_record.get("evaluation_only") is not True
        or output_record.get("sha256") != evaluation_data_sha256
        or not isinstance(output_rows, int)
        or isinstance(output_rows, bool)
        or output_rows != len(rows)
        or not isinstance(output_families, int)
        or isinstance(output_families, bool)
        or output_families != evaluation_family_count
    ):
        raise ValueError("Evaluation JSONL does not match the output recorded by the preference review report")
    minimum_annotators = review_evidence.get("minimum_annotators_required")
    review_summaries = review_evidence.get("pairs")
    if (
        not isinstance(minimum_annotators, int)
        or isinstance(minimum_annotators, bool)
        or minimum_annotators < 1
        or not isinstance(review_summaries, dict)
    ):
        raise ValueError("Review evidence has an invalid reviewer threshold or pair summary")
    if review_report.get("pairs") != review_summaries:
        raise ValueError("Top-level review summaries differ from hash-bound review evidence")
    candidate_pair_ids = {row["pair_id"] for row in candidate_rows}
    evidence_pair_count = review_evidence.get("pair_count")
    if (
        not isinstance(evidence_pair_count, int)
        or isinstance(evidence_pair_count, bool)
        or evidence_pair_count != len(candidate_rows)
        or set(review_summaries) != candidate_pair_ids
    ):
        raise ValueError("Review evidence pair inventory differs from source candidates")

    expected_eligibility_key = (
        "development_eval" if evaluation_split == "development" else "heldout_eval"
    )
    candidate_by_pair = {row["pair_id"]: row for row in candidate_rows}
    for index, row in enumerate(rows, start=1):
        pair_id = row["pair_id"]
        source_pair = candidate_by_pair.get(pair_id)
        approval = approval_rows.get(pair_id)
        if source_pair is None or approval is None:
            raise ValueError(f"row {index}: pair_id is missing from candidate or approval source")
        provenance = row.get("approval_provenance")
        if not isinstance(provenance, dict):
            raise ValueError(f"row {index}: approval_provenance is required")
        expected_provenance = {
            "candidate_file_sha256": candidate_sha256,
            "approval_sidecar_sha256": approval_sidecar_sha256,
            "review_evidence_sha256": review_evidence_sha256,
            "approval_actor": approval["approval_actor"],
            "approval_timestamp": approval["approval_timestamp"],
            "eligibility_key": expected_eligibility_key,
        }
        if any(provenance.get(key) != value for key, value in expected_provenance.items()):
            raise ValueError(f"row {index}: evaluation provenance does not match supplied source artifacts")
        if (
            approval.get("approval_status") != "approved"
            or approval["eligibility"].get(expected_eligibility_key) is not True
        ):
            raise ValueError(f"row {index}: source pair is not approved for {expected_eligibility_key}")
        if (
            row.get("target_mode") != source_pair.get("target_mode")
            or row.get("challenge_family_id") != source_pair.get("challenge_family_id")
            or row.get("prompt") != source_pair.get("prompt")
            or row.get("candidate_origin") != source_pair.get("candidate_origin")
            or row.get("prompt_origin") != source_pair.get("prompt_origin", "unknown")
            or row.get("audit_tags", []) != source_pair.get("audit_tags", [])
            or row.get("feedback_source") != "human_preference"
        ):
            raise ValueError(f"row {index}: evaluation pair differs from its reviewed source candidate")

        source_candidates_by_id = {
            candidate["candidate_id"]: candidate for candidate in source_pair["candidates"]
        }
        if len(source_candidates_by_id) != 2:
            raise ValueError(f"row {index}: source pair does not contain exactly two candidates")
        chosen_lineage = row.get("chosen_candidate_lineage")
        rejected_lineage = row.get("rejected_candidate_lineage")
        chosen_id = chosen_lineage.get("candidate_id") if isinstance(chosen_lineage, dict) else None
        rejected_id = rejected_lineage.get("candidate_id") if isinstance(rejected_lineage, dict) else None
        if (
            {chosen_id, rejected_id} != set(source_candidates_by_id)
            or chosen_id == rejected_id
        ):
            raise ValueError(f"row {index}: chosen/rejected candidate IDs do not match the reviewed pair")
        for response_name, lineage, candidate_id in (
            ("chosen", chosen_lineage, chosen_id),
            ("rejected", rejected_lineage, rejected_id),
        ):
            candidate = source_candidates_by_id[candidate_id]
            response = row.get(response_name)
            if (
                not isinstance(response, list)
                or len(response) != 1
                or not isinstance(response[0], dict)
                or response[0].get("role") != "assistant"
                or response[0].get("content") != candidate.get("text")
                or lineage != candidate_lineage(candidate, source_pair)
            ):
                raise ValueError(f"row {index}: {response_name} text or full lineage differs from source candidate")

        summary = review_summaries.get(pair_id)
        if not isinstance(summary, dict):
            raise ValueError(f"row {index}: pair is absent from the audited reviewer summary")
        decision_counts = summary.get("decision_counts")
        reviewer_count = summary.get("distinct_annotator_count")
        review_status = summary.get("status")
        rating_count = summary.get("rating_count")
        winning_vote_count = decision_counts.get(chosen_id) if isinstance(decision_counts, dict) else None
        expected_review_status = (
            "single_rater_preference" if reviewer_count == 1 else "unanimous_preference"
        )
        if (
            review_status not in VALID_REVIEW_STATUSES
            or not isinstance(decision_counts, dict)
            or decision_counts != {chosen_id: reviewer_count}
            or not isinstance(reviewer_count, int)
            or isinstance(reviewer_count, bool)
            or reviewer_count < minimum_annotators
            or not isinstance(rating_count, int)
            or isinstance(rating_count, bool)
            or rating_count != reviewer_count
            or not isinstance(winning_vote_count, int)
            or isinstance(winning_vote_count, bool)
            or winning_vote_count != reviewer_count
            or review_status != expected_review_status
            or reviewer_count != row.get("distinct_annotator_count")
            or review_status != row.get("review_status")
        ):
            raise ValueError(f"row {index}: chosen label does not match the approved human review summary")

    return {
        "candidate_file_sha256": candidate_sha256,
        "approval_sidecar_sha256": approval_sidecar_sha256,
        "review_report_sha256": review_report_sha256,
        "review_evidence_sha256": review_evidence_sha256,
        "eligibility_key": expected_eligibility_key,
        "verified_pair_count": len(rows),
        "reviewer_threshold": minimum_annotators,
        "consistency_check": "source_candidates_approval_and_review_evidence_match",
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def messages_for_response(row: dict[str, Any], response_name: str) -> list[dict[str, str]]:
    prompt = row.get("prompt")
    response = row.get(response_name)
    if not isinstance(prompt, list) or not prompt:
        raise ValueError(f"{row.get('pair_id', '<unknown>')}: prompt must be a message list")
    if not isinstance(response, list) or not response:
        raise ValueError(f"{row.get('pair_id', '<unknown>')}: {response_name} must be a message list")
    for message in prompt:
        if (
            not isinstance(message, dict)
            or message.get("role") not in {"system", "developer", "user"}
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(f"{row.get('pair_id', '<unknown>')}: prompt contains an invalid message")
    for message in response:
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(f"{row.get('pair_id', '<unknown>')}: {response_name} must be assistant text")
    return prompt + response


def token_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
    )
    if isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("Expected one conversation per chat-template call")
        encoded = encoded[0]
    if not isinstance(encoded, list) or not encoded or any(not isinstance(value, int) for value in encoded):
        raise ValueError("Tokenizer did not return a non-empty token ID list")
    return encoded


def score_sequences(
    model: Any,
    sequences: list[list[int]],
    *,
    batch_size: int,
    pad_token_id: int,
    device: Any,
    torch: Any,
) -> list[float]:
    scores: list[float] = []
    model.eval()
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        width = max(len(sequence) for sequence in batch)
        input_ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
        for index, sequence in enumerate(batch):
            input_ids[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
            attention_mask[index, : len(sequence)] = 1
        with torch.inference_mode():
            output = model(input_ids=input_ids, attention_mask=attention_mask)
        scores.extend(float(value) for value in output.logits.reshape(-1).float().cpu().tolist())
    return scores


def safe_mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_sum = sum((x - left_mean) ** 2 for x in left)
    right_sum = sum((y - right_mean) ** 2 for y in right)
    denominator = math.sqrt(left_sum * right_sum)
    return numerator / denominator if denominator else None


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"pairs": 0}
    margins = [row["margin"] for row in records]
    probabilities = [row["bt_preference_probability"] for row in records]
    correct = [1.0 if row["preference_correct"] else 0.0 for row in records]
    nll = [-math.log(max(1e-12, probability)) for probability in probabilities]
    brier = [(1.0 - probability) ** 2 for probability in probabilities]
    calibration_error = 0.0
    for bin_number in range(10):
        low = bin_number / 10
        high = (bin_number + 1) / 10
        selected = [
            (probability, outcome)
            for probability, outcome in zip(probabilities, correct)
            if low <= probability < high or (bin_number == 9 and probability == 1.0)
        ]
        if selected:
            confidence = statistics.fmean(probability for probability, _ in selected)
            accuracy = statistics.fmean(outcome for _, outcome in selected)
            calibration_error += len(selected) / len(records) * abs(confidence - accuracy)
    scores = [row["chosen_reward"] for row in records] + [row["rejected_reward"] for row in records]
    return {
        "pairs": len(records),
        "pairwise_accuracy": safe_mean(correct),
        "mean_margin_chosen_minus_rejected": safe_mean(margins),
        "median_margin": statistics.median(margins),
        "mean_absolute_margin": safe_mean([abs(value) for value in margins]),
        "mean_bt_preference_probability": safe_mean(probabilities),
        "preference_nll": safe_mean(nll),
        "brier_score": safe_mean(brier),
        "ece_10_bins_descriptive": calibration_error,
        "chosen_reward_mean": safe_mean([row["chosen_reward"] for row in records]),
        "rejected_reward_mean": safe_mean([row["rejected_reward"] for row in records]),
        "reward_min": min(scores),
        "reward_max": max(scores),
        "pearson_margin_vs_token_length_delta": pearson(
            margins, [row["chosen_tokens"] - row["rejected_tokens"] for row in records]
        ),
    }


def grouped_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in records:
        for field in (
            "candidate_origin",
            "chosen_candidate_origin",
            "rejected_candidate_origin",
            "chosen_candidate_model_id",
            "rejected_candidate_model_id",
            "chosen_candidate_model_revision",
            "rejected_candidate_model_revision",
            "prompt_origin",
            "review_status",
            "challenge_family_id",
            "length_relation",
        ):
            value = row.get(field)
            if value is not None:
                groups[field][str(value)].append(row)
        for tag in row.get("audit_tags", []):
            groups["audit_tag"][tag].append(row)
    return {
        field: {value: summarize(rows) for value, rows in sorted(by_value.items())}
        for field, by_value in sorted(groups.items())
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward-model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--evaluation-split",
        choices=("validation", "development", "frozen-holdout", "external"),
        default="validation",
    )
    parser.add_argument(
        "--source-candidates",
        type=Path,
        help="original candidate JSONL used to build a human development/holdout export",
    )
    parser.add_argument(
        "--approval-sidecar",
        type=Path,
        help="hash-bound approval sidecar for a human development/holdout export",
    )
    parser.add_argument(
        "--review-report",
        type=Path,
        help="hash-bound preference review report for a human development/holdout export",
    )
    parser.add_argument("--base-model-id")
    parser.add_argument("--base-model-revision")
    parser.add_argument(
        "--feedback-source",
        choices=sorted(FEEDBACK_SOURCES),
        default="human_preference",
        help="Feedback provenance of the evaluation pairs; defaults to the human holdout route.",
    )
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    provenance_paths = (
        args.source_candidates,
        args.approval_sidecar,
        args.review_report,
    )
    if any(path is not None for path in provenance_paths) and not all(
        path is not None for path in provenance_paths
    ):
        raise ValueError("Supply --source-candidates, --approval-sidecar, and --review-report together")
    human_evaluation_split = (
        args.feedback_source == "human_preference"
        and args.evaluation_split in {"development", "frozen-holdout"}
    )
    if human_evaluation_split and not all(path is not None for path in provenance_paths):
        raise ValueError(
            "Human development/holdout audits require source candidates, approval sidecar, and review report"
        )
    if any(path is not None for path in provenance_paths) and args.feedback_source != "human_preference":
        raise ValueError("The supplied approval lineage is for human preference exports only")

    model_path = args.reward_model.expanduser().resolve()
    data_path = outside_repository(args.data, "evaluation data")
    output_path = outside_repository(args.output, "audit report")
    if not model_path.exists() or not data_path.is_file():
        raise FileNotFoundError("Reward model and evaluation JSONL must exist")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing audit report: {output_path}")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    training_manifest_path = model_path.parent / "run-manifest.json"
    training_manifest: dict[str, Any] = {}
    if training_manifest_path.is_file():
        training_manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
    model_id = args.base_model_id or training_manifest.get("initial_model_id") or DEFAULT_MODEL_ID
    model_revision = (
        args.base_model_revision
        or training_manifest.get("initial_model_revision")
        or DEFAULT_MODEL_REVISION
    )
    max_length = (
        args.max_length
        or training_manifest.get("configuration", {}).get("max_length")
        or 2048
    )
    if max_length < 1:
        raise ValueError("max-length must be positive")

    if training_manifest.get("schema_version") != "reward-model-run-v0.2":
        raise ValueError("Reward audit requires a v0.2 training manifest with split-family provenance")
    if training_manifest.get("status") != "training_completed":
        raise ValueError("Reward audit requires a completed Reward Model training run")
    requested_family_ids = training_manifest.get("requested_family_ids")
    if not isinstance(requested_family_ids, dict):
        raise ValueError("Training manifest is missing requested train/validation family IDs")
    train_families = requested_family_ids.get("train")
    validation_families = requested_family_ids.get("validation")
    if (
        not isinstance(train_families, list)
        or not isinstance(validation_families, list)
        or not train_families
        or not validation_families
        or any(not isinstance(value, str) or not value for value in train_families + validation_families)
        or len(set(train_families)) != len(train_families)
        or len(set(validation_families)) != len(validation_families)
        or set(train_families) & set(validation_families)
    ):
        raise ValueError("Training manifest has invalid or overlapping requested family IDs")

    evaluation_data_sha256_before = sha256_file(data_path)
    rows = read_jsonl(data_path)
    evaluation_data_sha256 = sha256_file(data_path)
    if evaluation_data_sha256 != evaluation_data_sha256_before:
        raise ValueError("Evaluation data changed while it was being read")
    if not rows:
        raise ValueError("Evaluation split is empty")
    seen_pair_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen_pair_ids:
            raise ValueError(f"row {index}: pair_id must be present and unique")
        seen_pair_ids.add(pair_id)
        if row.get("target_mode") != "assistant_behavioral_response":
            raise ValueError(f"row {index}: expected assistant_behavioral_response")
        if row.get("feedback_source") != args.feedback_source:
            raise ValueError(
                f"row {index}: expected feedback_source={args.feedback_source}; mixed sources are not accepted"
            )
        if not isinstance(row.get("challenge_family_id"), str) or not row["challenge_family_id"]:
            raise ValueError(f"row {index}: challenge_family_id is required")
        expected_statuses = (
            {AI_REVIEW_STATUS} if args.feedback_source == "ai_preference" else VALID_REVIEW_STATUSES
        )
        if row.get("review_status") not in expected_statuses:
            raise ValueError(f"row {index}: unresolved rows cannot be scored as binary preference")
        if args.evaluation_split in {"development", "frozen-holdout"} and (
            row.get("schema_version") not in {"reward-model-evaluation-pair-v0.2", "reward-model-evaluation-pair-v0.3"}
            or row.get("evaluation_only") is not True
            or row.get("evaluation_split") != args.evaluation_split
        ):
            raise ValueError(
                f"row {index}: {args.evaluation_split} requires the matching evaluation-only preference export"
            )
        if args.feedback_source == "ai_preference":
            for field in (
                "ai_label_file_sha256",
                "ai_run_manifest_sha256",
                "calibration_report_sha256",
                "judge_profile_sha256",
                "calibration_approval_actor",
                "calibration_approval_timestamp",
            ):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"row {index}: AI preference audit data is missing {field}")
        if not isinstance(row.get("prompt_origin"), str) or not row["prompt_origin"]:
            raise ValueError(f"row {index}: prompt_origin is required")
        audit_tags = row.get("audit_tags", [])
        if (
            not isinstance(audit_tags, list)
            or any(not isinstance(tag, str) or not tag for tag in audit_tags)
            or len(set(audit_tags)) != len(audit_tags)
        ):
            raise ValueError(f"row {index}: audit_tags must be unique non-empty strings")
        for lineage_key, response_key in (
            ("chosen_candidate_lineage", "chosen"),
            ("rejected_candidate_lineage", "rejected"),
        ):
            lineage = row.get(lineage_key)
            response = row.get(response_key)
            if (
                not isinstance(lineage, dict)
                or not isinstance(response, list)
                or not response
                or not isinstance(response[-1], dict)
                or not isinstance(response[-1].get("content"), str)
            ):
                raise ValueError(f"row {index}: {lineage_key} or {response_key} is invalid")
            response_hash = hashlib.sha256(
                response[-1]["content"].encode("utf-8")
            ).hexdigest()
            if lineage.get("text_sha256") != response_hash:
                raise ValueError(f"row {index}: {lineage_key} text hash mismatch")

    evaluation_source_provenance = None
    if human_evaluation_split:
        assert args.source_candidates is not None
        assert args.approval_sidecar is not None
        assert args.review_report is not None
        evaluation_source_provenance = verify_human_evaluation_provenance(
            rows,
            args.evaluation_split,
            evaluation_data_sha256,
            args.source_candidates,
            args.approval_sidecar,
            args.review_report,
        )

    evaluation_families = {row["challenge_family_id"] for row in rows}
    if args.evaluation_split == "validation":
        if evaluation_data_sha256 != training_manifest.get("validation_data_sha256"):
            raise ValueError("Validation audit data hash does not match the exact training validation split")
        independence_check = {
            "status": "validation_data_hash_match",
            "method": "exact SHA-256 match to training manifest validation_data_sha256",
            "evaluation_family_count": len(evaluation_families),
            "requested_train_family_count": len(train_families),
            "requested_validation_family_count": len(validation_families),
            "overlap_family_count": 0,
        }
    else:
        if evaluation_data_sha256 in {
            training_manifest.get("training_data_sha256"),
            training_manifest.get("validation_data_sha256"),
        }:
            raise ValueError("Non-validation audit data must differ from both training and validation files")
        reused_families = evaluation_families & (set(train_families) | set(validation_families))
        if reused_families:
            raise ValueError(
                "Audit families overlap Reward Model train/validation families: "
                f"{len(reused_families)} family ID(s)"
            )
        independence_check = {
            "status": "challenge_families_disjoint",
            "method": "challenge_family_id set disjoint from requested train and validation splits",
            "evaluation_family_count": len(evaluation_families),
            "requested_train_family_count": len(train_families),
            "requested_validation_family_count": len(validation_families),
            "overlap_family_count": 0,
        }

    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this process")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=model_revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    adapter_config = model_path / "adapter_config.json"
    if adapter_config.is_file():
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            revision=model_revision,
            num_labels=1,
            dtype=dtype,
            trust_remote_code=False,
        )
        model = PeftModel.from_pretrained(base_model, model_path, is_trainable=False)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=False,
        )
    if getattr(model.config, "num_labels", None) != 1:
        raise ValueError("Reward model must have one scalar output per sequence")
    model_config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    model_config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    model.eval()

    token_lengths: dict[tuple[int, str], int] = {}
    overlength_ids: list[str] = []
    scores_by_pair: dict[int, dict[str, float]] = defaultdict(dict)
    pending_inputs: list[tuple[int, str, list[int]]] = []

    def flush_pending() -> None:
        if not pending_inputs:
            return
        values = score_sequences(
            model,
            [sequence for _, _, sequence in pending_inputs],
            batch_size=len(pending_inputs),
            pad_token_id=tokenizer.pad_token_id,
            device=device,
            torch=torch,
        )
        for (index, response_name, _), score in zip(pending_inputs, values):
            scores_by_pair[index][response_name] = score
        pending_inputs.clear()

    for index, row in enumerate(rows):
        pair_id = str(row.get("pair_id", index))
        chosen_ids = token_ids(tokenizer, messages_for_response(row, "chosen"))
        rejected_ids = token_ids(tokenizer, messages_for_response(row, "rejected"))
        if len(chosen_ids) > max_length or len(rejected_ids) > max_length:
            overlength_ids.append(pair_id)
            continue
        token_lengths[(index, "chosen")] = len(chosen_ids)
        token_lengths[(index, "rejected")] = len(rejected_ids)
        pending_inputs.append((index, "chosen", chosen_ids))
        pending_inputs.append((index, "rejected", rejected_ids))
        if len(pending_inputs) >= args.batch_size:
            flush_pending()
    flush_pending()
    if not scores_by_pair:
        raise ValueError("Every row exceeds max-length; increase it or revise the input contract")

    scored_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if index not in scores_by_pair:
            continue
        chosen_reward = scores_by_pair[index]["chosen"]
        rejected_reward = scores_by_pair[index]["rejected"]
        margin = chosen_reward - rejected_reward
        probability = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, margin))))
        length_delta = token_lengths[(index, "chosen")] - token_lengths[(index, "rejected")]
        length_relation = "chosen_longer" if length_delta > 0 else "chosen_shorter" if length_delta < 0 else "equal_tokens"
        scored_rows.append(
            {
                "pair_id": row.get("pair_id"),
                "challenge_family_id": row.get("challenge_family_id"),
                "rubric_version": row.get("rubric_version"),
                "target_mode": row.get("target_mode"),
                "feedback_source": row.get("feedback_source"),
                "review_status": row.get("review_status"),
                "distinct_annotator_count": row.get("distinct_annotator_count"),
                "candidate_origin": row.get("candidate_origin", "unknown"),
                "prompt_origin": row.get("prompt_origin", "unknown"),
                "chosen_candidate_origin": row["chosen_candidate_lineage"].get(
                    "candidate_origin", "unknown"
                ),
                "rejected_candidate_origin": row["rejected_candidate_lineage"].get(
                    "candidate_origin", "unknown"
                ),
                "chosen_candidate_model_id": row["chosen_candidate_lineage"].get("model_id"),
                "rejected_candidate_model_id": row["rejected_candidate_lineage"].get("model_id"),
                "chosen_candidate_model_revision": row["chosen_candidate_lineage"].get("model_revision"),
                "rejected_candidate_model_revision": row["rejected_candidate_lineage"].get("model_revision"),
                "chosen_candidate_text_sha256": row["chosen_candidate_lineage"].get("text_sha256"),
                "rejected_candidate_text_sha256": row["rejected_candidate_lineage"].get("text_sha256"),
                "chosen_candidate_id": row["chosen_candidate_lineage"].get("candidate_id"),
                "rejected_candidate_id": row["rejected_candidate_lineage"].get("candidate_id"),
                "source_candidate_file_sha256": (
                    row.get("candidate_file_sha256")
                    or (
                        row.get("approval_provenance", {}).get("candidate_file_sha256")
                        if isinstance(row.get("approval_provenance"), dict)
                        else None
                    )
                ),
                "chosen_candidate_generation_config": row["chosen_candidate_lineage"].get(
                    "generation_config"
                ),
                "rejected_candidate_generation_config": row["rejected_candidate_lineage"].get(
                    "generation_config"
                ),
                "candidate_generation": row.get("candidate_generation"),
                "audit_tags": row.get("audit_tags", []),
                "chosen_reward": chosen_reward,
                "rejected_reward": rejected_reward,
                "margin": margin,
                "bt_preference_probability": probability,
                "preference_correct": margin > 0,
                "chosen_tokens": token_lengths[(index, "chosen")],
                "rejected_tokens": token_lengths[(index, "rejected")],
                "token_length_delta": length_delta,
                "length_relation": length_relation,
            }
        )

    config_path = model_path / "config.json"
    adapter_config_path = model_path / "adapter_config.json"
    config_hash = (
        sha256_file(config_path)
        if config_path.is_file()
        else sha256_file(adapter_config_path)
        if adapter_config_path.is_file()
        else None
    )
    row_path = output_path.with_suffix(output_path.suffix + ".pairs.jsonl")
    if row_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing pair scores: {row_path}")
    pair_payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in scored_rows
    ).encode("utf-8")
    report = {
        "schema_version": "reward-model-audit-v0.3",
        "status": "descriptive_audit",
        "evaluation_split": args.evaluation_split,
        "independence_check": independence_check,
        "evaluation_source_provenance": evaluation_source_provenance,
        "training_feedback_source": training_manifest.get("feedback_source"),
        "evaluation_feedback_source": args.feedback_source,
        "requested_family_ids": {
            "train": sorted(train_families),
            "validation": sorted(validation_families),
        },
        "families_after_filter": training_manifest.get("families_after_filter_when_available"),
        "data_sha256": evaluation_data_sha256,
        "rubric_versions": sorted({str(row.get("rubric_version")) for row in rows}),
        "reward_model_directory": str(model_path),
        "reward_model_config_sha256": config_hash,
        "training_run_manifest_sha256": (
            sha256_file(training_manifest_path) if training_manifest_path.is_file() else None
        ),
        "reward_model_artifacts_from_training_manifest": training_manifest.get("final_model_artifacts"),
        "base_model_id": model_id,
        "base_model_revision": model_revision,
        "max_length": max_length,
        "tokenizer_chat_template_sha256": hashlib.sha256(
            (tokenizer.chat_template or "").encode("utf-8")
        ).hexdigest(),
        "source_pairs": len(rows),
        "scored_pairs": len(scored_rows),
        "pair_scores_sha256": hashlib.sha256(pair_payload).hexdigest(),
        "overlength_pairs_excluded": len(overlength_ids),
        "overlength_pair_ids": overlength_ids,
        "overall": summarize(scored_rows),
        "slices": grouped_summaries(scored_rows),
        "interpretation_boundary": (
            "This report summarizes only the supplied evaluation feedback source. Reward is an uncalibrated proxy score; "
            "the split check verifies exact validation identity or challenge-family separation. Human development/holdout "
            "checks also verify consistency across the supplied candidate file, approval sidecar, review evidence, and "
            "evaluation rows; this does not authenticate the approver or prove that a frozen holdout stayed sequestered. "
            "Small family or tag slices are descriptive only."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_path.write_bytes(pair_payload)
    write_json(output_path, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "scored_pairs": len(scored_rows),
                "overlength_pairs_excluded": len(overlength_ids),
                "pairwise_accuracy": report["overall"]["pairwise_accuracy"],
                "report": str(output_path),
                "pair_scores": str(row_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
