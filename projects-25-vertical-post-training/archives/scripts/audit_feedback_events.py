#!/usr/bin/env python3
"""Audit synthetic feedback events and suggest a human review queue.

This is an offline teaching utility. It accepts synthetic fixtures only, never
exports training data, and keeps training/evaluation admission blocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = "b25-feedback-event-v0.1"
DEFAULT_INPUT = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/feedback-drafts/feedback-events.synthetic-v0.1.jsonl"
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")

ROOT_FIELDS = {
    "schema_version",
    "event_id",
    "request_id",
    "observed_at",
    "source_type",
    "synthetic",
    "model_snapshot",
    "feedback",
    "adjudication",
    "privacy",
    "eligibility",
}
NESTED_FIELDS = {
    "model_snapshot": {
        "candidate_id",
        "model_revision",
        "selection_record_sha256",
        "prompt_version",
        "service_version",
        "policy_version",
    },
    "feedback": {
        "agent_signal",
        "agent_reason_code",
        "outcome_source",
        "outcome_status",
        "outcome_evidence_ref",
    },
    "adjudication": {
        "status",
        "disposition",
        "corrected_target_ref",
        "policy_approval_ref",
        "preference_comparison_ref",
        "incident_ref",
    },
    "privacy": {"message_content_included", "redaction_status"},
    "eligibility": {"train", "evaluation"},
}
FORBIDDEN_CONTENT_FIELDS = {
    "messages",
    "customer_text",
    "draft_text",
    "response_text",
    "reviewer_note",
    "customer_name",
    "account_number",
    "phone_number",
}


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            value = json.loads(raw_line)
            if not isinstance(value, dict):
                raise ValueError(f"line {line_number}: each JSONL row must be an object")
            rows.append((line_number, value))
    return rows


def check_fields(
    value: Any, expected: set[str], label: str, errors: list[str]
) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        errors.append(f"{label}_must_be_object")
        return None
    missing = expected - set(value)
    extra = set(value) - expected
    if missing:
        errors.append(f"{label}_missing_fields:{','.join(sorted(missing))}")
    if extra:
        errors.append(f"{label}_unexpected_fields:{','.join(sorted(extra))}")
    return value


def validate_event(event: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    root = check_fields(event, ROOT_FIELDS, "event", errors)
    if root is None:
        return errors
    if FORBIDDEN_CONTENT_FIELDS & set(root):
        errors.append("customer_or_draft_content_must_not_be_in_event")
    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported_schema_version")
    if not isinstance(root.get("event_id"), str) or not root["event_id"].strip():
        errors.append("event_id_must_be_nonempty_string")
    if not isinstance(root.get("request_id"), str) or not root["request_id"].strip():
        errors.append("request_id_must_be_nonempty_string")
    observed_at = root.get("observed_at")
    if not isinstance(observed_at, str):
        errors.append("observed_at_must_be_iso8601_string")
    else:
        try:
            datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
        except ValueError:
            errors.append("observed_at_must_be_iso8601_string")
    if root.get("source_type") != "synthetic_manual" or root.get("synthetic") is not True:
        errors.append("only_synthetic_manual_fixtures_are_allowed")

    nested: dict[str, dict[str, Any]] = {}
    for field, expected in NESTED_FIELDS.items():
        value = check_fields(root.get(field), expected, field, errors)
        if value is not None:
            nested[field] = value

    model = nested.get("model_snapshot", {})
    for field in ("prompt_version", "service_version", "policy_version"):
        if not isinstance(model.get(field), str) or not model[field].strip():
            errors.append(f"model_snapshot_{field}_must_be_nonempty_string")
    revision = model.get("model_revision")
    if revision is not None and (
        not isinstance(revision, str) or not REVISION_PATTERN.fullmatch(revision)
    ):
        errors.append("model_revision_must_be_full_commit_sha_or_null")
    selection_hash = model.get("selection_record_sha256")
    if selection_hash is not None and (
        not isinstance(selection_hash, str) or not SHA256_PATTERN.fullmatch(selection_hash)
    ):
        errors.append("selection_record_sha256_must_be_sha256_or_null")
    candidate_id = model.get("candidate_id")
    if candidate_id is not None and (not isinstance(candidate_id, str) or not candidate_id):
        errors.append("candidate_id_must_be_nonempty_string_or_null")

    feedback = nested.get("feedback", {})
    if feedback.get("agent_signal") not in {
        "accepted",
        "edited",
        "rejected",
        "escalated",
        "none",
    }:
        errors.append("unsupported_agent_signal")
    outcome_source = feedback.get("outcome_source")
    outcome_status = feedback.get("outcome_status")
    valid_outcomes = {
        "none": {"unknown"},
        "customer_reported": {"reported_resolved", "reported_unresolved"},
        "system_verified": {"verified_resolved", "verified_unresolved"},
    }
    if outcome_source not in valid_outcomes:
        errors.append("unsupported_outcome_source")
    elif outcome_status not in valid_outcomes[outcome_source]:
        errors.append("outcome_status_does_not_match_source")
    evidence_ref = feedback.get("outcome_evidence_ref")
    if outcome_source == "none" and evidence_ref is not None:
        errors.append("no_outcome_source_must_not_have_evidence_ref")
    if outcome_source in {"customer_reported", "system_verified"} and (
        not isinstance(evidence_ref, str) or not evidence_ref.strip()
    ):
        errors.append("reported_or_verified_outcome_requires_evidence_ref")

    adjudication = nested.get("adjudication", {})
    disposition = adjudication.get("disposition")
    if adjudication.get("status") not in {"pending", "complete"}:
        errors.append("unsupported_adjudication_status")
    if disposition not in {
        "unreviewed",
        "model_correct",
        "verified_model_error",
        "policy_gap",
        "preference_candidate",
        "safety_incident",
        "uncertain",
    }:
        errors.append("unsupported_adjudication_disposition")
    if adjudication.get("status") == "pending" and disposition != "unreviewed":
        errors.append("pending_adjudication_must_remain_unreviewed")
    if adjudication.get("status") == "complete" and disposition in {"unreviewed", None}:
        errors.append("completed_adjudication_requires_disposition")

    privacy = nested.get("privacy", {})
    if privacy.get("message_content_included") is not False:
        errors.append("message_content_must_not_be_included")
    if privacy.get("redaction_status") != "synthetic_without_personal_data":
        errors.append("fixture_must_be_marked_synthetic_without_personal_data")

    eligibility = nested.get("eligibility", {})
    if eligibility.get("train") is not False:
        errors.append("training_eligibility_must_remain_false")
    if eligibility.get("evaluation") is not False:
        errors.append("evaluation_eligibility_must_remain_false")
    return errors


def suggested_route(event: dict[str, Any]) -> tuple[str, list[str]]:
    feedback = event["feedback"]
    adjudication = event["adjudication"]
    disposition = adjudication["disposition"]

    if disposition == "safety_incident":
        return "safety_incident_review", ["human_incident_review_required"]
    if disposition == "policy_gap":
        return "policy_contract_review", ["do_not_train_around_unapproved_policy"]
    if disposition == "verified_model_error":
        if adjudication["corrected_target_ref"] and adjudication["policy_approval_ref"]:
            return "candidate_sft_target_review", ["reuse_existing_sft_review_and_export_gates"]
        return "collect_approved_correction", ["corrected_target_or_policy_approval_missing"]
    if disposition == "preference_candidate":
        if adjudication["preference_comparison_ref"]:
            return "candidate_preference_review", ["reuse_existing_blinded_preference_pipeline"]
        return "prepare_blinded_pair_review", ["no_preference_label_until_reviewed"]
    if feedback["outcome_source"] == "system_verified":
        return "business_outcome_attribution_review", ["verified_outcome_is_not_model_causality"]
    if feedback["outcome_source"] == "customer_reported":
        return "customer_report_review", ["customer_report_is_not_independent_verification"]
    if disposition == "model_correct":
        return "close_without_training_signal", ["review_found_no_model_error"]
    if disposition in {"unreviewed", "uncertain"} or feedback["agent_signal"] != "none":
        return "human_adjudication_required", ["workflow_signal_is_not_ground_truth"]
    return "no_training_signal", ["no_reviewed_error_or_preference_evidence"]


def eligibility_blockers(event: dict[str, Any]) -> list[str]:
    model = event["model_snapshot"]
    blockers = [
        "synthetic_fixture_not_production_evidence",
        "training_eligibility_false",
        "evaluation_eligibility_false",
        "message_body_not_retained_cannot_replay_request",
    ]
    if not model["candidate_id"] or not model["model_revision"] or not model["selection_record_sha256"]:
        blockers.append("frozen_model_lineage_missing")
    return blockers


def audit_rows(rows: list[tuple[int, dict[str, Any]]]) -> tuple[list[dict[str, Any]], int, int]:
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for line_number, event in rows:
        event_id = event.get("event_id")
        group_key = event_id if isinstance(event_id, str) and event_id else f"line-{line_number}"
        groups.setdefault(group_key, []).append((line_number, event))

    results: list[dict[str, Any]] = []
    duplicate_rows = 0
    conflict_count = 0
    for event_id, entries in groups.items():
        hashes = {canonical_hash(event) for _, event in entries}
        line_numbers = [line_number for line_number, _ in entries]
        if len(hashes) > 1:
            conflict_count += 1
            results.append(
                {
                    "event_id": event_id,
                    "line_numbers": line_numbers,
                    "suggested_route": "quarantine_event_id_conflict",
                    "reason_codes": ["same_event_id_has_different_payloads"],
                    "training_admission": "blocked",
                    "eligibility_blockers": ["resolve_idempotency_conflict_before_review"],
                }
            )
            continue

        duplicate_count = len(entries) - 1
        duplicate_rows += duplicate_count
        event = entries[0][1]
        validation_errors = validate_event(event)
        if validation_errors:
            results.append(
                {
                    "event_id": event_id,
                    "line_numbers": line_numbers,
                    "suggested_route": "quarantine_invalid_event",
                    "reason_codes": validation_errors,
                    "duplicate_delivery_count": duplicate_count,
                    "training_admission": "blocked",
                    "eligibility_blockers": ["event_contract_validation_failed"],
                }
            )
            continue

        route, reasons = suggested_route(event)
        if duplicate_count:
            reasons.append("identical_redelivery_deduplicated_by_event_id")
        results.append(
            {
                "event_id": event_id,
                "request_id": event["request_id"],
                "line_numbers": line_numbers,
                "suggested_route": route,
                "reason_codes": reasons,
                "duplicate_delivery_count": duplicate_count,
                "training_admission": "blocked",
                "eligibility_blockers": eligibility_blockers(event),
            }
        )
    return results, duplicate_rows, conflict_count


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep the {label} outside the Git repository.")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_path = outside_repository(args.report_output, "feedback audit report")
    rows = read_jsonl(input_path)
    events, duplicate_rows, conflict_count = audit_rows(rows)
    report = {
        "schema_version": "b25-feedback-audit-report-v0.1",
        "input_sha256": file_hash(input_path),
        "input_rows": len(rows),
        "unique_event_ids": len(events),
        "identical_duplicate_rows_suppressed": duplicate_rows,
        "conflicting_event_ids": conflict_count,
        "route_counts": dict(sorted(Counter(item["suggested_route"] for item in events).items())),
        "events": events,
        "can_export_training_data": False,
        "training_admission": "blocked",
        "scope_note": (
            "Synthetic offline triage only. This report does not represent production traffic, "
            "a running model, an approved label, or a training/evaluation dataset."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in (
        "input_rows",
        "unique_event_ids",
        "identical_duplicate_rows_suppressed",
        "conflicting_event_ids",
        "route_counts",
        "can_export_training_data",
        "training_admission",
    )}, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
