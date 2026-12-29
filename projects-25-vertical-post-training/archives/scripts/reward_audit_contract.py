"""Shared admission checks for Reward Model evaluation-source evidence."""

from __future__ import annotations

from typing import Any


FEEDBACK_SOURCES = {"human_preference", "ai_preference"}
PROVENANCE_HASH_FIELDS = (
    "candidate_file_sha256",
    "approval_sidecar_sha256",
    "review_report_sha256",
    "review_evidence_sha256",
)


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_reward_audit_evaluation_source(
    reward_audit: dict[str, Any], audit_split: str
) -> str:
    """Require human evaluation for promotion and provenance for local frozen holdouts."""
    feedback_source = reward_audit.get("evaluation_feedback_source")
    if feedback_source not in FEEDBACK_SOURCES:
        raise ValueError("Reward Model audit does not identify a supported evaluation feedback source")
    if audit_split in {"frozen-holdout", "external"} and feedback_source != "human_preference":
        raise ValueError("A frozen/external RL admission requires a human preference audit")
    if audit_split == "frozen-holdout":
        provenance = reward_audit.get("evaluation_source_provenance")
        if not isinstance(provenance, dict):
            raise ValueError("Frozen human preference audit is missing evaluation_source_provenance")
        if any(not is_sha256(provenance.get(field)) for field in PROVENANCE_HASH_FIELDS):
            raise ValueError("Frozen human preference audit has incomplete source artifact hashes")
        for field in ("verified_pair_count", "reviewer_threshold"):
            value = provenance.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"Frozen human preference audit has invalid {field}")
        if provenance.get("eligibility_key") != "heldout_eval":
            raise ValueError("Frozen human preference audit does not prove heldout_eval eligibility")
        if provenance.get("consistency_check") != "source_candidates_approval_and_review_evidence_match":
            raise ValueError("Frozen human preference audit lacks the required source consistency check")
    return feedback_source
