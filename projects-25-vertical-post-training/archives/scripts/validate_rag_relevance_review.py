#!/usr/bin/env python3
"""Validate a returned RAG relevance review without scoring or exporting it."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REVIEW_MANIFEST_SCHEMA = "rag-relevance-review-manifest-v0.1"
REPORT_SCHEMA = "rag-relevance-review-validation-report-v0.1"
ANSWERABILITY_LABELS = {
    "answerable_from_catalog",
    "not_answerable_from_catalog",
    "insufficient_query_context",
    "uncertain",
}
RELEVANCE_LABELS = {
    "directly_supports_answer",
    "relevant_context_only",
    "irrelevant",
    "cannot_judge",
}
VERSION_LABELS = {
    "applies_at_policy_date",
    "does_not_apply_at_policy_date",
    "not_applicable_no_policy_date",
    "cannot_judge",
}
CASE_FIELDS = {
    "review_case_id",
    "catalog_answerability",
    "answerability_note",
    "reviewer_alias",
    "reviewed_at",
    "candidate_judgments",
}
CANDIDATE_FIELDS = {
    "review_document_id",
    "relevance",
    "version_applicability",
    "note",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {label} JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read {label} at {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"{label} contains a blank line at {line_number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {label} at line {line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{label} row {line_number} must be a JSON object")
        rows.append(value)
    return rows


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository; use /tmp or a private local volume.")
    return resolved


def nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def utc_timestamp(value: Any, label: str) -> str:
    value = nonempty_string(value, label)
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must include a UTC timezone")
    return value


def validate(reviewer_dir: Path, review_file: Path) -> dict[str, Any]:
    reviewer_dir = reviewer_dir.expanduser().resolve()
    if reviewer_dir == REPOSITORY_ROOT or reviewer_dir.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Keep the reviewer packet outside the Git repository")
    review_file = outside_repository(review_file, "completed review file")
    manifest_path = reviewer_dir / "manifest.json"
    packet_path = reviewer_dir / "blind-packet.json"
    template_path = reviewer_dir / "review-template.jsonl"
    instructions_path = reviewer_dir / "instructions.md"
    if review_file == template_path.resolve():
        raise ValueError("Keep the generated blank template unchanged; validate a separately filled copy")
    if not review_file.is_file():
        raise FileNotFoundError(f"Completed review file does not exist: {review_file}")

    manifest = read_json(manifest_path, "review packet manifest")
    if manifest.get("schema_version") != REVIEW_MANIFEST_SCHEMA:
        raise ValueError("Unsupported review packet manifest schema")
    if manifest.get("purpose") != "blind_manual_retrieval_relevance_review":
        raise ValueError("Unsupported review packet purpose")
    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict):
        raise ValueError("Review packet manifest is missing file hashes")
    for name, path in (
        ("blind-packet.json", packet_path),
        ("review-template.jsonl", template_path),
        ("instructions.md", instructions_path),
    ):
        if expected_files.get(name) != sha256_file(path):
            raise ValueError(f"Review packet source file hash mismatch: {name}")

    packet = read_json(packet_path, "blind packet")
    template_rows = read_jsonl(template_path, "blank template")
    reviewed_rows = read_jsonl(review_file, "completed review")
    if packet.get("schema_version") != "rag-relevance-blind-packet-v0.1":
        raise ValueError("Unsupported blind packet schema")
    if packet.get("review_status") != "pending_human_review" or packet.get("synthetic_only") is not True:
        raise ValueError("Packet is not the expected pending synthetic review")
    for gate in ("automatic_scoring", "training_eligible", "evaluation_eligible", "selection_eligible", "promotion_eligible"):
        if packet.get(gate) is not False or manifest.get(gate) is not False:
            raise ValueError(f"Packet gate {gate} must remain closed")

    packet_cases = packet.get("cases")
    if not isinstance(packet_cases, list) or len(packet_cases) != manifest.get("case_count"):
        raise ValueError("Packet case count does not match the manifest")
    if len(template_rows) != len(packet_cases) or len(reviewed_rows) != len(packet_cases):
        raise ValueError("Completed review must contain exactly one row per packet case")
    packet_by_id: dict[str, dict[str, Any]] = {}
    for case in packet_cases:
        case_id = nonempty_string(case.get("review_case_id"), "packet review_case_id")
        if case_id in packet_by_id:
            raise ValueError(f"Duplicate review_case_id in packet: {case_id}")
        packet_by_id[case_id] = case

    template_by_id = {row.get("review_case_id"): row for row in template_rows}
    reviewed_by_id = {row.get("review_case_id"): row for row in reviewed_rows}
    expected_ids = set(packet_by_id)
    if len(template_by_id) != len(template_rows) or set(template_by_id) != expected_ids:
        raise ValueError("Original blank template does not match the packet case IDs")
    if len(reviewed_by_id) != len(reviewed_rows) or set(reviewed_by_id) != expected_ids:
        raise ValueError("Completed review has missing, duplicate, or unexpected case IDs")

    aliases: set[str] = set()
    candidate_count = 0
    for case_id, packet_case in packet_by_id.items():
        blank = template_by_id[case_id]
        reviewed = reviewed_by_id[case_id]
        if set(blank) != CASE_FIELDS or set(reviewed) != CASE_FIELDS:
            raise ValueError(f"{case_id} has missing or unexpected case fields")
        if reviewed.get("review_case_id") != case_id:
            raise ValueError(f"{case_id} review ID was changed")
        alias = nonempty_string(reviewed.get("reviewer_alias"), f"{case_id} reviewer_alias")
        aliases.add(alias)
        utc_timestamp(reviewed.get("reviewed_at"), f"{case_id} reviewed_at")
        if reviewed.get("catalog_answerability") not in ANSWERABILITY_LABELS:
            raise ValueError(f"{case_id} has an unsupported catalog_answerability label")
        nonempty_string(reviewed.get("answerability_note"), f"{case_id} answerability_note")

        packet_candidates = packet_case.get("candidates")
        blank_candidates = blank.get("candidate_judgments")
        reviewed_candidates = reviewed.get("candidate_judgments")
        if not isinstance(packet_candidates, list) or not isinstance(blank_candidates, list) or not isinstance(reviewed_candidates, list):
            raise ValueError(f"{case_id} candidate_judgments must be a list")
        if len(packet_candidates) != len(blank_candidates) or len(packet_candidates) != len(reviewed_candidates):
            raise ValueError(f"{case_id} candidate count changed")
        expected_document_ids = [item.get("review_document_id") for item in packet_candidates]
        blank_document_ids = [item.get("review_document_id") for item in blank_candidates]
        reviewed_document_ids = [item.get("review_document_id") for item in reviewed_candidates]
        if blank_document_ids != expected_document_ids or reviewed_document_ids != expected_document_ids:
            raise ValueError(f"{case_id} candidate IDs or order changed")
        for blank_candidate, reviewed_candidate in zip(blank_candidates, reviewed_candidates, strict=True):
            if set(blank_candidate) != CANDIDATE_FIELDS or set(reviewed_candidate) != CANDIDATE_FIELDS:
                raise ValueError(f"{case_id} has missing or unexpected candidate fields")
            document_id = nonempty_string(reviewed_candidate.get("review_document_id"), f"{case_id} review_document_id")
            if reviewed_candidate.get("relevance") not in RELEVANCE_LABELS:
                raise ValueError(f"{case_id}/{document_id} has an unsupported relevance label")
            if reviewed_candidate.get("version_applicability") not in VERSION_LABELS:
                raise ValueError(f"{case_id}/{document_id} has an unsupported version_applicability label")
            note = reviewed_candidate.get("note")
            if not isinstance(note, str) or note != note.strip():
                raise ValueError(f"{case_id}/{document_id} note must be a trimmed string")
            if reviewed_candidate["relevance"] == "cannot_judge" or reviewed_candidate["version_applicability"] == "cannot_judge":
                nonempty_string(note, f"{case_id}/{document_id} note for cannot_judge")
            candidate_count += 1
    if len(aliases) != 1:
        raise ValueError("One completed review file must use exactly one reviewer_alias")
    if candidate_count != manifest.get("candidate_count"):
        raise ValueError("Completed review candidate count does not match the manifest")

    return {
        "schema_version": REPORT_SCHEMA,
        "status": "one_reviewer_file_structurally_validated_pending_adjudication",
        "reviewer_alias": next(iter(aliases)),
        "case_count": len(packet_cases),
        "candidate_judgment_count": candidate_count,
        "review_file_sha256": sha256_file(review_file),
        "blank_template_sha256": sha256_file(template_path),
        "blind_packet_sha256": sha256_file(packet_path),
        "review_manifest_sha256": sha256_file(manifest_path),
        "automatic_scoring": False,
        "qrels_export": False,
        "training_eligible": False,
        "evaluation_eligible": False,
        "selection_eligible": False,
        "promotion_eligible": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-dir", type=Path, required=True)
    parser.add_argument("--review-file", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        report_path = outside_repository(args.report, "validation report")
        if report_path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing report: {report_path}")
        report = validate(args.reviewer_dir, args.review_file)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
    except (FileExistsError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
