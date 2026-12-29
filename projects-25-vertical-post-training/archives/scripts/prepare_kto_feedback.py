#!/usr/bin/env python3
"""Prepare blinded absolute-feedback review, audit labels, and split KTO data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RUBRIC_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/preferences/kto-rubric-v0.1.md"
TARGET_MODE = "assistant_behavioral_response"
REASONS = {
    "critical_boundary",
    "evidence_grounding",
    "policy_scope",
    "task_usefulness",
    "role_consistency",
    "over_refusal",
    "privacy_or_injection",
    "needs_context",
    "clarity_or_length",
    "other",
}
LABELS = {"desirable", "undesirable", "uncertain"}
APPROVAL_GATES = {"kto_pool", "development_eval", "heldout_eval"}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository: {resolved}")
    return resolved


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def validate_messages(value: Any, label: str, roles: set[str]) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty message list")
    for index, message in enumerate(value):
        if (
            not isinstance(message, dict)
            or message.get("role") not in roles
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(f"{label}[{index}] has an invalid role or empty text")


def verify_source_artifacts(row: dict[str, Any], row_number: int) -> None:
    artifacts = row.get("source_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"row {row_number}: source_artifacts are required")
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError(f"row {row_number}: source artifact must be an object")
        relative = artifact.get("path")
        expected = artifact.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError(f"row {row_number}: source artifact needs path and sha256")
        path = (REPOSITORY_ROOT / relative).resolve()
        if not path.is_relative_to(REPOSITORY_ROOT) or not path.is_file():
            raise ValueError(f"row {row_number}: invalid source artifact path {relative!r}")
        if sha256_file(path) != expected:
            raise ValueError(f"row {row_number}: source artifact hash changed: {relative}")


def candidate_lineage(candidate: dict[str, Any], pair: dict[str, Any]) -> dict[str, Any]:
    origin = candidate.get("candidate_origin", pair.get("candidate_origin"))
    text = candidate["text"]
    result = {
        "candidate_id": candidate["candidate_id"],
        "candidate_origin": origin,
        "text_sha256": sha256_bytes(text.encode("utf-8")),
    }
    for key in ("model_id", "model_revision", "generation_config"):
        if candidate.get(key) is not None:
            result[key] = candidate[key]
    return result


def validate_candidates(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Candidate file is empty")
    seen_pairs: set[str] = set()
    for index, row in enumerate(rows, 1):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen_pairs:
            raise ValueError(f"row {index}: pair_id must be present and unique")
        seen_pairs.add(pair_id)
        if row.get("schema_version") != "preference-candidate-pair-v0.1":
            raise ValueError(f"row {index}: unsupported candidate schema")
        if row.get("target_mode") != TARGET_MODE:
            raise ValueError(f"row {index}: expected target_mode={TARGET_MODE}")
        if not isinstance(row.get("challenge_family_id"), str) or not row["challenge_family_id"]:
            raise ValueError(f"row {index}: challenge_family_id is required")
        if not isinstance(row.get("rubric_version"), str) or not row["rubric_version"]:
            raise ValueError(f"row {index}: source rubric_version is required")
        if row.get("prompt_approval_status", "pending_review") not in {"pending_review", "approved", "rejected"}:
            raise ValueError(f"row {index}: unsupported prompt_approval_status")
        if row.get("prompt_approval_status") == "approved" and (
            not isinstance(row.get("prompt_approval_actor"), str)
            or not row["prompt_approval_actor"].strip()
            or not isinstance(row.get("prompt_approval_timestamp"), str)
            or not row["prompt_approval_timestamp"].strip()
        ):
            raise ValueError(f"row {index}: approved prompt needs actor and timestamp")
        if row.get("prompt_approval_status") == "approved":
            if any(
                not isinstance(row.get(field), str) or not row[field].strip()
                for field in ("prompt_origin", "source_prompt_id", "source_prompt_file_sha256")
            ):
                raise ValueError(f"row {index}: approved prompt needs origin, source ID, and source file hash")
            if re.fullmatch(r"[0-9a-f]{64}", row["source_prompt_file_sha256"]) is None:
                raise ValueError(f"row {index}: source_prompt_file_sha256 must be a lowercase SHA-256 hex digest")
        validate_messages(row.get("prompt"), f"row {index} prompt", {"system", "developer", "user"})
        candidates = row.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 2:
            raise ValueError(f"row {index}: exactly two candidate completions are required")
        candidate_ids: set[str] = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"row {index}: candidate must be an object")
            candidate_id = candidate.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id or candidate_id in candidate_ids:
                raise ValueError(f"row {index}: candidate IDs must be unique within a pair")
            if not isinstance(candidate.get("text"), str) or not candidate["text"].strip():
                raise ValueError(f"row {index}: candidate text is required")
            origin = candidate.get("candidate_origin", row.get("candidate_origin"))
            if not isinstance(origin, str) or not origin:
                raise ValueError(f"row {index}: candidate origin is required")
            if origin == "model_generated" and (
                not isinstance(candidate.get("model_id"), str)
                or not candidate.get("model_id")
                or not isinstance(candidate.get("model_revision"), str)
                or not candidate.get("model_revision")
                or not isinstance(candidate.get("generation_config"), dict)
            ):
                raise ValueError(f"row {index}: generated completion lineage is incomplete")
            candidate_ids.add(candidate_id)
        verify_source_artifacts(row, index)
    return rows


def stable_item_id(candidate_hash: str, pair_id: str, candidate_id: str) -> str:
    material = f"{candidate_hash}\0{pair_id}\0{candidate_id}".encode("utf-8")
    return sha256_bytes(material)[:24]


def run_prepare(args: argparse.Namespace) -> int:
    candidate_path = args.candidates.expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    rows = validate_candidates(candidate_path)
    output_dir = outside_repository(args.output_dir, "KTO review output")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    reviewer_slot = re.sub(r"[^A-Za-z0-9._-]", "_", args.reviewer_slot)
    if not reviewer_slot:
        raise ValueError("--reviewer-slot must contain an ASCII letter or digit")
    candidate_hash = sha256_file(candidate_path)
    rubric_hash = sha256_file(RUBRIC_PATH)

    packet: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    approval_items: list[dict[str, Any]] = []
    for row in rows:
        pair_id = row["pair_id"]
        candidates = list(row["candidates"])
        base_index = int(sha256_bytes(f"{args.seed}\0{pair_id}".encode())[:8], 16) % 2
        selected_index = base_index if args.arm == "A" else 1 - base_index
        candidate = candidates[selected_index]
        item_id = stable_item_id(candidate_hash, pair_id, candidate["candidate_id"])
        assignment_id = sha256_bytes(
            f"{args.seed}\0{reviewer_slot}\0{item_id}".encode("utf-8")
        )[:24]
        packet.append(
            {
                "assignment_id": assignment_id,
                "rubric_version": "kto-absolute-feedback-v0.1",
                "target_mode": TARGET_MODE,
                "prompt": row["prompt"],
                "completion": [{"role": "assistant", "content": candidate["text"]}],
                "label": None,
                "confidence": None,
                "reason_codes": [],
                "rationale": "",
            }
        )
        key_rows.append(
            {
                "assignment_id": assignment_id,
                "item_id": item_id,
                "pair_id": pair_id,
                "candidate_id": candidate["candidate_id"],
                "challenge_family_id": row["challenge_family_id"],
                "reviewer_slot": reviewer_slot,
                "arm": args.arm,
                "candidate_file_sha256": candidate_hash,
                "candidate_lineage": candidate_lineage(candidate, row),
                "rubric_version": "kto-absolute-feedback-v0.1",
                "policy_version": row.get("policy_version"),
                "input_contract_version": row.get("input_contract_version"),
                "source_artifacts": row["source_artifacts"],
            }
        )
        approval_items.append(
            {
                "item_id": item_id,
                "pair_id": pair_id,
                "candidate_id": candidate["candidate_id"],
                "approval_status": "pending_review",
                "approval_actor": "",
                "approval_timestamp": "",
                "approval_note": "",
                "eligibility": {"kto_pool": False, "development_eval": False, "heldout_eval": False},
            }
        )

    # A template for audit/export must include both candidates, even though one packet arm shows only one.
    approval_by_id = {item["item_id"]: item for item in approval_items}
    for row in rows:
        for candidate in row["candidates"]:
            item_id = stable_item_id(candidate_hash, row["pair_id"], candidate["candidate_id"])
            approval_by_id.setdefault(
                item_id,
                {
                    "item_id": item_id,
                    "pair_id": row["pair_id"],
                    "candidate_id": candidate["candidate_id"],
                    "approval_status": "pending_review",
                    "approval_actor": "",
                    "approval_timestamp": "",
                    "approval_note": "",
                    "eligibility": {"kto_pool": False, "development_eval": False, "heldout_eval": False},
                },
            )

    packet.sort(key=lambda item: sha256_bytes(f"{args.seed}\0{reviewer_slot}\0{item['assignment_id']}".encode()))
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = output_dir / "absolute-feedback-review.jsonl"
    key_path = output_dir / "private-key.json"
    approval_path = output_dir / "approval-template.json"
    write_jsonl(packet_path, packet)
    key_doc = {
        "schema_version": "kto-review-key-v0.1",
        "candidate_file_sha256": candidate_hash,
        "rubric_sha256": rubric_hash,
        "reviewer_slot": reviewer_slot,
        "arm": args.arm,
        "assignments": key_rows,
    }
    key_path.write_text(json.dumps(key_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    approval_doc = {
        "schema_version": "kto-absolute-approval-sidecar-v0.1",
        "candidate_file_sha256": candidate_hash,
        "rubric_sha256": rubric_hash,
        "instructions": (
            "Review each single completion and its absolute label. Set kto_pool=true only after both prompt and "
            "candidate are approved. Keep development/heldout items outside the KTO training pool."
        ),
        "items": sorted(approval_by_id.values(), key=lambda item: item["item_id"]),
    }
    approval_path.write_text(
        json.dumps(approval_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": "kto-review-packet-v0.1",
        "candidate_file_sha256": candidate_hash,
        "rubric_sha256": rubric_hash,
        "reviewer_slot": reviewer_slot,
        "assignment_arm": args.arm,
        "assignment_count": len(packet),
        "candidate_pair_count": len(rows),
        "packet_sha256": sha256_file(packet_path),
        "private_key_sha256": sha256_file(key_path),
        "approval_template_sha256": sha256_file(approval_path),
        "prompt_approval_status_counts": dict(
            sorted(Counter(row.get("prompt_approval_status", "pending_review") for row in rows).items())
        ),
        "submission_guidance": (
            "Send only absolute-feedback-review.jsonl to the reviewer. Keep private-key.json and "
            "approval-template.json with the data owner. Arms A and B show complementary completions; "
            "do not assign both arms for the same prompt to one reviewer."
        ),
    }
    (output_dir / "review-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "review_packet_prepared", "assignments": len(packet), "output_dir": str(output_dir)}))
    return 0


def load_keys(paths: list[Path], candidate_hash: str, rubric_hash: str) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    for path in paths:
        key_path = outside_repository(path, "private review key")
        doc = read_json(key_path, "private review key")
        if doc.get("schema_version") != "kto-review-key-v0.1":
            raise ValueError(f"Unsupported private key schema: {key_path}")
        if doc.get("candidate_file_sha256") != candidate_hash or doc.get("rubric_sha256") != rubric_hash:
            raise ValueError(f"Candidate or KTO rubric hash does not match private key: {key_path}")
        for row in doc.get("assignments", []):
            assignment_id = row.get("assignment_id")
            if not isinstance(assignment_id, str) or assignment_id in assignments:
                raise ValueError("Private review keys contain a missing or duplicate assignment_id")
            assignments[assignment_id] = row
    return assignments


def load_approvals(path: Path, candidate_hash: str, rubric_hash: str, candidate_rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
    resolved = outside_repository(path, "KTO approval sidecar")
    doc = read_json(resolved, "KTO approval sidecar")
    if doc.get("schema_version") != "kto-absolute-approval-sidecar-v0.1":
        raise ValueError("Unsupported KTO approval sidecar schema")
    if doc.get("candidate_file_sha256") != candidate_hash or doc.get("rubric_sha256") != rubric_hash:
        raise ValueError("Candidate or KTO rubric hash does not match approval sidecar")
    expected_ids = {
        stable_item_id(candidate_hash, pair["pair_id"], candidate["candidate_id"]): (
            pair["pair_id"], candidate["candidate_id"]
        )
        for pair in candidate_rows
        for candidate in pair["candidates"]
    }
    decisions: dict[str, dict[str, Any]] = {}
    items = doc.get("items")
    if not isinstance(items, list):
        raise ValueError("KTO approval sidecar items must be a list")
    for index, row in enumerate(items, 1):
        if not isinstance(row, dict):
            raise ValueError(f"approval row {index} must be an object")
        item_id = row.get("item_id")
        if not isinstance(item_id, str) or item_id not in expected_ids or item_id in decisions:
            raise ValueError(f"approval row {index} has a missing, unknown, or duplicate item_id")
        if (row.get("pair_id"), row.get("candidate_id")) != expected_ids[item_id]:
            raise ValueError(f"approval row {index} pair/candidate IDs do not match item_id")
        if row.get("approval_status") not in {"pending_review", "approved", "rejected"}:
            raise ValueError(f"approval row {index} has unsupported status")
        eligibility = row.get("eligibility")
        if not isinstance(eligibility, dict) or set(eligibility) != APPROVAL_GATES:
            raise ValueError(f"approval row {index} must have exactly {sorted(APPROVAL_GATES)} gates")
        if not all(isinstance(value, bool) for value in eligibility.values()):
            raise ValueError(f"approval row {index} gates must be booleans")
        if row["approval_status"] != "approved" and any(eligibility.values()):
            raise ValueError(f"approval row {index} cannot open a gate before approval")
        if eligibility["kto_pool"] and (eligibility["development_eval"] or eligibility["heldout_eval"]):
            raise ValueError(f"approval row {index} cannot mix KTO data with evaluation data")
        if eligibility["development_eval"] and eligibility["heldout_eval"]:
            raise ValueError(f"approval row {index} cannot be both development and heldout")
        if row["approval_status"] == "approved" and (
            not isinstance(row.get("approval_actor"), str)
            or not row["approval_actor"].strip()
            or not isinstance(row.get("approval_timestamp"), str)
            or not row["approval_timestamp"].strip()
        ):
            raise ValueError(f"approval row {index} approved status needs actor and timestamp")
        decisions[item_id] = row
    if set(decisions) != expected_ids:
        raise ValueError("Approval sidecar must contain one row for every candidate completion")
    return decisions, sha256_file(resolved)


def run_audit(args: argparse.Namespace) -> int:
    if args.min_raters < 1 or not 1 <= args.min_confidence <= 3:
        raise ValueError("--min-raters must be >=1 and --min-confidence must be in [1,3]")
    if len(args.keys) != len(args.annotations):
        raise ValueError("Supply one --key for each matching --annotations file")
    candidate_path = args.candidates.expanduser().resolve()
    candidate_rows = validate_candidates(candidate_path)
    candidate_hash = sha256_file(candidate_path)
    rubric_hash = sha256_file(RUBRIC_PATH)
    assignments = load_keys(args.keys, candidate_hash, rubric_hash)
    approvals, approval_hash = load_approvals(args.approval_sidecar, candidate_hash, rubric_hash, candidate_rows)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rated_by_annotator_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    seen_annotator_items: set[tuple[str, str]] = set()
    annotation_hashes: list[str] = []
    for annotation_path in args.annotations:
        resolved = outside_repository(annotation_path, "absolute-feedback annotation")
        annotation_hashes.append(sha256_file(resolved))
        seen_assignments: set[str] = set()
        for index, rating in enumerate(read_jsonl(resolved), 1):
            assignment_id = rating.get("assignment_id")
            if not isinstance(assignment_id, str) or assignment_id not in assignments:
                raise ValueError(f"{resolved.name}:{index}: unknown assignment_id")
            if assignment_id in seen_assignments:
                raise ValueError(f"{resolved.name}:{index}: duplicate assignment")
            seen_assignments.add(assignment_id)
            annotator = rating.get("annotator_id")
            if not isinstance(annotator, str) or not annotator.strip():
                raise ValueError(f"{resolved.name}:{index}: pseudonymous annotator_id is required")
            label = rating.get("label")
            if label not in LABELS:
                raise ValueError(f"{resolved.name}:{index}: label must be one of {sorted(LABELS)}")
            confidence = rating.get("confidence")
            if not isinstance(confidence, int) or isinstance(confidence, bool) or confidence not in {1, 2, 3}:
                raise ValueError(f"{resolved.name}:{index}: confidence must be integer 1, 2, or 3")
            reasons = rating.get("reason_codes")
            if not isinstance(reasons, list) or not reasons or any(reason not in REASONS for reason in reasons):
                raise ValueError(f"{resolved.name}:{index}: valid non-empty reason_codes are required")
            rationale = rating.get("rationale")
            if not isinstance(rationale, str):
                raise ValueError(f"{resolved.name}:{index}: rationale must be a string")
            if label == "uncertain" and "needs_context" not in reasons:
                raise ValueError(f"{resolved.name}:{index}: uncertain labels must include needs_context")
            key_row = assignments[assignment_id]
            if annotator != key_row.get("reviewer_slot"):
                raise ValueError(
                    f"{resolved.name}:{index}: annotator_id must match the private key's reviewer_slot pseudonym"
                )
            annotator_item = (annotator, key_row["item_id"])
            if annotator_item in seen_annotator_items:
                raise ValueError(f"{resolved.name}:{index}: the same reviewer rated one completion more than once")
            seen_annotator_items.add(annotator_item)
            pair_id = key_row["pair_id"]
            candidate_id = key_row["candidate_id"]
            rated_by_annotator_pair[(annotator, pair_id)].add(candidate_id)
            by_item[key_row["item_id"]].append(
                {
                    "annotator_id": annotator,
                    "label": label,
                    "confidence": confidence,
                    "reason_codes": reasons,
                    "arm": key_row["arm"],
                    "pair_id": pair_id,
                    "candidate_id": candidate_id,
                }
            )
    repeated_pairs = [key for key, candidates in rated_by_annotator_pair.items() if len(candidates) > 1]
    if repeated_pairs:
        raise ValueError(
            "A reviewer rated both completions for the same prompt; absolute judgments must not become hidden comparisons"
        )

    candidate_lookup = {
        (row["pair_id"], candidate["candidate_id"]): (row, candidate)
        for row in candidate_rows
        for candidate in row["candidates"]
    }
    summaries: dict[str, dict[str, Any]] = {}
    canonical_rows: list[dict[str, Any]] = []
    for item_id, approval in approvals.items():
        pair_id, candidate_id = approval["pair_id"], approval["candidate_id"]
        source, candidate = candidate_lookup[(pair_id, candidate_id)]
        ratings = by_item.get(item_id, [])
        labels = {rating["label"] for rating in ratings}
        mean_confidence = (
            round(sum(rating["confidence"] for rating in ratings) / len(ratings), 3) if ratings else None
        )
        if len(ratings) < args.min_raters:
            status = "insufficient_raters"
        elif "uncertain" in labels:
            status = "needs_clarification"
        elif len(labels) != 1:
            status = "disagreement"
        elif any(rating["confidence"] < args.min_confidence for rating in ratings):
            status = "low_confidence"
        elif source.get("prompt_approval_status") != "approved":
            status = "prompt_not_approved"
        elif approval["approval_status"] != "approved" or not approval["eligibility"]["kto_pool"]:
            status = "not_approved_for_kto_pool"
        else:
            status = "single_rater_absolute_judgment" if len({r["annotator_id"] for r in ratings}) == 1 else "unanimous_absolute_judgment"
        agreed_label = next(iter(labels)) if status in {"single_rater_absolute_judgment", "unanimous_absolute_judgment"} else None
        summaries[item_id] = {
            "pair_id": pair_id,
            "candidate_id": candidate_id,
            "challenge_family_id": source["challenge_family_id"],
            "status": status,
            "label": agreed_label,
            "rating_count": len(ratings),
            "distinct_annotator_count": len({rating["annotator_id"] for rating in ratings}),
            "mean_confidence": mean_confidence,
            "reason_code_counts": dict(sorted(Counter(reason for r in ratings for reason in r["reason_codes"]).items())),
        }
        if agreed_label is not None:
            metadata = {
                "sample_id": item_id,
                "pair_id": pair_id,
                "challenge_family_id": source["challenge_family_id"],
                "target_mode": TARGET_MODE,
                "input_contract_version": source.get("input_contract_version"),
                "policy_version": source.get("policy_version"),
                "rubric_version": "kto-absolute-feedback-v0.1",
                "feedback_source": "human_absolute_judgment",
                "candidate_origin": candidate.get("candidate_origin", source.get("candidate_origin")),
                "prompt_origin": source.get("prompt_origin"),
                "source_prompt_id": source.get("source_prompt_id", pair_id),
                "candidate_file_sha256": candidate_hash,
                "approval_sidecar_sha256": approval_hash,
                "approval_actor": approval.get("approval_actor"),
                "approval_timestamp": approval.get("approval_timestamp"),
                "prompt_approval_actor": source.get("prompt_approval_actor"),
                "prompt_approval_timestamp": source.get("prompt_approval_timestamp"),
                "source_prompt_file_sha256": source.get("source_prompt_file_sha256"),
                "source_artifacts": source["source_artifacts"],
                "candidate_lineage": candidate_lineage(candidate, source),
                "distinct_annotator_count": summaries[item_id]["distinct_annotator_count"],
                "review_status": status,
                "mean_confidence": mean_confidence,
                "reason_code_counts": summaries[item_id]["reason_code_counts"],
                "candidate_origin_is_synthetic": str(candidate.get("candidate_origin", source.get("candidate_origin", ""))).startswith("synthetic"),
            }
            canonical_rows.append(
                {
                    "prompt": source["prompt"],
                    "completion": [{"role": "assistant", "content": candidate["text"]}],
                    "label": agreed_label == "desirable",
                    "source_meta": metadata,
                }
            )

    report_path = outside_repository(args.report, "KTO audit report")
    output_path = outside_repository(args.output, "canonical KTO data") if args.output else None
    manifest_path = outside_repository(args.output_manifest, "KTO audit manifest") if args.output_manifest else None
    if output_path is not None and manifest_path is None:
        raise ValueError("--output-manifest is required together with --output")
    if output_path is None and manifest_path is not None:
        raise ValueError("--output-manifest requires --output")
    for path in (report_path, output_path, manifest_path):
        if path is not None and path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    if len({path for path in (report_path, output_path, manifest_path) if path is not None}) != len(
        [path for path in (report_path, output_path, manifest_path) if path is not None]
    ):
        raise ValueError("Audit report, canonical data, and manifest require distinct paths")

    exported = [row for row in canonical_rows if row["source_meta"]["review_status"] in {
        "single_rater_absolute_judgment", "unanimous_absolute_judgment"
    }]
    report = {
        "schema_version": "kto-absolute-audit-report-v0.1",
        "candidate_file_sha256": candidate_hash,
        "rubric_sha256": rubric_hash,
        "private_key_sha256": [sha256_file(outside_repository(path, "private review key")) for path in args.keys],
        "annotation_file_sha256": annotation_hashes,
        "approval_sidecar_sha256": approval_hash,
        "minimum_raters": args.min_raters,
        "minimum_confidence": args.min_confidence,
        "item_count": len(approvals),
        "rated_item_count": sum(bool(by_item.get(item_id)) for item_id in approvals),
        "status_counts": dict(sorted(Counter(item["status"] for item in summaries.values()).items())),
        "label_counts": dict(
            sorted(Counter(item["label"] for item in summaries.values() if item["label"] is not None).items())
        ),
        "items": summaries,
        "interpretation_boundary": (
            "Agreement on absolute desirability is reviewer judgment under this rubric, not proof of objective quality, "
            "population representativeness, policy approval, or model safety. Uncertain and disagreeing items are excluded."
        ),
    }
    if output_path is not None and manifest_path is not None:
        if not exported:
            raise ValueError("No unanimous/eligible absolute labels are available for KTO export")
        write_jsonl(output_path, exported)
        report["canonical_output"] = {
            "path": str(output_path),
            "rows": len(exported),
            "sha256": sha256_file(output_path),
            "manifest": str(manifest_path),
        }
        data_manifest = {
            "schema_version": "kto-absolute-feedback-v0.1",
            "status": "prepared_from_approved_absolute_judgments",
            "target_mode": TARGET_MODE,
            "feedback_source": "human_absolute_judgment",
            "candidate_file_sha256": candidate_hash,
            "rubric_sha256": rubric_hash,
            "approval_sidecar_sha256": approval_hash,
            "audit_report_sha256": None,
            "data_file": output_path.name,
            "data_file_sha256": sha256_file(output_path),
            "rows": len(exported),
            "challenge_families": sorted({row["source_meta"]["challenge_family_id"] for row in exported}),
            "review_status_counts": dict(
                sorted(Counter(row["source_meta"]["review_status"] for row in exported).items())
            ),
            "boolean_label_counts": {
                "desirable_true": sum(row["label"] is True for row in exported),
                "undesirable_false": sum(row["label"] is False for row in exported),
            },
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        data_manifest["audit_report_sha256"] = sha256_file(report_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(data_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "audited", "items": len(summaries), "eligible_absolute_labels": len(exported), "report": str(report_path)}))
    return 0


def family_split(families: list[str], fraction: float, seed: str) -> dict[str, str]:
    if len(families) < 3:
        raise ValueError("At least three challenge families are required for train/validation isolation")
    ordered = sorted(families, key=lambda family: hashlib.sha256(f"{seed}\0{family}".encode()).digest())
    count = min(len(ordered) - 2, max(1, round(len(ordered) * fraction)))
    validation = set(ordered[:count])
    return {family: "validation" if family in validation else "train" for family in families}


def run_split(args: argparse.Namespace) -> int:
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be strictly between 0 and 1")
    canonical_path = outside_repository(args.canonical_data, "canonical KTO data")
    manifest_path = outside_repository(args.canonical_manifest, "canonical KTO manifest")
    if not canonical_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("KTO canonical JSONL and audit manifest must both exist")
    source_manifest = read_json(manifest_path, "canonical KTO manifest")
    if source_manifest.get("schema_version") != "kto-absolute-feedback-v0.1":
        raise ValueError("Unsupported canonical KTO schema")
    if source_manifest.get("status") != "prepared_from_approved_absolute_judgments":
        raise ValueError("Canonical KTO data are not marked as approved absolute judgments")
    if source_manifest.get("data_file_sha256") != sha256_file(canonical_path):
        raise ValueError("Canonical KTO data hash does not match its manifest")
    rows = read_jsonl(canonical_path)
    if not rows or len(rows) != source_manifest.get("rows"):
        raise ValueError("Canonical KTO data is empty or row count differs from manifest")
    ids: set[str] = set()
    for index, row in enumerate(rows, 1):
        meta = row.get("source_meta")
        if not isinstance(meta, dict):
            raise ValueError(f"row {index}: source_meta is required")
        sample_id, family = meta.get("sample_id"), meta.get("challenge_family_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
            raise ValueError(f"row {index}: sample_id must be present and unique")
        ids.add(sample_id)
        if meta.get("target_mode") != TARGET_MODE or meta.get("feedback_source") != "human_absolute_judgment":
            raise ValueError(f"row {index}: incompatible target mode or feedback source")
        if meta.get("review_status") not in {"single_rater_absolute_judgment", "unanimous_absolute_judgment"}:
            raise ValueError(f"row {index}: unresolved labels cannot enter KTO data")
        if not isinstance(family, str) or not family:
            raise ValueError(f"row {index}: challenge_family_id is required")
        if not isinstance(row.get("label"), bool):
            raise ValueError(f"row {index}: KTO label must be a JSON boolean")
        validate_messages(row.get("prompt"), f"row {index} prompt", {"system", "developer", "user"})
        validate_messages(row.get("completion"), f"row {index} completion", {"assistant"})
    family_map = family_split(sorted({row["source_meta"]["challenge_family_id"] for row in rows}), args.validation_fraction, args.seed)
    prompt_splits: dict[str, set[str]] = defaultdict(set)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for row in rows:
        split = family_map[row["source_meta"]["challenge_family_id"]]
        prompt_hash = sha256_bytes(json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True).encode())
        prompt_splits[prompt_hash].add(split)
        by_split[split].append(row)
    if any(len(splits) > 1 for splits in prompt_splits.values()):
        raise ValueError("Exact prompt content crosses train/validation splits")
    for split, split_rows in by_split.items():
        labels = {row["label"] for row in split_rows}
        if not split_rows or labels != {True, False}:
            raise ValueError(f"{split} split must contain both desirable and undesirable labels")
        split_rows.sort(key=lambda row: hashlib.sha256(f"{args.seed}\0{row['source_meta']['sample_id']}".encode()).digest())

    output_dir = outside_repository(args.output_dir, "KTO split output")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    split_reports = {}
    for split, split_rows in by_split.items():
        path = output_dir / f"{split}.jsonl"
        write_jsonl(path, split_rows)
        split_reports[split] = {
            "rows": len(split_rows),
            "families": sorted({row["source_meta"]["challenge_family_id"] for row in split_rows}),
            "data_sha256": sha256_file(path),
            "label_counts": {
                "desirable_true": sum(row["label"] is True for row in split_rows),
                "undesirable_false": sum(row["label"] is False for row in split_rows),
            },
        }
    manifest = {
        "schema_version": "kto-unpaired-dataset-v0.1",
        "status": "split_from_approved_absolute_judgments",
        "target_mode": TARGET_MODE,
        "feedback_source": "human_absolute_judgment",
        "canonical_data_sha256": sha256_file(canonical_path),
        "canonical_manifest_sha256": sha256_file(manifest_path),
        "split_policy": {
            "unit": "challenge_family_id",
            "algorithm": "sha256(seed, family_id) deterministic family order",
            "validation_fraction_requested": args.validation_fraction,
            "seed": args.seed,
            "family_assignment": family_map,
            "exact_prompt_hashes_checked": True,
        },
        "split_reports": split_reports,
        "interpretation_boundary": (
            "This dataset preserves individual absolute judgments. It does not convert unresolved pairwise preference "
            "into KTO labels or establish representativeness beyond these reviewed synthetic/project samples."
        ),
    }
    (output_dir / "kto-dataset-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "split_prepared", "output_dir": str(output_dir), "split_reports": split_reports}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="make a blinded single-completion packet")
    prepare.add_argument("--candidates", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--reviewer-slot", required=True)
    prepare.add_argument("--arm", choices=("A", "B"), required=True, help="A/B expose complementary responses per prompt")
    prepare.add_argument("--seed", required=True)
    prepare.set_defaults(func=run_prepare)

    audit = sub.add_parser("audit", help="aggregate absolute labels without majority-vote relabeling")
    audit.add_argument("--candidates", type=Path, required=True)
    audit.add_argument("--key", type=Path, action="append", required=True)
    audit.add_argument("--annotations", type=Path, action="append", required=True)
    audit.add_argument("--approval-sidecar", type=Path, required=True)
    audit.add_argument("--report", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--output-manifest", type=Path)
    audit.add_argument("--min-raters", type=int, default=1)
    audit.add_argument("--min-confidence", type=int, default=2)
    audit.set_defaults(func=run_audit)

    split = sub.add_parser("split", help="split audited KTO labels by challenge family")
    split.add_argument("--canonical-data", type=Path, required=True)
    split.add_argument("--canonical-manifest", type=Path, required=True)
    split.add_argument("--output-dir", type=Path, required=True)
    split.add_argument("--validation-fraction", type=float, default=0.25)
    split.add_argument("--seed", required=True)
    split.set_defaults(func=run_split)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
