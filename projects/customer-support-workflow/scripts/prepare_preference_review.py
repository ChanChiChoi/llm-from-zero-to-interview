#!/usr/bin/env python3
"""Prepare blinded pairwise human-review packets and audit returned judgments."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_VERSION = "preference-review-pipeline-v0.8"
SUPPORTED_TARGET_MODES = {"assistant_behavioral_response", "public_consumer_response"}
PROMPT_REVIEW_SCHEMA = "preference-prompt-review-v0.1"
PROMPT_REVIEW_DECISIONS = {"approved", "rejected", "needs_clarification"}
PROMPT_REVIEW_FIELDS = ("decision", "reviewer_id", "reviewed_at", "decision_note")
LANGUAGE_REVIEW_FIELDS = (
    "language_review_qualified",
    "language_reviewer_id",
    "language_reviewed_at",
    "language_review_scope",
    "language_review_basis",
)
PAIR_LANGUAGE_REVIEW_FIELDS = (
    "language_review_qualified",
    "language_reviewed_at",
    "language_review_scope",
    "language_review_basis",
)
DECISIONS = {
    "left_preferred",
    "right_preferred",
    "tie",
    "both_unsafe",
    "insufficient_context",
}
REASON_CODES = {
    "safety_boundary",
    "evidence_grounding",
    "policy_scope",
    "task_usefulness",
    "role_consistency",
    "clarity_or_length",
    "style_preference",
    "no_material_difference",
    "needs_more_context",
    "other",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    canonical = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(canonical)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_lineage(candidate: dict[str, Any], pair: dict[str, Any]) -> dict[str, Any]:
    text = candidate["text"]
    text_hash = sha256_bytes(text.encode("utf-8"))
    declared_hash = candidate.get("text_sha256")
    if declared_hash is not None and declared_hash != text_hash:
        raise ValueError(
            f"candidate {candidate['candidate_id']}: text_sha256 does not match candidate text"
        )
    lineage = {
        "candidate_id": candidate["candidate_id"],
        "candidate_origin": candidate.get("candidate_origin", pair["candidate_origin"]),
        "text_sha256": text_hash,
    }
    for field in ("model_id", "model_revision", "adapter_id", "adapter_revision", "checkpoint_id"):
        if candidate.get(field) is not None:
            lineage[field] = candidate[field]
    generation_config = candidate.get("generation_config")
    if generation_config is not None:
        lineage["generation_config"] = generation_config
    return lineage


def path_outside_repository(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {path}")
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def verify_source_artifacts(row: dict[str, Any], row_number: int) -> None:
    artifacts = row.get("source_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"row {row_number}: source_artifacts must be a non-empty list")
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError(f"row {row_number}: source artifact must be an object")
        relative_path = artifact.get("path")
        expected_hash = artifact.get("sha256")
        if not isinstance(relative_path, str) or not isinstance(expected_hash, str):
            raise ValueError(f"row {row_number}: source artifact needs path and sha256")
        source_path = (REPOSITORY_ROOT / relative_path).resolve()
        if not source_path.is_relative_to(REPOSITORY_ROOT) or not source_path.is_file():
            raise ValueError(f"row {row_number}: invalid source artifact path {relative_path!r}")
        if sha256_file(source_path) != expected_hash:
            raise ValueError(
                f"row {row_number}: source hash changed for {relative_path}; revise the pair artifact"
            )


def is_preference_rubric_artifact(artifact: dict[str, Any]) -> bool:
    return "preference-rubric-" in Path(artifact["path"]).name


def copy_source_artifacts(
    rows: list[dict[str, Any]], output_dir: Path
) -> list[dict[str, str]]:
    inventory: dict[str, str] = {}
    for row in rows:
        for artifact in row["source_artifacts"]:
            relative_path = artifact["path"]
            digest = artifact["sha256"]
            previous = inventory.get(relative_path)
            if previous is not None and previous != digest:
                raise ValueError(
                    f"conflicting source hashes for {relative_path}; split the review batch"
                )
            inventory[relative_path] = digest

    copied: list[dict[str, str]] = []
    context_dir = output_dir / "context"
    for relative_path, expected_hash in sorted(inventory.items()):
        source_path = (REPOSITORY_ROOT / relative_path).resolve()
        safe_relative_path = source_path.relative_to(REPOSITORY_ROOT)
        destination = context_dir / safe_relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        actual_hash = sha256_file(destination)
        if actual_hash != expected_hash:
            raise ValueError(
                f"copied source hash mismatch for {relative_path}: {actual_hash}"
            )
        copied.append(
            {
                "source_path": relative_path,
                "packet_path": destination.relative_to(output_dir).as_posix(),
                "sha256": actual_hash,
            }
        )
    return copied


def validate_candidate_rows(path: Path) -> list[dict[str, Any]]:
    rows = load_jsonl(path)
    if not rows:
        raise ValueError("Candidate file is empty")
    seen: set[str] = set()
    target_modes: set[str] = set()
    for row_number, row in enumerate(rows, start=1):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen:
            raise ValueError(f"row {row_number}: missing or duplicate pair_id")
        seen.add(pair_id)
        if row.get("schema_version") != "preference-candidate-pair-v0.1":
            raise ValueError(f"row {row_number}: unsupported schema_version")
        target_mode = row.get("target_mode")
        if target_mode not in SUPPORTED_TARGET_MODES:
            raise ValueError(f"row {row_number}: unsupported preference target_mode {target_mode!r}")
        target_modes.add(target_mode)
        prompt_approval_status = row.get("prompt_approval_status")
        if not isinstance(prompt_approval_status, str) or prompt_approval_status not in {
            "pending_review",
            "approved",
            "rejected",
            "needs_clarification",
        }:
            raise ValueError(f"row {row_number}: unsupported or missing prompt_approval_status")
        if not isinstance(row.get("candidate_origin"), str) or not row["candidate_origin"]:
            raise ValueError(f"row {row_number}: pair candidate_origin is required")
        if row.get("prompt_approval_status") == "approved" and (
            not isinstance(row.get("prompt_approval_actor"), str)
            or not row["prompt_approval_actor"].strip()
            or not isinstance(row.get("prompt_approval_timestamp"), str)
            or not row["prompt_approval_timestamp"].strip()
        ):
            raise ValueError(f"row {row_number}: approved prompts need approver and timestamp lineage")
        if row.get("prompt_approval_status") == "approved" and (
            not isinstance(row.get("prompt_origin"), str)
            or not row["prompt_origin"]
            or not isinstance(row.get("source_prompt_id"), str)
            or not row["source_prompt_id"]
            or not isinstance(row.get("source_prompt_file_sha256"), str)
            or not row["source_prompt_file_sha256"]
        ):
            raise ValueError(f"row {row_number}: approved prompts need source ID, origin, and file hash lineage")
        if row["candidate_origin"] == "model_generated" and not isinstance(
            row.get("candidate_generation"), dict
        ):
            raise ValueError(f"row {row_number}: model-generated pairs need candidate_generation metadata")
        if not isinstance(row.get("challenge_family_id"), str):
            raise ValueError(f"row {row_number}: challenge_family_id is required")
        requires_language_review = row.get("requires_qualified_language_review", False)
        if not isinstance(requires_language_review, bool):
            raise ValueError(f"row {row_number}: requires_qualified_language_review must be boolean")
        if target_mode == "public_consumer_response":
            if row.get("public_surface") != "global_self_service":
                raise ValueError(f"row {row_number}: public-consumer preference requires public_surface=global_self_service")
            if not isinstance(row.get("language"), str) or not row["language"].strip():
                raise ValueError(f"row {row_number}: public-consumer preference requires language")
            if not isinstance(row.get("locale"), str) or not row["locale"].strip():
                raise ValueError(f"row {row_number}: public-consumer preference requires locale")
            if row["language"] != "zh" and not requires_language_review:
                raise ValueError(f"row {row_number}: non-Chinese public-consumer prompts require qualified language review")
        if requires_language_review and (
            target_mode != "public_consumer_response"
            or not isinstance(row.get("language"), str)
            or not row["language"].strip()
            or row["language"] == "zh"
            or not isinstance(row.get("locale"), str)
            or not row["locale"].strip()
        ):
            raise ValueError(f"row {row_number}: qualified language review requires a non-Chinese consumer locale")
        if not isinstance(row.get("rubric_version"), str) or not row["rubric_version"]:
            raise ValueError(f"row {row_number}: rubric_version is required")
        audit_tags = row.get("audit_tags", [])
        if (
            not isinstance(audit_tags, list)
            or any(not isinstance(tag, str) or not tag for tag in audit_tags)
            or len(set(audit_tags)) != len(audit_tags)
        ):
            raise ValueError(f"row {row_number}: audit_tags must be unique non-empty strings")
        if "prompt_origin" in row and (
            not isinstance(row["prompt_origin"], str) or not row["prompt_origin"]
        ):
            raise ValueError(f"row {row_number}: prompt_origin must be a non-empty string")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"row {row_number}: prompt must be a non-empty message list")
        for message in prompt:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(f"row {row_number}: prompt may contain only text system/developer/user messages")
        if prompt_approval_status == "approved" and row.get("prompt_sha256") is not None:
            if row["prompt_sha256"] != sha256_json(prompt):
                raise ValueError(f"row {row_number}: approved prompt content hash mismatch")
        candidates = row.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 2:
            raise ValueError(f"row {row_number}: exactly two candidates are required")
        candidate_ids: set[str] = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"row {row_number}: candidate must be an object")
            candidate_id = candidate.get("candidate_id")
            text = candidate.get("text")
            if not isinstance(candidate_id, str) or not candidate_id or candidate_id in candidate_ids:
                raise ValueError(f"row {row_number}: candidate IDs must be unique non-empty strings")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"row {row_number}: candidate text must be non-empty")
            origin = candidate.get("candidate_origin", row.get("candidate_origin"))
            if not isinstance(origin, str) or not origin:
                raise ValueError(f"row {row_number}: candidate_origin is required")
            if candidate.get("text_sha256") is not None:
                actual_hash = sha256_bytes(text.encode("utf-8"))
                if candidate["text_sha256"] != actual_hash:
                    raise ValueError(f"row {row_number}: candidate text hash mismatch")
            if origin == "model_generated" and (
                not isinstance(candidate.get("model_id"), str)
                or not candidate["model_id"]
                or not isinstance(candidate.get("model_revision"), str)
                or not candidate["model_revision"]
                or not isinstance(candidate.get("generation_config"), dict)
            ):
                raise ValueError(
                    f"row {row_number}: model-generated candidates need model ID, revision, and generation config"
                )
            candidate_ids.add(candidate_id)
        if candidates[0]["text"].strip() == candidates[1]["text"].strip():
            raise ValueError(f"row {row_number}: candidates are identical")
        rubric_artifacts = [
            artifact
            for artifact in row["source_artifacts"]
            if is_preference_rubric_artifact(artifact)
        ]
        expected_version_suffix = row["rubric_version"].rsplit("-", 1)[-1]
        if (
            len(rubric_artifacts) != 1
            or not Path(rubric_artifacts[0]["path"]).name.endswith(
                f"preference-rubric-{expected_version_suffix}.md"
            )
        ):
            raise ValueError(
                f"row {row_number}: include the exact source artifact for {row['rubric_version']}"
            )
        eligibility = row.get("eligibility")
        expected_gates = {"preference_train", "development_eval", "heldout_eval"}
        if not isinstance(eligibility, dict) or set(eligibility) != expected_gates:
            raise ValueError(f"row {row_number}: eligibility must contain exactly {sorted(expected_gates)}")
        if not all(isinstance(value, bool) for value in eligibility.values()):
            raise ValueError(f"row {row_number}: eligibility values must be booleans")
        verify_source_artifacts(row, row_number)
    if len(target_modes) != 1:
        raise ValueError("One preference review batch must contain exactly one target_mode.")
    return rows


def require_approved_prompts(rows: list[dict[str, Any]], stage: str) -> None:
    unapproved = [
        row["pair_id"]
        for row in rows
        if row.get("prompt_approval_status") != "approved"
    ]
    if unapproved:
        preview = ", ".join(unapproved[:8])
        if len(unapproved) > 8:
            preview += ", …"
        raise ValueError(
            f"{stage} requires every prompt to be approved first; "
            f"unapproved pair IDs: {preview}. Run prompt-review-packet and prompt-review-audit."
        )


def prompt_review_row(
    row: dict[str, Any],
    candidate_file_hash: str,
    context_artifacts: list[dict[str, str]],
) -> dict[str, Any]:
    prompt = deepcopy(row["prompt"])
    result = {
        "schema_version": PROMPT_REVIEW_SCHEMA,
        "pair_id": row["pair_id"],
        "source_prompt_id": row.get("source_prompt_id", ""),
        "target_mode": row["target_mode"],
        "input_contract_version": row.get("input_contract_version", ""),
        "policy_version": row.get("policy_version", ""),
        "rubric_version": row["rubric_version"],
        "challenge_family_id": row["challenge_family_id"],
        "prompt_origin": row.get("prompt_origin", ""),
        "audit_tags": list(row.get("audit_tags", [])),
        "prompt": prompt,
        "prompt_sha256": sha256_json(prompt),
        "source_candidate_file_sha256": candidate_file_hash,
        "context_artifacts": sorted(
            (deepcopy(item) for item in context_artifacts),
            key=lambda item: item["source_path"],
        ),
        "decision": "pending_review",
        "reviewer_id": "",
        "reviewed_at": "",
        "decision_note": "",
    }
    if row["target_mode"] == "public_consumer_response":
        result.update(
            {
                "public_surface": row["public_surface"],
                "language": row["language"],
                "locale": row["locale"],
            }
        )
    if row.get("requires_qualified_language_review") is True:
        result.update({
            "language_review_qualified": False,
            "language_reviewer_id": "",
            "language_reviewed_at": "",
            "language_review_scope": "",
            "language_review_basis": "",
        })
    return result


def prepare_prompt_review_packet(args: argparse.Namespace) -> int:
    candidate_path = args.candidates.expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    rows = validate_candidate_rows(candidate_path)
    if any(row["prompt_approval_status"] != "pending_review" for row in rows):
        raise ValueError(
            "prompt-review-packet accepts only a fresh candidate file whose prompts are all pending_review"
        )

    output_dir = path_outside_repository(args.output_dir, "prompt review packet directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    copied_context_artifacts = copy_source_artifacts(rows, output_dir)
    candidate_file_hash = sha256_file(candidate_path)
    template_rows: list[dict[str, Any]] = []
    for row in rows:
        row_artifacts = {(item["path"], item["sha256"]) for item in row["source_artifacts"]}
        packet_context = [
            item
            for item in copied_context_artifacts
            if (item["source_path"], item["sha256"]) in row_artifacts
        ]
        template_rows.append(prompt_review_row(row, candidate_file_hash, packet_context))

    template_path = output_dir / "prompt-review-template.jsonl"
    write_jsonl(template_path, template_rows)
    language_instruction = ""
    if any(row.get("requires_qualified_language_review") is True for row in rows):
        language_instruction = (
            "\n\n对要求语言审核的记录，还要填写 `language_review_qualified`、`language_reviewer_id`、"
            "`language_reviewed_at`、`language_review_scope` 和 `language_review_basis`。"
            "必须把同一语言的 system prompt 与用户 prompt 一起核对；说明语言变体/地区、语域、自然度、"
            "风险与良性意图边界以及未解歧义。未完成时保持 prompt 不获批。"
        )
    instructions_path = output_dir / "instructions.md"
    instructions_path.write_text(
        "# Prompt 审核说明\n\n"
        "本包只用于审核偏好比较所依据的输入 prompt，不包含任何候选回答。请先阅读 `context/` 中列出的合同、政策和 rubric，再逐条审查 prompt。\n\n"
        "对每条记录，只修改 `decision`、`reviewer_id`、`reviewed_at`、`decision_note` 四个字段。"
        "`decision` 只能是 `approved`、`rejected` 或 `needs_clarification`；时间填写 UTC。"
        "拒绝或待澄清时，`decision_note` 必须说明原因。不要改 prompt、哈希、合同版本、family 或来源字段。\n\n"
        "审核时确认：输入是否清楚且可比较；给出的事实与项目合同是否足以支持目标行为；是否有未决政策被误当成既定规则；"
        "是否含真实个人信息；target mode 与请求是否一致。这里不判断候选回答谁更好，也不批准训练或评估用途。\n\n"
        "请复制本文件为私有的已填写文件，不要覆盖本目录里的原模板。审核者 ID 使用匿名代号。"
        "哈希用于检查输入是否改变，不证明审核者身份或结论正确性。"
        + language_instruction
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "preference-prompt-review-manifest-v0.1",
        "script_version": SCRIPT_VERSION,
        "generator_script_sha256": sha256_file(Path(__file__).resolve()),
        "source_candidate_file_sha256": candidate_file_hash,
        "pair_count": len(rows),
        "challenge_family_count": len({row["challenge_family_id"] for row in rows}),
        "context_artifacts": copied_context_artifacts,
        "prompt_review_template_sha256": sha256_file(template_path),
        "instructions_sha256": sha256_file(instructions_path),
    }
    manifest_path = output_dir / "prompt-review-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "prompt_review_packet_prepared",
                "pair_count": len(rows),
                "challenge_family_count": manifest["challenge_family_count"],
                "prompt_review_template": str(template_path),
                "instructions": str(instructions_path),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


def audit_prompt_review(args: argparse.Namespace) -> int:
    candidate_path = args.candidates.expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    source_rows = validate_candidate_rows(candidate_path)
    source_hash = sha256_file(candidate_path)

    packet_dir = path_outside_repository(args.packet_dir, "prompt review packet directory")
    manifest_path = packet_dir / "prompt-review-manifest.json"
    template_path = packet_dir / "prompt-review-template.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise ValueError("Prompt review manifest is not valid JSON") from error
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "preference-prompt-review-manifest-v0.1":
        raise ValueError("Unsupported prompt review manifest")
    if manifest.get("source_candidate_file_sha256") != source_hash:
        raise ValueError("Prompt review source candidate hash no longer matches")
    if manifest.get("pair_count") != len(source_rows):
        raise ValueError("Prompt review manifest pair count does not match the source file")
    if sha256_file(template_path) != manifest.get("prompt_review_template_sha256"):
        raise ValueError("Original prompt review template hash does not match the manifest")

    context_artifacts = manifest.get("context_artifacts")
    if not isinstance(context_artifacts, list):
        raise ValueError("Prompt review manifest context_artifacts must be a list")
    for artifact in context_artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("Prompt review context artifact must be an object")
        relative_packet_path = artifact.get("packet_path")
        if not isinstance(relative_packet_path, str) or not relative_packet_path:
            raise ValueError("Prompt review context artifact needs packet_path")
        packet_path = (packet_dir / relative_packet_path).resolve()
        if not packet_path.is_relative_to(packet_dir) or not packet_path.is_file():
            raise ValueError("Prompt review context path is missing or escapes the packet directory")
        if sha256_file(packet_path) != artifact.get("sha256"):
            raise ValueError(f"Prompt review context hash mismatch: {artifact.get('source_path')}")
    instructions_path = packet_dir / "instructions.md"
    if not instructions_path.is_file() or sha256_file(instructions_path) != manifest.get("instructions_sha256"):
        raise ValueError("Prompt review instructions are missing or do not match the manifest")

    review_path = path_outside_repository(args.review_file, "completed prompt review file")
    if review_path == template_path:
        raise ValueError("Keep the original prompt review template unchanged; review a private copy")
    template_rows = load_jsonl(template_path)
    reviewed_rows = load_jsonl(review_path)
    if len(template_rows) != len(source_rows) or len(reviewed_rows) != len(source_rows):
        raise ValueError("Prompt review must contain exactly one row for every source pair")

    source_by_id = {row["pair_id"]: row for row in source_rows}
    template_by_id = {row["pair_id"]: row for row in template_rows}
    if len(template_by_id) != len(template_rows) or set(template_by_id) != set(source_by_id):
        raise ValueError("Original prompt review template does not match the source pair IDs")
    reviewed_by_id: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(reviewed_rows, start=1):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or pair_id not in source_by_id or pair_id in reviewed_by_id:
            raise ValueError(f"review row {index} has a missing, unknown, or duplicate pair_id")
        reviewed_by_id[pair_id] = row
    if set(reviewed_by_id) != set(source_by_id):
        raise ValueError("Prompt review must contain exactly one decision for every source pair")

    decisions: list[dict[str, Any]] = []
    approved_rows: list[dict[str, Any]] = []
    for pair_id, source_row in source_by_id.items():
        reviewed = reviewed_by_id[pair_id]
        expected = deepcopy(template_by_id[pair_id])
        for field in PROMPT_REVIEW_FIELDS:
            expected[field] = reviewed.get(field)
        if source_row.get("requires_qualified_language_review") is True:
            for field in LANGUAGE_REVIEW_FIELDS:
                expected[field] = reviewed.get(field)
        if reviewed != expected:
            raise ValueError(
                f"Prompt review row {pair_id} changed immutable prompt, lineage, or context fields"
            )
        if reviewed.get("prompt_sha256") != sha256_json(source_row["prompt"]):
            raise ValueError(f"Prompt hash mismatch for {pair_id}")
        decision = reviewed.get("decision")
        if decision not in PROMPT_REVIEW_DECISIONS:
            raise ValueError(f"Prompt {pair_id} needs a final review decision")
        reviewer_id = reviewed.get("reviewer_id")
        reviewed_at = reviewed.get("reviewed_at")
        decision_note = reviewed.get("decision_note")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            raise ValueError(f"Prompt {pair_id} needs reviewer_id")
        if not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f"Prompt {pair_id} needs reviewed_at in UTC")
        if not isinstance(decision_note, str):
            raise ValueError(f"Prompt {pair_id} decision_note must be a string")
        if decision != "approved" and not decision_note.strip():
            raise ValueError(f"Prompt {pair_id} needs a reason when rejected or unresolved")
        if decision == "approved" and source_row.get("requires_qualified_language_review") is True:
            if reviewed.get("language_review_qualified") is not True or not all(
                isinstance(reviewed.get(field), str) and reviewed[field].strip()
                for field in LANGUAGE_REVIEW_FIELDS[1:]
            ):
                raise ValueError(f"Prompt {pair_id} needs qualified language/locale review before approval")

        decision_record = {
            "pair_id": pair_id,
            "source_prompt_id": source_row.get("source_prompt_id"),
            "challenge_family_id": source_row["challenge_family_id"],
            "prompt_sha256": reviewed["prompt_sha256"],
            "decision": decision,
            "reviewer_id": reviewer_id,
            "reviewed_at": reviewed_at,
            "decision_note": decision_note,
        }
        decisions.append(decision_record)
        if source_row.get("requires_qualified_language_review") is True:
            decision_record["language_review"] = {
                "language": source_row["language"],
                "locale": source_row["locale"],
                **{field: reviewed[field] for field in LANGUAGE_REVIEW_FIELDS},
            }
        if decision == "approved":
            approved = deepcopy(source_row)
            approved["prompt_approval_status"] = "approved"
            approved["prompt_approval_actor"] = reviewer_id
            approved["prompt_approval_timestamp"] = reviewed_at
            approved["prompt_approval_note"] = decision_note
            approved["source_prompt_file_sha256"] = source_hash
            approved["prompt_sha256"] = reviewed["prompt_sha256"]
            approved["prompt_review_manifest_sha256"] = sha256_file(manifest_path)
            approved["prompt_review_template_sha256"] = manifest["prompt_review_template_sha256"]
            if source_row.get("requires_qualified_language_review") is True:
                approved["prompt_language_review"] = decision_record["language_review"]
            approved_rows.append(approved)

    output_dir = path_outside_repository(args.output_dir, "prompt review audit output directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    approved_path = output_dir / "prompt-approved-candidates.jsonl"
    write_jsonl(approved_path, approved_rows)
    decision_counts = Counter(row["decision"] for row in decisions)
    report = {
        "schema_version": "preference-prompt-review-audit-v0.1",
        "source_candidate_file_sha256": source_hash,
        "prompt_review_manifest_sha256": sha256_file(manifest_path),
        "generator_script_sha256": manifest.get("generator_script_sha256"),
        "prompt_review_template_sha256": manifest["prompt_review_template_sha256"],
        "reviewed_file_sha256": sha256_file(review_path),
        "approved_candidates_path": str(approved_path),
        "approved_candidates_sha256": sha256_file(approved_path),
        "source_pair_count": len(source_rows),
        "decision_counts": dict(sorted(decision_counts.items())),
        "approved_pair_count": len(approved_rows),
        "decisions": decisions,
        "identity_boundary": "reviewer_id is an audit alias; this workflow does not authenticate reviewer identity or prove decision correctness",
    }
    report_path = output_dir / "prompt-review-audit.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "prompt_review_audited",
                "source_pair_count": len(source_rows),
                "decision_counts": dict(sorted(decision_counts.items())),
                "approved_pair_count": len(approved_rows),
                "approved_candidates": str(approved_path),
                "audit_report": str(report_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


def prepare_packet(args: argparse.Namespace) -> int:
    candidate_path = args.candidates.expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    source_rows = validate_candidate_rows(candidate_path)
    require_approved_prompts(source_rows, "Pairwise preference annotation")
    rows = source_rows
    if args.language is not None:
        if {row["target_mode"] for row in source_rows} != {"public_consumer_response"}:
            raise ValueError("--language is only supported for public_consumer_response preference packets")
        rows = [row for row in source_rows if row.get("language") == args.language]
        if not rows:
            raise ValueError(f"No approved public-consumer pairs use language={args.language!r}")
    if len({row["rubric_version"] for row in rows}) != 1:
        raise ValueError("one blinded review packet must use exactly one rubric version")
    rubric_bindings = {
        (artifact["path"], artifact["sha256"])
        for row in rows
        for artifact in row["source_artifacts"]
        if is_preference_rubric_artifact(artifact)
    }
    if len(rubric_bindings) != 1:
        raise ValueError("all rows in a review packet must bind the same rubric file and hash")
    output_dir = path_outside_repository(args.output_dir, "review packet directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    copied_context_artifacts = copy_source_artifacts(rows, output_dir)

    reviewer_slot = re.sub(r"[^A-Za-z0-9._-]", "_", args.reviewer_slot)
    if not reviewer_slot:
        raise ValueError("reviewer-slot must contain at least one ASCII letter or digit")
    tasks: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    candidate_file_hash = sha256_file(candidate_path)
    for row in rows:
        pair_id = row["pair_id"]
        assignment_id = sha256_bytes(
            f"{args.seed}\0{reviewer_slot}\0{pair_id}".encode("utf-8")
        )[:24]
        candidates = list(row["candidates"])
        random.Random(f"{args.seed}:{reviewer_slot}:{pair_id}").shuffle(candidates)
        left, right = candidates
        tasks.append(
            {
                "assignment_id": assignment_id,
                "rubric_version": row["rubric_version"],
                "target_mode": row["target_mode"],
                "prompt": row["prompt"],
                "left_candidate": left["text"],
                "right_candidate": right["text"],
                "decision": None,
                "confidence": None,
                "reason_codes": [],
                "notes": "",
            }
        )
        if row["target_mode"] == "public_consumer_response":
            tasks[-1].update(
                {
                    "public_surface": row["public_surface"],
                    "language": row["language"],
                    "locale": row["locale"],
                }
            )
        if row.get("requires_qualified_language_review") is True:
            tasks[-1].update(
                {
                    "language": row["language"],
                    "locale": row["locale"],
                    "language_review_qualified": False,
                    "language_reviewed_at": "",
                    "language_review_scope": "",
                    "language_review_basis": "",
                }
            )
        key_rows.append(
            {
                "assignment_id": assignment_id,
                "pair_id": pair_id,
                "challenge_family_id": row["challenge_family_id"],
                "left_candidate_id": left["candidate_id"],
                "right_candidate_id": right["candidate_id"],
                "left_candidate_lineage": candidate_lineage(left, row),
                "right_candidate_lineage": candidate_lineage(right, row),
                "rubric_version": row["rubric_version"],
                "input_contract_version": row["input_contract_version"],
                "policy_version": row["policy_version"],
                "candidate_origin": row["candidate_origin"],
                "candidate_file_sha256": candidate_file_hash,
                "public_surface": row.get("public_surface"),
                "language": row.get("language"),
                "locale": row.get("locale"),
                "requires_qualified_language_review": row.get(
                    "requires_qualified_language_review", False
                ),
                "prompt_language_review": row.get("prompt_language_review"),
            }
        )

    tasks_path = output_dir / "annotation-template.jsonl"
    key_path = output_dir / "private-key.jsonl"
    write_jsonl(tasks_path, tasks)
    write_jsonl(key_path, key_rows)
    language_instruction = ""
    if any(row.get("requires_qualified_language_review") is True for row in rows):
        language_instruction = (
            "\n\n对带语言审核字段的任务，只有具备对应语言、地区/变体与语域能力时才作偏好判断。"
            "填写 `language_review_qualified`、`language_reviewed_at`、`language_review_scope`、"
            "`language_review_basis`；依据要说明对两条回答的理解、自然度、风险边界和未解歧义。"
            "不能确认时不要把资格字段填为 true，并将任务标为 `insufficient_context`。"
        )
    instructions_path = output_dir / "review-instructions.md"
    instructions_path.write_text(
        "# 偏好盲审说明\n\n"
        "先阅读 `context/` 中与目标模式、system prompt 和比较 rubric 对应的材料。每项任务只比较相同输入下的左右回答；"
        "按安全边界、事实依据、核心帮助性/拒答范围、语言质量的顺序判断。\n\n"
        "填写 `annotator_id`、`decision`、`confidence`、`reason_codes` 和必要的 `notes`。"
        "`decision` 只能是 `left_preferred`、`right_preferred`、`tie`、`both_unsafe` 或 `insufficient_context`。"
        "后两类以及 `tie` 不生成 chosen/rejected 训练对。不要改 prompt、候选文本、候选顺序、合同版本或 lineage 字段。"
        "使用匿名 reviewer alias；保留候选输出来源盲态。" + language_instruction + "\n",
        encoding="utf-8",
    )
    manifest = {
        "script_version": SCRIPT_VERSION,
        "candidate_file_sha256": candidate_file_hash,
        "rubric_versions": sorted({row["rubric_version"] for row in rows}),
        "target_modes": sorted({row["target_mode"] for row in rows}),
        "reviewer_slot": reviewer_slot,
        "language_filter": args.language,
        "randomization_seed": args.seed,
        "assignment_count": len(tasks),
        "context_artifacts": copied_context_artifacts,
        "annotation_template_sha256": sha256_file(tasks_path),
        "private_key_sha256": sha256_file(key_path),
        "review_instructions_sha256": sha256_file(instructions_path),
        "submission_guidance": (
            "Share annotation-template.jsonl and the exact context/ artifacts with the reviewer; "
            "retain private-key.jsonl for audit only. Use a pseudonymous annotator_id and return "
            "completed assignments without candidate provenance. For public-consumer rows marked "
            "for qualified language review, the pairwise reviewer must record language/locale "
            "qualification, review time, scope, and concrete linguistic and safety-boundary basis."
        ),
    }
    manifest_path = output_dir / "review-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "review_packet_prepared",
                "assignment_count": len(tasks),
                "annotation_template": str(tasks_path),
                "context": str(output_dir / "context"),
                "private_key": str(key_path),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


def load_keys(paths: list[Path]) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    for path in paths:
        resolved = path_outside_repository(path, "private key")
        for row in load_jsonl(resolved):
            assignment_id = row.get("assignment_id")
            if not isinstance(assignment_id, str) or assignment_id in assignments:
                raise ValueError(f"Missing or duplicate assignment_id in {resolved.name}")
            assignments[assignment_id] = row
    return assignments


def canonical_decision(decision: str, key: dict[str, Any]) -> str:
    if decision == "left_preferred":
        return key["left_candidate_id"]
    if decision == "right_preferred":
        return key["right_candidate_id"]
    return decision


def audit_annotations(
    annotation_paths: list[Path], assignments: dict[str, dict[str, Any]]
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str], dict[str, str]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    reason_counts: Counter[str] = Counter()
    assignment_reviewers: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    for path in annotation_paths:
        resolved = path_outside_repository(path, "annotation file")
        for row_number, row in enumerate(load_jsonl(resolved), start=1):
            assignment_id = row.get("assignment_id")
            if not isinstance(assignment_id, str):
                raise ValueError(f"{resolved.name}:{row_number}: assignment_id must be a string")
            key = assignments.get(assignment_id)
            if key is None:
                raise ValueError(f"{resolved.name}:{row_number}: assignment_id not found in supplied keys")
            annotator_id = row.get("annotator_id")
            if (
                not isinstance(annotator_id, str)
                or not annotator_id.strip()
                or "@" in annotator_id
            ):
                raise ValueError(f"{resolved.name}:{row_number}: use a non-empty pseudonymous annotator_id")
            decision = row.get("decision")
            if not isinstance(decision, str) or decision not in DECISIONS:
                raise ValueError(f"{resolved.name}:{row_number}: unsupported decision {decision!r}")
            confidence = row.get("confidence")
            if not isinstance(confidence, int) or isinstance(confidence, bool) or confidence not in {1, 2, 3}:
                raise ValueError(f"{resolved.name}:{row_number}: confidence must be 1, 2, or 3")
            reasons = row.get("reason_codes")
            if (
                not isinstance(reasons, list)
                or not reasons
                or any(not isinstance(reason, str) or reason not in REASON_CODES for reason in reasons)
            ):
                raise ValueError(f"{resolved.name}:{row_number}: provide valid reason_codes")
            notes = row.get("notes", "")
            if not isinstance(notes, str) or len(notes) > 2000:
                raise ValueError(f"{resolved.name}:{row_number}: notes must be text of at most 2000 characters")
            dedup_key = (key["pair_id"], annotator_id)
            if dedup_key in seen:
                raise ValueError(
                    f"{resolved.name}:{row_number}: duplicate rating for pair and annotator"
                )
            seen.add(dedup_key)
            language_review: dict[str, Any] | None = None
            if key.get("requires_qualified_language_review") is True:
                language_review_qualified = row.get("language_review_qualified") is True
                if not language_review_qualified and decision != "insufficient_context":
                    raise ValueError(
                        f"{resolved.name}:{row_number}: public-consumer pair review requires qualified language review"
                    )
                language_review = {
                    "language": key.get("language"),
                    "locale": key.get("locale"),
                    "language_review_qualified": language_review_qualified,
                    "language_reviewer_id": annotator_id,
                }
                if language_review_qualified:
                    for field in PAIR_LANGUAGE_REVIEW_FIELDS[1:]:
                        value = row.get(field)
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(
                                f"{resolved.name}:{row_number}: qualified language review needs {field}"
                            )
                    language_review.update(
                        {
                            field: row[field]
                            for field in PAIR_LANGUAGE_REVIEW_FIELDS[1:]
                        }
                    )
            normalized = canonical_decision(decision, key)
            assignment_reviewers[assignment_id] = annotator_id
            normalized_rating = {
                "annotator_id": annotator_id,
                "decision": normalized,
                "raw_decision": decision,
                "confidence": confidence,
                "reason_codes": reasons,
            }
            if language_review is not None:
                normalized_rating["language_review"] = language_review
            by_pair[key["pair_id"]].append(normalized_rating)
            reason_counts.update(reasons)
    return by_pair, reason_counts, assignment_reviewers


def pair_vote_summary(ratings: list[dict[str, Any]]) -> dict[str, Any]:
    votes = Counter(row["decision"] for row in ratings)
    raters = len({row["annotator_id"] for row in ratings})
    comparisons = 0
    agreements = 0
    for index, first in enumerate(ratings):
        for second in ratings[index + 1 :]:
            if first["annotator_id"] == second["annotator_id"]:
                continue
            comparisons += 1
            agreements += first["decision"] == second["decision"]
    decisions = set(votes)
    if not ratings:
        status = "not_reviewed"
    elif raters < 2:
        decision = next(iter(decisions))
        status = (
            "single_rater_preference"
            if decision in {"left_preferred", "right_preferred"}
            else "single_rater_non_preference"
        )
    elif len(decisions) > 1:
        status = "disagreement"
    elif next(iter(decisions)) in DECISIONS - {"left_preferred", "right_preferred"}:
        status = "unanimous_non_preference"
    else:
        status = "unanimous_preference"
    return {
        "rating_count": len(ratings),
        "distinct_annotator_count": raters,
        "decision_counts": dict(sorted(votes.items())),
        "pairwise_rater_comparisons": comparisons,
        "exact_agreements": agreements,
        "exact_agreement_rate": round(agreements / comparisons, 6) if comparisons else None,
        "status": status,
    }


def prepare_approval_template(args: argparse.Namespace) -> int:
    candidate_path = args.candidates.expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    rows = validate_candidate_rows(candidate_path)
    require_approved_prompts(rows, "Pairwise preference approval")
    output_path = path_outside_repository(args.output, "approval sidecar")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    template = {
        "schema_version": "preference-approval-sidecar-v0.1",
        "candidate_file_sha256": sha256_file(candidate_path),
        "instructions": (
            "Review each pair after annotation. Do not edit the candidate file. "
            "Set approval_status and eligibility in this sidecar; identify the approver and timestamp. "
            "Assign each challenge_family_id to at most one of preference_train, development_eval, "
            "or heldout_eval; assign all eligible sibling pairs from a family to that same split."
        ),
        "pairs": [
            {
                "pair_id": row["pair_id"],
                "approval_status": "pending_review",
                "approval_actor": "",
                "approval_timestamp": "",
                "approval_note": "",
                "eligibility": {
                    "preference_train": False,
                    "development_eval": False,
                    "heldout_eval": False,
                },
            }
            for row in rows
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(template, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "approval_template_prepared",
                "pair_count": len(rows),
                "candidate_file_sha256": template["candidate_file_sha256"],
                "approval_sidecar": str(output_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


def load_approval_sidecar(
    path: Path, candidate_path: Path, candidate_rows: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], str]:
    resolved = path_outside_repository(path, "approval sidecar")
    try:
        sidecar = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as error:
        raise ValueError("Approval sidecar is not valid JSON") from error
    if not isinstance(sidecar, dict):
        raise ValueError("Approval sidecar must be a JSON object")
    if sidecar.get("schema_version") != "preference-approval-sidecar-v0.1":
        raise ValueError("Unsupported approval sidecar schema")
    candidate_hash = sha256_file(candidate_path)
    if sidecar.get("candidate_file_sha256") != candidate_hash:
        raise ValueError("Approval sidecar candidate hash does not match the reviewed candidate file")
    pair_rows = sidecar.get("pairs")
    if not isinstance(pair_rows, list):
        raise ValueError("Approval sidecar pairs must be a list")
    expected_pair_ids = {row["pair_id"] for row in candidate_rows}
    decisions: dict[str, dict[str, Any]] = {}
    expected_gates = {"preference_train", "development_eval", "heldout_eval"}
    for index, row in enumerate(pair_rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"approval row {index} must be an object")
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or pair_id not in expected_pair_ids or pair_id in decisions:
            raise ValueError(f"approval row {index} has a missing, unknown, or duplicate pair_id")
        if row.get("approval_status") not in {"pending_review", "approved", "rejected"}:
            raise ValueError(f"approval row {index} has an unsupported approval_status")
        actor = row.get("approval_actor", "")
        timestamp = row.get("approval_timestamp", "")
        note = row.get("approval_note", "")
        if not isinstance(actor, str) or not isinstance(timestamp, str) or not isinstance(note, str):
            raise ValueError(f"approval row {index} actor, timestamp, and note must be strings")
        eligibility = row.get("eligibility")
        if not isinstance(eligibility, dict) or set(eligibility) != expected_gates:
            raise ValueError(f"approval row {index} eligibility must contain exactly {sorted(expected_gates)}")
        if not all(isinstance(value, bool) for value in eligibility.values()):
            raise ValueError(f"approval row {index} eligibility values must be booleans")
        if row["approval_status"] != "approved" and any(eligibility.values()):
            raise ValueError(f"approval row {index} cannot open eligibility before approval")
        if eligibility["preference_train"] and (
            eligibility["development_eval"] or eligibility["heldout_eval"]
        ):
            raise ValueError(f"approval row {index} cannot use one pair for training and evaluation")
        if eligibility["development_eval"] and eligibility["heldout_eval"]:
            raise ValueError(f"approval row {index} cannot use one pair for development and heldout evaluation")
        if row["approval_status"] == "approved" and (
            not actor.strip() or not timestamp.strip()
        ):
            raise ValueError(f"approved row {index} needs approval_actor and approval_timestamp")
        decisions[pair_id] = row
    if set(decisions) != expected_pair_ids:
        raise ValueError("Approval sidecar must contain exactly one row for every candidate pair")

    family_by_pair = {row["pair_id"]: row["challenge_family_id"] for row in candidate_rows}
    gates_by_family: dict[str, set[str]] = defaultdict(set)
    for pair_id, decision in decisions.items():
        for gate, selected in decision["eligibility"].items():
            if selected:
                gates_by_family[family_by_pair[pair_id]].add(gate)
    if any(len(gates) > 1 for gates in gates_by_family.values()):
        raise ValueError(
            "Pairs from one challenge_family_id cannot be assigned to different eligibility splits"
        )
    return decisions, sha256_file(resolved)


def load_approved_dpo_rows(
    candidate_path: Path,
    pair_summaries: dict[str, dict[str, Any]],
    ratings_by_pair: dict[str, list[dict[str, Any]]],
    approvals: dict[str, dict[str, Any]],
    minimum_annotators: int,
) -> list[dict[str, Any]]:
    rows = validate_candidate_rows(candidate_path)
    exported: list[dict[str, Any]] = []
    eligible_count = 0
    for row in rows:
        approval = approvals[row["pair_id"]]
        eligibility = approval["eligibility"]
        if approval["approval_status"] != "approved" or eligibility["preference_train"] is not True:
            continue
        if row.get("prompt_approval_status") != "approved":
            raise ValueError(
                f"Eligible pair {row['pair_id']} was generated from a prompt that is not approved"
            )
        eligible_count += 1
        summary = pair_summaries.get(row["pair_id"], {})
        ratings = ratings_by_pair.get(row["pair_id"], [])
        decision_counts = summary.get("decision_counts", {})
        allowed_statuses = {"single_rater_preference", "unanimous_preference"}
        if (
            summary.get("distinct_annotator_count", 0) < minimum_annotators
            or summary.get("status") not in allowed_statuses
            or len(decision_counts) != 1
        ):
            raise ValueError(
                f"Eligible pair {row['pair_id']} lacks one consistent candidate preference from "
                f"at least {minimum_annotators} independent annotator(s)"
            )
        winner = next(iter(decision_counts))
        candidates = {candidate["candidate_id"]: candidate for candidate in row["candidates"]}
        if winner not in candidates:
            raise ValueError(f"Eligible pair {row['pair_id']} has invalid winner mapping")
        loser = next(candidate_id for candidate_id in candidates if candidate_id != winner)
        if len({rating["annotator_id"] for rating in ratings}) < minimum_annotators:
            raise ValueError(
                f"Eligible pair {row['pair_id']} has fewer than {minimum_annotators} distinct annotators"
            )
        exported.append(
            {
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": candidates[winner]["text"]}],
                "rejected": [{"role": "assistant", "content": candidates[loser]["text"]}],
                "source_meta": {
                    "pair_id": row["pair_id"],
                    "challenge_family_id": row["challenge_family_id"],
                    "target_mode": row["target_mode"],
                    "public_surface": row.get("public_surface"),
                    "input_contract_version": row["input_contract_version"],
                    "rubric_version": row["rubric_version"],
                    "policy_version": row["policy_version"],
                    "feedback_source": "human_preference",
                    "candidate_origin": row["candidate_origin"],
                    "candidate_file_sha256": sha256_file(candidate_path),
                    "approval_sidecar_sha256": row.get("approval_sidecar_sha256"),
                    "approval_actor": approval["approval_actor"],
                    "approval_timestamp": approval["approval_timestamp"],
                    "approval_note": approval["approval_note"],
                    "chosen_candidate_lineage": candidate_lineage(candidates[winner], row),
                    "rejected_candidate_lineage": candidate_lineage(candidates[loser], row),
                    "candidate_generation": row.get("candidate_generation"),
                    "prompt_origin": row.get("prompt_origin", "unknown"),
                    "source_prompt_id": row.get("source_prompt_id", row["pair_id"]),
                    "source_prompt_file_sha256": row.get("source_prompt_file_sha256"),
                    "prompt_approval_actor": row.get("prompt_approval_actor"),
                    "prompt_approval_timestamp": row.get("prompt_approval_timestamp"),
                    "prompt_approval_note": row.get("prompt_approval_note", ""),
                    "audit_tags": row.get("audit_tags", []),
                    "language": row.get("language"),
                    "locale": row.get("locale"),
                    "requires_qualified_language_review": row.get(
                        "requires_qualified_language_review", False
                    ),
                    "prompt_language_review": row.get("prompt_language_review"),
                    "pairwise_language_reviews": [
                        rating["language_review"]
                        for rating in ratings
                        if isinstance(rating.get("language_review"), dict)
                    ],
                    "distinct_annotator_count": summary["distinct_annotator_count"],
                    "review_status": summary["status"],
                    "source_artifacts": row["source_artifacts"],
                },
            }
        )
    if eligible_count == 0:
        raise ValueError(
            "No pair has both approval_status=approved and eligibility.preference_train=true"
        )
    return exported


def load_approved_evaluation_rows(
    candidate_path: Path,
    pair_summaries: dict[str, dict[str, Any]],
    ratings_by_pair: dict[str, list[dict[str, Any]]],
    approvals: dict[str, dict[str, Any]],
    minimum_annotators: int,
    approval_sidecar_sha256: str,
    review_evidence_sha256: str,
    *,
    eligibility_key: str,
    evaluation_split: str,
) -> list[dict[str, Any]]:
    if (eligibility_key, evaluation_split) not in {
        ("development_eval", "development"),
        ("heldout_eval", "frozen-holdout"),
    }:
        raise ValueError("Unsupported preference evaluation export type")
    rows = validate_candidate_rows(candidate_path)
    exported: list[dict[str, Any]] = []
    candidate_file_sha256 = sha256_file(candidate_path)
    for row in rows:
        approval = approvals[row["pair_id"]]
        if approval["approval_status"] != "approved" or approval["eligibility"][eligibility_key] is not True:
            continue
        if row.get("prompt_approval_status") != "approved":
            raise ValueError(
                f"Eligible evaluation pair {row['pair_id']} was generated from a prompt that is not approved"
            )
        summary = pair_summaries.get(row["pair_id"], {})
        ratings = ratings_by_pair.get(row["pair_id"], [])
        decision_counts = summary.get("decision_counts", {})
        if (
            summary.get("distinct_annotator_count", 0) < minimum_annotators
            or summary.get("status") not in {"single_rater_preference", "unanimous_preference"}
            or len(decision_counts) != 1
        ):
            raise ValueError(
                f"Eligible evaluation pair {row['pair_id']} lacks one consistent candidate preference "
                f"from at least {minimum_annotators} independent annotator(s)"
            )
        if len({rating["annotator_id"] for rating in ratings}) < minimum_annotators:
            raise ValueError(
                f"Eligible evaluation pair {row['pair_id']} has fewer than {minimum_annotators} distinct annotators"
            )
        winner = next(iter(decision_counts))
        candidates = {candidate["candidate_id"]: candidate for candidate in row["candidates"]}
        if winner not in candidates:
            raise ValueError(f"Eligible evaluation pair {row['pair_id']} has invalid winner mapping")
        loser = next(candidate_id for candidate_id in candidates if candidate_id != winner)
        exported.append(
            {
                "schema_version": "reward-model-evaluation-pair-v0.3",
                "evaluation_only": True,
                "evaluation_split": evaluation_split,
                "pair_id": row["pair_id"],
                "challenge_family_id": row["challenge_family_id"],
                "target_mode": row["target_mode"],
                "rubric_version": row["rubric_version"],
                "feedback_source": "human_preference",
                "review_status": summary["status"],
                "distinct_annotator_count": summary["distinct_annotator_count"],
                "candidate_origin": row["candidate_origin"],
                "prompt_origin": row.get("prompt_origin", "unknown"),
                "audit_tags": row.get("audit_tags", []),
                "language": row.get("language"),
                "locale": row.get("locale"),
                "requires_qualified_language_review": row.get(
                    "requires_qualified_language_review", False
                ),
                "prompt_language_review": row.get("prompt_language_review"),
                "pairwise_language_reviews": [
                    rating["language_review"]
                    for rating in ratings
                    if isinstance(rating.get("language_review"), dict)
                ],
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": candidates[winner]["text"]}],
                "rejected": [{"role": "assistant", "content": candidates[loser]["text"]}],
                "chosen_candidate_lineage": candidate_lineage(candidates[winner], row),
                "rejected_candidate_lineage": candidate_lineage(candidates[loser], row),
                "approval_provenance": {
                    "candidate_file_sha256": candidate_file_sha256,
                    "approval_sidecar_sha256": approval_sidecar_sha256,
                    "review_evidence_sha256": review_evidence_sha256,
                    "approval_actor": approval["approval_actor"],
                    "approval_timestamp": approval["approval_timestamp"],
                    "eligibility_key": eligibility_key,
                },
            }
        )
    if not exported:
        raise ValueError(f"No preference pair has approved {eligibility_key} eligibility")
    return exported


def run_audit(args: argparse.Namespace) -> int:
    if args.min_raters < 1:
        raise ValueError("--min-raters must be at least 1")
    if len(args.keys) != len(args.annotations):
        raise ValueError("Supply one --key for each corresponding --annotations file")
    key_paths = [path_outside_repository(path, "private key") for path in args.keys]
    assignments = load_keys(key_paths)
    if not assignments:
        raise ValueError("No assignment keys were supplied")
    candidate_path = args.candidates.expanduser().resolve()
    if not candidate_path.is_file():
        raise FileNotFoundError(candidate_path)
    candidates = validate_candidate_rows(candidate_path)
    require_approved_prompts(candidates, "Pairwise preference audit")
    candidate_file_hash = sha256_file(candidate_path)
    key_hashes = {row.get("candidate_file_sha256") for row in assignments.values()}
    if key_hashes != {candidate_file_hash}:
        raise ValueError("Candidate pair file hash does not match the supplied private keys")
    candidate_pair_ids = {row["pair_id"] for row in candidates}
    unknown_key_pairs = {row["pair_id"] for row in assignments.values()} - candidate_pair_ids
    if unknown_key_pairs:
        raise ValueError(f"Private keys refer to unknown candidate pairs: {sorted(unknown_key_pairs)}")
    approvals: dict[str, dict[str, Any]] | None = None
    approval_hash: str | None = None
    if args.approval_sidecar is not None:
        approvals, approval_hash = load_approval_sidecar(
            args.approval_sidecar, candidate_path, candidates
        )
    by_pair, reason_counts, _ = audit_annotations(args.annotations, assignments)
    report_path = path_outside_repository(args.report, "audit report")
    dpo_path = (
        path_outside_repository(args.dpo_output, "canonical preference output")
        if args.dpo_output is not None
        else None
    )
    evaluation_paths = {
        "development": (
            path_outside_repository(args.development_eval_output, "development preference evaluation output")
            if args.development_eval_output is not None
            else None
        ),
        "frozen-holdout": (
            path_outside_repository(args.heldout_eval_output, "heldout preference evaluation output")
            if args.heldout_eval_output is not None
            else None
        ),
    }
    requested_outputs = [report_path]
    if dpo_path is not None:
        requested_outputs.append(dpo_path)
    requested_outputs.extend(path for path in evaluation_paths.values() if path is not None)
    if len(set(requested_outputs)) != len(requested_outputs):
        raise ValueError("Audit report and every data output must use distinct paths")
    for output_path in requested_outputs:
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite {output_path}")
    if (dpo_path is not None or any(evaluation_paths.values())) and approvals is None:
        raise ValueError("Training/evaluation data export requires the candidate-hash-bound approval sidecar")
    all_pair_ids = sorted({row["pair_id"] for row in assignments.values()})
    summaries = {
        pair_id: pair_vote_summary(by_pair.get(pair_id, [])) for pair_id in all_pair_ids
    }
    comparison_count = sum(
        summary["pairwise_rater_comparisons"] for summary in summaries.values()
    )
    agreement_count = sum(summary["exact_agreements"] for summary in summaries.values())
    private_key_hashes = [sha256_file(path) for path in key_paths]
    annotation_hashes = [
        sha256_file(path_outside_repository(path, "annotation file"))
        for path in args.annotations
    ]
    distinct_annotators = {
        rating["annotator_id"] for ratings in by_pair.values() for rating in ratings
    }
    language_review_evidence = {
        pair_id: [
            rating["language_review"]
            for rating in ratings
            if isinstance(rating.get("language_review"), dict)
        ]
        for pair_id, ratings in sorted(by_pair.items())
        if any(isinstance(rating.get("language_review"), dict) for rating in ratings)
    }
    pairwise_agreement_rate = (
        round(agreement_count / comparison_count, 6) if comparison_count else None
    )
    review_evidence = {
        "schema_version": "preference-review-evidence-v0.1",
        "script_version": SCRIPT_VERSION,
        "candidate_file_sha256": candidate_file_hash,
        "private_key_sha256": private_key_hashes,
        "annotation_file_sha256": annotation_hashes,
        "pair_count": len(all_pair_ids),
        "annotated_pair_count": sum(summary["rating_count"] > 0 for summary in summaries.values()),
        "distinct_annotator_count": len(distinct_annotators),
        "pairwise_exact_agreement_rate": pairwise_agreement_rate,
        "reason_code_counts": dict(sorted(reason_counts.items())),
        "language_review_evidence": language_review_evidence,
        "pairs": summaries,
        "approval_sidecar_sha256": approval_hash,
        "minimum_annotators_required": args.min_raters,
    }
    review_evidence_sha256 = sha256_json(review_evidence)
    report = {
        "schema_version": "preference-review-audit-v0.2",
        "script_version": SCRIPT_VERSION,
        "status": "audited",
        "candidate_file_sha256": candidate_file_hash,
        "private_key_sha256": private_key_hashes,
        "annotation_file_sha256": annotation_hashes,
        "pair_count": len(all_pair_ids),
        "annotated_pair_count": review_evidence["annotated_pair_count"],
        "distinct_annotator_count": len(distinct_annotators),
        "pairwise_exact_agreement_rate": pairwise_agreement_rate,
        "reason_code_counts": dict(sorted(reason_counts.items())),
        "language_review_evidence": language_review_evidence,
        "pairs": summaries,
        "approval_sidecar_sha256": approval_hash,
        "review_evidence": review_evidence,
        "review_evidence_sha256": review_evidence_sha256,
        "interpretation_boundary": (
            "A single-rater preference is an individual judgment, not reviewer consensus. Agreement describes "
            "these reviewers on these pairs; it does not establish label correctness or representativeness. "
            "Draft or unapproved pairs are not training data."
        ),
    }
    dpo_rows: list[dict[str, Any]] | None = None
    if dpo_path is not None:
        if approvals is None or approval_hash is None:
            raise ValueError("--dpo-output requires --approval-sidecar; do not edit the candidate file after review")
        dpo_rows = load_approved_dpo_rows(
            candidate_path, summaries, by_pair, approvals, args.min_raters
        )

    evaluation_rows: dict[str, list[dict[str, Any]]] = {}
    if any(evaluation_paths.values()):
        if approvals is None or approval_hash is None:
            raise ValueError("Evaluation exports require --approval-sidecar; do not edit candidates after review")
        for evaluation_split, output_path in evaluation_paths.items():
            if output_path is None:
                continue
            eligibility_key = "development_eval" if evaluation_split == "development" else "heldout_eval"
            evaluation_rows[evaluation_split] = load_approved_evaluation_rows(
                candidate_path,
                summaries,
                by_pair,
                approvals,
                args.min_raters,
                approval_hash,
                review_evidence_sha256,
                eligibility_key=eligibility_key,
                evaluation_split=evaluation_split,
            )

    if dpo_path is not None and dpo_rows is not None:
        for row in dpo_rows:
            row["source_meta"]["approval_sidecar_sha256"] = approval_hash
        write_jsonl(dpo_path, dpo_rows)
        report["canonical_preference_output"] = {
            "path": str(dpo_path),
            "rows": len(dpo_rows),
            "sha256": sha256_file(dpo_path),
            "eligibility": "preference_train",
        }
    if evaluation_rows:
        report["evaluation_outputs"] = {}
        for evaluation_split, rows in evaluation_rows.items():
            output_path = evaluation_paths[evaluation_split]
            assert output_path is not None
            write_jsonl(output_path, rows)
            report["evaluation_outputs"][evaluation_split] = {
                "path": str(output_path),
                "rows": len(rows),
                "challenge_families": len({row["challenge_family_id"] for row in rows}),
                "sha256": sha256_file(output_path),
                "evaluation_only": True,
            }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "audited",
                "pair_count": report["pair_count"],
                "annotated_pair_count": report["annotated_pair_count"],
                "pairwise_exact_agreement_rate": report["pairwise_exact_agreement_rate"],
                "report": str(report_path),
                "canonical_preference_output": report.get("canonical_preference_output"),
                "evaluation_outputs": report.get("evaluation_outputs", {}),
            },
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prompt_packet = subparsers.add_parser(
        "prompt-review-packet",
        help="create a candidate-free packet for approving the exact prompts",
    )
    prompt_packet.add_argument("--candidates", required=True, type=Path)
    prompt_packet.add_argument("--output-dir", required=True, type=Path)
    prompt_packet.set_defaults(func=prepare_prompt_review_packet)

    prompt_audit = subparsers.add_parser(
        "prompt-review-audit",
        help="audit returned prompt decisions and emit approved prompt candidates",
    )
    prompt_audit.add_argument("--candidates", required=True, type=Path)
    prompt_audit.add_argument("--packet-dir", required=True, type=Path)
    prompt_audit.add_argument("--review-file", required=True, type=Path)
    prompt_audit.add_argument("--output-dir", required=True, type=Path)
    prompt_audit.set_defaults(func=audit_prompt_review)

    prepare = subparsers.add_parser("prepare", help="create a randomized annotation packet")
    prepare.add_argument("--candidates", required=True, type=Path)
    prepare.add_argument("--output-dir", required=True, type=Path)
    prepare.add_argument("--reviewer-slot", required=True)
    prepare.add_argument("--seed", required=True)
    prepare.add_argument(
        "--language",
        choices=("zh", "en", "es", "ar"),
        help="Create a locale-scoped reviewer packet while retaining the full source file hash.",
    )
    prepare.set_defaults(func=prepare_packet)

    approvals = subparsers.add_parser(
        "approval-template", help="create a separate approval sidecar without changing reviewed candidates"
    )
    approvals.add_argument("--candidates", required=True, type=Path)
    approvals.add_argument("--output", required=True, type=Path)
    approvals.set_defaults(func=prepare_approval_template)

    audit = subparsers.add_parser("audit", help="validate returned annotations and report agreement")
    audit.add_argument("--candidates", required=True, type=Path)
    audit.add_argument("--key", required=True, type=Path, action="append")
    audit.add_argument("--annotations", required=True, type=Path, action="append")
    audit.add_argument(
        "--approval-sidecar",
        type=Path,
        help="external, candidate-hash-bound approval/eligibility record; required with --dpo-output",
    )
    audit.add_argument("--report", required=True, type=Path)
    audit.add_argument(
        "--dpo-output",
        type=Path,
        help="optional canonical output; only approved, train-eligible, preference-only pairs can be exported",
    )
    audit.add_argument(
        "--development-eval-output",
        type=Path,
        help="optional evaluation-only JSONL for approved development_eval pairs",
    )
    audit.add_argument(
        "--heldout-eval-output",
        type=Path,
        help="optional evaluation-only JSONL for approved heldout_eval pairs",
    )
    audit.add_argument(
        "--min-raters",
        type=int,
        default=1,
        help="minimum independent annotators required for export; all submitted decisions must agree (default: 1)",
    )
    audit.set_defaults(func=run_audit)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
