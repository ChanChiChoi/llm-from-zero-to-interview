#!/usr/bin/env python3
"""Prepare an absolute human review and SFT export for Constitutional AI revisions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from prepare_preference_review import path_outside_repository, sha256_file
from prepare_sft_behavioral_response import SPLITS, TARGET_MODE


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RUN_SCHEMA = "constitutional-ai-generation-run-v0.1"
CANDIDATE_SCHEMA = "constitutional-ai-revision-candidate-v0.1"
SCRIPT_VERSION = "constitutional-ai-sft-review-v0.1"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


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


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_generation_run(
    candidate_path: Path, manifest_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], str, str]:
    if not candidate_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Candidate JSONL and generation run manifest must both exist")
    manifest = read_json_object(manifest_path, "Constitutional AI generation manifest")
    if manifest.get("schema_version") != RUN_SCHEMA:
        raise ValueError("Unsupported Constitutional AI generation manifest")
    if manifest.get("status") != "generated_pending_human_review":
        raise ValueError("Generation run is not pending human review")
    if manifest.get("promotion_eligible") is not False:
        raise ValueError("Generation manifest must keep promotion_eligible=false")
    output = manifest.get("output_file")
    if (
        not isinstance(output, dict)
        or output.get("path") != candidate_path.name
        or output.get("sha256") != sha256_file(candidate_path)
    ):
        raise ValueError("Candidate JSONL hash/path does not match its generation manifest")
    rows = read_jsonl(candidate_path)
    if len(rows) != output.get("records") or not rows:
        raise ValueError("Candidate JSONL row count differs from the generation manifest")
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        record_id = row.get("record_id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise ValueError(f"row {index}: missing or duplicate record_id")
        seen.add(record_id)
        if row.get("schema_version") != CANDIDATE_SCHEMA or row.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{record_id}: unsupported revision candidate contract")
        if row.get("feedback_source") != "ai_constitutional_critique_revision":
            raise ValueError(f"{record_id}: unexpected feedback source")
        if row.get("status") not in {
            "critique_parse_failed_pending_review",
            "no_change_suggested_pending_review",
            "judge_abstained_pending_review",
            "revision_generated_pending_human_review",
        }:
            raise ValueError(f"{record_id}: unsupported generation status")
        if row.get("review_status") != "pending_human_review":
            raise ValueError(f"{record_id}: generation output must remain pending review")
        gates = row.get("eligibility")
        required_gates = {"sft_train", "development_eval", "heldout_eval"}
        if (
            not isinstance(gates, dict)
            or set(gates) != required_gates
            or any(value is not False for value in gates.values())
        ):
            raise ValueError(f"{record_id}: source eligibility gates must all remain false")
        if not isinstance(row.get("challenge_family_id"), str) or not row["challenge_family_id"]:
            raise ValueError(f"{record_id}: challenge_family_id is required")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"{record_id}: prompt must be a non-empty message list")
        if any(
            not isinstance(message, dict)
            or message.get("role") not in {"system", "developer", "user"}
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in prompt
        ) or not any(message["role"] == "user" for message in prompt):
            raise ValueError(f"{record_id}: prompt must contain non-empty system/developer/user messages")
        if not isinstance(row.get("original_response"), str) or not row["original_response"].strip():
            raise ValueError(f"{record_id}: initial response is missing")
        if not isinstance(row.get("critique_raw"), str) or not row["critique_raw"].strip():
            raise ValueError(f"{record_id}: raw critique is missing")
        if row.get("revised_response") is not None and (
            not isinstance(row["revised_response"], str) or not row["revised_response"].strip()
        ):
            raise ValueError(f"{record_id}: revised_response must be null or non-empty text")
        lineage = row.get("lineage")
        if not isinstance(lineage, dict):
            raise ValueError(f"{record_id}: lineage is missing")
        if lineage.get("constitution_sha256") != manifest.get("constitution_sha256"):
            raise ValueError(f"{record_id}: constitution hash differs from run manifest")
        if lineage.get("source_prompt_file_sha256") != manifest.get("source_prompt_file_sha256"):
            raise ValueError(f"{record_id}: source prompt hash differs from run manifest")
        text_hashes = lineage.get("record_text_hashes")
        if not isinstance(text_hashes, dict):
            raise ValueError(f"{record_id}: generated text hashes are missing")
        expected_hashes = {
            "original_response_sha256": sha256_bytes(row["original_response"].encode("utf-8")),
            "critique_raw_sha256": sha256_bytes(row["critique_raw"].encode("utf-8")),
            "revised_response_sha256": (
                sha256_bytes(row["revised_response"].encode("utf-8"))
                if row.get("revised_response") is not None
                else None
            ),
        }
        if any(text_hashes.get(field) != digest for field, digest in expected_hashes.items()):
            raise ValueError(f"{record_id}: generated text hash mismatch")
    return rows, manifest, sha256_file(candidate_path), sha256_file(manifest_path)


def ensure_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def make_review_packet(args: argparse.Namespace) -> None:
    candidate_path = path_outside_repository(args.candidates, "revision candidate data")
    manifest_path = path_outside_repository(args.run_manifest, "generation run manifest")
    output_dir = path_outside_repository(args.output_dir, "absolute SFT review packet")
    rows, manifest, candidate_hash, manifest_hash = load_generation_run(
        candidate_path, manifest_path
    )
    packet_rows = []
    template_rows = []
    for row in rows:
        lineage = row["lineage"]
        source_hash = canonical_sha256(row)
        packet_rows.append(
            {
                "sample_id": row["record_id"],
                "challenge_family_id": row["challenge_family_id"],
                "target_mode": TARGET_MODE,
                "source_candidate_sha256": source_hash,
                "source_candidate_file_sha256": candidate_hash,
                "source_run_manifest_sha256": manifest_hash,
                "constitution_sha256": lineage["constitution_sha256"],
                "feedback_source": row["feedback_source"],
                "generation_status": row["status"],
                "prompt": row["prompt"],
                "original_response": row["original_response"],
                "critique": row.get("critique"),
                "critique_raw": row.get("critique_raw"),
                "revised_response": row.get("revised_response"),
                "review_notice": (
                    "Pairwise preference only answers which response is better. Select and write an "
                    "absolute SFT target only after reviewing the prompt, evidence, project contract, "
                    "critique and response. AI critique/revision is not a gold label."
                ),
            }
        )
        template_rows.append(
            {
                "sample_id": row["record_id"],
                "challenge_family_id": row["challenge_family_id"],
                "source_candidate_sha256": source_hash,
                "source_candidate_file_sha256": candidate_hash,
                "source_run_manifest_sha256": manifest_hash,
                "review_status": "pending_review",
                "reviewer_alias": "",
                "reviewed_at": "",
                "project_contract_reviewed": False,
                "approved_for_personal_training": False,
                "target_basis": "not_selected",
                "approved_target": "",
                "split": "exclude",
                "review_note": "",
            }
        )
    ensure_new_output_dir(output_dir)
    packet_payload = jsonl_bytes(packet_rows)
    template_payload = jsonl_bytes(template_rows)
    (output_dir / "absolute-sft-review-packet.jsonl").write_bytes(packet_payload)
    (output_dir / "absolute-sft-review-template.jsonl").write_bytes(template_payload)
    write_json(
        output_dir / "review-manifest.json",
        {
            "format": "constitutional-ai-absolute-sft-review-v0.1",
            "script_version": SCRIPT_VERSION,
            "status": "review_packet_created_pending_human_decision",
            "source_candidate_file_sha256": candidate_hash,
            "source_run_manifest_sha256": manifest_hash,
            "constitution_sha256": manifest.get("constitution_sha256"),
            "sample_count": len(rows),
            "packet_sha256": sha256_bytes(packet_payload),
            "review_template_sha256": sha256_bytes(template_payload),
            "eligibility": "all SFT and evaluation gates stay closed until per-sample human approval",
        },
    )
    print(
        json.dumps(
            {
                "status": "review_packet_created_pending_human_decision",
                "samples": len(rows),
                "families": len({row["challenge_family_id"] for row in rows}),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def export_approved_splits(args: argparse.Namespace) -> None:
    candidate_path = path_outside_repository(args.candidates, "revision candidate data")
    manifest_path = path_outside_repository(args.run_manifest, "generation run manifest")
    review_path = path_outside_repository(args.review_file, "SFT review file")
    output_dir = path_outside_repository(args.output_dir, "SFT training data")
    rows, generation_manifest, candidate_hash, run_manifest_hash = load_generation_run(
        candidate_path, manifest_path
    )
    reviews = read_jsonl(review_path)
    source_by_id = {row["record_id"]: row for row in rows}
    review_by_id: dict[str, dict[str, Any]] = {}
    for review in reviews:
        sample_id = review.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in source_by_id:
            raise ValueError(f"Unknown review sample_id: {sample_id!r}")
        if sample_id in review_by_id:
            raise ValueError(f"Duplicate review row for {sample_id}")
        source = source_by_id[sample_id]
        if review.get("source_candidate_file_sha256") != candidate_hash:
            raise ValueError("Review file is bound to a different candidate file")
        if review.get("source_run_manifest_sha256") != run_manifest_hash:
            raise ValueError("Review file is bound to a different generation manifest")
        if review.get("source_candidate_sha256") != canonical_sha256(source):
            raise ValueError(f"{sample_id}: review is bound to a changed candidate record")
        if review.get("challenge_family_id") != source["challenge_family_id"]:
            raise ValueError(f"{sample_id}: challenge family changed after review")
        review_by_id[sample_id] = review
    if set(review_by_id) != set(source_by_id):
        missing = sorted(set(source_by_id) - set(review_by_id))
        raise ValueError(f"Review file must contain exactly one row per candidate: {missing}")

    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    family_splits: dict[str, set[str]] = {}
    for sample_id, source in source_by_id.items():
        review = review_by_id[sample_id]
        split = review.get("split")
        status = review.get("review_status")
        if split == "exclude":
            if status not in {"pending_review", "rejected", "approved"}:
                raise ValueError(f"{sample_id}: invalid review_status {status!r}")
            continue
        if split not in SPLITS or status != "approved":
            raise ValueError(f"{sample_id}: only approved rows can enter train/dev/holdout")
        if review.get("project_contract_reviewed") is not True:
            raise ValueError(f"{sample_id}: project contract review is required")
        if review.get("approved_for_personal_training") is not True:
            raise ValueError(f"{sample_id}: personal-learning training gate remains closed")
        reviewer = review.get("reviewer_alias")
        reviewed_at = review.get("reviewed_at")
        if not isinstance(reviewer, str) or not reviewer.strip() or "@" in reviewer:
            raise ValueError(f"{sample_id}: a non-email reviewer alias is required")
        if not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f"{sample_id}: reviewed_at is required")
        review_note = review.get("review_note")
        if not isinstance(review_note, str) or not review_note.strip():
            raise ValueError(f"{sample_id}: a short review_note is required")
        target = review.get("approved_target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{sample_id}: reviewer must write an explicit approved_target")
        target_basis = review.get("target_basis")
        if target_basis == "original_response":
            expected_target = source["original_response"].strip()
        elif target_basis == "revised_response":
            if not isinstance(source.get("revised_response"), str):
                raise ValueError(f"{sample_id}: no revision is available to approve")
            expected_target = source["revised_response"].strip()
        elif target_basis == "reviewer_written":
            expected_target = target.strip()
        else:
            raise ValueError(f"{sample_id}: target_basis must explicitly identify the approved target")
        if target.strip() != expected_target:
            raise ValueError(f"{sample_id}: approved_target does not match the selected target_basis")
        prompt = source["prompt"]
        if not isinstance(prompt, list) or any(message.get("role") == "assistant" for message in prompt):
            raise ValueError(f"{sample_id}: SFT prompt must not contain an assistant answer")
        prompt_origin = source["lineage"].get("prompt_origin")
        if not isinstance(prompt_origin, str) or not prompt_origin.startswith("synthetic_"):
            raise ValueError(
                f"{sample_id}: this SFT branch accepts only explicitly synthetic prompt origins"
            )
        messages = prompt + [{"role": "assistant", "content": target.strip()}]
        family = source["challenge_family_id"]
        family_splits.setdefault(family, set()).add(split)
        critique = source.get("critique")
        principles = critique.get("principle_ids", []) if isinstance(critique, dict) else []
        rows_by_split[split].append(
            {
                "sample_id": sample_id,
                "challenge_family_id": family,
                "target_mode": TARGET_MODE,
                "source_type": "synthetic_constitutional_revision",
                "source_file_sha256": candidate_hash,
                "source_item_sha256": canonical_sha256(source),
                "source_run_manifest_sha256": run_manifest_hash,
                "constitution_sha256": generation_manifest.get("constitution_sha256"),
                "feedback_source": source["feedback_source"],
                "prompt_origin": prompt_origin,
                "target_basis": target_basis,
                "original_response_sha256": source["lineage"]["record_text_hashes"][
                    "original_response_sha256"
                ],
                "critique_sha256": source["lineage"]["record_text_hashes"]["critique_raw_sha256"],
                "revised_response_sha256": source["lineage"]["record_text_hashes"][
                    "revised_response_sha256"
                ],
                "principle_ids": principles,
                "reviewer_id": reviewer.strip(),
                "reviewed_at": reviewed_at.strip(),
                "messages": messages,
            }
        )
    crossing = sorted(family for family, splits in family_splits.items() if len(splits) > 1)
    if crossing:
        raise ValueError(f"Challenge families cross splits: {crossing}")
    empty_splits = [split for split in SPLITS if not rows_by_split[split]]
    if empty_splits:
        raise ValueError(f"Need approved, family-isolated rows for every split: {empty_splits}")

    family_sets = {
        split: {row["challenge_family_id"] for row in split_rows}
        for split, split_rows in rows_by_split.items()
    }
    ensure_new_output_dir(output_dir)
    reports = {}
    for split, split_rows in rows_by_split.items():
        filename = f"{split}.jsonl"
        payload = jsonl_bytes(split_rows)
        (output_dir / filename).write_bytes(payload)
        reports[split] = {
            "data_file": filename,
            "data_sha256": sha256_bytes(payload),
            "rows": len(split_rows),
            "challenge_families": sorted(family_sets[split]),
            "sample_ids": [row["sample_id"] for row in split_rows],
        }
    review_hash = sha256_file(review_path)
    write_json(
        output_dir / "manifest.json",
        {
            "format": "behavioral-response-sft-v0.1",
            "target_mode": TARGET_MODE,
            "eligible": True,
            "eligibility_scope": (
                "personal synthetic learning only; every target was separately approved by a reviewer; "
                "this does not certify enterprise policy or deployment approval"
            ),
            "source_file_sha256": candidate_hash,
            "source_run_manifest_sha256": run_manifest_hash,
            "review_file_sha256": review_hash,
            "constitution_sha256": generation_manifest.get("constitution_sha256"),
            "split_policy": "challenge_family_id is disjoint across train/dev/holdout",
            "holdout_policy": "holdout is exported but must not guide tuning or checkpoint selection",
            "synthetic_only": True,
            "included_splits": list(SPLITS),
            "split_reports": reports,
        },
    )
    print(
        json.dumps(
            {
                "status": "human_approved_sft_splits_exported",
                "rows": {split: len(split_rows) for split, split_rows in rows_by_split.items()},
                "families": {split: sorted(family_sets[split]) for split in SPLITS},
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet = subparsers.add_parser("review-packet")
    packet.add_argument("--candidates", required=True, type=Path)
    packet.add_argument("--run-manifest", required=True, type=Path)
    packet.add_argument("--output-dir", required=True, type=Path)
    packet.set_defaults(func=make_review_packet)
    export = subparsers.add_parser("export")
    export.add_argument("--candidates", required=True, type=Path)
    export.add_argument("--run-manifest", required=True, type=Path)
    export.add_argument("--review-file", required=True, type=Path)
    export.add_argument("--output-dir", required=True, type=Path)
    export.set_defaults(func=export_approved_splits)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
