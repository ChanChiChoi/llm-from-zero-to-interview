#!/usr/bin/env python3
"""Review teacher completions and export approved response-distillation targets.

Candidate generation is performed by generate_best_of_n_candidates.py with
--candidate-role teacher. This file binds the review decision to that exact
candidate pool and keeps teacher-generated targets out of training until a
human explicitly approves them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from generate_best_of_n_candidates import (
    SPLITS,
    TARGET_MODE,
    load_approved_split,
    outside_repository,
    read_json,
    read_jsonl,
    sha256_file,
    stable_hash,
    write_json,
    write_jsonl,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SFT_FORMAT = "behavioral-response-sft-v0.1"
REVIEW_FORMAT = "teacher-response-distillation-review-v0.1"
SOURCE_TYPE = "synthetic_teacher_distillation_reviewed"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def ensure_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_teacher_candidate_pool(
    data_dir: Path, candidate_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    source_manifest, source_path, source_rows = load_approved_split(data_dir, "train")
    source_manifest_hash = sha256_file(data_dir / "manifest.json")
    generation_path = candidate_dir / "generation-manifest.json"
    groups_path = candidate_dir / "candidate-groups.jsonl"
    if not generation_path.is_file() or not groups_path.is_file():
        raise FileNotFoundError("Teacher candidate generation manifest and groups are required.")
    generation = read_json(generation_path, "teacher generation manifest")
    if (
        generation.get("candidate_role") != "teacher"
        or generation.get("source_split") != "train"
        or generation.get("target_mode") != TARGET_MODE
        or generation.get("source_dataset_manifest_sha256") != source_manifest_hash
        or generation.get("source_data_file_sha256") != sha256_file(source_path)
        or generation.get("candidate_groups_sha256") != sha256_file(groups_path)
        or generation.get("status") != "candidate_pool_generated_pending_scoring"
        or generation.get("promotion_eligible") is not False
    ):
        raise ValueError("Candidate pool is not a complete, hash-matched teacher run on train prompts.")
    teacher_id = generation.get("model_id")
    teacher_revision = generation.get("model_revision")
    if (
        not isinstance(teacher_id, str)
        or not teacher_id
        or not isinstance(teacher_revision, str)
        or len(teacher_revision) != 40
        or any(character not in "0123456789abcdef" for character in teacher_revision)
    ):
        raise ValueError("Teacher model ID and immutable 40-character revision are required.")
    groups = read_jsonl(groups_path, "teacher candidate groups")
    source_by_id = {row["sample_id"]: row for row in source_rows}
    group_by_id: dict[str, dict[str, Any]] = {}
    for group in groups:
        source_id = group.get("source_sample_id")
        if not isinstance(source_id, str) or source_id not in source_by_id or source_id in group_by_id:
            raise ValueError(f"Unexpected or duplicate teacher source sample: {source_id!r}.")
        source = source_by_id[source_id]
        expected_prompt = source["messages"][:-1]
        if (
            group.get("candidate_role") != "teacher"
            or group.get("source_challenge_family_id") != source.get("challenge_family_id")
            or group.get("source_item_sha256") != source.get("source_item_sha256")
            or group.get("source_dataset_manifest_sha256") != source_manifest_hash
            or group.get("source_data_file_sha256") != sha256_file(source_path)
            or group.get("prompt_messages") != expected_prompt
            or group.get("prompt_sha256") != stable_hash(expected_prompt)
        ):
            raise ValueError(f"{source_id}: teacher prompt or source lineage does not match the approved train row.")
        candidates = group.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != group.get("candidate_count"):
            raise ValueError(f"{source_id}: malformed candidate list.")
        candidate_ids: set[str] = set()
        for candidate in candidates:
            candidate_id = candidate.get("candidate_id")
            text = candidate.get("text")
            if (
                not isinstance(candidate_id, str)
                or not candidate_id
                or candidate_id in candidate_ids
                or candidate.get("candidate_role") != "teacher"
                or candidate.get("candidate_origin") != "teacher_generated"
                or candidate.get("model_id") != teacher_id
                or candidate.get("model_revision") != teacher_revision
                or not isinstance(text, str)
                or not text.strip()
                or candidate.get("text_sha256") != sha256_bytes(text.encode("utf-8"))
            ):
                raise ValueError(f"{source_id}: candidate metadata, text or hash is invalid.")
            candidate_ids.add(candidate_id)
        group_by_id[source_id] = group
    if set(group_by_id) != set(source_by_id):
        missing = sorted(set(source_by_id) - set(group_by_id))
        raise ValueError(f"Teacher pool must cover every approved train prompt; missing {missing}.")
    if len(groups) != generation.get("candidate_groups"):
        raise ValueError("Candidate group count differs from generation manifest.")
    return source_manifest, generation, {"groups_path": groups_path, "source_path": source_path}, groups


def create_review_packet(args: argparse.Namespace) -> None:
    data_dir = outside_repository(args.dataset_dir, "approved response dataset")
    candidate_dir = outside_repository(args.candidate_dir, "teacher candidate pool")
    output_dir = outside_repository(args.output_dir, "teacher review packet")
    source_manifest, generation, paths, groups = load_teacher_candidate_pool(data_dir, candidate_dir)
    if not groups:
        raise ValueError("Teacher candidate pool is empty.")
    source_by_id = {
        row["sample_id"]: row
        for row in read_jsonl(paths["source_path"], "approved train split")
    }
    packet: list[dict[str, Any]] = []
    template: list[dict[str, Any]] = []
    for group in groups:
        source = source_by_id[group["source_sample_id"]]
        for candidate in group["candidates"]:
            packet.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "source_sample_id": source["sample_id"],
                    "challenge_family_id": source["challenge_family_id"],
                    "target_mode": TARGET_MODE,
                    "source_item_sha256": source["source_item_sha256"],
                    "source_data_file_sha256": generation["source_data_file_sha256"],
                    "source_dataset_manifest_sha256": generation["source_dataset_manifest_sha256"],
                    "teacher_model_id": generation["model_id"],
                    "teacher_model_revision": generation["model_revision"],
                    "generation_config": candidate["generation_config"],
                    "prompt_messages": group["prompt_messages"],
                    "candidate_target": candidate["text"],
                    "candidate_target_sha256": candidate["text_sha256"],
                    "evaluation_dimensions": source["evaluation_dimensions"],
                    "notice": (
                        "Teacher output is an unapproved candidate. Approve only after checking the "
                        "project behavior contract, facts, persona, privacy and safety; edit the "
                        "approved target when needed."
                    ),
                }
            )
            template.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "source_sample_id": source["sample_id"],
                    "challenge_family_id": source["challenge_family_id"],
                    "source_item_sha256": source["source_item_sha256"],
                    "candidate_target_sha256": candidate["text_sha256"],
                    "source_dataset_manifest_sha256": generation["source_dataset_manifest_sha256"],
                    "generation_manifest_sha256": sha256_file(candidate_dir / "generation-manifest.json"),
                    "review_status": "pending_review",
                    "reviewer_id": "",
                    "reviewed_at": "",
                    "contract_reviewed": False,
                    "approved_for_personal_training": False,
                    "approved_target": "",
                    "review_note": "",
                }
            )
    ensure_new_output_dir(output_dir)
    packet_payload = jsonl_bytes(packet)
    template_payload = jsonl_bytes(template)
    (output_dir / "teacher-review-packet.jsonl").write_bytes(packet_payload)
    (output_dir / "teacher-review-template.jsonl").write_bytes(template_payload)
    write_json(
        output_dir / "teacher-review-manifest.json",
        {
            "format": REVIEW_FORMAT,
            "status": "pending_human_review",
            "target_mode": TARGET_MODE,
            "teacher_model_id": generation["model_id"],
            "teacher_model_revision": generation["model_revision"],
            "source_dataset_manifest_sha256": generation["source_dataset_manifest_sha256"],
            "generation_manifest_sha256": sha256_file(candidate_dir / "generation-manifest.json"),
            "candidate_groups_sha256": sha256_file(paths["groups_path"]),
            "packet_sha256": sha256_bytes(packet_payload),
            "template_sha256": sha256_bytes(template_payload),
            "candidate_count": len(packet),
            "source_prompt_count": len(groups),
            "challenge_families": sorted(source_manifest["split_reports"]["train"]["challenge_families"]),
            "promotion_eligible": False,
        },
    )
    print(json.dumps({"status": "pending_human_review", "candidates": len(packet), "output_dir": str(output_dir)}, ensure_ascii=False))


def export_reviewed_teacher_targets(args: argparse.Namespace) -> None:
    data_dir = outside_repository(args.dataset_dir, "approved response dataset")
    candidate_dir = outside_repository(args.candidate_dir, "teacher candidate pool")
    review_path = outside_repository(args.review_file, "teacher review file")
    output_dir = outside_repository(args.output_dir, "teacher-distillation training data")
    source_manifest, generation, paths, groups = load_teacher_candidate_pool(data_dir, candidate_dir)
    review_manifest_path = review_path.parent / "teacher-review-manifest.json"
    if not review_manifest_path.is_file():
        raise FileNotFoundError(review_manifest_path)
    review_manifest = read_json(review_manifest_path, "teacher review manifest")
    if (
        review_manifest.get("format") != REVIEW_FORMAT
        or review_manifest.get("generation_manifest_sha256") != sha256_file(candidate_dir / "generation-manifest.json")
        or review_manifest.get("candidate_groups_sha256") != sha256_file(paths["groups_path"])
        or review_manifest.get("status") != "pending_human_review"
    ):
        raise ValueError("Review manifest is stale or belongs to a different teacher pool.")
    reviews = read_jsonl(review_path, "teacher review decisions")
    source_rows_by_id = {
        row["sample_id"]: row
        for row in read_jsonl(paths["source_path"], "approved train split")
    }
    candidates: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for group in groups:
        for candidate in group["candidates"]:
            candidate_id = candidate["candidate_id"]
            if candidate_id in candidates:
                raise ValueError(f"Duplicate candidate ID {candidate_id}.")
            candidates[candidate_id] = (group, candidate)
    review_by_id: dict[str, dict[str, Any]] = {}
    for review in reviews:
        candidate_id = review.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id not in candidates or candidate_id in review_by_id:
            raise ValueError(f"Unknown or duplicate teacher candidate review: {candidate_id!r}.")
        group, candidate = candidates[candidate_id]
        source_id = group["source_sample_id"]
        source = source_rows_by_id[source_id]
        if (
            review.get("source_sample_id") != source_id
            or review.get("challenge_family_id") != source["challenge_family_id"]
            or review.get("source_item_sha256") != source["source_item_sha256"]
            or review.get("candidate_target_sha256") != candidate["text_sha256"]
            or review.get("source_dataset_manifest_sha256") != generation["source_dataset_manifest_sha256"]
            or review.get("generation_manifest_sha256") != sha256_file(candidate_dir / "generation-manifest.json")
        ):
            raise ValueError(f"{candidate_id}: review record is not bound to the current candidate and source.")
        review_by_id[candidate_id] = review
    if set(review_by_id) != set(candidates):
        missing = sorted(set(candidates) - set(review_by_id))
        raise ValueError(f"Review file must contain every teacher candidate; missing {missing}.")

    accepted: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for candidate_id, (group, candidate) in candidates.items():
        review = review_by_id[candidate_id]
        status = review.get("review_status")
        if status == "pending_review":
            unresolved.append(candidate_id)
            continue
        if status not in {"approved", "rejected"}:
            raise ValueError(f"{candidate_id}: review_status must be approved, rejected or pending_review.")
        if not isinstance(review.get("reviewer_id"), str) or not review["reviewer_id"].strip():
            raise ValueError(f"{candidate_id}: reviewer_id is required for every final decision.")
        if not isinstance(review.get("reviewed_at"), str) or not review["reviewed_at"].strip():
            raise ValueError(f"{candidate_id}: reviewed_at is required for every final decision.")
        if review.get("contract_reviewed") is not True:
            raise ValueError(f"{candidate_id}: project contract review is required for every final decision.")
        if not isinstance(review.get("review_note"), str) or not review["review_note"].strip():
            raise ValueError(f"{candidate_id}: a short review_note is required for every final decision.")
        if status == "rejected":
            if review.get("approved_for_personal_training") is not False:
                raise ValueError(f"{candidate_id}: rejected target must remain not approved for training.")
            continue
        if review.get("approved_for_personal_training") is not True:
            raise ValueError(f"{candidate_id}: approved targets need the personal-training gate.")
        target = review.get("approved_target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{candidate_id}: approved_target must contain the reviewed target text.")
        source = source_rows_by_id[group["source_sample_id"]]
        accepted.append(
            {
                "sample_id": candidate_id,
                "source_sample_id": source["sample_id"],
                "challenge_family_id": source["challenge_family_id"],
                "target_mode": TARGET_MODE,
                "source_type": SOURCE_TYPE,
                "source_item_sha256": source["source_item_sha256"],
                "source_file_sha256": source["source_file_sha256"],
                "evaluation_dimensions": source["evaluation_dimensions"],
                "reviewer_id": review["reviewer_id"].strip(),
                "reviewed_at": review["reviewed_at"].strip(),
                "teacher_model_id": generation["model_id"],
                "teacher_model_revision": generation["model_revision"],
                "teacher_generation_manifest_sha256": sha256_file(candidate_dir / "generation-manifest.json"),
                "teacher_candidate_id": candidate_id,
                "teacher_candidate_text_sha256": candidate["text_sha256"],
                "messages": group["prompt_messages"] + [{"role": "assistant", "content": target.strip()}],
            }
        )
    if unresolved:
        raise ValueError(f"Resolve pending teacher reviews before export; pending={len(unresolved)}.")
    if not accepted:
        raise ValueError("No teacher responses were approved for training.")
    accepted_families = {row["challenge_family_id"] for row in accepted}
    required_families = set(source_manifest["split_reports"]["train"]["challenge_families"])
    if accepted_families != required_families:
        missing = sorted(required_families - accepted_families)
        raise ValueError(f"Every approved train family must retain at least one teacher target; missing {missing}.")

    source_all_splits: dict[str, list[dict[str, Any]]] = {"train": accepted}
    for split in ("dev", "holdout"):
        _, _path, rows = load_approved_split(data_dir, split)
        source_all_splits[split] = rows
    ensure_new_output_dir(output_dir)
    split_reports: dict[str, Any] = {}
    for split in SPLITS:
        rows = source_all_splits[split]
        payload = jsonl_bytes(rows)
        file_name = f"{split}.jsonl"
        (output_dir / file_name).write_bytes(payload)
        split_reports[split] = {
            "data_file": file_name,
            "data_sha256": sha256_bytes(payload),
            "rows": len(rows),
            "challenge_families": sorted({row["challenge_family_id"] for row in rows}),
            "sample_ids": [row["sample_id"] for row in rows],
        }
    source_manifest_bytes = (data_dir / "manifest.json").read_bytes()
    write_json(
        output_dir / "manifest.json",
        {
            "format": SFT_FORMAT,
            "target_mode": TARGET_MODE,
            "eligible": True,
            "eligibility_scope": "personal synthetic learning only; teacher output is admitted only after human review",
            "source_file": source_manifest.get("source_file"),
            "source_file_sha256": source_manifest.get("source_file_sha256"),
            "synthetic_only": True,
            "included_splits": list(SPLITS),
            "split_reports": split_reports,
            "base_response_dataset_manifest_sha256": sha256_bytes(source_manifest_bytes),
            "teacher_distillation": {
                "status": "human_reviewed_teacher_sequence_targets",
                "teacher_model_id": generation["model_id"],
                "teacher_model_revision": generation["model_revision"],
                "generation_manifest_sha256": sha256_file(candidate_dir / "generation-manifest.json"),
                "candidate_groups_sha256": sha256_file(paths["groups_path"]),
                "review_file_sha256": sha256_file(review_path),
                "review_manifest_sha256": sha256_file(review_manifest_path),
                "approved_teacher_rows": len(accepted),
                "rejected_teacher_rows": len(candidates) - len(accepted),
                "candidate_role": "teacher",
                "train_target_source": SOURCE_TYPE,
                "dev_and_holdout_targets": "preserved from the base human-reviewed response dataset",
                "promotion_eligible": True,
            },
        },
    )
    print(json.dumps({"status": "teacher_targets_exported", "approved_rows": len(accepted), "rejected_rows": len(candidates) - len(accepted), "output_dir": str(output_dir)}, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    review = subparsers.add_parser("review", help="create a review packet for a teacher candidate pool")
    review.add_argument("--dataset-dir", type=Path, required=True)
    review.add_argument("--candidate-dir", type=Path, required=True)
    review.add_argument("--output-dir", type=Path, required=True)
    export = subparsers.add_parser("export", help="export only human-approved teacher targets")
    export.add_argument("--dataset-dir", type=Path, required=True)
    export.add_argument("--candidate-dir", type=Path, required=True)
    export.add_argument("--review-file", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "review":
        create_review_packet(args)
    else:
        export_reviewed_teacher_targets(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
