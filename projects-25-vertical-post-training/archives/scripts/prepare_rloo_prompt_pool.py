#!/usr/bin/env python3
"""Prepare a hash-bound conversational prompt-only pool for the TRL RLOO branch."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
SCRIPT_VERSION = "rloo-prompt-pool-v0.1"
TARGET_MODE = "assistant_behavioral_response"
VALID_REVIEW_STATUSES = {"single_rater_preference", "unanimous_preference"}
AI_REVIEW_STATUS = "ai_preference_human_calibrated"
FEEDBACK_SOURCES = {"human_preference", "ai_preference"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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


def validate_source_rows(
    rows: list[dict[str, Any]], minimum_annotators: int, feedback_source: str
) -> tuple[set[str], dict[str, int]]:
    if not rows:
        raise ValueError("Reward train split is empty")
    seen_pair_ids: set[str] = set()
    family_ids: set[str] = set()
    prompt_origins: dict[str, int] = {}
    for index, row in enumerate(rows, start=1):
        pair_id = row.get("pair_id")
        family_id = row.get("challenge_family_id")
        prompt_origin = row.get("prompt_origin")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen_pair_ids:
            raise ValueError(f"row {index}: pair_id must be present and unique")
        seen_pair_ids.add(pair_id)
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"row {index}: challenge_family_id is required")
        family_ids.add(family_id)
        if row.get("target_mode") != TARGET_MODE:
            raise ValueError(f"row {index}: only assistant_behavioral_response is accepted")
        if row.get("feedback_source") != feedback_source:
            raise ValueError(f"row {index}: expected feedback_source={feedback_source}")
        allowed_statuses = {AI_REVIEW_STATUS} if feedback_source == "ai_preference" else VALID_REVIEW_STATUSES
        if row.get("review_status") not in allowed_statuses:
            raise ValueError(f"row {index}: unresolved preferences cannot feed the rollout pool")
        annotators = row.get("distinct_annotator_count")
        if (
            not isinstance(annotators, int)
            or isinstance(annotators, bool)
            or annotators < minimum_annotators
        ):
            raise ValueError(f"row {index}: below the configured reviewer threshold")
        if feedback_source == "ai_preference":
            for field in (
                "ai_label_file_sha256",
                "ai_run_manifest_sha256",
                "calibration_report_sha256",
                "judge_profile_sha256",
                "calibration_approval_actor",
                "calibration_approval_timestamp",
                "reviewer_alias",
                "reviewed_at",
            ):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"row {index}: AI feedback lineage is missing {field}")
            order_audit = row.get("ai_order_bias_audit")
            if (
                row.get("ai_label_status") != "stable_preference_pending_human_calibration"
                or not isinstance(order_audit, dict)
                or order_audit.get("same_candidate_preferred") is not True
            ):
                raise ValueError(f"row {index}: unstable AI labels cannot feed the rollout pool")
        if not isinstance(prompt_origin, str) or not prompt_origin:
            raise ValueError(f"row {index}: prompt_origin is required")
        prompt_origins[prompt_origin] = prompt_origins.get(prompt_origin, 0) + 1
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"row {index}: prompt must be a non-empty message list")
        for message in prompt:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ValueError(f"row {index}: prompt roles/content are invalid")
    if len(family_ids) < 2:
        raise ValueError("RLOO train pool must cover at least two independent challenge families")
    return family_ids, prompt_origins


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--min-input-tokens", type=int, default=4)
    parser.add_argument("--min-annotators", type=int, default=1)
    parser.add_argument(
        "--feedback-source",
        choices=sorted(FEEDBACK_SOURCES),
        default="human_preference",
        help="Select the already approved preference source used to construct this prompt pool.",
    )
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()

    train_path = outside_repository(args.train_data, "Reward train data")
    manifest_path = outside_repository(args.dataset_manifest, "Reward dataset manifest")
    output_dir = outside_repository(args.output_dir, "RLOO prompt-pool output")
    if not train_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Train JSONL and its Reward dataset manifest must exist")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    if args.max_input_tokens < 1 or args.min_input_tokens < 1 or args.min_annotators < 1:
        raise ValueError("Token limits and reviewer threshold must be positive")
    if args.min_input_tokens > args.max_input_tokens:
        raise ValueError("min-input-tokens cannot exceed max-input-tokens")

    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("schema_version") not in {"reward-preference-dataset-v0.2", "reward-preference-dataset-v0.3"}:
        raise ValueError("Unsupported Reward dataset manifest schema")
    if dataset_manifest.get("status") != "prepared_from_approved_canonical_preferences":
        raise ValueError("RLOO requires an approved canonical preference split")
    if dataset_manifest.get("target_mode") != TARGET_MODE:
        raise ValueError(f"RLOO prompt pool requires target_mode={TARGET_MODE}")
    if dataset_manifest.get("feedback_source") != args.feedback_source:
        raise ValueError("Reward dataset feedback source differs from --feedback-source")
    train_report = dataset_manifest.get("split_reports", {}).get("train", {})
    if train_report.get("sha256") != sha256_file(train_path):
        raise ValueError("Train JSONL hash does not match the Reward dataset manifest")

    source_rows = read_jsonl(train_path)
    if train_report.get("rows") != len(source_rows):
        raise ValueError("Train JSONL row count does not match the Reward dataset manifest")
    family_ids, observed_prompt_origins = validate_source_rows(
        source_rows, args.min_annotators, args.feedback_source
    )
    if sorted(family_ids) != sorted(train_report.get("families", [])):
        raise ValueError("Train challenge families do not match the Reward dataset manifest")

    candidate_origins = dataset_manifest.get("candidate_origin_counts", {})
    declared_prompt_origins = dataset_manifest.get("prompt_origin_counts", {})
    prompt_origins = declared_prompt_origins or observed_prompt_origins
    rubric_pilot_only = "synthetic_hand_authored_for_rubric_pilot" in candidate_origins
    synthetic_prompt_pilot_only = bool(prompt_origins) and all(
        "synthetic" in str(origin).lower() or "hand_authored" in str(origin).lower()
        for origin, count in prompt_origins.items()
        if count
    )
    pilot_only = rubric_pilot_only or synthetic_prompt_pilot_only
    if pilot_only and not args.allow_pilot:
        raise ValueError(
            "This split contains only synthetic/hand-authored pilot data. Pass --allow-pilot "
            "for a non-promotable pipeline exercise."
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        trust_remote_code=False,
        padding_side="left",
    )
    if not tokenizer.chat_template:
        raise ValueError("Policy tokenizer has no chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    template_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()

    unique: dict[str, dict[str, Any]] = {}
    unique_token_lengths: dict[str, int] = {}
    for row in source_rows:
        prompt = row["prompt"]
        input_ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(input_ids, dict):
            input_ids = input_ids["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            if len(input_ids) != 1:
                raise ValueError("Expected one prompt per chat-template call")
            input_ids = input_ids[0]
        if (
            not isinstance(input_ids, list)
            or not input_ids
            or any(not isinstance(token_id, int) or isinstance(token_id, bool) for token_id in input_ids)
        ):
            raise ValueError("Chat template did not return one non-empty integer token sequence")
        if len(input_ids) < args.min_input_tokens:
            raise ValueError(f"A prompt has only {len(input_ids)} tokens; review the source prompt")
        if len(input_ids) > args.max_input_tokens:
            raise ValueError(
                f"A prompt has {len(input_ids)} tokens, above --max-input-tokens={args.max_input_tokens}; "
                "revise the sample or agreed length limit rather than silently truncating it."
            )
        token_hash = stable_sha256([int(token_id) for token_id in input_ids])
        unique_token_lengths[token_hash] = len(input_ids)
        unique.setdefault(token_hash, {"prompt": prompt, "challenge_family_ids": set()})
        unique[token_hash]["challenge_family_ids"].add(row["challenge_family_id"])

    if len(unique) < 2:
        raise ValueError("RLOO requires at least two unique prompts in the train pool")

    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = output_dir / "train-prompts.jsonl"
    with prompt_path.open("w", encoding="utf-8", newline="\n") as stream:
        for token_hash in sorted(unique):
            stream.write(
                json.dumps({"prompt": unique[token_hash]["prompt"]}, ensure_ascii=False, sort_keys=True)
                + "\n"
            )

    manifest = {
        "schema_version": "rloo-prompt-pool-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "prepared_prompt_only_rollout_pool",
        "target_mode": TARGET_MODE,
        "feedback_source": args.feedback_source,
        "source_split": "train",
        "source_train_data_sha256": sha256_file(train_path),
        "source_reward_dataset_manifest_sha256": sha256_file(manifest_path),
        "policy_tokenizer_model_id": args.model_id,
        "policy_tokenizer_revision": args.model_revision,
        "tokenizer_chat_template_sha256": template_hash,
        "prompt_jsonl_sha256": sha256_file(prompt_path),
        "unique_prompts": len(unique),
        "source_preference_rows": len(source_rows),
        "challenge_family_count": len(family_ids),
        "challenge_family_ids": sorted(family_ids),
        "prompt_family_map": {
            token_hash: sorted(item["challenge_family_ids"])
            for token_hash, item in sorted(unique.items())
        },
        "token_lengths": {
            "min": min(unique_token_lengths.values()),
            "median": statistics.median(unique_token_lengths.values()),
            "max": max(unique_token_lengths.values()),
        },
        "candidate_origin_counts": candidate_origins,
        "prompt_origin_counts": prompt_origins,
        "pilot_only": pilot_only,
        "promotion_eligible": not pilot_only,
        "interpretation_boundary": (
            "Contains conversational prompt messages only from the Reward Model train split. "
            "Chosen/rejected responses and validation/frozen-holdout prompts are excluded."
        ),
    }
    manifest_path_out = output_dir / "rloo-prompt-pool-manifest.json"
    manifest_path_out.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "unique_prompts": manifest["unique_prompts"],
                "challenge_families": manifest["challenge_family_count"],
                "pilot_only": pilot_only,
                "manifest": str(manifest_path_out),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
