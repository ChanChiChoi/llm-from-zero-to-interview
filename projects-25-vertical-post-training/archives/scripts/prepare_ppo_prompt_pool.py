#!/usr/bin/env python3
"""Create a hash-bound prompt-only PPO rollout pool from the RM training split."""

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
SCRIPT_VERSION = "ppo-prompt-pool-v0.1"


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


def synthetic_only(values: dict[str, Any]) -> bool:
    names = [str(name).lower() for name, count in values.items() if count]
    return bool(names) and all("synthetic" in name or "hand_authored" in name for name in names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--min-input-tokens", type=int, default=4)
    parser.add_argument(
        "--challenge-families",
        help="Optional comma-separated challenge families for one domain-specialized PPO teacher.",
    )
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()

    train_path = outside_repository(args.train_data, "PPO train data")
    manifest_path = outside_repository(args.dataset_manifest, "Reward dataset manifest")
    output_dir = outside_repository(args.output_dir, "PPO prompt pool output")
    if not train_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Train JSONL and its Reward dataset manifest must exist")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    if args.max_input_tokens < 1 or args.min_input_tokens < 1:
        raise ValueError("Token limits must be positive")
    if args.min_input_tokens > args.max_input_tokens:
        raise ValueError("min-input-tokens cannot exceed max-input-tokens")

    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("schema_version") not in {"reward-preference-dataset-v0.2", "reward-preference-dataset-v0.3"}:
        raise ValueError("Unsupported Reward dataset manifest schema")
    if dataset_manifest.get("status") != "prepared_from_approved_canonical_preferences":
        raise ValueError("PPO accepts only an approved canonical preference split")
    if dataset_manifest.get("target_mode") != "assistant_behavioral_response":
        raise ValueError("PPO prompt pool requires target_mode=assistant_behavioral_response")
    train_report = dataset_manifest.get("split_reports", {}).get("train", {})
    if train_report.get("sha256") != sha256_file(train_path):
        raise ValueError("Train JSONL hash does not match the Reward dataset manifest")

    candidate_origins = dataset_manifest.get("candidate_origin_counts", {})
    prompt_origins = dataset_manifest.get("prompt_origin_counts", {})
    pilot_only = synthetic_only(prompt_origins) or (
        bool(candidate_origins)
        and all("synthetic_hand_authored_for_rubric_pilot" in str(name) for name in candidate_origins)
    )
    if pilot_only and not args.allow_pilot:
        raise ValueError(
            "This split is a synthetic/hand-authored pilot. Pass --allow-pilot for a "
            "non-promotable pipeline exercise only."
        )

    source_rows = read_jsonl(train_path)
    if not source_rows:
        raise ValueError("Reward train split is empty")
    for index, row in enumerate(source_rows, start=1):
        if row.get("target_mode") != "assistant_behavioral_response":
            raise ValueError(f"row {index}: incompatible target_mode")
        prompt = row.get("prompt")
        family = row.get("challenge_family_id")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"row {index}: prompt must be a non-empty message list")
        if not isinstance(family, str) or not family:
            raise ValueError(f"row {index}: challenge_family_id is required")
        for message in prompt:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(f"row {index}: prompt roles/content are invalid")

    requested_families = None
    if args.challenge_families:
        requested_families = sorted({value.strip() for value in args.challenge_families.split(",") if value.strip()})
        if not requested_families:
            raise ValueError("--challenge-families must contain at least one non-empty family ID")
        available_families = {row["challenge_family_id"] for row in source_rows}
        missing_families = sorted(set(requested_families) - available_families)
        if missing_families:
            raise ValueError(f"Requested challenge families are absent from train data: {missing_families}")
        source_rows = [row for row in source_rows if row["challenge_family_id"] in set(requested_families)]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        trust_remote_code=False,
    )
    if not tokenizer.chat_template:
        raise ValueError("Policy tokenizer has no chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    template_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()

    unique: dict[str, dict[str, Any]] = {}
    token_lengths: list[int] = []
    family_ids: set[str] = set()
    for row in source_rows:
        prompt = row["prompt"]
        family = row["challenge_family_id"]
        prompt_hash = stable_sha256(prompt)
        family_ids.add(family)
        if prompt_hash in unique:
            unique[prompt_hash]["challenge_family_ids"].add(family)
            continue
        input_ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        if not isinstance(input_ids, list) or not input_ids:
            raise ValueError("Chat template returned no token IDs")
        if len(input_ids) < args.min_input_tokens:
            raise ValueError(
                f"Prompt {prompt_hash[:12]} has only {len(input_ids)} tokens; review the prompt."
            )
        if len(input_ids) > args.max_input_tokens:
            raise ValueError(
                f"Prompt {prompt_hash[:12]} has {len(input_ids)} tokens, above "
                f"--max-input-tokens={args.max_input_tokens}; revise the prompt or limit."
            )
        token_lengths.append(len(input_ids))
        unique[prompt_hash] = {
            "ppo_prompt_id": prompt_hash,
            "challenge_family_ids": {family},
            "input_ids": [int(token_id) for token_id in input_ids],
        }
    if not requested_families and len(family_ids) < 2:
        raise ValueError("PPO train pool must cover at least two independent challenge families")
    if len(unique) < 2:
        raise ValueError("PPO needs at least two unique prompts for a rollout batch")

    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = output_dir / "train-prompts.jsonl"
    with prompt_path.open("w", encoding="utf-8", newline="\n") as stream:
        for prompt_hash in sorted(unique):
            item = unique[prompt_hash]
            stream.write(
                json.dumps(
                    {
                        "ppo_prompt_id": item["ppo_prompt_id"],
                        "challenge_family_ids": sorted(item["challenge_family_ids"]),
                        "input_ids": item["input_ids"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    manifest = {
        "schema_version": "ppo-prompt-pool-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "prepared_prompt_only_rollout_pool",
        "target_mode": "assistant_behavioral_response",
        "source_split": "train",
        "source_train_data_sha256": sha256_file(train_path),
        "source_reward_dataset_manifest_sha256": sha256_file(manifest_path),
        "policy_tokenizer_model_id": args.model_id,
        "policy_tokenizer_revision": args.model_revision,
        "tokenizer_chat_template_sha256": template_hash,
        "prompt_jsonl_sha256": sha256_file(prompt_path),
        "unique_prompts": len(unique),
        "source_preference_rows": len(source_rows),
        "challenge_family_selection": "explicit" if requested_families else "all_train_families",
        "challenge_family_count": len(family_ids),
        "challenge_family_ids": sorted(family_ids),
        "token_lengths": {
            "min": min(token_lengths),
            "median": statistics.median(token_lengths),
            "max": max(token_lengths),
        },
        "candidate_origin_counts": candidate_origins,
        "prompt_origin_counts": prompt_origins,
        "pilot_only": pilot_only,
        "promotion_eligible": not pilot_only,
        "interpretation_boundary": (
            "Contains prompt token IDs only from the Reward Model train split. "
            "Chosen/rejected responses, validation, and frozen holdout are excluded."
        ),
    }
    manifest_path_out = output_dir / "ppo-prompt-pool-manifest.json"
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
                "challenge_family_ids": manifest["challenge_family_ids"],
                "pilot_only": pilot_only,
                "manifest": str(manifest_path_out),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
