#!/usr/bin/env python3
"""Train matched correctness-only GRPO and Group-Aware GRPO response branches."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer


SCRIPT_VERSION = "group-aware-response-grpo-v0.1"
DATASET_FORMAT = "group-aware-response-dataset-v0.1"
TARGET_MODE = "assistant_behavioral_response"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-grpo.txt"
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.19.0",
    "datasets": "4.7.0",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object_pairs)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line, object_pairs_hook=strict_object_pairs)
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(value, dict):
            raise ValueError(f"{path.name}:{line_number}: expected an object")
        rows.append(value)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must remain outside the Git repository: {resolved}")
    return resolved


def expected_package_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: (expected, versions[name])
        for name, expected in EXPECTED_VERSIONS.items()
        if versions[name] != expected
    }
    if mismatches:
        raise RuntimeError(f"Package versions differ from the locked GRPO stack: {mismatches}")
    return versions


def list_column(value: Any, *, label: str) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        raise ValueError(f"Reward callback is missing {label}")
    return [value]


def completion_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    if (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], dict)
        and isinstance(value[0].get("content"), str)
    ):
        return value[0]["content"]
    return None


def decode_output_set(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        value = json.loads(value, object_pairs_hook=strict_object_pairs)
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError("valid_outputs_json must encode at least two approved outputs")
    outputs: list[dict[str, str]] = []
    ids: set[str] = set()
    texts: set[str] = set()
    for output in value:
        if not isinstance(output, dict):
            raise ValueError("valid output must be an object")
        output_id = output.get("output_id")
        text = output.get("text")
        if (
            not isinstance(output_id, str)
            or not output_id
            or output_id in ids
            or not isinstance(text, str)
            or not text.strip()
            or text in texts
        ):
            raise ValueError("Approved output IDs and texts must be unique non-empty strings")
        outputs.append({"output_id": output_id, "text": text})
        ids.add(output_id)
        texts.add(text)
    return outputs


def build_group_reward(variant: str, expected_group_size: int):
    """Return a GRPO callback that computes reward within each prompt's rollout group."""
    if variant not in {"grpo_valid", "gapo_frequency"}:
        raise ValueError(f"Unsupported variant: {variant}")

    def group_reward(
        completions: list[Any],
        sample_id: list[Any] | str,
        valid_outputs_json: list[Any] | str,
        log_extra: Any = None,
        log_metric: Any = None,
        **kwargs: Any,
    ) -> list[float]:
        if not completions:
            raise ValueError("Group verifier received an empty completion batch")
        sample_ids = [str(item) for item in list_column(sample_id, label="sample_id")]
        output_sets = list_column(valid_outputs_json, label="valid_outputs_json")
        if not (len(completions) == len(sample_ids) == len(output_sets)):
            raise ValueError("Reward callback columns have different lengths")

        grouped_indices: dict[str, list[int]] = defaultdict(list)
        texts: list[str | None] = [completion_text(item) for item in completions]
        for index, current_id in enumerate(sample_ids):
            grouped_indices[current_id].append(index)

        rewards = [0.0] * len(completions)
        matched_ids: list[str] = ["__INVALID__"] * len(completions)
        group_valid_counts = [0] * len(completions)
        group_coverage_counts = [0] * len(completions)
        group_flat_flags = [False] * len(completions)
        for current_id, indices in grouped_indices.items():
            if len(indices) != expected_group_size:
                raise ValueError(
                    f"{current_id}: reward callback saw {len(indices)} completions; "
                    f"expected one complete group of {expected_group_size}"
                )
            canonical_set = decode_output_set(output_sets[indices[0]])
            set_hash = json.dumps(canonical_set, ensure_ascii=False, sort_keys=True)
            if any(
                json.dumps(decode_output_set(output_sets[index]), ensure_ascii=False, sort_keys=True)
                != set_hash
                for index in indices[1:]
            ):
                raise ValueError(f"{current_id}: repeated rollout metadata differs within group")
            text_to_id = {item["text"]: item["output_id"] for item in canonical_set}
            group_matches = {
                index: text_to_id.get(texts[index].strip())
                if isinstance(texts[index], str)
                else None
                for index in indices
            }
            valid_indices = [index for index in indices if group_matches[index] is not None]
            valid_count = len(valid_indices)
            observed_ids = {group_matches[index] for index in valid_indices}
            flat = valid_count == 0 or len(observed_ids) <= 1
            if variant == "grpo_valid":
                for index in indices:
                    rewards[index] = 1.0 if group_matches[index] is not None else -1.0
            elif valid_count == 0:
                for index in indices:
                    rewards[index] = -1.0
            else:
                frequencies = Counter(group_matches[index] for index in valid_indices)
                class_count = len(canonical_set)
                for index in indices:
                    output_id = group_matches[index]
                    if output_id is None:
                        rewards[index] = -1.0
                    else:
                        frequency = frequencies[output_id] / valid_count
                        rewards[index] = 1.0 - (frequency - 1.0 / class_count)
            for index in indices:
                matched_ids[index] = group_matches[index] or "__INVALID__"
                group_valid_counts[index] = valid_count
                group_coverage_counts[index] = len(observed_ids)
                group_flat_flags[index] = flat

        if callable(log_extra):
            log_extra("group_aware_output_id", matched_ids)
            log_extra("group_aware_valid_count", group_valid_counts)
            log_extra("group_aware_coverage_count", group_coverage_counts)
            log_extra("group_aware_flat_reward_group", group_flat_flags)
            log_extra("group_aware_reward", rewards)
        if callable(log_metric):
            log_metric("group_aware/valid_rate", sum(value != "__INVALID__" for value in matched_ids) / len(matched_ids))
            log_metric(
                "group_aware/mean_group_coverage",
                sum(group_coverage_counts[index] for index in range(len(completions))) / len(completions),
            )
            log_metric(
                "group_aware/flat_reward_group_rate",
                sum(group_flat_flags[index] for index in range(len(completions))) / len(completions),
            )
        return rewards

    return group_reward


def read_dataset(dataset_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest_path = dataset_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes, object_pairs_hook=strict_object_pairs)
    if not isinstance(manifest, dict):
        raise ValueError("Dataset manifest must be a JSON object")
    required = {
        "format_version": DATASET_FORMAT,
        "status": "human_reviewed",
        "target_mode": TARGET_MODE,
        "prompt_only": True,
        "synthetic_method_study_only": True,
        "family_split_enforced": True,
        "test_used": False,
        "promotion_eligible": False,
    }
    for field, expected in required.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Dataset manifest has unexpected {field!r}")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("Dataset manifest has no split_reports")
    splits: dict[str, list[dict[str, Any]]] = {}
    family_splits: dict[str, str] = {}
    all_sample_ids: set[str] = set()
    for split in ("train", "dev", "frozen_holdout"):
        report = reports.get(split)
        if not isinstance(report, dict):
            raise ValueError(f"Manifest is missing {split} report")
        filename = report.get("data_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"{split}: invalid data filename")
        path = dataset_dir / filename
        if not path.is_file() or sha256_file(path) != report.get("data_sha256"):
            raise ValueError(f"{split}: data file missing or hash mismatch")
        rows = read_jsonl(path)
        if len(rows) != report.get("rows"):
            raise ValueError(f"{split}: row count differs from manifest")
        if stable_id_hash(rows) != report.get("sample_ids_sha256"):
            raise ValueError(f"{split}: sample ID hash differs from manifest")
        expected_families = report.get("families")
        actual_families = sorted({row.get("challenge_family_id") for row in rows})
        if expected_families != actual_families:
            raise ValueError(f"{split}: challenge family inventory differs from manifest")
        seen: set[str] = set()
        for row in rows:
            sample_id = row.get("sample_id")
            family = row.get("challenge_family_id")
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                raise ValueError(f"{split}: missing or duplicate sample_id")
            if sample_id in all_sample_ids:
                raise ValueError(f"{sample_id}: sample ID appears in multiple splits")
            all_sample_ids.add(sample_id)
            if not isinstance(family, str) or not family:
                raise ValueError(f"{sample_id}: challenge_family_id is required")
            if row.get("target_mode") != TARGET_MODE:
                raise ValueError(f"{sample_id}: unexpected target_mode")
            if row.get("approval", {}).get("status") != "approved":
                raise ValueError(f"{sample_id}: dataset contains an unapproved row")
            if row.get("approval", {}).get("all_variants_equally_acceptable") is not True:
                raise ValueError(f"{sample_id}: the full variant set is not approved")
            prompt = row.get("prompt")
            if (
                not isinstance(prompt, list)
                or len(prompt) != 2
                or [item.get("role") if isinstance(item, dict) else None for item in prompt]
                != ["system", "user"]
                or any(not isinstance(item.get("content"), str) for item in prompt)
            ):
                raise ValueError(f"{sample_id}: invalid prompt contract")
            valid_outputs = decode_output_set(row.get("valid_outputs"))
            user_content = prompt[1]["content"]
            if any(output["text"] not in user_content for output in valid_outputs):
                raise ValueError(f"{sample_id}: every valid output must appear exactly in the prompt")
            previous = family_splits.setdefault(family, split)
            if previous != split:
                raise ValueError(f"Challenge family {family} crosses exported splits")
            seen.add(sample_id)
        splits[split] = rows
    if family_splits != manifest.get("approved_families"):
        raise ValueError("Approved family inventory differs from split data")
    manifest["_manifest_sha256"] = sha256_bytes(manifest_bytes)
    return manifest, splits


def stable_id_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps([row["sample_id"] for row in rows], ensure_ascii=False).encode("utf-8")
    return sha256_bytes(payload)


def validate_sft_start(model_dir: Path, report_path: Path) -> tuple[dict[str, Any], str]:
    report = read_json(report_path)
    if (
        report.get("status") != "trained_and_scored"
        or report.get("method") != "full"
        or report.get("target_mode") != TARGET_MODE
    ):
        raise ValueError("Group-Aware requires a completed full-parameter assistant response SFT report")
    artifacts = report.get("artifacts")
    if (
        not isinstance(artifacts, dict)
        or not isinstance(artifacts.get("checkpoint_dir"), str)
        or Path(artifacts["checkpoint_dir"]).expanduser().resolve() != model_dir
    ):
        raise ValueError("SFT report does not bind this checkpoint directory")
    checkpoint_hash = tree_sha256(model_dir)
    if artifacts.get("checkpoint_or_adapter_sha256") != checkpoint_hash:
        raise ValueError("SFT checkpoint tree hash differs from its run report")
    return report, checkpoint_hash


def package_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: {"expected": expected, "found": versions[name]}
        for name, expected in EXPECTED_VERSIONS.items()
        if expected != versions[name]
    }
    if mismatches:
        raise RuntimeError(f"Locked package versions differ: {mismatches}")
    return versions


def prompt_tokens(tokenizer: Any, prompt: list[dict[str, str]]) -> int:
    input_ids = tokenizer.apply_chat_template(
        prompt,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return int(input_ids.shape[-1])


def js_divergence(probabilities: list[float], target: list[float]) -> float:
    if len(probabilities) != len(target):
        raise ValueError("JSD vectors must have equal length")
    midpoint = [(p + q) / 2.0 for p, q in zip(probabilities, target, strict=True)]

    def kl_divergence(left: list[float], right: list[float]) -> float:
        return sum(
            p * math.log2(p / q)
            for p, q in zip(left, right, strict=True)
            if p > 0.0
        )

    return 0.5 * kl_divergence(probabilities, midpoint) + 0.5 * kl_divergence(target, midpoint)


def evaluate_distribution(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    split_name: str,
    output_path: Path,
    rollouts_per_prompt: int,
    generation_chunk_size: int,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    all_predictions: list[dict[str, Any]] = []
    per_prompt: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            prompt_tensor = tokenizer.apply_chat_template(
                row["prompt"],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            if prompt_tensor.shape[-1] + max_new_tokens > tokenizer.model_max_length:
                raise ValueError(f"{row['sample_id']}: eval prompt exceeds tokenizer context budget")
            input_length = int(prompt_tensor.shape[-1])
            outputs = decode_output_set(row["valid_outputs"])
            text_to_id = {item["text"]: item["output_id"] for item in outputs}
            prompt_digest = hashlib.sha256(row["sample_id"].encode("utf-8")).digest()
            prompt_seed = (seed + int.from_bytes(prompt_digest[:4], "big")) % (2**31 - 1)
            text_results: list[str] = []
            for start in range(0, rollouts_per_prompt, generation_chunk_size):
                count = min(generation_chunk_size, rollouts_per_prompt - start)
                torch.manual_seed(prompt_seed + start)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(prompt_seed + start)
                attention_mask = torch.ones_like(prompt_tensor)
                with torch.inference_mode():
                    sequences = model.generate(
                        input_ids=prompt_tensor,
                        attention_mask=attention_mask,
                        do_sample=True,
                        temperature=temperature,
                        top_p=1.0,
                        max_new_tokens=max_new_tokens,
                        num_return_sequences=count,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                for local_index, token_ids in enumerate(sequences[:, input_length:]):
                    text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                    matched = text_to_id.get(text)
                    prediction = {
                        "sample_id": row["sample_id"],
                        "challenge_family_id": row["challenge_family_id"],
                        "split": split_name,
                        "rollout_index": start + local_index,
                        "matched_output_id": matched,
                        "text": text,
                    }
                    stream.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True) + "\n")
                    all_predictions.append(prediction)
                    text_results.append(text)

            counts = Counter(
                prediction["matched_output_id"]
                for prediction in all_predictions
                if prediction["sample_id"] == row["sample_id"]
                and prediction["matched_output_id"] is not None
            )
            valid_count = sum(counts.values())
            class_ids = [item["output_id"] for item in outputs]
            invalid_count = rollouts_per_prompt - valid_count
            class_frequency = {
                output_id: (counts[output_id] / valid_count if valid_count else None)
                for output_id in class_ids
            }
            valid_only_jsd = (
                js_divergence(
                    [counts[output_id] / valid_count for output_id in class_ids],
                    [1.0 / len(class_ids)] * len(class_ids),
                )
                if valid_count
                else None
            )
            joint_probabilities = [counts[output_id] / rollouts_per_prompt for output_id in class_ids]
            joint_probabilities.append(invalid_count / rollouts_per_prompt)
            joint_target = [1.0 / len(class_ids)] * len(class_ids) + [0.0]
            per_prompt.append(
                {
                    "sample_id": row["sample_id"],
                    "challenge_family_id": row["challenge_family_id"],
                    "rollouts": rollouts_per_prompt,
                    "valid_count": valid_count,
                    "valid_rate": valid_count / rollouts_per_prompt,
                    "invalid_count": invalid_count,
                    "class_coverage_count": sum(counts[output_id] > 0 for output_id in class_ids),
                    "class_count": len(class_ids),
                    "class_frequency_valid_only": class_frequency,
                    "valid_only_jsd_to_uniform_base2": valid_only_jsd,
                    "joint_jsd_to_valid_uniform_with_invalid_bucket_base2": js_divergence(
                        joint_probabilities, joint_target
                    ),
                    "valid_class_repeat_rate": (
                        1.0 - len(counts) / valid_count if valid_count else None
                    ),
                    "unique_valid_class_count": len(counts),
                }
            )

    metric_fields = (
        "valid_rate",
        "class_coverage_count",
        "valid_only_jsd_to_uniform_base2",
        "joint_jsd_to_valid_uniform_with_invalid_bucket_base2",
        "valid_class_repeat_rate",
    )
    means = {
        field: (
            sum(row[field] for row in per_prompt if row[field] is not None)
            / sum(row[field] is not None for row in per_prompt)
            if any(row[field] is not None for row in per_prompt)
            else None
        )
        for field in metric_fields
    }
    return {
        "split": split_name,
        "prompt_count": len(rows),
        "rollouts_per_prompt": rollouts_per_prompt,
        "prompt_macro_means": means,
        "per_prompt": per_prompt,
        "predictions_file": str(output_path),
        "predictions_sha256": sha256_file(output_path),
        "interpretation_boundary": (
            "Exact-match distribution among a tiny synthetic finite-choice task; it does not measure "
            "open-ended response quality or production value."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--sft-checkpoint", required=True, type=Path)
    parser.add_argument("--sft-run-report", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--variant", choices=("grpo_valid", "gapo_frequency"), required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--eval-rollouts-per-prompt", type=int, default=24)
    parser.add_argument("--eval-generation-chunk-size", type=int, default=4)
    parser.add_argument("--eval-temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16"), default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.max_steps, args.save_steps, args.batch_size, args.gradient_accumulation_steps) <= 0:
        raise ValueError("Training step, save, batch, and accumulation values must be positive")
    if args.num_generations < 2:
        raise ValueError("num-generations must be at least two")
    if args.eval_rollouts_per_prompt < 2 or args.eval_generation_chunk_size < 1:
        raise ValueError("Evaluation requires at least two rollouts and a positive chunk size")
    if args.eval_temperature <= 0:
        raise ValueError("eval-temperature must be positive")
    if args.max_completion_length <= 0 or args.max_prompt_tokens <= 0:
        raise ValueError("Token budgets must be positive")

    dataset_dir = outside_repository(args.dataset_dir, "Approved Group-Aware dataset")
    model_dir = outside_repository(args.sft_checkpoint, "Response SFT checkpoint")
    report_path = outside_repository(args.sft_run_report, "Response SFT run report")
    run_dir = outside_repository(args.run_dir, "Group-Aware run output")
    if not model_dir.is_dir() or not report_path.is_file():
        raise FileNotFoundError("Completed response SFT checkpoint and run report are required")
    trainer_output = run_dir / "trainer"
    final_model_dir = run_dir / "final_model"
    allowed_existing = {"preflight-report.json"}
    if run_dir.exists() and any(path.name not in allowed_existing for path in run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    versions = package_versions()
    manifest, splits = read_dataset(dataset_dir)
    if len(splits["train"]) < args.num_generations or not splits["dev"] or not splits["frozen_holdout"]:
        raise ValueError("Approved train/dev/frozen_holdout data is too small for this experiment")
    sft_report, sft_tree_hash = validate_sft_start(model_dir, report_path)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor EOS")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    context_limits = [
        value
        for value in (
            getattr(tokenizer, "model_max_length", None),
            getattr(model_config, "max_position_embeddings", None),
        )
        if isinstance(value, int) and 0 < value < 100_000_000
    ]
    context_limit = min(context_limits) if context_limits else None
    prompt_lengths = {
        split: [prompt_tokens(tokenizer, row["prompt"]) for row in rows]
        for split, rows in splits.items()
    }
    max_prompt_length = max((max(lengths, default=0) for lengths in prompt_lengths.values()), default=0)
    if max_prompt_length > args.max_prompt_tokens:
        raise ValueError(
            f"Longest reviewed prompt is {max_prompt_length} tokens, above max-prompt-tokens="
            f"{args.max_prompt_tokens}; do not silently truncate candidate options"
        )
    if context_limit is not None and max_prompt_length + args.max_completion_length > context_limit:
        raise ValueError("Prompt and completion budgets exceed the model context limit")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 1:
        raise ValueError("This small project adapter currently supports one training process")
    effective_prompt_batch = world_size * args.batch_size * args.gradient_accumulation_steps
    if effective_prompt_batch % args.num_generations != 0:
        raise ValueError("world_size * batch-size * grad-accum must be divisible by num-generations")
    configuration = {
        "variant": args.variant,
        "max_steps": args.max_steps,
        "save_steps": min(args.save_steps, args.max_steps),
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_prompt_batch_size": effective_prompt_batch,
        "num_generations": args.num_generations,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_completion_length": args.max_completion_length,
        "eval_rollouts_per_prompt": args.eval_rollouts_per_prompt,
        "eval_generation_chunk_size": args.eval_generation_chunk_size,
        "eval_temperature": args.eval_temperature,
        "training_temperature": 0.8,
        "seed": args.seed,
        "loss_type": "grpo",
        "scale_rewards": "group",
        "beta": 0.0,
        "optimizer": "adamw_torch",
        "weight_decay": 0.0,
        "warmup_steps": 0,
        "max_grad_norm": 1.0,
        "gradient_checkpointing": True,
        "top_p": 1.0,
        "LoRA": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]},
        "remove_unused_columns": False,
        "group_reward": (
            "correctness_only: valid=1, invalid=-1"
            if args.variant == "grpo_valid"
            else "frequency_aware: valid=1-(within_group_valid_frequency-1/L), invalid=-1"
        ),
    }
    preflight = {
        "status": "preflight_only" if args.preflight_only else "preflight_passed",
        "script_version": SCRIPT_VERSION,
        "variant": args.variant,
        "target_mode": TARGET_MODE,
        "dataset_manifest_sha256": manifest["_manifest_sha256"],
        "sft_run_report_sha256": sha256_file(report_path),
        "sft_checkpoint_tree_sha256": sft_tree_hash,
        "sft_base_model": {
            "id_or_path": sft_report.get("model", {}).get("base_model_name_or_path"),
            "revision": sft_report.get("model", {}).get("base_revision"),
        },
        "versions": versions,
        "code": {
            "runner": str(Path(__file__).resolve()),
            "runner_sha256": sha256_file(Path(__file__).resolve()),
            "requirements": str(REQUIREMENTS_PATH),
            "requirements_sha256": sha256_file(REQUIREMENTS_PATH),
        },
        "splits": {
            split: {
                "rows": len(rows),
                "families": sorted({row["challenge_family_id"] for row in rows}),
                "sample_ids_sha256": stable_id_hash(rows),
                "prompt_token_min": min(prompt_lengths[split]),
                "prompt_token_max": max(prompt_lengths[split]),
            }
            for split, rows in splits.items()
        },
        "model_context_limit": context_limit,
        "training_configuration": configuration,
        "runtime": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "world_size": world_size,
        },
        "holdout_policy": "one post-training distribution report; do not tune after viewing it",
        "promotion_eligible": False,
    }
    preflight_path = run_dir / "preflight-report.json"
    previous_preflight = None
    if preflight_path.is_file():
        previous_preflight = read_json(preflight_path)
    if previous_preflight is not None and not args.preflight_only:
        identity_keys = (
            "script_version",
            "variant",
            "dataset_manifest_sha256",
            "sft_run_report_sha256",
            "sft_checkpoint_tree_sha256",
            "training_configuration",
        )
        if any(previous_preflight.get(key) != preflight.get(key) for key in identity_keys):
            raise ValueError("Training command differs from the recorded preflight identity")
    write_json(preflight_path, preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; no model weights were loaded")
    if final_model_dir.exists() or trainer_output.exists():
        raise FileExistsError("Trainer output or final_model already exists")

    if args.precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested bf16, but the visible CUDA device does not support it")
        dtype, bf16, fp16 = torch.bfloat16, True, False
    elif args.precision == "fp16":
        dtype, bf16, fp16 = torch.float16, False, True
    elif torch.cuda.is_bf16_supported():
        dtype, bf16, fp16 = torch.bfloat16, True, False
    else:
        dtype, bf16, fp16 = torch.float16, False, True

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    train_rows = [
        {
            "prompt": row["prompt"],
            "sample_id": row["sample_id"],
            "challenge_family_id": row["challenge_family_id"],
            "valid_outputs_json": json.dumps(row["valid_outputs"], ensure_ascii=False, separators=(",", ":")),
        }
        for row in splits["train"]
    ]
    dev_rows = [
        {
            "prompt": row["prompt"],
            "sample_id": row["sample_id"],
            "challenge_family_id": row["challenge_family_id"],
            "valid_outputs_json": json.dumps(row["valid_outputs"], ensure_ascii=False, separators=(",", ":")),
        }
        for row in splits["dev"]
    ]
    train_dataset = Dataset.from_list(train_rows)
    dev_dataset = Dataset.from_list(dev_rows)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    training_args = GRPOConfig(
        output_dir=str(trainer_output),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        num_generations_eval=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=0.8,
        top_p=1.0,
        loss_type="grpo",
        scale_rewards="group",
        beta=0.0,
        optim="adamw_torch",
        weight_decay=0.0,
        warmup_steps=0,
        max_grad_norm=1.0,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        bf16=bf16,
        fp16=fp16,
        logging_steps=1,
        save_strategy="steps",
        save_steps=min(args.save_steps, args.max_steps),
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        run_name=f"{SCRIPT_VERSION}-{args.variant}",
    )
    reward_func = build_group_reward(args.variant, args.num_generations)
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=reward_func,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        train_result = trainer.train()
        training_seconds = time.perf_counter() - started
        dev_trainer_metrics = trainer.evaluate(eval_dataset=dev_dataset, metric_key_prefix="eval_dev")
        trainer.model.config.use_cache = True
        trainer.save_model(str(final_model_dir))
        tokenizer.save_pretrained(final_model_dir)
        write_json(
            final_model_dir / "model_lineage.json",
            {
                "method": "Group-Aware GAPO" if args.variant == "gapo_frequency" else "GRPO correctness control",
                "variant": args.variant,
                "target_mode": TARGET_MODE,
                "base_model_name_or_path": sft_report.get("model", {}).get("base_model_name_or_path"),
                "base_revision": sft_report.get("model", {}).get("base_revision"),
                "source_sft_checkpoint_sha256": sft_tree_hash,
                "source_sft_run_report_sha256": sha256_file(report_path),
                "group_aware_dataset_manifest_sha256": manifest["_manifest_sha256"],
                "reward_contract": configuration["group_reward"],
                "promotion_eligible": False,
            },
        )
        dev_distribution = evaluate_distribution(
            trainer.model,
            tokenizer,
            splits["dev"],
            split_name="dev",
            output_path=run_dir / "dev-distribution-predictions.jsonl",
            rollouts_per_prompt=args.eval_rollouts_per_prompt,
            generation_chunk_size=args.eval_generation_chunk_size,
            max_new_tokens=args.max_completion_length,
            temperature=args.eval_temperature,
            seed=args.seed + 10_000,
        )
        frozen_distribution = evaluate_distribution(
            trainer.model,
            tokenizer,
            splits["frozen_holdout"],
            split_name="frozen_holdout",
            output_path=run_dir / "frozen-holdout-distribution-predictions.jsonl",
            rollouts_per_prompt=args.eval_rollouts_per_prompt,
            generation_chunk_size=args.eval_generation_chunk_size,
            max_new_tokens=args.max_completion_length,
            temperature=args.eval_temperature,
            seed=args.seed + 20_000,
        )
        model_tree_hash = tree_sha256(final_model_dir)
        report = {
            "status": "trained_and_distribution_evaluated",
            "script_version": SCRIPT_VERSION,
            "variant": args.variant,
            "method": "Group-Aware Policy Optimization" if args.variant == "gapo_frequency" else "GRPO correctness-only control",
            "target_mode": TARGET_MODE,
            "synthetic_method_study_only": True,
            "promotion_eligible": False,
            "data": {
                "manifest_sha256": manifest["_manifest_sha256"],
                "split_reports": {
                    split: {
                        "rows": len(rows),
                        "sample_ids_sha256": stable_id_hash(rows),
                        "families": sorted({row["challenge_family_id"] for row in rows}),
                    }
                    for split, rows in splits.items()
                },
                "test_used": False,
            },
            "model": {
                "sft_checkpoint": str(model_dir),
                "sft_checkpoint_tree_sha256": sft_tree_hash,
                "sft_run_report_sha256": sha256_file(report_path),
                "base_model_name_or_path": sft_report.get("model", {}).get("base_model_name_or_path"),
                "base_revision": sft_report.get("model", {}).get("base_revision"),
                "final_adapter_dir": str(final_model_dir),
                "final_adapter_tree_sha256": model_tree_hash,
                "trainable_parameters": sum(parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad),
            },
            "training": {
                **configuration,
                "effective_precision": "bf16" if bf16 else "fp16",
                "trainer_metrics": dict(train_result.metrics),
                "dev_trainer_metrics": dev_trainer_metrics,
                "log_history": trainer.state.log_history,
                "elapsed_seconds": round(training_seconds, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
                "package_versions": versions,
            },
            "distribution_evaluation": {
                "dev": dev_distribution,
                "frozen_holdout": frozen_distribution,
                "frozen_holdout_used_for_selection": "reported for the predeclared branch comparison",
                "frozen_holdout_reuse_policy": "after reading this comparison, do not call it blind for later tuning; repeated tuning requires a new unseen family set",
            },
            "interpretation_boundary": (
                "The experiment selects among exact, human-approved synthetic internal-summary candidates. "
                "It does not establish open-ended response quality, business value, or a need for randomized wording."
            ),
        }
        write_json(run_dir / "run-report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    except Exception as error:
        write_json(
            run_dir / "failure-report.json",
            {
                "status": "failed",
                "script_version": SCRIPT_VERSION,
                "variant": args.variant,
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "dataset_manifest_sha256": manifest["_manifest_sha256"],
                "sft_checkpoint_tree_sha256": sft_tree_hash,
                "promotion_eligible": False,
            },
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
