#!/usr/bin/env python3
"""Train small LoRA GRPO or Dr. GRPO branches for pinned ABCD action events.

This is source-event reproduction only. It does not train a business policy.
Gold labels remain reward metadata and are excluded from model prompts.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import heapq
import hashlib
import importlib.metadata
import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Iterator

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from verify_raw_action_event import (
    COMPLETION_CONTRACT_VERSION,
    ONTOLOGY_SHA256,
    SOURCE_COMMIT,
    SOURCE_DATASET_SHA256,
    VERIFIER_VERSION,
    build_grpo_reward_func,
    load_allowed_actions,
    metric_summary,
    sha256_file,
    strict_json_loads,
    verify_completion,
)


SCRIPT_VERSION = "raw-action-event-grpo-v0.2"
DATASET_FORMAT_VERSION = "raw-action-event-grpo-prompt-v0.1"
EXPECTED_ROWS = {"train": 29_186, "dev": 3_684}
VARIANT_CONFIGS = {
    "grpo": {
        "loss_type": "grpo",
        "scale_rewards": "group",
        "method": "GRPO-LoRA",
    },
    "dr_grpo": {
        "loss_type": "dr_grpo",
        "scale_rewards": False,
        "method": "Dr. GRPO-LoRA",
    },
}
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.19.0",
    "datasets": "4.7.0",
}
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
HISTORY_PREFIX = "目标之前的历史：\n"
ROLE_MARKER = re.compile(r"(?m)^<[^>\r\n]{1,64}> ")


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must remain outside the Git repository: {resolved}")
    return resolved


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = strict_json_loads(line)
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSONL row") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            yield row


def retain_stable_subset(
    heap: list[tuple[bytes, int, dict[str, Any]]],
    row: dict[str, Any],
    row_index: int,
    limit: int,
) -> None:
    digest = hashlib.sha256(row["sample_id"].encode("utf-8")).digest()
    inverted_digest = bytes(255 - value for value in digest)
    candidate = (inverted_digest, -row_index, row)
    if len(heap) < limit:
        heapq.heappush(heap, candidate)
    elif candidate[:2] > heap[0][:2]:
        heapq.heapreplace(heap, candidate)


def read_dataset(
    dataset_dir: Path,
    ontology_path: Path,
    sample_limits: dict[str, int],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], set[str]]:
    manifest_path = dataset_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = strict_json_loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("GRPO dataset manifest must be a JSON object")
    expected = {
        "format_version": DATASET_FORMAT_VERSION,
        "target_mode": "raw_action_event",
        "source_commit": SOURCE_COMMIT,
        "source_dataset_sha256": SOURCE_DATASET_SHA256,
        "ontology_sha256": ONTOLOGY_SHA256,
        "included_splits": ["train", "dev"],
        "test_policy": "test was not exported",
        "prompt_only": True,
        "gold_action_name_usage": "reward metadata only; never included in prompt",
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"Unexpected GRPO dataset manifest field {field!r}")
    if sha256_file(ontology_path) != ONTOLOGY_SHA256:
        raise ValueError("Ontology hash does not match the pinned ABCD revision")
    allowed_actions = load_allowed_actions(ontology_path)
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("GRPO dataset manifest has no split_reports object")

    splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "dev"):
        limit = sample_limits[split]
        if limit < 0:
            raise ValueError(f"{split} sample limit must be zero (all rows) or positive")
        report = reports.get(split)
        if not isinstance(report, dict) or report.get("rows") != EXPECTED_ROWS[split]:
            raise ValueError(f"Unexpected {split} row count in GRPO dataset manifest")
        data_name = report.get("data_file")
        lineage_name = report.get("lineage_file")
        if not isinstance(data_name, str) or Path(data_name).name != data_name:
            raise ValueError(f"Invalid {split} data filename")
        if not isinstance(lineage_name, str) or Path(lineage_name).name != lineage_name:
            raise ValueError(f"Invalid {split} lineage filename")
        data_path = dataset_dir / data_name
        lineage_path = dataset_dir / lineage_name
        if (
            not data_path.is_file()
            or sha256_file(data_path) != report.get("data_sha256")
            or not lineage_path.is_file()
            or sha256_file(lineage_path) != report.get("lineage_sha256")
        ):
            raise ValueError(f"{split} data or lineage file is missing or has a hash mismatch")
        seen_ids: set[str] = set()
        selected_rows: list[dict[str, Any]] = []
        subset_heap: list[tuple[bytes, int, dict[str, Any]]] = []
        row_count = 0
        for index, (row, lineage) in enumerate(
            zip(jsonl_rows(data_path), jsonl_rows(lineage_path), strict=True)
        ):
            row_count += 1
            sample_id = row.get("sample_id")
            gold = row.get("gold_action_name")
            prompt = row.get("prompt")
            if set(row) != {"prompt", "gold_action_name", "sample_id"}:
                raise ValueError(f"{split}:{index}: unexpected GRPO dataset columns")
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
                raise ValueError(f"{split}:{index}: missing or duplicate sample_id")
            if (
                lineage.get("row_index") != index
                or lineage.get("sample_id") != sample_id
                or lineage.get("split") != split
                or lineage.get("target_mode") != "raw_action_event"
                or lineage.get("source_commit") != SOURCE_COMMIT
                or lineage.get("source_dataset_sha256") != SOURCE_DATASET_SHA256
            ):
                raise ValueError(f"{split}:{index}: GRPO lineage does not match data row")
            if not isinstance(gold, str) or gold not in allowed_actions:
                raise ValueError(f"{split}:{index}: invalid reward metadata target")
            if (
                not isinstance(prompt, list)
                or len(prompt) != 2
                or [item.get("role") if isinstance(item, dict) else None for item in prompt]
                != ["system", "user"]
                or not isinstance(prompt[1].get("content"), str)
                or not prompt[1]["content"].startswith(HISTORY_PREFIX)
            ):
                raise ValueError(f"{split}:{index}: invalid or out-of-contract prompt")
            if any(
                not isinstance(item.get("content"), str) or not item["content"].strip()
                for item in prompt
            ):
                raise ValueError(f"{split}:{index}: prompt contains empty or non-text content")
            seen_ids.add(sample_id)
            if limit == 0:
                selected_rows.append(row)
            else:
                retain_stable_subset(subset_heap, row, index, limit)
        if report.get("completion_target_in_prompt") is not False:
            raise ValueError(f"{split}: manifest does not certify target exclusion")
        if row_count != EXPECTED_ROWS[split]:
            raise ValueError(f"{split} row count differs from the pinned contract")
        if limit > 0:
            selected_rows = [
                item[2] for item in sorted(subset_heap, key=lambda item: -item[1])
            ]
        splits[split] = selected_rows
    manifest["_manifest_sha256"] = sha256_bytes(manifest_bytes)
    return manifest, splits, allowed_actions


def normalize_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Expected one prompt from the chat template")
        value = value[0]
    if not isinstance(value, list) or any(
        not isinstance(token, int) or isinstance(token, bool) for token in value
    ):
        raise ValueError("Chat template returned invalid token IDs")
    return value


def encode_prompt(tokenizer: Any, prompt: list[dict[str, str]]) -> list[int]:
    return normalize_ids(
        tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )
    )


def truncate_oldest_turn(
    tokenizer: Any,
    prompt: list[dict[str, str]],
) -> tuple[list[dict[str, str]], int, bool]:
    adjusted = copy.deepcopy(prompt)
    user_messages = [item for item in adjusted if item.get("role") == "user"]
    if len(user_messages) != 1 or not user_messages[0]["content"].startswith(HISTORY_PREFIX):
        raise ValueError("Cannot safely truncate a prompt outside the frozen history format")
    user = user_messages[0]
    history = user["content"][len(HISTORY_PREFIX) :]
    markers = list(ROLE_MARKER.finditer(history))
    if len(markers) > 1:
        user["content"] = HISTORY_PREFIX + "[更早历史轮次已截断]\n" + history[markers[1].start() :]
        return adjusted, 1, False
    if len(markers) == 1:
        marker = markers[0].group(0).rstrip()
        body = history[markers[0].end() :]
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        if len(body_ids) <= 1:
            raise ValueError("Cannot trim the final history turn without removing its role tag")
        keep_count = max(1, len(body_ids) * 2 // 3)
        tail = tokenizer.decode(body_ids[-keep_count:], skip_special_tokens=False)
        user["content"] = HISTORY_PREFIX + marker + " [较早内容已截断]\n" + tail
        return adjusted, 0, True
    if history == "[此前没有历史轮次]":
        raise ValueError("Static prompt tokens already exceed the context budget")
    raise ValueError("Cannot find role-tagged history turns for safe truncation")


def prepare_model_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    prompt_budget: int,
    completion_budget: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    truncated_turns = 0
    truncated_turn_contents = 0
    for index, row in enumerate(rows):
        prompt = copy.deepcopy(row["prompt"])
        length = len(encode_prompt(tokenizer, prompt))
        local_turns = 0
        local_content = False
        while length > prompt_budget:
            previous_prompt = prompt
            prompt, removed_turns, content_cut = truncate_oldest_turn(tokenizer, prompt)
            if prompt == previous_prompt:
                raise ValueError(f"{row['sample_id']}: history trim made no change")
            local_turns += removed_turns
            local_content = local_content or content_cut
            next_length = len(encode_prompt(tokenizer, prompt))
            length = next_length
            if local_content and length > prompt_budget:
                raise ValueError(
                    f"{row['sample_id']}: final history turn still exceeds prompt budget; "
                    "refusing silent truncation"
                )
        if length + completion_budget > tokenizer.model_max_length:
            raise ValueError(f"{row['sample_id']}: prompt plus completion exceeds tokenizer limit")
        prepared.append(
            {
                "prompt": prompt,
                "gold_action_name": row["gold_action_name"],
                "sample_id": row["sample_id"],
            }
        )
        prompt_lengths.append(length)
        truncated_turns += local_turns
        truncated_turn_contents += int(local_content)
    return prepared, {
        "rows": len(prepared),
        "max_prompt_tokens": max(prompt_lengths, default=0),
        "mean_prompt_tokens": round(sum(prompt_lengths) / len(prompt_lengths), 3)
        if prompt_lengths
        else None,
        "history_turns_removed": truncated_turns,
        "final_turn_contents_trimmed": truncated_turn_contents,
        "completion_token_budget": completion_budget,
    }


def validate_start_checkpoint(
    model_dir: Path,
    sft_report_path: Path,
    dataset_manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    report_bytes = sft_report_path.read_bytes()
    report = strict_json_loads(report_bytes.decode("utf-8"))
    if not isinstance(report, dict):
        raise ValueError("SFT run report must be a JSON object")
    if report.get("status") != "trained_and_scored":
        raise ValueError("GRPO requires a completed raw-action SFT training report")
    if report.get("target_mode") != "raw_action_event":
        raise ValueError("SFT checkpoint target mode is not raw_action_event")
    expected_checkpoint = report.get("artifacts", {}).get("checkpoint_dir")
    if not isinstance(expected_checkpoint, str) or Path(expected_checkpoint).resolve() != model_dir:
        raise ValueError("SFT report does not identify the supplied checkpoint directory")
    source_manifest_hash = dataset_manifest.get("source_sft_manifest_sha256")
    if report.get("data", {}).get("input_manifest_sha256") != source_manifest_hash:
        raise ValueError("SFT report and prompt dataset do not share the same input manifest")
    lineage_path = model_dir / "model_lineage.json"
    if not lineage_path.is_file():
        raise ValueError("SFT checkpoint has no model_lineage.json")
    lineage = strict_json_loads(lineage_path.read_text(encoding="utf-8"))
    if not isinstance(lineage, dict):
        raise ValueError("SFT model lineage must be a JSON object")
    return {
        "report": report,
        "report_sha256": sha256_bytes(report_bytes),
        "checkpoint_sha256": tree_sha256(model_dir),
        "checkpoint_dir": str(model_dir),
    }, lineage


def expected_package_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: {"expected": EXPECTED_VERSIONS[name], "found": version}
        for name, version in versions.items()
        if version != EXPECTED_VERSIONS[name]
    }
    if mismatches:
        raise RuntimeError(f"Installed GRPO package versions differ from the lock: {mismatches}")
    return versions


def choose_precision(requested: str) -> tuple[torch.dtype, bool, bool]:
    if not torch.cuda.is_available():
        raise RuntimeError("This GRPO runner requires a CUDA training container")
    if requested == "fp32":
        return torch.float32, False, False
    if requested == "fp16":
        return torch.float16, False, True
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 was requested but this CUDA device does not support it")
        return torch.bfloat16, True, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, True, False
    return torch.float16, False, True


def render_predictions(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    output_path: Path,
    allowed_actions: set[str],
    batch_size: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    indexes = list(range(len(rows)))
    if not indexes:
        raise ValueError("Evaluation selection is empty")
    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    assistant_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if assistant_end_id is None or assistant_end_id == tokenizer.unk_token_id:
        raise ValueError("Tokenizer does not expose Qwen's assistant end token")
    gold: list[str] = []
    predictions: list[str | None] = []
    results: list[dict[str, Any]] = []
    generated_token_lengths: list[int] = []
    hit_generation_limit: list[bool] = []
    started = time.perf_counter()
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for offset in range(0, len(indexes), batch_size):
            batch_indexes = indexes[offset : offset + batch_size]
            encoded = [encode_prompt(tokenizer, rows[index]["prompt"]) for index in batch_indexes]
            width = max(len(item) for item in encoded)
            input_ids = torch.full((len(encoded), width), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
            for batch_index, token_ids in enumerate(encoded):
                input_ids[batch_index, width - len(token_ids) :] = torch.tensor(token_ids)
                attention_mask[batch_index, width - len(token_ids) :] = 1
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=int(assistant_end_id),
                    use_cache=True,
                )
            texts = tokenizer.batch_decode(
                generated[:, width:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for row_index, completion, token_row in zip(
                batch_indexes, texts, generated[:, width:].tolist(), strict=True
            ):
                try:
                    stop_index = token_row.index(int(assistant_end_id))
                    generated_token_lengths.append(stop_index)
                    hit_generation_limit.append(False)
                except ValueError:
                    generated_token_lengths.append(len(token_row))
                    hit_generation_limit.append(len(token_row) >= max_new_tokens)
                row = rows[row_index]
                result = verify_completion(completion, row["gold_action_name"], allowed_actions)
                results.append(result)
                gold.append(row["gold_action_name"])
                predictions.append(
                    result["predicted_action_name"] if result["output_contract_valid"] else None
                )
                stream.write(
                    json.dumps(
                        {"sample_id": row["sample_id"], "completion": completion},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
    sorted_lengths = sorted(generated_token_lengths)
    return {
        "metrics": metric_summary(gold, predictions, results),
        "rows": len(rows),
        "decoding": {"do_sample": False, "num_beams": 1, "max_new_tokens": max_new_tokens},
        "completion_length_tokens": {
            "mean": round(sum(generated_token_lengths) / len(generated_token_lengths), 3),
            "p50": sorted_lengths[(len(sorted_lengths) - 1) * 50 // 100],
            "p95": sorted_lengths[(len(sorted_lengths) - 1) * 95 // 100],
            "max": sorted_lengths[-1],
            "hit_max_new_tokens_rate": round(
                sum(hit_generation_limit) / len(hit_generation_limit), 6
            ),
        },
        "generation_seconds": round(time.perf_counter() - started, 3),
        "predictions_file": str(output_path),
        "predictions_sha256": sha256_file(output_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--sft-checkpoint", required=True, type=Path)
    parser.add_argument("--sft-run-report", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--variant", choices=tuple(VARIANT_CONFIGS), default="grpo")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-train-samples", type=int, default=512)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    variant_config = VARIANT_CONFIGS[args.variant]
    if args.max_steps <= 0 or args.save_steps <= 0 or args.num_generations < 2:
        raise ValueError("max-steps/save-steps must be positive and num-generations at least 2")
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("batch-size and gradient-accumulation-steps must be positive")
    if args.max_prompt_tokens <= 0 or args.max_completion_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Prompt and completion token limits must be positive")

    dataset_dir = outside_repository(args.dataset_dir, "Dialogue-bearing GRPO dataset")
    ontology_path = outside_repository(args.ontology, "Pinned ontology")
    model_dir = outside_repository(args.sft_checkpoint, "SFT checkpoint")
    sft_report_path = outside_repository(args.sft_run_report, "SFT run report")
    run_dir = outside_repository(args.run_dir, "GRPO run output")
    if not model_dir.is_dir() or not sft_report_path.is_file():
        raise FileNotFoundError("The raw-action SFT checkpoint and its run report are required")
    trainer_output = run_dir / "trainer"
    final_model_dir = run_dir / "final_model"
    resume_path = None
    if args.resume_from_checkpoint:
        resume_path = outside_repository(Path(args.resume_from_checkpoint), "Resume checkpoint")
        if not resume_path.is_dir() or not resume_path.is_relative_to(trainer_output):
            raise ValueError("Resume checkpoint must be an existing child of this run's trainer directory")
    allowed_existing = {"preflight-report.json"}
    if resume_path is not None:
        allowed_existing.update({"trainer", "failure-report.json"})
    if run_dir.exists() and any(path.name not in allowed_existing for path in run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty GRPO run directory: {run_dir}")
    if resume_path is not None and not trainer_output.is_dir():
        raise FileNotFoundError("Trainer output directory is missing for checkpoint resume")
    run_dir.mkdir(parents=True, exist_ok=True)

    package_versions = expected_package_versions()
    dataset_manifest, data_splits, allowed_actions = read_dataset(
        dataset_dir,
        ontology_path,
        {"train": args.max_train_samples, "dev": args.eval_samples},
    )
    model_identity, model_lineage = validate_start_checkpoint(
        model_dir, sft_report_path, dataset_manifest
    )
    train_rows = data_splits["train"]
    eval_rows = data_splits["dev"]
    if len(train_rows) < args.num_generations or not eval_rows:
        raise ValueError("Selected train/dev subset is too small for the requested GRPO groups")

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a padding token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_config = AutoConfig.from_pretrained(
        model_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    context_limits = [
        limit
        for limit in (
            getattr(tokenizer, "model_max_length", None),
            getattr(model_config, "max_position_embeddings", None),
        )
        if isinstance(limit, int) and 0 < limit < 100_000_000
    ]
    context_limit = min(context_limits) if context_limits else None
    prompt_budget = args.max_prompt_tokens
    if context_limit is not None:
        prompt_budget = min(prompt_budget, context_limit - args.max_completion_length)
    if prompt_budget <= 0:
        raise ValueError("Completion budget leaves no room for the prompt")

    train_model_rows, train_token_report = prepare_model_rows(
        train_rows, tokenizer, prompt_budget, args.max_completion_length
    )
    eval_model_rows, eval_token_report = prepare_model_rows(
        eval_rows, tokenizer, prompt_budget, args.max_completion_length
    )
    effective_prompt_batch = (
        int(os.environ.get("WORLD_SIZE", "1"))
        * args.batch_size
        * args.gradient_accumulation_steps
    )
    if effective_prompt_batch % args.num_generations != 0:
        raise ValueError(
            "world_size * batch_size * gradient_accumulation_steps must be divisible "
            "by num_generations"
        )

    configuration = {
        "max_steps": args.max_steps,
        "save_steps": min(args.save_steps, args.max_steps),
        "learning_rate": args.learning_rate,
        "variant": args.variant,
        "method": variant_config["method"],
        "loss_type": variant_config["loss_type"],
        "scale_rewards": variant_config["scale_rewards"],
        "beta": args.beta,
        "temperature": args.temperature,
        "num_generations": args.num_generations,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.num_generations,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_prompt_batch_size": effective_prompt_batch,
        "max_prompt_tokens": prompt_budget,
        "max_completion_length": args.max_completion_length,
        "max_new_tokens_for_greedy_eval": args.max_new_tokens,
        "greedy_eval_batch_size": args.eval_batch_size,
        "LoRA": {"r": 16, "alpha": 32, "dropout": 0.05},
        "remove_unused_columns": False,
        "seed": args.seed,
    }
    preflight = {
        "status": "preflight_only" if args.preflight_only else "preflight_passed",
        "script_version": SCRIPT_VERSION,
        "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
        "source_sft_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
        "sft_run_report_sha256": model_identity["report_sha256"],
        "sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
        "sft_base_model": {
            "id_or_path": model_lineage.get("base_model_name_or_path"),
            "revision": model_lineage.get("base_revision"),
        },
        "ontology_sha256": ONTOLOGY_SHA256,
        "versions": package_versions,
        "train": {
            **train_token_report,
            "sample_id_subset_sha256": sha256_bytes(
                "\n".join(row["sample_id"] for row in train_model_rows).encode("utf-8")
            ),
        },
        "dev": {
            **eval_token_report,
            "sample_id_subset_sha256": sha256_bytes(
                "\n".join(row["sample_id"] for row in eval_model_rows).encode("utf-8")
            ),
        },
        "model_context_limit": context_limit,
        "training_configuration": configuration,
        "target_boundary": (
            "The task reproduces the pinned ABCD source action event. It is not a "
            "business-policy or customer-action recommendation objective."
        ),
    }
    preflight_path = run_dir / "preflight-report.json"
    if resume_path is not None:
        if not preflight_path.is_file():
            raise ValueError("Resume requires the original preflight report in this run directory")
        previous_preflight = strict_json_loads(preflight_path.read_text(encoding="utf-8"))
        if not isinstance(previous_preflight, dict):
            raise ValueError("Original preflight report must be a JSON object")
        identity_keys = (
            "script_version",
            "dataset_manifest_sha256",
            "source_sft_manifest_sha256",
            "sft_run_report_sha256",
            "sft_checkpoint_sha256",
            "ontology_sha256",
        )
        if any(previous_preflight.get(key) != preflight.get(key) for key in identity_keys):
            raise ValueError("Resume run identity differs from the original preflight report")
        previous_configuration = previous_preflight.get("training_configuration", {})
        if not isinstance(previous_configuration, dict):
            raise ValueError("Original preflight has no valid training configuration")
        method_keys = ("variant", "method", "loss_type", "scale_rewards")
        if any(
            previous_configuration.get(key) != configuration.get(key) for key in method_keys
        ):
            raise ValueError("Cannot resume a checkpoint under a different GRPO variant")
        for split in ("train", "dev"):
            previous_split = previous_preflight.get(split)
            if not isinstance(previous_split, dict) or previous_split.get(
                "sample_id_subset_sha256"
            ) != preflight[split]["sample_id_subset_sha256"]:
                raise ValueError(f"Resume {split} sample IDs differ from the original preflight")
    write_json(preflight_path, preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; no model was loaded")
    dtype, bf16, fp16 = choose_precision(args.precision)
    if final_model_dir.exists() or (trainer_output.exists() and resume_path is None):
        raise FileExistsError("Trainer output or final_model already exists; pass a valid resume checkpoint")

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    train_dataset = Dataset.from_list(train_model_rows)
    eval_dataset = Dataset.from_list(eval_model_rows)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )
    training_args = GRPOConfig(
        output_dir=str(trainer_output),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(args.num_generations, 1),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        num_generations_eval=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        loss_type=variant_config["loss_type"],
        scale_rewards=variant_config["scale_rewards"],
        beta=args.beta,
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
    reward_func = build_grpo_reward_func(allowed_actions)
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=reward_func,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        train_result = trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
        training_seconds = time.perf_counter() - started
        eval_metrics = trainer.evaluate(
            eval_dataset=eval_dataset, metric_key_prefix=f"eval_{args.variant}"
        )
        trainer.model.config.use_cache = True
        trainer.save_model(str(final_model_dir))
        tokenizer.save_pretrained(final_model_dir)
        write_json(
            final_model_dir / "model_lineage.json",
            {
                "method": variant_config["method"],
                "variant": args.variant,
                "loss_type": variant_config["loss_type"],
                "scale_rewards": variant_config["scale_rewards"],
                "target_mode": "raw_action_event",
                "base_model_name_or_path": model_lineage.get("base_model_name_or_path"),
                "base_revision": model_lineage.get("base_revision"),
                "source_sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "source_sft_run_report_sha256": model_identity["report_sha256"],
                "grpo_dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "grpo_script_version": SCRIPT_VERSION,
                "completion_contract_version": COMPLETION_CONTRACT_VERSION,
                "verifier_version": VERIFIER_VERSION,
            },
        )
        predictions_path = run_dir / f"dev-{args.variant.replace('_', '-')}-verifier-predictions.jsonl"
        greedy_report = render_predictions(
            trainer.model,
            tokenizer,
            eval_model_rows,
            predictions_path,
            allowed_actions,
            args.eval_batch_size,
            args.max_new_tokens,
        )
        report = {
            "status": "trained_and_evaluated",
            "script_version": SCRIPT_VERSION,
            "method": variant_config["method"],
            "variant": args.variant,
            "target_mode": "raw_action_event",
            "reference_basis_type": "source_event_observation",
            "promotion_eligible": False,
            "data": {
                "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "source_sft_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
                "train_selected_rows": len(train_model_rows),
                "dev_selected_rows": len(eval_model_rows),
                "test_used": False,
                "train_sample_id_subset_sha256": preflight["train"]["sample_id_subset_sha256"],
                "dev_sample_id_subset_sha256": preflight["dev"]["sample_id_subset_sha256"],
                "train_history_turns_removed": train_token_report["history_turns_removed"],
                "dev_history_turns_removed": eval_token_report["history_turns_removed"],
                "dev_final_turn_contents_trimmed": eval_token_report[
                    "final_turn_contents_trimmed"
                ],
            },
            "model": {
                "start_checkpoint_dir": str(model_dir),
                "start_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "base_model_name_or_path": model_lineage.get("base_model_name_or_path"),
                "base_revision": model_lineage.get("base_revision"),
                "final_adapter_dir": str(final_model_dir),
                "final_adapter_sha256": tree_sha256(final_model_dir),
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in trainer.model.parameters()
                    if parameter.requires_grad
                ),
            },
            "training": {
                **configuration,
                "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
                "resume_from_checkpoint": str(resume_path) if resume_path else None,
                "trainer_metrics": dict(train_result.metrics),
                "eval_reward_metrics": eval_metrics,
                "log_history": trainer.state.log_history,
                "elapsed_seconds": round(training_seconds, 3),
                "peak_allocated_gib": round(
                    torch.cuda.max_memory_allocated() / (1024**3), 3
                ),
                "peak_reserved_gib": round(
                    torch.cuda.max_memory_reserved() / (1024**3), 3
                ),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
                "package_versions": package_versions,
            },
            "greedy_dev_verifier": greedy_report,
            "interpretation_limit": (
                "The reward and dev metrics measure exact reproduction of the pinned source "
                "action-event label only. They do not measure whether an action is safe, "
                "approved, appropriate, or helpful to a customer."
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
                "method": variant_config["method"],
                "loss_type": variant_config["loss_type"],
                "scale_rewards": variant_config["scale_rewards"],
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "target_mode": "raw_action_event",
                "promotion_eligible": False,
            },
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
