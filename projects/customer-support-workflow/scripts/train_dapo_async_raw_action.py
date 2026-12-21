#!/usr/bin/env python3
"""Run a small DAPO-component LoRA branch with TRL AsyncGRPO.

This adapts DAPO's four named components to TRL's asynchronous trainer. It is
not a reproduction of the original verl training system. Labels remain reward
metadata and are never included in model prompts.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.metadata
import json
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from transformers import AutoConfig, AutoTokenizer
from trl import AsyncGRPOConfig, AsyncGRPOTrainer

from train_grpo_raw_action import (
    choose_precision,
    outside_repository,
    prepare_model_rows,
    read_dataset,
    render_predictions,
    validate_start_checkpoint,
    write_json,
)
from verify_raw_action_event import (
    COMPLETION_CONTRACT_VERSION,
    ONTOLOGY_SHA256,
    SOURCE_COMMIT,
    SOURCE_DATASET_SHA256,
    VERIFIER_VERSION,
    sha256_file,
    verify_completion,
)


SCRIPT_VERSION = "raw-action-event-dapo-async-v0.1"
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.20.0",
    "vllm": "0.35.0",
    "datasets": "4.7.0",
    "aiohttp": "3.13.3",
}
METHOD_COMPONENTS = {
    "clip_higher": {"epsilon": 0.2, "epsilon_high": 0.28},
    "dynamic_sampling": "TRL AsyncGRPO drops groups whose combined rewards are all equal and fills the update from retained groups",
    "token_level_loss": "score_centering=False clipped objective normalized over trained tokens in the optimizer step",
    "overlong_reward_shaping": "soft length penalty computed from completion_ids",
}
MIN_VLLM_COMPUTE_CAPABILITY = (7, 5)
MIN_ASYNC_TRAINING_COMPUTE_CAPABILITY = (8, 0)


def installed_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: {"expected": EXPECTED_VERSIONS[name], "found": version}
        for name, version in versions.items()
        if version != EXPECTED_VERSIONS[name]
    }
    if mismatches:
        raise RuntimeError(f"Installed DAPO trainer packages differ from the lock: {mismatches}")
    return versions


def sample_id_hash(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(str(row["sample_id"]) for row in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def visible_gpu_report() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(index)
        devices.append(
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "compute_capability": f"{major}.{minor}",
                "async_training_supported": (major, minor)
                >= MIN_ASYNC_TRAINING_COMPUTE_CAPABILITY,
            }
        )
    return devices


def normalize_batch(value: Any, expected: int, field: str) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if expected == 1 and not isinstance(value, (list, tuple)):
        return [value]
    if not isinstance(value, (list, tuple)) or len(value) != expected:
        raise ValueError(f"AsyncGRPO reward received invalid {field} batch")
    return list(value)


def raw_action_event_reward(
    completions: list[Any],
    gold_action_name: list[Any] | str,
    allowed_actions: frozenset[str],
    **kwargs: Any,
) -> list[float]:
    """Exact source-event reward; this module-level callable is spawn-picklable."""
    if not completions:
        raise ValueError("Verifier received an empty completion batch")
    gold_values = normalize_batch(gold_action_name, len(completions), "gold_action_name")
    results = [
        verify_completion(completion, gold, set(allowed_actions))
        for completion, gold in zip(completions, gold_values, strict=True)
    ]
    if any(result["outcome_status"] == "unknown" for result in results):
        raise ValueError("Verifier received an unknown gold target; reject the data row")
    return [float(result["reward"]) for result in results]


def soft_overlong_reward(
    completion_ids: list[Any],
    completions: list[Any] | None,
    max_completion_length: int,
    overlong_buffer: int,
    **kwargs: Any,
) -> list[float]:
    """DAPO-style soft penalty: zero before the buffer, then linearly to -1."""
    if not isinstance(completion_ids, (list, tuple)) or not completion_ids:
        raise ValueError("Overlong reward requires tokenized completions")
    if completions is not None and len(completions) != len(completion_ids):
        raise ValueError("Completion/token ID batch lengths do not match")
    rewards: list[float] = []
    threshold = max_completion_length - overlong_buffer
    for token_ids in completion_ids:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if not isinstance(token_ids, (list, tuple)):
            raise ValueError("Overlong reward received an invalid token sequence")
        length = len(token_ids)
        penalty = 0.0 if length <= threshold else (threshold - length) / overlong_buffer
        rewards.append(max(-1.0, min(0.0, float(penalty))))
    return rewards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--sft-checkpoint", required=True, type=Path)
    parser.add_argument("--sft-run-report", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--vllm-server-url", default="http://localhost:8000")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=512)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--overlong-buffer", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--token-budget", type=int, default=1536)
    parser.add_argument("--max-concurrent-rollouts", type=int, default=16)
    parser.add_argument("--max-staleness", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_steps <= 0 or args.save_steps <= 0 or args.num_generations < 2:
        raise ValueError("max-steps/save-steps must be positive and num-generations at least 2")
    if args.max_train_samples <= 0 or args.eval_samples <= 0:
        raise ValueError("max-train-samples and eval-samples must be positive")
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("batch-size and gradient-accumulation-steps must be positive")
    if args.temperature <= 0:
        raise ValueError("temperature must be positive")
    if args.max_prompt_tokens <= 0 or args.max_completion_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Prompt and completion token limits must be positive")
    if not 0 < args.overlong_buffer < args.max_completion_length:
        raise ValueError("overlong-buffer must be between 1 and max-completion-length - 1")
    if args.max_new_tokens > args.max_completion_length:
        raise ValueError("max-new-tokens cannot exceed the training completion cap")
    if args.token_budget <= 0 or args.max_concurrent_rollouts <= 0 or args.max_staleness < 0:
        raise ValueError("token-budget/concurrency must be positive and max-staleness nonnegative")
    parsed_server = urlparse(args.vllm_server_url)
    if parsed_server.scheme not in {"http", "https"} or not parsed_server.netloc:
        raise ValueError("vllm-server-url must be an absolute HTTP(S) URL")

    dataset_dir = outside_repository(args.dataset_dir, "Dialogue-bearing DAPO dataset")
    ontology_path = outside_repository(args.ontology, "Pinned ontology")
    model_dir = outside_repository(args.sft_checkpoint, "SFT checkpoint")
    sft_report_path = outside_repository(args.sft_run_report, "SFT run report")
    run_dir = outside_repository(args.run_dir, "DAPO run output")
    if not model_dir.is_dir() or not sft_report_path.is_file():
        raise FileNotFoundError("The raw-action SFT checkpoint and its run report are required")
    if run_dir.exists() and any(path.name != "preflight-report.json" for path in run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty DAPO run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    package_versions = installed_versions()
    gpu_devices = visible_gpu_report()
    async_gpu_compatible = bool(gpu_devices) and all(
        device["async_training_supported"] for device in gpu_devices
    )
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
        raise ValueError("Selected train/dev subset is too small for the requested groups")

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

    train_model_rows, train_stats = prepare_model_rows(
        train_rows, tokenizer, prompt_budget, args.max_completion_length
    )
    eval_model_rows, eval_stats = prepare_model_rows(
        eval_rows, tokenizer, prompt_budget, args.max_completion_length
    )
    largest_prompt = max(train_stats["max_prompt_tokens"], eval_stats["max_prompt_tokens"])
    if args.token_budget < largest_prompt + args.max_completion_length:
        raise ValueError("token-budget must fit the longest prepared prompt plus completion cap")

    preflight = {
        "status": (
            "preflight_only_no_cuda"
            if args.preflight_only and not gpu_devices
            else "preflight_only_incompatible_gpu"
            if args.preflight_only and not async_gpu_compatible
            else "preflight_only"
            if args.preflight_only
            else "preflight_failed_no_cuda"
            if not gpu_devices
            else "preflight_failed_incompatible_gpu"
            if not async_gpu_compatible
            else "preflight_passed"
        ),
        "script_version": SCRIPT_VERSION,
        "method": "DAPO-component recipe via TRL AsyncGRPO-LoRA",
        "recipe_boundary": "TRL AsyncGRPO implementation; not an original DAPO/verl system reproduction",
        "promotion_eligible": False,
        "vllm_server_url": args.vllm_server_url,
        "vllm_server_required": True,
        "vllm_server_checked": False,
        "hardware": {
            "visible_training_gpus": gpu_devices,
            "async_training_min_compute_capability": "8.0 (Ampere)",
            "vllm_server_min_compute_capability": ".".join(
                str(value) for value in MIN_VLLM_COMPUTE_CAPABILITY
            ),
            "trl_supported_vllm_server_versions": ">=0.23.0,<0.36.0",
            "vllm_server_recommended_version_at_research_date": "0.35.0",
            "visible_training_gpus_compatible": async_gpu_compatible,
            "server_hardware_must_be_checked_separately": True,
            "server_version_must_be_checked_separately": True,
        },
        "package_versions": package_versions,
        "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
        "source_sft_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
        "source_commit": SOURCE_COMMIT,
        "source_dataset_sha256": SOURCE_DATASET_SHA256,
        "ontology_sha256": ONTOLOGY_SHA256,
        "sft_checkpoint": model_identity,
        "sft_model_lineage": model_lineage,
        "train": {
            **train_stats,
            "sample_id_subset_sha256": sample_id_hash(train_rows),
        },
        "dev": {
            **eval_stats,
            "sample_id_subset_sha256": sample_id_hash(eval_rows),
        },
        "training_configuration": {
            "precision_requested": args.precision,
            "epsilon": METHOD_COMPONENTS["clip_higher"]["epsilon"],
            "epsilon_high": METHOD_COMPONENTS["clip_higher"]["epsilon_high"],
            "score_centering": False,
            "dynamic_sampling": "drop zero-standard-deviation reward groups and refill updates",
            "num_generations": args.num_generations,
            "max_completion_length": args.max_completion_length,
            "overlong_buffer": args.overlong_buffer,
            "overlong_penalty_starts_at_tokens": args.max_completion_length - args.overlong_buffer,
            "overlong_penalty_at_cap": -1.0,
            "token_budget": args.token_budget,
            "max_concurrent_rollouts": args.max_concurrent_rollouts,
            "max_staleness": args.max_staleness,
            "vllm_max_loras_required": args.max_staleness + 2,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps,
            "save_steps": min(args.save_steps, args.max_steps),
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "temperature": args.temperature,
            "reference_kl": "not used by AsyncGRPOTrainer",
            "seed": args.seed,
            "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05},
        },
        "method_components": METHOD_COMPONENTS,
    }
    preflight_path = run_dir / "preflight-report.json"
    write_json(preflight_path, preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("Async DAPO training requires a CUDA training container")
    if not async_gpu_compatible:
        raise RuntimeError(
            "TRL AsyncGRPO's FlashAttention 3 training path requires Ampere-class GPUs "
            "(compute capability 8.0 or newer); select a compatible machine and keep the "
            "vLLM server on a separate compatible GPU."
        )
    dtype, bf16, fp16 = choose_precision(args.precision)
    dtype_name = {
        torch.float32: "float32",
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
    }[dtype]
    trainer_output = run_dir / "trainer"
    final_model_dir = run_dir / "final_model"
    if trainer_output.exists() or final_model_dir.exists():
        raise FileExistsError("Trainer output or final_model already exists; choose a fresh run directory")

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
    training_args = AsyncGRPOConfig(
        output_dir=str(trainer_output),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        epsilon=METHOD_COMPONENTS["clip_higher"]["epsilon"],
        epsilon_high=METHOD_COMPONENTS["clip_higher"]["epsilon_high"],
        score_centering=False,
        vllm_server_base_url=args.vllm_server_url,
        token_budget=args.token_budget,
        max_concurrent_rollouts=args.max_concurrent_rollouts,
        max_staleness=args.max_staleness,
        weight_sync_steps=1,
        dtype=dtype_name,
        model_init_kwargs={"local_files_only": True, "trust_remote_code": False},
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
        run_name=SCRIPT_VERSION,
    )
    raw_reward = functools.partial(
        raw_action_event_reward,
        allowed_actions=frozenset(allowed_actions),
    )
    length_reward = functools.partial(
        soft_overlong_reward,
        max_completion_length=args.max_completion_length,
        overlong_buffer=args.overlong_buffer,
    )
    trainer = AsyncGRPOTrainer(
        model=str(model_dir),
        args=training_args,
        reward_funcs=[raw_reward, length_reward],
        train_dataset=Dataset.from_list(train_model_rows),
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        train_result = trainer.train()
        training_seconds = time.perf_counter() - started
        trainer.model.config.use_cache = True
        trainer.save_model(str(final_model_dir))
        trainer.save_state()
        tokenizer.save_pretrained(final_model_dir)
        write_json(
            final_model_dir / "model_lineage.json",
            {
                "method": "DAPO-component recipe via TRL AsyncGRPO-LoRA",
                "recipe_boundary": preflight["recipe_boundary"],
                "dapo_components": METHOD_COMPONENTS,
                "training_configuration": preflight["training_configuration"],
                "target_mode": "raw_action_event",
                "base_model_name_or_path": model_lineage.get("base_model_name_or_path"),
                "base_revision": model_lineage.get("base_revision"),
                "source_sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "source_sft_run_report_sha256": model_identity["report_sha256"],
                "grpo_dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "script_version": SCRIPT_VERSION,
                "completion_contract_version": COMPLETION_CONTRACT_VERSION,
                "verifier_version": VERIFIER_VERSION,
                "source_commit": SOURCE_COMMIT,
                "source_dataset_sha256": SOURCE_DATASET_SHA256,
            },
        )
        predictions_path = run_dir / "dev-dapo-async-verifier-predictions.jsonl"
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
            "method": preflight["method"],
            "recipe_boundary": preflight["recipe_boundary"],
            "target_mode": "raw_action_event",
            "reference_basis_type": "source_event_observation",
            "promotion_eligible": False,
            "data": {
                "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "source_sft_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
                "source_commit": SOURCE_COMMIT,
                "source_dataset_sha256": SOURCE_DATASET_SHA256,
                "ontology_sha256": ONTOLOGY_SHA256,
                "train_sample_id_subset_sha256": sample_id_hash(train_rows),
                "dev_sample_id_subset_sha256": sample_id_hash(eval_rows),
            },
            "method_components": METHOD_COMPONENTS,
            "training_configuration": preflight["training_configuration"],
            "training_metrics": train_result.metrics,
            "trainer_log_history": trainer.state.log_history,
            "greedy_dev_verifier": greedy_report,
            "training_seconds": round(training_seconds, 3),
            "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "artifacts": {
                "final_model_dir": str(final_model_dir),
                "predictions_file": greedy_report["predictions_file"],
                "predictions_sha256": greedy_report["predictions_sha256"],
            },
            "interpretation_boundary": (
                "The verifier measures exact reproduction of pinned ABCD source-action labels. "
                "It does not measure policy correctness, customer outcomes, or business safety."
            ),
        }
        write_json(run_dir / "run-report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as error:
        write_json(
            run_dir / "failure-report.json",
            {
                "status": "failed",
                "script_version": SCRIPT_VERSION,
                "error": repr(error),
                "traceback": traceback.format_exc(),
                "preflight_report_sha256": sha256_file(preflight_path),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            },
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
