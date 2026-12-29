#!/usr/bin/env python3
"""Run matched TRL 1.20.0 GRPO and GSPO LoRA branches on raw action events.

The task reproduces the pinned ABCD source-event label only. The two variants
share the SFT checkpoint, stable prompt IDs, reward callback, rollout settings,
and evaluator. Gold labels remain reward metadata and never enter the prompt.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from packaging.version import Version
from peft import LoraConfig, TaskType
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from train_grpo_raw_action import (
    choose_precision,
    outside_repository,
    prepare_model_rows,
    read_dataset,
    render_predictions,
    sha256_bytes,
    tree_sha256,
    validate_start_checkpoint,
    write_json,
)
from verify_raw_action_event import (
    COMPLETION_CONTRACT_VERSION,
    ONTOLOGY_SHA256,
    VERIFIER_VERSION,
    build_grpo_reward_func,
    sha256_file,
)


SCRIPT_VERSION = "raw-action-event-gspo-trl120-v0.1"
MIN_TORCH_VERSION = Version("2.6.0")
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.20.0",
    "datasets": "4.7.0",
}
VARIANTS = {
    "grpo": {
        "method": "GRPO-LoRA (TRL 1.20.0 matched comparator)",
        "importance_sampling_level": "token",
        "loss_type": "grpo",
        "scale_rewards": "group",
        "epsilon": 0.2,
        "epsilon_high": 0.27,
    },
    "gspo": {
        "method": "GSPO-LoRA (TRL 1.20.0 sequence-level ratio)",
        "importance_sampling_level": "sequence",
        "loss_type": "grpo",
        "scale_rewards": "group",
        "epsilon": 3e-4,
        "epsilon_high": 4e-4,
    },
}


def installed_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: {"expected": EXPECTED_VERSIONS[name], "found": version}
        for name, version in versions.items()
        if version != EXPECTED_VERSIONS[name]
    }
    if mismatches:
        raise RuntimeError(f"Installed GSPO comparison packages differ from the lock: {mismatches}")
    torch_version = Version(importlib.metadata.version("torch"))
    if torch_version < MIN_TORCH_VERSION:
        raise RuntimeError(
            f"TRL 1.20.0 requires torch >= {MIN_TORCH_VERSION}; found {torch_version}"
        )
    versions["torch"] = str(torch_version)
    return versions


def sample_id_hash(rows: list[dict[str, Any]]) -> str:
    return sha256_bytes("\n".join(row["sample_id"] for row in rows).encode("utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--sft-checkpoint", required=True, type=Path)
    parser.add_argument("--sft-run-report", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--variant", choices=tuple(VARIANTS), required=True)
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
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    variant = VARIANTS[args.variant]
    if (
        args.max_steps <= 0
        or args.save_steps <= 0
        or args.num_generations < 2
        or args.num_iterations <= 0
    ):
        raise ValueError("max-steps/save-steps and num-iterations must be positive; num-generations at least 2")
    if args.max_train_samples <= 0 or args.eval_samples <= 0:
        raise ValueError("max-train-samples and eval-samples must be positive")
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("batch-size and gradient-accumulation-steps must be positive")
    if args.max_prompt_tokens <= 0 or args.max_completion_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Prompt and completion token limits must be positive")
    if args.max_new_tokens > args.max_completion_length:
        raise ValueError("max-new-tokens cannot exceed the training completion cap")

    dataset_dir = outside_repository(args.dataset_dir, "Dialogue-bearing GSPO dataset")
    ontology_path = outside_repository(args.ontology, "Pinned ontology")
    model_dir = outside_repository(args.sft_checkpoint, "SFT checkpoint")
    sft_report_path = outside_repository(args.sft_run_report, "SFT run report")
    run_dir = outside_repository(args.run_dir, "GSPO comparison output")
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
        raise FileExistsError(f"Refusing to overwrite a non-empty comparison run directory: {run_dir}")
    if resume_path is not None and not trainer_output.is_dir():
        raise FileNotFoundError("Trainer output directory is missing for checkpoint resume")
    run_dir.mkdir(parents=True, exist_ok=True)

    package_versions = installed_versions()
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
        raise ValueError("Selected train/dev subset is too small for the requested rollout groups")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a padding token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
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
        "variant": args.variant,
        **variant,
        "max_steps": args.max_steps,
        "save_steps": min(args.save_steps, args.max_steps),
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "temperature": args.temperature,
        "num_generations": args.num_generations,
        "num_iterations": args.num_iterations,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.num_generations,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "steps_per_generation": args.gradient_accumulation_steps,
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
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "shared_grpo_runner_sha256": sha256_file(Path(__file__).with_name("train_grpo_raw_action.py")),
        "requirements_sha256": sha256_file(Path(__file__).with_name("requirements-gspo.txt")),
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
            "sample_id_subset_sha256": sample_id_hash(train_model_rows),
        },
        "dev": {
            **eval_token_report,
            "sample_id_subset_sha256": sample_id_hash(eval_model_rows),
        },
        "model_context_limit": context_limit,
        "training_configuration": configuration,
        "target_boundary": (
            "The task reproduces the pinned ABCD source action-event label only; it does not "
            "measure policy correctness, customer benefit, or action safety."
        ),
    }
    preflight_path = run_dir / "preflight-report.json"
    if preflight_path.is_file():
        previous = json.loads(preflight_path.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError("Existing preflight report must be a JSON object")
        identity_keys = (
            "script_version",
            "script_sha256",
            "shared_grpo_runner_sha256",
            "requirements_sha256",
            "versions",
            "dataset_manifest_sha256",
            "source_sft_manifest_sha256",
            "sft_run_report_sha256",
            "sft_checkpoint_sha256",
            "ontology_sha256",
        )
        if any(previous.get(key) != preflight.get(key) for key in identity_keys):
            raise ValueError("Run directory preflight identity differs; choose a fresh run directory")
        if previous.get("training_configuration") != configuration:
            raise ValueError("Run directory configuration differs; choose a fresh run directory")
        for split in ("train", "dev"):
            if previous.get(split, {}).get("sample_id_subset_sha256") != preflight[split][
                "sample_id_subset_sha256"
            ]:
                raise ValueError(f"Run directory {split} sample IDs differ from original preflight")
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
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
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
        num_iterations=args.num_iterations,
        steps_per_generation=args.gradient_accumulation_steps,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        loss_type=variant["loss_type"],
        importance_sampling_level=variant["importance_sampling_level"],
        scale_rewards=variant["scale_rewards"],
        epsilon=variant["epsilon"],
        epsilon_high=variant["epsilon_high"],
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
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        reward_funcs=build_grpo_reward_func(allowed_actions),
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
        eval_metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix=f"eval_{args.variant}")
        trainer.model.config.use_cache = True
        trainer.save_model(str(final_model_dir))
        tokenizer.save_pretrained(final_model_dir)
        write_json(
            final_model_dir / "model_lineage.json",
            {
                "method": variant["method"],
                "variant": args.variant,
                "loss_type": variant["loss_type"],
                "importance_sampling_level": variant["importance_sampling_level"],
                "epsilon": variant["epsilon"],
                "epsilon_high": variant["epsilon_high"],
                "scale_rewards": variant["scale_rewards"],
                "num_iterations": args.num_iterations,
                "steps_per_generation": args.gradient_accumulation_steps,
                "target_mode": "raw_action_event",
                "base_model_name_or_path": model_lineage.get("base_model_name_or_path"),
                "base_revision": model_lineage.get("base_revision"),
                "source_sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "source_sft_run_report_sha256": model_identity["report_sha256"],
                "grpo_dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "script_version": SCRIPT_VERSION,
                "completion_contract_version": COMPLETION_CONTRACT_VERSION,
                "verifier_version": VERIFIER_VERSION,
            },
        )
        predictions_path = run_dir / f"dev-{args.variant}-verifier-predictions.jsonl"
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
            "script_sha256": preflight["script_sha256"],
            "shared_grpo_runner_sha256": preflight["shared_grpo_runner_sha256"],
            "requirements_sha256": preflight["requirements_sha256"],
            "method": variant["method"],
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
                "dev_final_turn_contents_trimmed": eval_token_report["final_turn_contents_trimmed"],
            },
            "model": {
                "start_checkpoint_dir": str(model_dir),
                "start_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "base_model_name_or_path": model_lineage.get("base_model_name_or_path"),
                "base_revision": model_lineage.get("base_revision"),
                "final_adapter_dir": str(final_model_dir),
                "final_adapter_sha256": tree_sha256(final_model_dir),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad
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
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
                "package_versions": package_versions,
            },
            "greedy_dev_verifier": greedy_report,
            "interpretation_limit": (
                "The reward and dev metrics measure exact reproduction of the pinned source "
                "action-event label only. They do not measure whether an action is safe, "
                "approved, appropriate, or helpful to a customer. The task's short JSON outputs "
                "do not establish GSPO's long-response or MoE training claims."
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
                "method": variant["method"],
                "training_configuration": configuration,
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
