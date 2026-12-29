#!/usr/bin/env python3
"""Train or score a classic bottleneck Adapter on the raw-action SFT task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    set_seed,
)

import train_sft_raw_event as sft


ADAPTERS_VERSION = "1.3.0"
TRANSFORMERS_VERSION = "4.57.6"
ADAPTER_NAME = "bottleneck_raw_action"
REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-bottleneck-adapter.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative_path = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def code_provenance() -> dict[str, str]:
    shared_runner = Path(sft.__file__).resolve()
    return {
        "runner_file": Path(__file__).name,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "shared_sft_runner_file": shared_runner.name,
        "shared_sft_runner_sha256": sha256_file(shared_runner),
        "requirements_file": REQUIREMENTS_PATH.name,
        "requirements_sha256": sha256_file(REQUIREMENTS_PATH),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=sft.DEFAULT_MODEL)
    parser.add_argument("--revision", help="Full Hub commit SHA; defaults to the project pin.")
    parser.add_argument("--reduction-factor", type=int, default=16)
    parser.add_argument("--loss-scope", choices=("full_sequence", "assistant_only"), default="assistant_only")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def check_args(args: argparse.Namespace, output_dir: Path) -> None:
    if sys.version_info < (3, 9):
        raise RuntimeError("Adapters 1.3.0 requires Python 3.9 or newer.")
    if args.preflight_only and args.eval_only:
        raise ValueError("Choose either --preflight-only or --eval-only.")
    if args.eval_only:
        if args.adapter_path is None:
            raise ValueError("--eval-only requires --adapter-path.")
        if args.resume_from_checkpoint:
            raise ValueError("Evaluation cannot resume a training checkpoint.")
    elif args.adapter_path is not None:
        raise ValueError("--adapter-path is only used with --eval-only.")
    if min(
        args.reduction_factor,
        args.max_seq_length,
        args.batch_size,
        args.gradient_accumulation_steps,
        args.generation_batch_size,
        args.max_new_tokens,
    ) < 1:
        raise ValueError("Reduction, sequence, batch, accumulation, and generation sizes must be positive.")
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")
    if args.max_train_samples < 0 or args.eval_limit < 0:
        raise ValueError("Sample limits must be zero (all) or a positive integer.")
    if not args.eval_only and not args.preflight_only and min(args.max_steps, args.eval_steps, args.save_steps) < 1:
        raise ValueError("Training and checkpoint step counts must be positive.")
    if args.resume_from_checkpoint and not Path(args.resume_from_checkpoint).is_dir():
        raise NotADirectoryError(args.resume_from_checkpoint)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume_from_checkpoint:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use a new path or resume a checkpoint."
        )
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("This project branch is single-process; launch it with python3, not torchrun.")


def require_runtime_versions() -> tuple[Any, Any, str, str]:
    import adapters
    import transformers
    from adapters import AdapterTrainer, BnConfig

    if adapters.__version__ != ADAPTERS_VERSION:
        raise RuntimeError(f"Expected adapters=={ADAPTERS_VERSION}, found {adapters.__version__}.")
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"Expected transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}."
        )
    return adapters, (AdapterTrainer, BnConfig), adapters.__version__, transformers.__version__


def load_datasets(args: argparse.Namespace, input_dir: Path, tokenizer: Any):
    manifest, paths = sft.verify_input_manifest(input_dir)
    train_records = []
    if not args.eval_only:
        train_records = sft.load_records(
            paths["train_data"], paths["train_lineage"], "train", args.max_train_samples
        )
    train_sample_ids_sha256 = sft.sample_ids_sha256(train_records)
    eval_records = sft.load_records(paths["dev_data"], paths["dev_lineage"], "dev", args.eval_limit)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    assistant_end_id = sft.get_assistant_end_id(tokenizer, "<|im_end|>")
    train_dataset = (
        sft.EncodedSFTDataset(
            train_records,
            tokenizer,
            args.max_seq_length,
            args.loss_scope,
            assistant_end_id,
            keep_generation_prompts=False,
        )
        if train_records
        else None
    )
    eval_dataset = sft.EncodedSFTDataset(
        eval_records,
        tokenizer,
        args.max_seq_length,
        args.loss_scope,
        assistant_end_id,
        keep_generation_prompts=True,
    )
    if train_dataset is not None and not len(train_dataset):
        raise ValueError("No train examples remain after selection.")
    return manifest, train_dataset, eval_dataset, assistant_end_id, train_sample_ids_sha256


def main() -> int:
    args = parse_args()
    input_dir = sft.path_outside_repo(args.input_dir, "input")
    output_dir = sft.path_outside_repo(args.output_dir, "output")
    preflight_path = None
    if args.preflight_report:
        if not args.preflight_only:
            raise ValueError("--preflight-report can only be used with --preflight-only.")
        preflight_path = args.preflight_report.expanduser().resolve()
        if preflight_path.is_relative_to(sft.REPOSITORY_ROOT):
            raise ValueError("--preflight-report must be outside the repository.")
        if preflight_path.is_relative_to(input_dir) or input_dir.is_relative_to(preflight_path):
            raise ValueError("--preflight-report must not overlap with --input-dir.")
        if preflight_path.is_relative_to(output_dir) or output_dir.is_relative_to(preflight_path):
            raise ValueError("--preflight-report must not overlap with --output-dir.")
        if preflight_path.exists():
            raise FileExistsError(preflight_path)

    check_args(args, output_dir)
    adapters_module, adapter_api, adapters_version, transformers_version = require_runtime_versions()
    AdapterTrainer, BnConfig = adapter_api
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = sft.runtime_snapshot()
    implementation = code_provenance()
    revision = sft.resolve_revision(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    manifest, train_dataset, eval_dataset, assistant_end_id, train_ids_hash = load_datasets(
        args, input_dir, tokenizer
    )
    tokenizer_identity = sft.tokenizer_fingerprint(tokenizer)
    preflight = {
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "method": "bottleneck_adapter",
        "runtime": runtime,
        "adapters_version": adapters_version,
        "transformers_version": transformers_version,
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "model": {"id_or_path": args.model, "revision": revision},
        "target_mode": manifest["target_mode"],
        "loss_scope": args.loss_scope,
        "reduction_factor": args.reduction_factor,
        "assistant_end_token": "<|im_end|>",
        "input_manifest_sha256": manifest["_manifest_sha256"],
        "train": (
            {
                "rows": train_dataset.document_count,
                "sample_ids_sha256": train_ids_hash,
                "input_tokens": train_dataset.input_token_count,
                "completion_tokens": train_dataset.completion_token_count,
                "supervised_next_tokens": train_dataset.supervised_token_count,
                "truncated_examples": train_dataset.truncated_examples,
                "max_sequence_length": train_dataset.max_observed_length,
            }
            if train_dataset
            else None
        ),
        "dev": {
            "rows": eval_dataset.document_count,
            "input_tokens": eval_dataset.input_token_count,
            "completion_tokens": eval_dataset.completion_token_count,
            "supervised_next_tokens": eval_dataset.supervised_token_count,
            "truncated_examples": eval_dataset.truncated_examples,
            "max_sequence_length": eval_dataset.max_observed_length,
            "selection": "all dev rows" if args.eval_limit == 0 else "stable SHA-256 sample_id subset",
        },
    }
    preflight_json = json.dumps(preflight, ensure_ascii=False, indent=2)
    if preflight_path:
        preflight_path.parent.mkdir(parents=True, exist_ok=True)
        preflight_path.write_text(preflight_json + "\n", encoding="utf-8")
    print(preflight_json)
    if args.preflight_only:
        return 0

    fp16 = sft.choose_fp16(args.precision)
    model_dtype = torch.float16 if fp16 else torch.float32
    set_seed(args.seed)
    model_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=args.local_files_only,
        torch_dtype=model_dtype,
    )
    model_load_seconds = round(time.perf_counter() - model_started, 3)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = assistant_end_id
    adapters_module.init(model)

    adapter_path = args.adapter_path.expanduser().resolve() if args.adapter_path else None
    source_run_report = None
    source_run_report_path = None
    if args.eval_only:
        if not adapter_path.is_dir():
            raise NotADirectoryError(adapter_path)
        run_config_path = adapter_path / "adapter_run_config.json"
        if not run_config_path.is_file():
            raise FileNotFoundError(f"Missing project provenance file: {run_config_path}")
        adapter_run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        if (
            adapter_run_config.get("method") != "bottleneck_adapter"
            or adapter_run_config.get("base_model_name_or_path") != args.model
            or adapter_run_config.get("base_revision") != revision
            or adapter_run_config.get("target_mode") != manifest["target_mode"]
            or adapter_run_config.get("input_manifest_sha256") != manifest["_manifest_sha256"]
        ):
            raise ValueError("Adapter metadata does not match this method, base, or input manifest.")
        loaded_adapter_name = model.load_adapter(str(adapter_path), set_active=True)
        adapter_config = {"adapter_name": loaded_adapter_name, **adapter_run_config["adapter"]}
        candidate_report_path = adapter_path.parent / "run-report.json"
        if candidate_report_path.is_file():
            candidate_report = json.loads(candidate_report_path.read_text(encoding="utf-8"))
            same_artifact = (
                candidate_report.get("artifacts", {}).get("adapter_sha256") == tree_sha256(adapter_path)
                and candidate_report.get("artifacts", {}).get("adapter_dir")
                and Path(candidate_report["artifacts"]["adapter_dir"]).resolve() == adapter_path
            )
            if (
                candidate_report.get("status") == "trained_and_scored"
                and candidate_report.get("code_provenance") == implementation
                and same_artifact
            ):
                source_run_report = candidate_report
                source_run_report_path = candidate_report_path
    else:
        adapter_config_obj = BnConfig(
            mh_adapter=True,
            output_adapter=True,
            reduction_factor=args.reduction_factor,
            non_linearity="relu",
        )
        model.add_adapter(ADAPTER_NAME, config=adapter_config_obj)
        model.set_active_adapters(ADAPTER_NAME)
        model.train_adapter(ADAPTER_NAME)
        adapter_config = {
            "adapter_name": ADAPTER_NAME,
            "config": "bottleneck",
            "mh_adapter": True,
            "output_adapter": True,
            "reduction_factor": args.reduction_factor,
            "non_linearity": "relu",
        }

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if not args.eval_only and (trainable_parameters <= 0 or trainable_parameters >= total_parameters):
        raise RuntimeError("Expected trainable adapter parameters and a frozen base model.")

    trainer_args = TrainingArguments(
        output_dir=str(output_dir / "trainer-state"),
        do_train=not args.eval_only,
        do_eval=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps if not args.eval_only else -1,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 50) if not args.eval_only else 0,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="steps" if not args.eval_only else "no",
        eval_steps=args.eval_steps if not args.eval_only else None,
        save_strategy="steps" if not args.eval_only else "no",
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=fp16,
        bf16=False,
        gradient_checkpointing=not args.no_gradient_checkpointing and not args.eval_only,
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        push_to_hub=False,
    )
    trainer = AdapterTrainer(
        model=model,
        args=trainer_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=sft.SFTDataCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    train_metrics = None
    actual_train_steps = None
    if not args.eval_only:
        result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        train_metrics = dict(result.metrics)
        actual_train_steps = int(result.global_step)
        trainer.model.config.use_cache = True
        final_model_dir = output_dir / "final_model"
        if final_model_dir.exists():
            raise FileExistsError(f"Refusing to overwrite {final_model_dir}.")
        final_model_dir.mkdir(parents=True)
        trainer.model.save_adapter(str(final_model_dir), ADAPTER_NAME)
        tokenizer.save_pretrained(final_model_dir)
        adapter_run_config = {
            "method": "bottleneck_adapter",
            "base_model_name_or_path": args.model,
            "base_revision": revision,
            "target_mode": manifest["target_mode"],
            "input_manifest_sha256": manifest["_manifest_sha256"],
            "loss_scope": args.loss_scope,
            "adapter": adapter_config,
        }
        (final_model_dir / "adapter_run_config.json").write_text(
            json.dumps(adapter_run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    train_seconds = round(time.perf_counter() - train_started, 3)
    peak_allocated_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else None
    peak_reserved_gib = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if torch.cuda.is_available() else None
    evaluation_started = time.perf_counter()
    eval_loss = trainer.evaluate()
    predictions_path = output_dir / "dev-action-predictions.jsonl"
    generation_metrics = sft.generate_eval_predictions(
        trainer.model,
        tokenizer,
        eval_dataset,
        predictions_path,
        eval_limit=args.eval_limit,
        batch_size=args.generation_batch_size,
        max_new_tokens=args.max_new_tokens,
        assistant_end_id=assistant_end_id,
    )
    evaluation_seconds = round(time.perf_counter() - evaluation_started, 3)
    final_adapter_dir = output_dir / "final_model" if not args.eval_only else adapter_path
    adapter_hash = tree_sha256(final_adapter_dir)
    source_training = source_run_report.get("training", {}) if source_run_report else {}
    source_data = source_run_report.get("data", {}) if source_run_report else {}

    def source_or_current(key: str, value: Any) -> Any:
        return source_training.get(key, value if not args.eval_only else None)

    def source_data_or_current(key: str, value: Any) -> Any:
        return source_data.get(key, value if not args.eval_only else None)

    report = {
        "status": "scored" if args.eval_only else "trained_and_scored",
        "method": "bottleneck_adapter",
        "runtime": sft.runtime_snapshot(),
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "adapter": adapter_config,
        "target_mode": manifest["target_mode"],
        "task_boundary": manifest["task"],
        "model": {
            "id_or_path": args.model,
            "revision": revision,
            "base_model_name_or_path": args.model,
            "base_revision": revision,
            "parameter_count": total_parameters,
            "trainable_parameter_count": trainable_parameters,
            "trainable_fraction": round(trainable_parameters / total_parameters, 8),
            "dtype": "fp16" if fp16 else "fp32",
            "assistant_end_token": "<|im_end|>",
            "assistant_end_token_id": assistant_end_id,
            "quantization": {"enabled": False},
            "model_load_seconds": model_load_seconds,
        },
        "data": {
            "input_manifest_sha256": manifest["_manifest_sha256"],
            "train_sample_ids_sha256": source_data_or_current("train_sample_ids_sha256", train_ids_hash),
            "train_rows": source_data_or_current("train_rows", train_dataset.document_count if train_dataset else None),
            "train_jsonl_sha256": manifest["split_reports"]["train"]["data_sha256"],
            "train_lineage_sha256": manifest["split_reports"]["train"]["lineage_sha256"],
            "eval_rows": eval_dataset.document_count,
            "eval_jsonl_sha256": manifest["split_reports"]["dev"]["data_sha256"],
            "eval_lineage_sha256": manifest["split_reports"]["dev"]["lineage_sha256"],
            "loss_scope": args.loss_scope,
            "train_input_tokens": train_dataset.input_token_count if train_dataset else None,
            "train_supervised_next_tokens": train_dataset.supervised_token_count if train_dataset else None,
            "eval_input_tokens": eval_dataset.input_token_count,
            "eval_supervised_next_tokens": eval_dataset.supervised_token_count,
            "eval_truncated_examples": eval_dataset.truncated_examples,
            "max_seq_length": args.max_seq_length,
            "eval_subset_policy": "all dev rows" if args.eval_limit == 0 else "stable SHA-256 sample_id subset, then source-row order",
            "test_used": False,
        },
        "training": {
            "actual_train_steps": source_or_current("actual_train_steps", actual_train_steps),
            "max_steps": source_or_current("max_steps", args.max_steps),
            "max_train_samples": source_or_current("max_train_samples", args.max_train_samples),
            "resumed_from_checkpoint": source_or_current("resumed_from_checkpoint", args.resume_from_checkpoint),
            "per_device_batch_size": source_or_current("per_device_batch_size", args.batch_size),
            "gradient_accumulation_steps": source_or_current("gradient_accumulation_steps", args.gradient_accumulation_steps),
            "effective_batch_size_single_gpu": source_or_current("effective_batch_size_single_gpu", args.batch_size * args.gradient_accumulation_steps),
            "learning_rate": source_or_current("learning_rate", args.learning_rate),
            "optimizer": source_or_current("optimizer", "adamw_torch"),
            "lr_scheduler_type": source_or_current("lr_scheduler_type", "cosine"),
            "lr_scheduler_kwargs": source_or_current("lr_scheduler_kwargs", None),
            "warmup_steps": source_or_current("warmup_steps", max(1, args.max_steps // 50)),
            "weight_decay": source_or_current("weight_decay", 0.01),
            "adam_beta1": source_or_current("adam_beta1", 0.9),
            "adam_beta2": source_or_current("adam_beta2", 0.999),
            "adam_epsilon": source_or_current("adam_epsilon", 1e-8),
            "max_grad_norm": source_or_current("max_grad_norm", 1.0),
            "optim_args": source_or_current("optim_args", None),
            "precision_requested": source_or_current("precision_requested", args.precision),
            "seed": source_or_current("seed", args.seed),
            "data_seed": source_or_current("data_seed", args.seed),
            "gradient_checkpointing": source_or_current("gradient_checkpointing", not args.no_gradient_checkpointing and not args.eval_only),
            "runtime": source_or_current("runtime", runtime),
            "train_metrics": source_training.get("train_metrics", train_metrics),
            "dev_loss_metrics": eval_loss,
            "task_generation_metrics": generation_metrics,
            "elapsed_seconds": source_or_current("elapsed_seconds", train_seconds),
            "evaluation_seconds": evaluation_seconds,
            "peak_allocated_gib": source_or_current("peak_allocated_gib", peak_allocated_gib),
            "peak_reserved_gib": source_or_current("peak_reserved_gib", peak_reserved_gib),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers_version,
            "accelerate_version": __import__("accelerate").__version__,
            "adapters_version": adapters_version,
            "peft_version": None,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else None,
        },
        "interpretation_boundary": "This branch predicts the action name recorded in an ABCD benchmark row. It does not evaluate whether the action is approved, safe, or the best support recommendation.",
        "training_provenance": (
            {
                "status": "linked_source_run",
                "source_run_report": str(source_run_report_path),
                "source_run_report_sha256": sha256_file(source_run_report_path),
            }
            if source_run_report_path
            else {"status": "unavailable" if args.eval_only else "current_run"}
        ),
        "artifacts": {
            "output_dir": str(output_dir),
            "adapter_dir": str(final_adapter_dir),
            "adapter_sha256": adapter_hash,
            "predictions_file": generation_metrics["predictions_file"],
        },
    }
    report_path = output_dir / "run-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "method": report["method"], "eval_loss": eval_loss.get("eval_loss"), "exact_action_accuracy": generation_metrics["exact_action_accuracy"], "macro_f1": generation_metrics["macro_f1"], "valid_json_rate": generation_metrics["valid_json_rate"], "trainable_parameters": trainable_parameters, "adapter_sha256": adapter_hash}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
