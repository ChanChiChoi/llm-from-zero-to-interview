#!/usr/bin/env python3
"""Train or score PEFT adapters on the raw-action SFT task."""

from __future__ import annotations

import argparse
import hashlib
import inspect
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
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

import train_sft_raw_event as sft


DEFAULT_MODEL = sft.DEFAULT_MODEL
DEFAULT_REVISION = sft.DEFAULT_REVISION
EXPECTED_PEFT_TYPES = {
    "lora": "LORA",
    "dora": "LORA",
    "qlora": "LORA",
    "ia3": "IA3",
    "prompt_tuning": "PROMPT_TUNING",
    "prefix_tuning": "PREFIX_TUNING",
}
LORA_METHODS = {"lora", "dora", "qlora"}
SOFT_PROMPT_METHODS = {"prompt_tuning", "prefix_tuning"}
REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-peft.txt"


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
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


def peft_runtime_snapshot(method: str) -> dict[str, Any]:
    import peft
    from peft import LoraConfig, PrefixTuningConfig, PromptTuningConfig

    lora_config_parameters = inspect.signature(LoraConfig).parameters
    use_dora_available = "use_dora" in lora_config_parameters
    if method == "dora" and not use_dora_available:
        raise RuntimeError(
            "The installed PEFT LoraConfig does not expose use_dora; install the "
            "project's pinned requirements-peft.txt before running DoRA."
        )
    return {
        "peft_version": peft.__version__,
        "method": method,
        "use_dora_available": use_dora_available,
        "prompt_tuning_available": PromptTuningConfig is not None,
        "prefix_tuning_available": PrefixTuningConfig is not None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Full Hub commit SHA; defaults to the project pin.")
    parser.add_argument(
        "--method",
        choices=("lora", "dora", "qlora", "ia3", "prompt_tuning", "prefix_tuning"),
        default="lora",
    )
    parser.add_argument(
        "--loss-scope",
        choices=("full_sequence", "assistant_only"),
        default="assistant_only",
    )
    parser.add_argument(
        "--lora-targets",
        choices=("all-linear", "qv"),
        default="all-linear",
        help="Use the same target scope for LoRA and QLoRA comparisons.",
    )
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--num-virtual-tokens", type=int, default=20)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--preflight-report",
        type=Path,
        help="Save preflight JSON outside the repository and run/input directories.",
    )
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
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision", choices=("auto", "fp16", "fp32"), default="auto"
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw_torch", "paged_adamw_32bit", "paged_adamw_8bit"),
        default="adamw_torch",
        help="Keep AdamW identical for the first LoRA/QLoRA comparison; page only in a separate run.",
    )
    parser.add_argument("--no-double-quant", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def choose_dtype(precision: str) -> tuple[torch.dtype, bool]:
    fp16 = sft.choose_fp16(precision)
    return (torch.float16 if fp16 else torch.float32), fp16


def check_mode(args: argparse.Namespace, output_dir: Path) -> None:
    if sys.version_info < (3, 11):
        raise RuntimeError("PEFT 0.22.0 requires Python 3.11 or newer.")
    if args.preflight_only and args.eval_only:
        raise ValueError("Choose either --preflight-only or --eval-only.")
    if args.eval_only:
        if args.adapter_path is None:
            raise ValueError("--eval-only requires --adapter-path.")
        if args.resume_from_checkpoint:
            raise ValueError("Evaluation cannot resume a training checkpoint.")
    elif args.adapter_path is not None:
        raise ValueError("--adapter-path is only used with --eval-only.")
    if args.method == "qlora" and args.lora_targets != "all-linear":
        raise ValueError("QLoRA uses target_modules='all-linear' in this project.")
    if args.method == "ia3" and args.optimizer != "adamw_torch":
        raise ValueError("Use AdamW for IA3 in this comparison; paged optimizer is a separate ablation.")
    if args.method == "prefix_tuning" and not args.eval_only and not args.no_gradient_checkpointing:
        raise ValueError(
            "PEFT prefix tuning does not support gradient checkpointing in this runner; "
            "pass --no-gradient-checkpointing explicitly."
        )
    if min(
        args.max_seq_length,
        args.batch_size,
        args.gradient_accumulation_steps,
        args.generation_batch_size,
        args.max_new_tokens,
    ) < 1:
        raise ValueError("Sequence, batch, accumulation, and generation sizes must be positive.")
    if args.method in LORA_METHODS and min(args.lora_rank, args.lora_alpha) < 1:
        raise ValueError("LoRA rank and alpha must be positive.")
    if args.method in SOFT_PROMPT_METHODS and args.num_virtual_tokens < 1:
        raise ValueError("--num-virtual-tokens must be positive for soft-prompt methods.")
    if not 0.0 <= args.lora_dropout < 1.0:
        raise ValueError("--lora-dropout must be in [0, 1).")
    if not args.eval_only and not args.preflight_only and min(
        args.max_steps, args.eval_steps, args.save_steps
    ) < 1:
        raise ValueError("Training and checkpoint step counts must be positive.")
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")
    if args.max_train_samples < 0 or args.eval_limit < 0:
        raise ValueError("Sample limits must be zero (all) or a positive integer.")
    if not args.preflight_only and output_dir.exists() and any(output_dir.iterdir()):
        if not args.resume_from_checkpoint or args.eval_only:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Use a new path; "
                "only training resume may reuse a run directory."
            )
    if args.method == "qlora" and not torch.cuda.is_available() and not args.preflight_only:
        raise RuntimeError("This QLoRA branch requires a CUDA GPU visible to the process.")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("This project script is a single-process training example; launch it with python3, not torchrun.")
    if args.method == "qlora" and args.precision == "fp16" and not torch.cuda.is_available():
        raise RuntimeError("--precision fp16 requires CUDA.")
    if args.optimizer.startswith("paged_") and not args.preflight_only:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as error:
            raise RuntimeError("Paged optimizers require the pinned bitsandbytes package.") from error


def load_base_model(
    args: argparse.Namespace,
    revision: str | None,
    dtype: torch.dtype,
    gradient_checkpointing: bool,
) -> tuple[Any, float, dict[str, Any]]:
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": args.local_files_only,
    }
    quantization: dict[str, Any] = {"enabled": False}
    if args.method == "qlora":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=not args.no_double_quant,
            bnb_4bit_compute_dtype=dtype,
        )
        model_kwargs["device_map"] = {"": torch.cuda.current_device()}
        quantization = {
            "enabled": True,
            "library": "bitsandbytes",
            "bits": 4,
            "quant_type": "nf4",
            "double_quant": not args.no_double_quant,
            "compute_dtype": "fp16" if dtype == torch.float16 else "fp32",
        }
    elif torch.cuda.is_available():
        model_kwargs["dtype"] = dtype

    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    load_seconds = round(time.perf_counter() - started, 3)
    return model, load_seconds, quantization


def make_peft_model(
    model: Any,
    args: argparse.Namespace,
    revision: str | None,
    for_training: bool,
) -> tuple[Any, dict[str, Any]]:
    from peft import (
        IA3Config,
        LoraConfig,
        PeftConfig,
        PeftModel,
        PrefixTuningConfig,
        PromptTuningConfig,
        PromptTuningInit,
        TaskType,
        get_peft_model,
    )

    if not for_training:
        adapter_config = PeftConfig.from_pretrained(args.adapter_path)
        actual_type = getattr(adapter_config.peft_type, "value", str(adapter_config.peft_type))
        expected_type = EXPECTED_PEFT_TYPES[args.method]
        if actual_type != expected_type:
            raise ValueError(
                f"--method {args.method} expects PEFT type {expected_type}, found {actual_type}."
            )
        stored_use_dora = bool(getattr(adapter_config, "use_dora", False))
        expected_use_dora = args.method == "dora"
        if stored_use_dora != expected_use_dora:
            raise ValueError(
                f"--method {args.method} expects use_dora={expected_use_dora}, "
                f"but the adapter config stores use_dora={stored_use_dora}."
            )
        stored_virtual_tokens = getattr(adapter_config, "num_virtual_tokens", None)
        if args.method in SOFT_PROMPT_METHODS and stored_virtual_tokens != args.num_virtual_tokens:
            raise ValueError(
                f"--method {args.method} expects {args.num_virtual_tokens} virtual tokens, "
                f"but the adapter config stores {stored_virtual_tokens}."
            )
        stored_base = adapter_config.base_model_name_or_path
        if stored_base and stored_base != args.model:
            raise ValueError(
                f"Adapter expects base {stored_base!r}, but --model is {args.model!r}."
            )
        stored_revision = getattr(adapter_config, "revision", None)
        if stored_revision and revision and stored_revision != revision:
            raise ValueError(
                "Adapter base revision does not match the requested revision: "
                f"{stored_revision} != {revision}."
            )
        adapter = PeftModel.from_pretrained(
            model,
            args.adapter_path,
            is_trainable=True,
            local_files_only=args.local_files_only,
        )
        return adapter, {
            "peft_type": actual_type,
            "use_dora": stored_use_dora,
            "base_model_name_or_path": stored_base,
            "revision": stored_revision,
            "adapter_path": str(args.adapter_path.resolve()),
            "target_modules": getattr(adapter_config, "target_modules", None),
            "num_virtual_tokens": stored_virtual_tokens,
            "prefix_projection": getattr(adapter_config, "prefix_projection", None),
            "prompt_tuning_init": getattr(adapter_config, "prompt_tuning_init", None),
        }

    if args.method in LORA_METHODS:
        targets: str | list[str]
        if args.lora_targets == "all-linear":
            targets = "all-linear"
        else:
            targets = ["q_proj", "v_proj"]
        config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=targets,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            revision=revision,
            use_dora=args.method == "dora",
        )
        adapter = get_peft_model(model, config)
        return adapter, {
            "peft_type": "LORA",
            "use_dora": args.method == "dora",
            "target_modules": targets,
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }

    if args.method == "ia3":
        config = IA3Config(
            target_modules=["q_proj", "v_proj", "down_proj"],
            feedforward_modules=["down_proj"],
            task_type=TaskType.CAUSAL_LM,
            revision=revision,
        )
        adapter = get_peft_model(model, config)
        return adapter, {
            "peft_type": "IA3",
            "use_dora": False,
            "target_modules": ["q_proj", "v_proj", "down_proj"],
            "feedforward_modules": ["down_proj"],
            "task_type": "CAUSAL_LM",
        }

    if args.method == "prompt_tuning":
        config = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=args.num_virtual_tokens,
            prompt_tuning_init=PromptTuningInit.SAMPLE_VOCAB,
            revision=revision,
        )
        adapter = get_peft_model(model, config)
        return adapter, {
            "peft_type": "PROMPT_TUNING",
            "use_dora": False,
            "num_virtual_tokens": args.num_virtual_tokens,
            "prompt_tuning_init": "SAMPLE_VOCAB",
            "task_type": "CAUSAL_LM",
            "mergeable_into_base_weights": False,
        }

    hidden_size = getattr(model.config, "hidden_size", None)
    if not isinstance(hidden_size, int) or hidden_size < 1:
        raise ValueError("Prefix tuning requires a model config with a positive hidden_size.")
    config = PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=args.num_virtual_tokens,
        prefix_projection=True,
        encoder_hidden_size=hidden_size,
        revision=revision,
    )
    adapter = get_peft_model(model, config)
    return adapter, {
        "peft_type": "PREFIX_TUNING",
        "use_dora": False,
        "num_virtual_tokens": args.num_virtual_tokens,
        "prefix_projection": True,
        "encoder_hidden_size": hidden_size,
        "task_type": "CAUSAL_LM",
        "mergeable_into_base_weights": False,
    }


def build_datasets(
    args: argparse.Namespace,
    input_dir: Path,
    tokenizer: Any,
) -> tuple[dict[str, Any], Any, Any, Any, str | None]:
    manifest, paths = sft.verify_input_manifest(input_dir)
    train_records = []
    if not args.eval_only:
        train_records = sft.load_records(
            paths["train_data"], paths["train_lineage"], "train", args.max_train_samples
        )
    train_sample_ids_sha256 = sft.sample_ids_sha256(train_records)
    eval_records = sft.load_records(
        paths["dev_data"], paths["dev_lineage"], "dev", args.eval_limit
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    assistant_end_token = "<|im_end|>"
    assistant_end_id = sft.get_assistant_end_id(tokenizer, assistant_end_token)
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


@sft.capture_cuda_ooms
def main() -> int:
    args = parse_args()
    input_dir = sft.path_outside_repo(args.input_dir, "input")
    output_dir = sft.path_outside_repo(args.output_dir, "output")
    preflight_report_path = None
    if args.preflight_report is not None:
        if not args.preflight_only:
            raise ValueError("--preflight-report can only be used with --preflight-only.")
        preflight_report_path = args.preflight_report.expanduser().resolve()
        if (
            preflight_report_path == sft.REPOSITORY_ROOT
            or preflight_report_path.is_relative_to(sft.REPOSITORY_ROOT)
        ):
            raise ValueError("--preflight-report must be outside the Git repository.")
        if (
            preflight_report_path.is_relative_to(input_dir)
            or input_dir.is_relative_to(preflight_report_path)
        ):
            raise ValueError("--preflight-report must not overlap with --input-dir.")
        if (
            preflight_report_path.is_relative_to(output_dir)
            or output_dir.is_relative_to(preflight_report_path)
        ):
            raise ValueError(
                "--preflight-report must stay outside --output-dir so that the run "
                "directory remains available for training after preflight."
            )
        if preflight_report_path.exists():
            raise FileExistsError(
                f"Preflight report already exists: {preflight_report_path}. "
                "Choose a new path to preserve each preflight result."
            )
    check_mode(args, output_dir)
    peft_runtime = peft_runtime_snapshot(args.method)
    output_dir.mkdir(parents=True, exist_ok=True)
    sft.begin_cuda_oom_tracking(output_dir, args)
    runtime = sft.runtime_snapshot()
    implementation = code_provenance()

    revision = sft.resolve_revision(args.model, args.revision)
    sft.set_cuda_oom_phase("tokenizer_load_and_encode")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    (
        manifest,
        train_dataset,
        eval_dataset,
        assistant_end_id,
        train_sample_ids_sha256,
    ) = build_datasets(args, input_dir, tokenizer)
    tokenizer_identity = sft.tokenizer_fingerprint(tokenizer)
    preflight = {
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "method": args.method,
        "runtime": runtime,
        "gpu_memory_snapshot": sft.gpu_memory_snapshot(),
        "peft_runtime": peft_runtime,
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "precision_requested": args.precision,
        "model": {"id_or_path": args.model, "revision": revision},
        "target_mode": manifest["target_mode"],
        "loss_scope": args.loss_scope,
        "assistant_end_token": "<|im_end|>",
        "input_manifest_sha256": manifest["_manifest_sha256"],
        "input_hashes": {
            "train_jsonl_gz": manifest["split_reports"]["train"]["data_sha256"],
            "train_lineage": manifest["split_reports"]["train"]["lineage_sha256"],
            "dev_jsonl_gz": manifest["split_reports"]["dev"]["data_sha256"],
            "dev_lineage": manifest["split_reports"]["dev"]["lineage_sha256"],
        },
        "train": (
            {
                "rows": train_dataset.document_count,
                "sample_ids_sha256": train_sample_ids_sha256,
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
            "selection": (
                "all dev rows"
                if args.eval_limit == 0 or args.eval_limit >= sft.EXPECTED_ROWS["dev"]
                else "stable SHA-256 sample_id subset, then source-row order"
            ),
        },
        "optimizer": args.optimizer,
        "lora_target_scope": args.lora_targets if args.method in LORA_METHODS else None,
        "soft_prompt": (
            {
                "num_virtual_tokens": args.num_virtual_tokens,
                "gradient_checkpointing_supported": args.method != "prefix_tuning",
            }
            if args.method in SOFT_PROMPT_METHODS
            else None
        ),
    }
    if preflight_report_path is not None:
        preflight["preflight_report_path"] = str(preflight_report_path)
    sft.update_cuda_oom_context(
        method=args.method,
        model_id_or_path=args.model,
        model_revision=revision,
        input_manifest_sha256=manifest["_manifest_sha256"],
        train_rows=(train_dataset.document_count if train_dataset is not None else 0),
        dev_rows=eval_dataset.document_count,
        loss_scope=args.loss_scope,
        optimizer=args.optimizer,
        preflight_status=preflight["status"],
    )
    preflight_json = json.dumps(preflight, ensure_ascii=False, indent=2)
    if preflight_report_path is not None:
        preflight_report_path.parent.mkdir(parents=True, exist_ok=True)
        preflight_report_path.write_text(preflight_json + "\n", encoding="utf-8")
    print(preflight_json)
    if args.preflight_only:
        return 0

    dtype, fp16 = choose_dtype(args.precision)
    gradient_checkpointing = (
        not args.no_gradient_checkpointing and not args.eval_only
    )
    if args.method == "qlora" and args.precision == "fp32":
        dtype = torch.float32
        fp16 = False
    set_seed(args.seed)
    sft.set_cuda_oom_phase("base_model_load")
    model, model_load_seconds, quantization = load_base_model(
        args, revision, dtype, gradient_checkpointing
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = not gradient_checkpointing
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = assistant_end_id

    from peft import prepare_model_for_kbit_training

    sft.set_cuda_oom_phase("peft_adapter_prepare")
    if args.eval_only:
        model, peft_config = make_peft_model(model, args, revision, for_training=False)
    else:
        if args.method == "qlora":
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=gradient_checkpointing,
            )
        model, peft_config = make_peft_model(model, args, revision, for_training=True)

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if not args.eval_only and (trainable_parameters <= 0 or trainable_parameters >= total_parameters):
        raise RuntimeError(
            "Expected a PEFT branch with trainable parameters strictly between zero and all parameters."
        )

    sft.set_cuda_oom_phase("trainer_setup")
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        do_train=not args.eval_only,
        do_eval=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps if not args.eval_only else -1,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 50) if not args.eval_only else 0,
        lr_scheduler_kwargs=None,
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
        gradient_checkpointing=gradient_checkpointing,
        optim=args.optimizer,
        optim_args=None,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        push_to_hub=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=sft.SFTDataCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    sft.set_cuda_oom_phase("training" if not args.eval_only else "evaluation")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        sft.mark_cuda_peak_stats_reset()
    train_started = time.perf_counter()
    train_metrics = None
    actual_train_steps = None
    if not args.eval_only:
        result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        train_metrics = dict(result.metrics)
        actual_train_steps = int(result.global_step)
        trainer.model.config.use_cache = True
        if trainer.is_world_process_zero():
            sft.set_cuda_oom_phase("checkpoint_save")
            final_model_dir = output_dir / "final_model"
            if final_model_dir.exists():
                raise FileExistsError(f"Refusing to overwrite {final_model_dir}.")
            trainer.save_model(str(final_model_dir))
            tokenizer.save_pretrained(final_model_dir)
            adapter_run_config = {
                "method": args.method,
                "peft_type": peft_config["peft_type"],
                "base_model_name_or_path": args.model,
                "base_revision": revision,
                "target_mode": manifest["target_mode"],
                "input_manifest_sha256": manifest["_manifest_sha256"],
                "loss_scope": args.loss_scope,
                "quantization": quantization,
                "adapter": peft_config,
            }
            (final_model_dir / "adapter_run_config.json").write_text(
                json.dumps(adapter_run_config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            trainer.save_metrics("train", train_metrics)
    train_seconds = round(time.perf_counter() - train_started, 3)
    peak_allocated_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    peak_reserved_gib = (
        round(torch.cuda.max_memory_reserved() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )

    evaluation_started = time.perf_counter()
    sft.set_cuda_oom_phase("evaluation_loss")
    eval_loss = trainer.evaluate()
    predictions_path = output_dir / "dev-action-predictions.jsonl"
    sft.set_cuda_oom_phase("evaluation_generation")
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
    final_adapter_dir = output_dir / "final_model" if not args.eval_only else args.adapter_path
    adapter_hash = tree_sha256(final_adapter_dir)

    source_training_report_path: Path | None = None
    source_training_report: dict[str, Any] | None = None
    if args.eval_only:
        candidate_report_path = args.adapter_path.resolve().parent / "run-report.json"
        if candidate_report_path.is_file():
            candidate_report = json.loads(
                candidate_report_path.read_text(encoding="utf-8")
            )
            candidate_artifacts = candidate_report.get("artifacts", {})
            candidate_adapter_dir = candidate_artifacts.get("adapter_dir")
            candidate_model = candidate_report.get("model", {})
            same_adapter = (
                isinstance(candidate_adapter_dir, str)
                and Path(candidate_adapter_dir).expanduser().resolve()
                == args.adapter_path.resolve()
                and candidate_artifacts.get("adapter_sha256") == adapter_hash
            )
            same_base = (
                candidate_model.get("base_model_name_or_path") == args.model
                and candidate_model.get("base_revision") == revision
            )
            if (
                candidate_report.get("status") == "trained_and_scored"
                and candidate_report.get("method") == args.method
                and candidate_report.get("code_provenance") == implementation
                and candidate_report.get("target_mode") == manifest["target_mode"]
                and candidate_report.get("data", {}).get("input_manifest_sha256")
                == manifest["_manifest_sha256"]
                and same_adapter
                and same_base
            ):
                source_training_report_path = candidate_report_path
                source_training_report = candidate_report
    source_training = (
        source_training_report.get("training", {}) if source_training_report else {}
    )
    source_training_data = (
        source_training_report.get("data", {}) if source_training_report else {}
    )

    def source_or_current(key: str, current_value: Any) -> Any:
        if key in source_training:
            return source_training[key]
        return current_value if not args.eval_only else None

    def source_data_or_current(key: str, current_value: Any) -> Any:
        if key in source_training_data:
            return source_training_data[key]
        return current_value if not args.eval_only else None

    training_provenance = (
        {
            "status": "linked_source_run",
            "source_run_report": str(source_training_report_path),
            "source_run_report_sha256": sha256_file(source_training_report_path),
        }
        if source_training_report_path is not None
        else {"status": "unavailable" if args.eval_only else "current_run"}
    )
    current_runtime = sft.runtime_snapshot()
    report = {
        "status": "scored" if args.eval_only else "trained_and_scored",
        "method": args.method,
        "runtime": current_runtime,
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "peft": peft_config,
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
            "quantization": quantization,
            "model_load_seconds": model_load_seconds,
        },
        "data": {
            "input_manifest_sha256": manifest["_manifest_sha256"],
            "train_sample_ids_sha256": source_data_or_current(
                "train_sample_ids_sha256", train_sample_ids_sha256
            ),
            "train_rows": source_data_or_current(
                "train_rows", train_dataset.document_count if train_dataset else None
            ),
            "train_jsonl_sha256": manifest["split_reports"]["train"]["data_sha256"],
            "train_lineage_sha256": manifest["split_reports"]["train"]["lineage_sha256"],
            "eval_rows": eval_dataset.document_count,
            "eval_jsonl_sha256": manifest["split_reports"]["dev"]["data_sha256"],
            "eval_lineage_sha256": manifest["split_reports"]["dev"]["lineage_sha256"],
            "loss_scope": args.loss_scope,
            "train_input_tokens": train_dataset.input_token_count if train_dataset else None,
            "train_supervised_next_tokens": (
                train_dataset.supervised_token_count if train_dataset else None
            ),
            "eval_input_tokens": eval_dataset.input_token_count,
            "eval_supervised_next_tokens": eval_dataset.supervised_token_count,
            "eval_truncated_examples": eval_dataset.truncated_examples,
            "max_seq_length": args.max_seq_length,
            "eval_subset_policy": preflight["dev"]["selection"],
            "test_used": False,
        },
        "training": {
            "actual_train_steps": source_or_current(
                "actual_train_steps", actual_train_steps
            ),
            "max_steps": source_or_current("max_steps", args.max_steps),
            "max_train_samples": source_or_current(
                "max_train_samples", args.max_train_samples
            ),
            "resumed_from_checkpoint": source_or_current(
                "resumed_from_checkpoint", args.resume_from_checkpoint
            ),
            "per_device_batch_size": source_or_current(
                "per_device_batch_size", args.batch_size
            ),
            "gradient_accumulation_steps": source_or_current(
                "gradient_accumulation_steps", args.gradient_accumulation_steps
            ),
            "effective_batch_size_single_gpu": source_or_current(
                "effective_batch_size_single_gpu",
                args.batch_size * args.gradient_accumulation_steps,
            ),
            "learning_rate": source_or_current("learning_rate", args.learning_rate),
            "optimizer": source_or_current("optimizer", args.optimizer),
            "lr_scheduler_type": source_or_current("lr_scheduler_type", "cosine"),
            "lr_scheduler_kwargs": source_or_current("lr_scheduler_kwargs", None),
            "warmup_steps": source_or_current(
                "warmup_steps", max(1, args.max_steps // 50)
            ),
            "weight_decay": source_or_current("weight_decay", 0.01),
            "adam_beta1": source_or_current("adam_beta1", 0.9),
            "adam_beta2": source_or_current("adam_beta2", 0.999),
            "adam_epsilon": source_or_current("adam_epsilon", 1e-8),
            "max_grad_norm": source_or_current("max_grad_norm", 1.0),
            "optim_args": source_or_current("optim_args", None),
            "precision_requested": source_or_current("precision_requested", args.precision),
            "seed": source_or_current("seed", args.seed),
            "data_seed": source_or_current("data_seed", args.seed),
            "gradient_checkpointing": source_or_current(
                "gradient_checkpointing", gradient_checkpointing
            ),
            "runtime": source_or_current("runtime", current_runtime),
            "train_metrics": source_training.get("train_metrics", train_metrics),
            "dev_loss_metrics": eval_loss,
            "task_generation_metrics": generation_metrics,
            "elapsed_seconds": source_or_current("elapsed_seconds", train_seconds),
            "evaluation_seconds": evaluation_seconds,
            "peak_allocated_gib": source_or_current(
                "peak_allocated_gib", peak_allocated_gib
            ),
            "peak_reserved_gib": source_or_current(
                "peak_reserved_gib", peak_reserved_gib
            ),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "peft_version": __import__("peft").__version__,
            "bitsandbytes_version": (
                __import__("bitsandbytes").__version__ if args.method == "qlora" or args.optimizer.startswith("paged_") else None
            ),
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            ),
        },
        "interpretation_boundary": (
            "This branch predicts the action name recorded in an ABCD benchmark row, "
            "conditional on the next row already being an action event. It does not "
            "evaluate whether an action is approved, safe, or the best support recommendation. "
            "Loss comparisons require the same loss_scope because token denominators differ."
        ),
        "training_provenance": training_provenance,
        "artifacts": {
            "output_dir": str(output_dir),
            "adapter_dir": str(final_adapter_dir),
            "adapter_sha256": adapter_hash,
            "source_training_report": (
                str(args.adapter_path.resolve().parent / "run-report.json")
                if source_training_report
                else None
            ),
            "predictions_file": generation_metrics["predictions_file"],
        },
    }
    report_path = output_dir / "run-report.json"
    sft.set_cuda_oom_phase("run_report_write")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "method": args.method,
                "eval_loss": eval_loss.get("eval_loss"),
                "exact_action_accuracy": generation_metrics["exact_action_accuracy"],
                "macro_f1": generation_metrics["macro_f1"],
                "valid_json_rate": generation_metrics["valid_json_rate"],
                "trainable_parameters": trainable_parameters,
                "peak_allocated_gib": peak_allocated_gib,
                "report": str(report_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
