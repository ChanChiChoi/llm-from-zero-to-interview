#!/usr/bin/env python3
"""Train an ORPO branch from audited pairwise preferences."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from train_dpo import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    FEEDBACK_SOURCES,
    TARGET_MODE,
    choose_fp16,
    load_dataset_bundle,
    outside_repository,
    select_train_rows,
    tree_sha256,
    validate_model_start,
)


EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.19.0",
    "datasets": "4.7.0",
}


def check_runtime_versions() -> dict[str, str]:
    installed = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: {"expected": expected, "installed": installed[name]}
        for name, expected in EXPECTED_VERSIONS.items()
        if installed[name] != expected
    }
    if mismatches:
        raise RuntimeError(f"Installed package versions do not match requirements-orpo.txt: {mismatches}")
    return installed


def import_orpo_api() -> tuple[Any, Any]:
    try:
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer
    except ImportError as error:
        raise RuntimeError(
            "The pinned TRL package does not expose trl.experimental.orpo; check requirements-orpo.txt."
        ) from error
    return ORPOConfig, ORPOTrainer


def resolve_model_start(args: argparse.Namespace) -> dict[str, Any]:
    if args.start_from == "sft":
        return validate_model_start(args)
    if args.sft_model is not None or args.sft_adapter is not None:
        raise ValueError("--sft-model/--sft-adapter are only valid with --start-from sft.")

    model_path = Path(args.base_model).expanduser()
    if model_path.is_dir():
        load_path = outside_repository(model_path, "general instruct model")
        revision = None
    else:
        load_path = args.base_model
        revision = args.base_revision
    return {
        "method": args.method,
        "start_from": "general_instruct",
        "load_path": str(load_path),
        "base_model_name_or_path": str(load_path),
        "base_revision": revision,
        "sft_artifact_sha256": None,
        "lineage": None,
    }


def audit_orpo_token_lengths(
    rows_by_split: dict[str, list[dict[str, Any]]], tokenizer: Any, max_length: int
) -> dict[str, Any]:
    """Mirror ORPO's prompt/completion token boundary and reject trainer truncation."""
    from preference_tokenization import encode_preference_pair

    report: dict[str, Any] = {}
    overlength: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    boundary_mismatch: dict[str, list[str]] = {"train": [], "validation": []}
    for split, rows in rows_by_split.items():
        prompt_lengths: list[int] = []
        chosen_lengths: list[int] = []
        rejected_lengths: list[int] = []
        maximum_sequence = 0
        for row in rows:
            encoded = encode_preference_pair(row, tokenizer)
            if encoded["status"] == "prompt_boundary_mismatch":
                boundary_mismatch[split].append(row["pair_id"])
                continue
            if encoded["status"] != "ok":
                raise ValueError(f"{row['pair_id']}: ORPO tokenization failed: {encoded['status']}.")

            chosen_sequence_length = encoded["chosen_sequence_tokens"]
            rejected_sequence_length = encoded["rejected_sequence_tokens"]
            prompt_lengths.append(encoded["prompt_tokens"])
            chosen_lengths.append(encoded["chosen_completion_tokens"])
            rejected_lengths.append(encoded["rejected_completion_tokens"])
            maximum_sequence = max(maximum_sequence, chosen_sequence_length, rejected_sequence_length)
            if max(chosen_sequence_length, rejected_sequence_length) > max_length:
                overlength[split].append(
                    {
                        "pair_id": row["pair_id"],
                        "chosen_tokens": chosen_sequence_length,
                        "rejected_tokens": rejected_sequence_length,
                    }
                )
        report[split] = {
            "rows": len(rows),
            "families": len({row["challenge_family_id"] for row in rows}),
            "prompt_tokens_max": max(prompt_lengths, default=0),
            "chosen_completion_tokens_max": max(chosen_lengths, default=0),
            "rejected_completion_tokens_max": max(rejected_lengths, default=0),
            "combined_sequence_tokens_max": maximum_sequence,
            "overlength_pairs": len(overlength[split]),
            "prompt_boundary_mismatch_pairs": len(boundary_mismatch[split]),
        }
    report["errors"] = {
        "overlength": overlength,
        "prompt_boundary_mismatch": boundary_mismatch,
    }
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("full", "lora"), required=True)
    parser.add_argument(
        "--feedback-source",
        choices=sorted(FEEDBACK_SOURCES),
        default="human_preference",
        help="Select one isolated, audited preference source; AI labels require calibration and human approval.",
    )
    parser.add_argument(
        "--start-from", choices=("general", "sft"), default="general",
        help="Use ORPO as a combined SFT/preference stage from the general instruct model, or continue from response SFT.",
    )
    parser.add_argument("--sft-model", type=Path, help="Full assistant-response SFT checkpoint.")
    parser.add_argument("--sft-adapter", type=Path, help="Assistant-response SFT LoRA adapter.")
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--base-revision", default=DEFAULT_REVISION)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", choices=("qv", "all-linear"), default="qv")
    parser.add_argument(
        "--beta", type=float, default=0.1,
        help="Weight on ORPO's odds-ratio term; tune only against development evaluation.",
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=25016)
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    return parser.parse_args()


def only_matching_preflight_report(output_dir: Path) -> bool:
    if not output_dir.is_dir():
        return False
    entries = list(output_dir.iterdir())
    if (
        len(entries) != 1
        or entries[0].name != "preflight-report.json"
        or entries[0].is_symlink()
        or not entries[0].is_file()
    ):
        return False
    try:
        report = json.loads(entries[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(report, dict)
        and report.get("status") in {"preflight_only", "data_ready", "rejected"}
        and report.get("preflight_report_type") == "orpo-preflight-v1"
        and report.get("runner_path") == str(Path(__file__).resolve())
    )


def main() -> int:
    args = parse_args()
    data_dir = outside_repository(args.data_dir, "preference data")
    output_dir = outside_repository(args.output_dir, "ORPO output")
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if args.preflight_only and args.resume_from_checkpoint:
        raise ValueError("A preflight cannot resume training.")
    if min(
        args.max_length,
        args.max_steps,
        args.eval_steps,
        args.save_steps,
        args.batch_size,
        args.eval_batch_size,
        args.gradient_accumulation_steps,
    ) < 1:
        raise ValueError("Length, step, batch, and accumulation values must be positive.")
    if args.beta <= 0 or (args.learning_rate is not None and args.learning_rate <= 0):
        raise ValueError("beta and learning rate must be positive.")
    if min(args.lora_rank, args.lora_alpha) < 1 or not 0 <= args.lora_dropout < 1:
        raise ValueError("LoRA rank/alpha must be positive and dropout must be in [0, 1).")
    if args.max_train_samples < 0:
        raise ValueError("--max-train-samples must be zero (all rows) or a positive integer.")

    model_start = resolve_model_start(args)
    versions = check_runtime_versions()
    ORPOConfig, ORPOTrainer = import_orpo_api()
    manifest, all_splits = load_dataset_bundle(data_dir, args.feedback_source)
    train_rows = select_train_rows(all_splits["train"], args.max_train_samples)
    validation_rows = all_splits["validation"]
    train_families = {row["challenge_family_id"] for row in train_rows}
    if not train_rows or len(train_families) < 2:
        raise ValueError("The selected training rows must cover at least two challenge families.")
    if output_dir.exists():
        if not only_matching_preflight_report(output_dir) and (
            not args.resume_from_checkpoint or args.preflight_only or not output_dir.is_dir()
        ):
            raise FileExistsError(f"Output directory already exists: {output_dir}")

    import torch
    from transformers import AutoTokenizer

    tokenizer_source = (
        model_start["load_path"]
        if args.method == "full" or args.start_from == "general"
        else args.base_model
    )
    tokenizer_revision = model_start["base_revision"] if tokenizer_source == args.base_model else None
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        revision=tokenizer_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a padding token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    token_audit = audit_orpo_token_lengths(
        {"train": train_rows, "validation": validation_rows}, tokenizer, args.max_length
    )
    fp16 = choose_fp16(args.precision, torch)
    learning_rate = args.learning_rate or (1e-5 if args.method == "lora" else 1e-6)
    config = ORPOConfig(
        output_dir=str(output_dir / "trainer-output"),
        beta=args.beta,
        max_length=args.max_length,
        learning_rate=learning_rate,
        max_steps=args.max_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        fp16=fp16,
        bf16=False,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        load_best_model_at_end=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    data_summary = {
        "manifest_path": manifest["_manifest_path"],
        "manifest_sha256": manifest["_manifest_sha256"],
        "manifest_schema": manifest["schema_version"],
        "feedback_source": manifest["feedback_source"],
        "minimum_annotators": manifest["minimum_annotators"],
        "train_jsonl_sha256": manifest["split_reports"]["train"]["sha256"],
        "validation_jsonl_sha256": manifest["split_reports"]["validation"]["sha256"],
        "train_rows_available": len(all_splits["train"]),
        "train_rows_selected": len(train_rows),
        "train_families_selected": sorted(train_families),
        "validation_rows": len(validation_rows),
        "validation_families": manifest["split_reports"]["validation"]["families"],
        "candidate_origin_counts_train": dict(
            sorted(Counter(row["candidate_origin"] for row in train_rows).items())
        ),
        "candidate_origin_counts_validation": dict(
            sorted(Counter(row["candidate_origin"] for row in validation_rows).items())
        ),
    }
    errors = token_audit["errors"]
    reference_policy = {
        "reference_model_required": False,
        "ref_model_argument": None,
        "construction": (
            "TRL v1.19.0 ORPOTrainer computes the odds-ratio term from the current policy only; "
            "the configured start_from field records whether that policy begins at the general instruct "
            "checkpoint or the assistant_behavioral_response SFT artifact."
        ),
        "trl_version": versions["trl"],
    }
    preflight = {
        "preflight_report_type": "orpo-preflight-v1",
        "runner_path": str(Path(__file__).resolve()),
        "status": "rejected" if any(
            errors[kind][split]
            for kind in errors
            for split in ("train", "validation")
        ) else ("preflight_only" if args.preflight_only else "data_ready"),
        "method": args.method,
        "objective": "orpo",
        "feedback_source": manifest["feedback_source"],
        "start_from": model_start.get("start_from", "assistant_behavioral_response_sft"),
        "target_mode": TARGET_MODE,
        "beta": args.beta,
        "trainer_api": "trl.experimental.orpo.ORPOTrainer",
        "model_start": {
            "load_path": model_start["load_path"],
            "base_model_name_or_path": model_start["base_model_name_or_path"],
            "base_revision": model_start["base_revision"],
            "sft_artifact_sha256": model_start["sft_artifact_sha256"],
        },
        "reference_policy": reference_policy,
        "data": data_summary,
        "sequence_audit": token_audit,
        "sequence_policy": (
            "reject overlength rows and unsupported prompt-boundary mismatches; do not allow "
            "ORPOTrainer to silently truncate reviewed examples"
        ),
        "package_versions": versions,
        "interpretation_boundary": (
            "Trainer validation measures fit to chosen/rejected pairs and the chosen-response NLL. "
            "It is not an independent behavioral, safety, or human-quality evaluation."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "preflight-report.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if preflight["status"] == "rejected":
        raise ValueError("ORPO preflight found overlength rows or prompt-boundary mismatches; see preflight-report.json.")
    if args.preflight_only:
        return 0

    dtype = torch.float16 if fp16 else torch.float32
    peft_config = None
    if args.method == "full":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_start["load_path"],
            revision=model_start["base_revision"] if args.start_from == "general" else None,
            dtype=dtype,
            trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
    elif args.start_from == "general":
        from peft import LoraConfig, TaskType
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_start["load_path"],
            revision=model_start["base_revision"],
            dtype=dtype,
            trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
        lora_targets: str | list[str] = (
            "all-linear" if args.lora_targets == "all-linear" else ["q_proj", "v_proj"]
        )
        peft_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=lora_targets,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            revision=model_start["base_revision"],
        )
    else:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            revision=args.base_revision,
            dtype=dtype,
            trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
        model = PeftModel.from_pretrained(
            base_model,
            model_start["load_path"],
            is_trainable=True,
            local_files_only=args.local_files_only,
        )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    from datasets import Dataset

    train_dataset = Dataset.from_list(
        [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in train_rows]
    )
    eval_dataset = Dataset.from_list(
        [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in validation_rows]
    )
    trainer = ORPOTrainer(
        model=model,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    total_parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad
    )
    if args.method == "full" and trainable_parameters != total_parameters:
        raise RuntimeError("Full ORPO selected, but some model parameters are frozen.")
    if args.method == "lora" and not 0 < trainable_parameters < total_parameters:
        raise RuntimeError("ORPO LoRA must train a strict subset of model parameters.")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        eval_metrics = trainer.evaluate()
    except Exception as error:
        failure = {
            "status": "training_failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "method": args.method,
            "objective": "orpo",
            "data_manifest_sha256": manifest["_manifest_sha256"],
            "sft_artifact_sha256": model_start["sft_artifact_sha256"],
        }
        (output_dir / "failure-report.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise
    train_seconds = round(time.perf_counter() - started, 3)

    final_model_dir = output_dir / "final_model"
    if final_model_dir.exists():
        raise FileExistsError(final_model_dir)
    model.config.use_cache = True
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(final_model_dir)
    output_lineage = {
        "target_mode": TARGET_MODE,
        "method": f"orpo_{args.method}",
        "objective": "orpo",
        "start_from": model_start.get("start_from", "assistant_behavioral_response_sft"),
        "base_model_name_or_path": model_start["base_model_name_or_path"],
        "base_revision": model_start["base_revision"],
        "starting_sft_artifact_sha256": model_start.get("sft_artifact_sha256"),
        "preference_manifest_sha256": manifest["_manifest_sha256"],
        "reference_policy": reference_policy,
    }
    (final_model_dir / "model_lineage.json").write_text(
        json.dumps(output_lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.method == "lora":
        (final_model_dir / "orpo_adapter_run_config.json").write_text(
            json.dumps(
                {
                    **output_lineage,
                    "learning_rate": learning_rate,
                    "beta": args.beta,
                    "trainer": "trl.experimental.orpo.ORPOTrainer",
                    "trl_version": versions["trl"],
                    "lora": (
                        {
                            "rank": args.lora_rank,
                            "alpha": args.lora_alpha,
                            "dropout": args.lora_dropout,
                            "target_modules": (
                                "all-linear"
                                if args.lora_targets == "all-linear"
                                else ["q_proj", "v_proj"]
                            ),
                        }
                        if args.start_from == "general"
                        else model_start["adapter_run_config"].get("adapter")
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    peak_allocated = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    peak_reserved = (
        round(torch.cuda.max_memory_reserved() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    report = {
        "status": "trained_pending_independent_behavior_review",
        "method": args.method,
        "objective": "orpo",
        "target_mode": TARGET_MODE,
        "model_start": output_lineage,
        "data": data_summary,
        "training": {
            "beta": args.beta,
            "learning_rate": learning_rate,
            "max_steps": args.max_steps,
            "train_batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_length": args.max_length,
            "gradient_checkpointing": not args.no_gradient_checkpointing,
            "precision": "fp16" if fp16 else "fp32",
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "train_seconds": train_seconds,
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
            "log_history": trainer.state.log_history,
        },
        "resources": {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "peak_allocated_gib": peak_allocated,
            "peak_reserved_gib": peak_reserved,
        },
        "artifacts": {
            "final_model_dir": str(final_model_dir),
            "final_model_tree_sha256": tree_sha256(final_model_dir),
            "trainer_output_dir": str(output_dir / "trainer-output"),
        },
        "package_versions": versions,
        "interpretation_boundary": (
            "Trainer metrics describe the chosen-response NLL and pairwise odds-ratio objective on these splits. "
            "They do not establish independent behavioral correctness, safety, or promotion readiness; use later "
            "blind human review and regression checks."
        ),
    }
    (output_dir / "run-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    trainer.save_state()
    print(json.dumps({"status": report["status"], "report": str(output_dir / "run-report.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
