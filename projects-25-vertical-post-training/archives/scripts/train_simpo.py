#!/usr/bin/env python3
"""Train a SimPO branch from approved pairwise preferences and a response-SFT start."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from preference_tokenization import encode_preference_pair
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
        raise RuntimeError(f"Installed package versions do not match requirements-simpo.txt: {mismatches}")
    return installed


def encode_split(
    rows: list[dict[str, Any]], tokenizer: Any, max_length: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded_rows: list[dict[str, Any]] = []
    boundary_mismatch: list[str] = []
    empty_completion: list[str] = []
    overlength: list[dict[str, Any]] = []
    prompt_lengths: list[int] = []
    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    maximum_sequence = 0

    for row in rows:
        encoded = encode_preference_pair(row, tokenizer)
        if encoded["status"] == "prompt_boundary_mismatch":
            boundary_mismatch.append(row["pair_id"])
            continue
        if encoded["status"] == "empty_completion":
            empty_completion.append(row["pair_id"])
            continue
        if encoded["status"] != "ok":
            raise ValueError(f"{row['pair_id']}: unsupported pair tokenization status {encoded['status']}.")

        chosen_tokens = encoded["chosen_sequence_tokens"]
        rejected_tokens = encoded["rejected_sequence_tokens"]
        maximum_sequence = max(maximum_sequence, chosen_tokens, rejected_tokens)
        prompt_lengths.append(encoded["prompt_tokens"])
        chosen_lengths.append(encoded["chosen_completion_tokens"])
        rejected_lengths.append(encoded["rejected_completion_tokens"])
        if max(chosen_tokens, rejected_tokens) > max_length:
            overlength.append(
                {
                    "pair_id": row["pair_id"],
                    "chosen_tokens": chosen_tokens,
                    "rejected_tokens": rejected_tokens,
                }
            )
            continue

        encoded_rows.append(
            {
                "pair_id": row["pair_id"],
                "challenge_family_id": row["challenge_family_id"],
                **encoded["prepared"],
            }
        )

    report = {
        "rows": len(rows),
        "families": len({row["challenge_family_id"] for row in rows}),
        "prompt_tokens_max": max(prompt_lengths, default=0),
        "chosen_completion_tokens_max": max(chosen_lengths, default=0),
        "rejected_completion_tokens_max": max(rejected_lengths, default=0),
        "combined_sequence_tokens_max": maximum_sequence,
        "prompt_boundary_mismatch_pairs": len(boundary_mismatch),
        "empty_completion_pairs": len(empty_completion),
        "overlength_pairs": len(overlength),
        "errors": {
            "prompt_boundary_mismatch": boundary_mismatch,
            "empty_completion": empty_completion,
            "overlength": overlength,
        },
    }
    return encoded_rows, report


class PreferenceCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    @staticmethod
    def _pad(sequences: list[list[int]], pad_value: int, width: int | None = None) -> Any:
        import torch

        width = width or max(len(sequence) for sequence in sequences)
        result = torch.full((len(sequences), width), pad_value, dtype=torch.long)
        for index, sequence in enumerate(sequences):
            result[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        return result

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        batch: dict[str, Any] = {}
        width = max(
            max(len(row["chosen_input_ids"]) for row in rows),
            max(len(row["rejected_input_ids"]) for row in rows),
        )
        for key in (
            "chosen_input_ids",
            "chosen_attention_mask",
            "chosen_completion_mask",
            "rejected_input_ids",
            "rejected_attention_mask",
            "rejected_completion_mask",
        ):
            pad_value = self.pad_token_id if key.endswith("input_ids") else 0
            batch[key] = self._pad([row[key] for row in rows], pad_value, width)
        batch["pair_id"] = [row["pair_id"] for row in rows]
        batch["challenge_family_id"] = [row["challenge_family_id"] for row in rows]
        return batch


def build_trainer_class(torch: Any, selective_log_softmax: Any) -> type:
    import torch.nn.functional as F
    from transformers import Trainer

    class SimPOTrainer(Trainer):
        def __init__(self, *args: Any, beta: float, gamma_beta_ratio: float, **kwargs: Any):
            self.simpo_beta = beta
            self.gamma_beta_ratio = gamma_beta_ratio
            self.simpo_stats: dict[str, dict[str, float]] = {}
            super().__init__(*args, **kwargs)

        def reset_simpo_stats(self, split: str) -> None:
            self.simpo_stats[split] = {
                "pairs": 0.0,
                "loss_sum": 0.0,
                "chosen_score_sum": 0.0,
                "rejected_score_sum": 0.0,
                "margin_sum": 0.0,
                "pairwise_correct": 0.0,
                "target_margin_satisfied": 0.0,
            }

        def simpo_diagnostics(self, split: str) -> dict[str, float]:
            values = self.simpo_stats.get(split, {})
            pairs = values.get("pairs", 0.0)
            if pairs == 0:
                return {"pairs": 0}
            return {
                "pairs": int(pairs),
                "mean_loss": values["loss_sum"] / pairs,
                "mean_chosen_score": values["chosen_score_sum"] / pairs,
                "mean_rejected_score": values["rejected_score_sum"] / pairs,
                "mean_reward_margin": values["margin_sum"] / pairs,
                "pairwise_accuracy": values["pairwise_correct"] / pairs,
                "target_margin_satisfaction": values["target_margin_satisfied"] / pairs,
            }

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any | None = None,
        ) -> Any:
            chosen_ids = inputs["chosen_input_ids"]
            rejected_ids = inputs["rejected_input_ids"]
            input_ids = torch.cat((chosen_ids, rejected_ids), dim=0)
            attention_mask = torch.cat(
                (inputs["chosen_attention_mask"], inputs["rejected_attention_mask"]), dim=0
            )
            completion_mask = torch.cat(
                (inputs["chosen_completion_mask"], inputs["rejected_completion_mask"]), dim=0
            )
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            labels = input_ids[:, 1:]
            shifted_mask = completion_mask[:, 1:].to(dtype=outputs.logits.dtype)
            per_token_logps = selective_log_softmax(outputs.logits[:, :-1, :], labels)
            completion_lengths = shifted_mask.sum(dim=1).clamp_min(1.0)
            average_logps = (per_token_logps * shifted_mask).sum(dim=1) / completion_lengths
            batch_size = chosen_ids.shape[0]
            chosen_scores = average_logps[:batch_size]
            rejected_scores = average_logps[batch_size:]
            reward_margin = chosen_scores - rejected_scores
            margin_logits = self.simpo_beta * (reward_margin - self.gamma_beta_ratio)
            per_pair_loss = -F.logsigmoid(margin_logits)
            loss = per_pair_loss.mean()

            split = "train" if model.training else "eval"
            if split not in self.simpo_stats:
                self.reset_simpo_stats(split)
            stats = self.simpo_stats[split]
            stats["pairs"] += float(batch_size)
            stats["loss_sum"] += float(per_pair_loss.detach().sum().cpu())
            stats["chosen_score_sum"] += float(chosen_scores.detach().sum().cpu())
            stats["rejected_score_sum"] += float(rejected_scores.detach().sum().cpu())
            stats["margin_sum"] += float(reward_margin.detach().sum().cpu())
            stats["pairwise_correct"] += float((reward_margin.detach() > 0).sum().cpu())
            stats["target_margin_satisfied"] += float((margin_logits.detach() >= 0).sum().cpu())

            if return_outputs:
                return loss, {"simpo_margin_logits": margin_logits.detach()}
            return loss

    return SimPOTrainer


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
    parser.add_argument("--beta", type=float, default=2.5)
    parser.add_argument("--gamma-beta-ratio", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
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
        and report.get("preflight_report_type") == "simpo-preflight-v1"
        and report.get("runner_path") == str(Path(__file__).resolve())
    )


def main() -> int:
    args = parse_args()
    data_dir = outside_repository(args.data_dir, "preference data")
    output_dir = outside_repository(args.output_dir, "SimPO output")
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
    if args.beta <= 0 or args.gamma_beta_ratio < 0 or args.learning_rate <= 0:
        raise ValueError("beta and learning rate must be positive; gamma-beta-ratio must be nonnegative.")
    if min(args.lora_rank, args.lora_alpha) < 1 or not 0 <= args.lora_dropout < 1:
        raise ValueError("LoRA rank/alpha must be positive and dropout must be in [0, 1).")
    if args.max_train_samples < 0:
        raise ValueError("--max-train-samples must be zero (all rows) or a positive integer.")
    if args.method == "full" and (args.sft_model is None or args.sft_adapter is not None):
        raise ValueError("--method full requires --sft-model and forbids --sft-adapter.")
    if args.method == "lora" and (args.sft_adapter is None or args.sft_model is not None):
        raise ValueError("--method lora requires --sft-adapter and forbids --sft-model.")

    model_start = validate_model_start(args)
    versions = check_runtime_versions()
    import torch
    from transformers import AutoTokenizer, TrainingArguments
    from trl.trainer.utils import selective_log_softmax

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

    tokenizer_source = model_start["load_path"] if args.method == "full" else args.base_model
    tokenizer_revision = None if args.method == "full" else args.base_revision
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

    train_encoded, train_audit = encode_split(train_rows, tokenizer, args.max_length)
    validation_encoded, validation_audit = encode_split(validation_rows, tokenizer, args.max_length)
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
    token_audit = {"train": train_audit, "validation": validation_audit}
    errors = any(
        split["prompt_boundary_mismatch_pairs"]
        or split["empty_completion_pairs"]
        or split["overlength_pairs"]
        for split in (train_audit, validation_audit)
    )
    gamma = args.beta * args.gamma_beta_ratio
    fp16 = choose_fp16(args.precision, torch)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer-output"),
        learning_rate=args.learning_rate,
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
        prediction_loss_only=True,
        label_names=["chosen_completion_mask"],
        load_best_model_at_end=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    preflight = {
        "preflight_report_type": "simpo-preflight-v1",
        "runner_path": str(Path(__file__).resolve()),
        "status": "rejected" if errors else ("preflight_only" if args.preflight_only else "data_ready"),
        "method": args.method,
        "objective": "simpo",
        "feedback_source": manifest["feedback_source"],
        "target_mode": TARGET_MODE,
        "model_start": {
            "load_path": model_start["load_path"],
            "base_model_name_or_path": model_start["base_model_name_or_path"],
            "base_revision": model_start["base_revision"],
            "sft_artifact_sha256": model_start["sft_artifact_sha256"],
        },
        "reference_policy": {
            "reference_model_required": False,
            "construction": "SimPO scores each response with the current policy's average completion-token log-probability.",
        },
        "data": data_summary,
        "sequence_audit": token_audit,
        "objective_parameters": {
            "beta": args.beta,
            "gamma_beta_ratio": args.gamma_beta_ratio,
            "gamma": gamma,
            "learning_rate": args.learning_rate,
        },
        "package_versions": versions,
        "interpretation_boundary": (
            "Pairwise loss and score diagnostics describe fit to approved preference pairs. "
            "They are not independent behavioral, safety, or human-quality evaluations."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "preflight-report.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if errors:
        raise ValueError("SimPO preflight found boundary, empty-completion, or overlength rows; see preflight-report.json.")
    if args.preflight_only:
        return 0

    dtype = torch.float16 if fp16 else torch.float32
    if args.method == "full":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_start["load_path"],
            dtype=dtype,
            trust_remote_code=False,
            local_files_only=args.local_files_only,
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
    if model.config.is_encoder_decoder:
        raise ValueError("This SimPO runner currently supports decoder-only causal language models.")
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    from datasets import Dataset

    train_dataset = Dataset.from_list(train_encoded)
    eval_dataset = Dataset.from_list(validation_encoded)
    SimPOTrainer = build_trainer_class(torch, selective_log_softmax)
    trainer = SimPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=PreferenceCollator(tokenizer.pad_token_id),
        beta=args.beta,
        gamma_beta_ratio=args.gamma_beta_ratio,
    )
    total_parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad
    )
    if args.method == "full" and trainable_parameters != total_parameters:
        raise RuntimeError("Full SimPO selected, but some model parameters are frozen.")
    if args.method == "lora" and not 0 < trainable_parameters < total_parameters:
        raise RuntimeError("SimPO LoRA must train a strict subset of model parameters.")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.reset_simpo_stats("eval")
        eval_metrics = trainer.evaluate()
        eval_simpo_metrics = trainer.simpo_diagnostics("eval")
        train_simpo_metrics = trainer.simpo_diagnostics("train")
    except Exception as error:
        failure = {
            "status": "training_failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "method": args.method,
            "objective": "simpo",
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
        "method": f"simpo_{args.method}",
        "objective": "simpo",
        "start_from": "assistant_behavioral_response_sft",
        "base_model_name_or_path": model_start["base_model_name_or_path"],
        "base_revision": model_start["base_revision"],
        "starting_sft_artifact_sha256": model_start["sft_artifact_sha256"],
        "preference_manifest_sha256": manifest["_manifest_sha256"],
        "reference_policy": preflight["reference_policy"],
    }
    (final_model_dir / "model_lineage.json").write_text(
        json.dumps(output_lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.method == "lora":
        (final_model_dir / "simpo_adapter_run_config.json").write_text(
            json.dumps(
                {
                    **output_lineage,
                    "beta": args.beta,
                    "gamma_beta_ratio": args.gamma_beta_ratio,
                    "gamma": gamma,
                    "learning_rate": args.learning_rate,
                    "lora_source_adapter_run_config": model_start["adapter_run_config"],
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
        "objective": "simpo",
        "target_mode": TARGET_MODE,
        "model_start": output_lineage,
        "data": data_summary,
        "objective_parameters": {
            "beta": args.beta,
            "gamma_beta_ratio": args.gamma_beta_ratio,
            "gamma": gamma,
            "learning_rate": args.learning_rate,
        },
        "training": {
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
            "simpo_train_diagnostics": train_simpo_metrics,
            "eval_metrics": eval_metrics,
            "simpo_eval_diagnostics": eval_simpo_metrics,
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
            "Pairwise loss and score diagnostics describe fit to these approved preference pairs. "
            "They do not establish independent behavioral correctness, safety, or promotion readiness."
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
