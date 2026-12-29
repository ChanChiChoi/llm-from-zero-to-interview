#!/usr/bin/env python3
"""Run a small, single-GPU LoRA adaptation of DCPO on prompt-only raw events.

This is a project-sized PyTorch implementation of the paper's SAS, dynamic
token clipping, dual cap, and only-token-mean (OTM) objective. It is not the
authors' distributed Verl implementation or a reproduction of their math runs.
The reward measures only reproduction of the pinned ABCD source-event label.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from packaging.version import Version
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from train_grpo_raw_action import (
    choose_precision,
    encode_prompt,
    expected_package_versions,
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
    sha256_file,
    verify_completion,
)


SCRIPT_VERSION = "raw-action-event-dcpo-pytorch-v0.1"
MIN_TORCH_VERSION = Version("2.6.0")
EPSILON_LOW = 0.16
EPSILON_HIGH = 0.20
RATIO_CAP = 10.0
SAS_STATE_VERSION = 1
RATIO_LOG_DIFF_LIMIT = 20.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--sft-checkpoint", required=True, type=Path)
    parser.add_argument("--sft-run-report", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--max-train-samples", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=100, help="rollout groups, including groups with zero advantages")
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument(
        "--sas-standard-deviation",
        choices=("sample", "population"),
        default="sample",
        help="sample matches the public DCPO core code; population matches paper Appendix A.7",
    )
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def selected_id_hash(rows: list[dict[str, Any]]) -> str:
    return sha256_bytes("\n".join(row["sample_id"] for row in rows).encode("utf-8"))


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def group_mean_std(rewards: list[float], standard_deviation: str) -> tuple[float, float]:
    values = np.asarray(rewards, dtype=np.float64)
    if values.size < 2:
        raise ValueError("DCPO requires at least two responses for each prompt group")
    ddof = 0 if standard_deviation == "population" else 1
    return float(values.mean()), float(values.std(ddof=ddof))


def dcpo_sas_advantages(
    rewards: list[float],
    prior_state: dict[str, float | int] | None,
    standard_deviation: str,
) -> tuple[list[float], dict[str, float | int], dict[str, Any]]:
    """Port the paper's two standardizations and smaller-absolute mix.

    The cumulative state follows the public DCPO core implementation's
    per-prompt interaction moments. Each visit has the same group size.
    """
    current_mean, current_std = group_mean_std(rewards, standard_deviation)
    old_times = int(prior_state.get("times", 0)) if prior_state else 0
    old_mean = float(prior_state.get("mean", 0.0)) if prior_state else 0.0
    old_std = float(prior_state.get("std", 0.0)) if prior_state else 0.0
    times = old_times + 1

    if old_times == 0:
        cumulative_mean = current_mean
        cumulative_std = current_std
    else:
        cumulative_mean = (old_mean * old_times + current_mean) / times
        variance = (
            old_times * old_std**2
            + current_std**2
            + old_times / times * (current_mean - old_mean) ** 2
        ) / times
        cumulative_std = math.sqrt(max(variance, 0.0))

    advantages: list[float] = []
    for reward in rewards:
        a_new = (reward - current_mean) / current_std if current_std > 0 else 0.0
        a_total = (
            (reward - cumulative_mean) / cumulative_std if cumulative_std > 0 else 0.0
        )
        smoothed_new = (times - 1) / times * a_new + 1 / times * a_total
        smoothed_total = 1 / times * a_new + (times - 1) / times * a_total
        advantages.append(
            smoothed_new if abs(smoothed_new) < abs(smoothed_total) else smoothed_total
        )

    state = {"times": times, "mean": cumulative_mean, "std": cumulative_std}
    metrics = {
        "prompt_visit": times,
        "current_group_mean": current_mean,
        "current_group_std": current_std,
        "sas_standard_deviation": standard_deviation,
        "cumulative_mean": cumulative_mean,
        "cumulative_std": cumulative_std,
        "nonzero_advantage_responses": sum(value != 0.0 for value in advantages),
    }
    return advantages, state, metrics


def token_log_probabilities(
    model: Any,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    *,
    dtype: torch.dtype,
    with_grad: bool,
) -> torch.Tensor:
    """Get policy log probabilities for generated completion tokens only."""
    full_ids = torch.cat((prompt_ids, completion_ids), dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(full_ids)
    context = torch.enable_grad() if with_grad else torch.no_grad()
    autocast_enabled = dtype != torch.float32
    with context, torch.autocast("cuda", dtype=dtype, enabled=autocast_enabled):
        outputs = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
        prompt_length = prompt_ids.numel()
        response_length = completion_ids.numel()
        logits = outputs.logits[
            0, prompt_length - 1 : prompt_length + response_length - 1, :
        ].float()
        targets = completion_ids.unsqueeze(-1)
        selected_logits = logits.gather(dim=-1, index=targets).squeeze(-1)
        log_probs = selected_logits - torch.logsumexp(logits, dim=-1)
    return log_probs if with_grad else log_probs.detach()


def completion_token_ids(
    generated_ids: torch.Tensor,
    *,
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> list[int]:
    values = [int(value) for value in generated_ids.tolist()]
    kept: list[int] = []
    for token_id in values:
        kept.append(token_id)
        if eos_token_id is not None and token_id == eos_token_id:
            break
        if pad_token_id is not None and token_id == pad_token_id:
            kept.pop()
            break
    if not kept:
        raise ValueError("Generation returned an empty completion after removing padding")
    return kept


@torch.inference_mode()
def generate_group(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    row: dict[str, Any],
    allowed_actions: set[str],
    *,
    num_generations: int,
    max_new_tokens: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[float]]:
    model.eval()
    model.config.use_cache = True
    encoded_prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    model_input = encoded_prompt.unsqueeze(0).repeat(num_generations, 1)
    attention_mask = torch.ones_like(model_input)
    generated = model.generate(
        input_ids=model_input,
        attention_mask=attention_mask,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        typical_p=1.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    response_tensors: list[dict[str, Any]] = []
    rewards: list[float] = []
    with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        for generated_row in generated:
            response_ids = completion_token_ids(
                generated_row[model_input.shape[1] :],
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            completion = torch.tensor(response_ids, dtype=torch.long, device=device)
            old_log_probs = token_log_probabilities(
                model, encoded_prompt, completion, dtype=dtype, with_grad=False
            )
            text = tokenizer.decode(response_ids, skip_special_tokens=True)
            verification = verify_completion(
                text,
                row["gold_action_name"],
                allowed_actions,
            )
            if verification["outcome_status"] == "unknown":
                raise ValueError(f"Verifier returned unknown for {row['sample_id']}")
            reward = float(verification["reward"])
            rewards.append(reward)
            response_tensors.append(
                {
                    "completion_ids": response_ids,
                    "old_log_probs": old_log_probs.detach().float().cpu().tolist(),
                    "text": text,
                    "reward": reward,
                    "verification": verification,
                }
            )
    model.config.use_cache = False
    return response_tensors, rewards


def dynamic_clip_bounds(
    old_log_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute DCPO's probability-dependent bounds from q=pi_old(token)."""
    q = old_log_probs.float().exp().clamp(min=1e-12, max=1.0)
    lower_inside = (1.0 - 4.0 * EPSILON_LOW / q).clamp(min=0.0)
    low = 0.5 + 0.5 * torch.sqrt(lower_inside)
    high = 0.5 + 0.5 * torch.sqrt(1.0 + 4.0 * EPSILON_HIGH / q)
    high = high.clamp(max=RATIO_CAP)
    return low, high


def dcpo_surrogate_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantage: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return negative maximization objective and clipping diagnostics."""
    low, high = dynamic_clip_bounds(old_log_probs)
    log_ratio = (new_log_probs.float() - old_log_probs.float()).clamp(
        min=-RATIO_LOG_DIFF_LIMIT, max=RATIO_LOG_DIFF_LIMIT
    )
    ratio = log_ratio.exp()
    clipped_ratio = torch.minimum(torch.maximum(ratio, low), high)
    adv = torch.full_like(ratio, float(advantage))
    unclipped_objective = ratio * adv
    clipped_objective = clipped_ratio * adv
    objective = torch.minimum(unclipped_objective, clipped_objective)
    dual_clip_mask = (adv < 0) & (ratio > RATIO_CAP)
    objective = torch.where(adv < 0, torch.maximum(objective, adv * RATIO_CAP), objective)
    directional_clip_mask = ((adv > 0) & (ratio > high)) | ((adv < 0) & (ratio < low))
    any_clip_mask = directional_clip_mask | dual_clip_mask
    return -objective, {
        "ratio": ratio.detach(),
        "low": low.detach(),
        "high": high.detach(),
        "directional_clip_mask": directional_clip_mask.detach(),
        "dual_clip_mask": dual_clip_mask.detach(),
        "any_clip_mask": any_clip_mask.detach(),
    }


def set_train_mode_without_dropout(model: Any) -> None:
    """Enable checkpointed training while keeping rollout/update probabilities aligned."""
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()


def run_update_epochs(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    responses: list[dict[str, Any]],
    prompt_ids: list[int],
    *,
    update_epochs: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[list[dict[str, Any]], int]:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    epoch_metrics: list[dict[str, Any]] = []
    optimizer_steps = 0
    for epoch in range(update_epochs):
        set_train_mode_without_dropout(model)
        model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        token_count = 0
        clipped_count = 0
        directional_count = 0
        dual_count = 0
        ratio_sum = 0.0
        ratio_min = float("inf")
        ratio_max = 0.0
        has_gradient_signal = False

        for response in responses:
            completion = torch.tensor(
                response["completion_ids"], dtype=torch.long, device=device
            )
            old_log_probs = torch.tensor(
                response["old_log_probs"], dtype=torch.float32, device=device
            )
            advantage = float(response["advantage"])
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                new_log_probs = token_log_probabilities(
                    model,
                    torch.tensor(prompt_ids, dtype=torch.long, device=device),
                    completion,
                    dtype=dtype,
                    with_grad=advantage != 0.0,
                )
                token_losses, diagnostics = dcpo_surrogate_loss(
                    new_log_probs, old_log_probs, advantage
                )
                response_loss = token_losses.mean()
            if advantage != 0.0:
                scaler.scale(response_loss).backward()
                has_gradient_signal = True

            count = int(completion.numel())
            token_count += count
            loss_sum += float(response_loss.detach().cpu())
            ratios = diagnostics["ratio"]
            ratio_sum += float(ratios.sum().cpu())
            ratio_min = min(ratio_min, float(ratios.min().cpu()))
            ratio_max = max(ratio_max, float(ratios.max().cpu()))
            clipped_count += int(diagnostics["any_clip_mask"].sum().cpu())
            directional_count += int(diagnostics["directional_clip_mask"].sum().cpu())
            dual_count += int(diagnostics["dual_clip_mask"].sum().cpu())

        grad_norm: float | None = None
        if has_gradient_signal:
            scaler.unscale_(optimizer)
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            grad_norm = float(grad_norm_tensor.detach().cpu())
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer_steps += 1
        else:
            optimizer.zero_grad(set_to_none=True)

        epoch_metrics.append(
            {
                "update_epoch": epoch + 1,
                "otm_loss_sum_over_responses": loss_sum,
                "responses": len(responses),
                "valid_completion_tokens": token_count,
                "mean_token_ratio": ratio_sum / token_count if token_count else None,
                "min_token_ratio": ratio_min if token_count else None,
                "max_token_ratio": ratio_max if token_count else None,
                "tcr_any_clipping": clipped_count / token_count if token_count else None,
                "directional_clip_fraction": directional_count / token_count if token_count else None,
                "dual_clip_fraction": dual_count / token_count if token_count else None,
                "gradient_norm_before_clip": grad_norm,
                "optimizer_step_applied": has_gradient_signal,
            }
        )
    return epoch_metrics, optimizer_steps


def save_checkpoint(
    checkpoint_root: Path,
    step: int,
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    state: dict[str, Any],
) -> Path:
    checkpoint_dir = checkpoint_root / f"step-{step:06d}"
    temp_dir = checkpoint_root / f".step-{step:06d}.tmp"
    if checkpoint_dir.exists() or temp_dir.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint_dir}")
    temp_dir.mkdir(parents=True)
    model.save_pretrained(temp_dir / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(temp_dir / "adapter")
    payload = {
        **state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
    }
    torch.save(payload, temp_dir / "training-state.pt")
    os.replace(temp_dir, checkpoint_dir)
    return checkpoint_dir


def main() -> int:
    args = parse_args()
    if args.max_steps <= 0 or args.save_steps <= 0 or args.num_generations < 2:
        raise ValueError("max-steps/save-steps must be positive and num-generations at least two")
    if args.update_epochs <= 0 or args.max_train_samples < 2 or args.eval_samples <= 0:
        raise ValueError("update-epochs must be positive; train samples >=2 and eval samples >0")
    if args.max_prompt_tokens <= 0 or args.max_completion_length <= 0 or args.max_new_tokens <= 0:
        raise ValueError("Prompt and completion token budgets must be positive")
    if args.max_new_tokens > args.max_completion_length:
        raise ValueError("max-new-tokens cannot exceed max-completion-length")
    scheduler_steps = args.max_steps * args.update_epochs
    if args.warmup_steps < 0 or args.warmup_steps >= scheduler_steps:
        raise ValueError("warmup-steps must be non-negative and smaller than max-steps * update-epochs")

    dataset_dir = outside_repository(args.dataset_dir, "Dialogue-bearing DCPO dataset")
    ontology_path = outside_repository(args.ontology, "Pinned ontology")
    model_dir = outside_repository(args.sft_checkpoint, "SFT checkpoint")
    report_path = outside_repository(args.sft_run_report, "SFT run report")
    run_dir = outside_repository(args.run_dir, "DCPO run output")
    if not model_dir.is_dir() or not report_path.is_file():
        raise FileNotFoundError("The raw-action SFT checkpoint and its run report are required")

    resume_path = None
    if args.resume_from_checkpoint is not None:
        resume_path = outside_repository(args.resume_from_checkpoint, "Resume checkpoint")
        checkpoint_root = run_dir / "checkpoints"
        if not resume_path.is_dir() or not resume_path.is_relative_to(checkpoint_root):
            raise ValueError("Resume checkpoint must be inside this run's checkpoints directory")
        if (run_dir / "final_model").exists():
            raise FileExistsError("A completed final_model already exists; refusing to resume over it")
    allowed_existing = {"preflight-report.json"}
    if resume_path is not None:
        allowed_existing.update(
            {"checkpoints", "failure-report.json", "rollout-events.jsonl"}
        )
    if run_dir.exists() and any(path.name not in allowed_existing for path in run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty DCPO run directory: {run_dir}")
    if resume_path is not None and not (run_dir / "preflight-report.json").is_file():
        raise FileNotFoundError("Resume requires the original preflight report")
    run_dir.mkdir(parents=True, exist_ok=True)

    package_versions = expected_package_versions()
    torch_version = Version(torch.__version__.split("+", maxsplit=1)[0])
    if torch_version < MIN_TORCH_VERSION:
        raise RuntimeError(f"This runner requires torch >= {MIN_TORCH_VERSION}; found {torch.__version__}")
    if sha256_file(ontology_path) != ONTOLOGY_SHA256:
        raise ValueError("Ontology hash does not match the pinned ABCD revision")
    dataset_manifest, data_splits, allowed_actions = read_dataset(
        dataset_dir,
        ontology_path,
        {"train": args.max_train_samples, "dev": args.eval_samples},
    )
    model_identity, model_lineage = validate_start_checkpoint(
        model_dir, report_path, dataset_manifest
    )
    train_rows = data_splits["train"]
    eval_rows = data_splits["dev"]
    if not train_rows or not eval_rows:
        raise ValueError("Selected train/dev subset is empty")

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a padding token nor EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_config = AutoConfig.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    context_limit = getattr(model_config, "max_position_embeddings", None)
    if not isinstance(context_limit, int) or context_limit <= 0:
        context_limit = getattr(tokenizer, "model_max_length", None)
    prompt_budget = args.max_prompt_tokens
    if isinstance(context_limit, int) and context_limit < 100_000_000:
        prompt_budget = min(prompt_budget, context_limit - args.max_completion_length)
    if prompt_budget <= 0:
        raise ValueError("Completion budget leaves no room for prompt tokens")
    train_model_rows, train_token_report = prepare_model_rows(
        train_rows, tokenizer, prompt_budget, args.max_completion_length
    )
    eval_model_rows, eval_token_report = prepare_model_rows(
        eval_rows, tokenizer, prompt_budget, args.max_completion_length
    )

    script_path = Path(__file__).resolve()
    requirements_path = script_path.parents[1] / "requirements-dcpo.txt"
    if not requirements_path.is_file():
        raise FileNotFoundError(f"Missing DCPO requirements lock: {requirements_path}")
    base_dropout_overrides = {
        name: value
        for name, value in vars(model_config).items()
        if "dropout" in name.lower()
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value != 0
    }
    for name in base_dropout_overrides:
        setattr(model_config, name, 0.0)
    config = {
        "method": "DCPO-LoRA project adaptation",
        "epsilon_low": EPSILON_LOW,
        "epsilon_high": EPSILON_HIGH,
        "ratio_cap": RATIO_CAP,
        "ratio_log_diff_limit": RATIO_LOG_DIFF_LIMIT,
        "loss_aggregation": "only-token-mean: sum each response's valid-token mean; no response/batch mean",
        "kl_penalty": "disabled",
        "num_generations": args.num_generations,
        "update_epochs": args.update_epochs,
        "sas_standard_deviation": args.sas_standard_deviation,
        "max_steps": args.max_steps,
        "max_optimizer_steps": scheduler_steps,
        "save_steps": min(args.save_steps, args.max_steps),
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "typical_p": 1.0,
        "repetition_penalty": 1.0,
        "max_prompt_tokens": prompt_budget,
        "max_completion_length": args.max_completion_length,
        "max_new_tokens": args.max_new_tokens,
        "LoRA": {"r": 16, "alpha": 32, "dropout": 0.0},
        "base_dropout_overrides_to_match_eval_rollout": base_dropout_overrides,
        "gradient_checkpointing": True,
        "seed": args.seed,
        "one_prompt_group_per_rollout_step": True,
        "cumulative_reward_state": "per sample_id; updated once per rollout group and checkpointed",
    }
    preflight = {
        "status": "preflight_only" if args.preflight_only else "preflight_passed",
        "script_version": SCRIPT_VERSION,
        "script_sha256": sha256_file(script_path),
        "requirements_sha256": sha256_file(requirements_path),
        "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
        "sft_run_report_sha256": model_identity["report_sha256"],
        "sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
        "source_sft_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
        "ontology_sha256": ONTOLOGY_SHA256,
        "completion_contract_version": COMPLETION_CONTRACT_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "package_versions": package_versions,
        "torch_version": torch.__version__,
        "train": {
            **train_token_report,
            "sample_id_subset_sha256": selected_id_hash(train_model_rows),
        },
        "dev": {
            **eval_token_report,
            "sample_id_subset_sha256": selected_id_hash(eval_model_rows),
        },
        "model_context_limit": context_limit,
        "training_configuration": config,
        "interpretation_limit": (
            "Exact reproduction of pinned ABCD source-event labels only; this is not a measure "
            "of business-policy correctness, customer outcomes, or the paper's math benchmarks."
        ),
    }
    identity = {
        key: preflight[key]
        for key in (
            "script_version",
            "script_sha256",
            "requirements_sha256",
            "dataset_manifest_sha256",
            "sft_run_report_sha256",
            "sft_checkpoint_sha256",
            "ontology_sha256",
            "train",
            "training_configuration",
        )
    }
    write_json(run_dir / "preflight-report.json", preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("DCPO project runner requires exactly one visible CUDA GPU")
    dtype, bf16, fp16 = choose_precision(args.precision)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    if resume_path is not None:
        resume_state_path = resume_path / "training-state.pt"
        if not resume_state_path.is_file() or not (resume_path / "adapter").is_dir():
            raise FileNotFoundError("Resume checkpoint is missing training-state.pt or adapter/")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        config=model_config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    if resume_path is None:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(base_model, lora_config)
    else:
        model = PeftModel.from_pretrained(
            base_model, resume_path / "adapter", is_trainable=True
        )
    model.to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("No trainable LoRA parameters were found")
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=scheduler_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=fp16)
    if resume_path is not None:
        saved = torch.load(
            resume_path / "training-state.pt", map_location="cpu", weights_only=False
        )
        if saved.get("state_version") != SAS_STATE_VERSION:
            raise ValueError("Resume checkpoint has an unsupported cumulative-reward state version")
        if saved.get("identity") != identity:
            raise ValueError("Resume checkpoint identity differs from this preflight")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state_all(saved["cuda_rng_state_all"])
        start_step = int(saved["rollout_step"])
        optimizer_steps = int(saved["optimizer_steps"])
        prompt_history = saved["prompt_history"]
        prompt_order = saved["prompt_order"]
        prompt_cursor = int(saved["prompt_cursor"])
        sampler_rng = random.Random()
        sampler_rng.setstate(saved["sampler_rng_state"])
        log_history = saved["log_history"]
    else:
        start_step = 0
        optimizer_steps = 0
        prompt_history: dict[str, dict[str, float | int]] = {}
        prompt_order = list(range(len(train_model_rows)))
        sampler_rng = random.Random(args.seed + 1)
        sampler_rng.shuffle(prompt_order)
        prompt_cursor = 0
        log_history: list[dict[str, Any]] = []

    checkpoint_root = run_dir / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    training_started = time.perf_counter()
    last_checkpoint: str | None = str(resume_path) if resume_path is not None else None
    try:
        for rollout_step in range(start_step, args.max_steps):
            if prompt_cursor >= len(prompt_order):
                prompt_order = list(range(len(train_model_rows)))
                sampler_rng.shuffle(prompt_order)
                prompt_cursor = 0
            row = train_model_rows[prompt_order[prompt_cursor]]
            prompt_cursor += 1
            prompt_ids = encode_prompt(tokenizer, row["prompt"])
            if len(prompt_ids) > prompt_budget:
                raise ValueError(f"{row['sample_id']}: prepared prompt exceeds the preflight budget")
            responses, rewards = generate_group(
                model,
                tokenizer,
                prompt_ids,
                row,
                allowed_actions,
                num_generations=args.num_generations,
                max_new_tokens=args.max_new_tokens,
                dtype=dtype,
                device=device,
            )
            advantages, updated_history, sas_metrics = dcpo_sas_advantages(
                rewards,
                prompt_history.get(row["sample_id"]),
                args.sas_standard_deviation,
            )
            prompt_history[row["sample_id"]] = updated_history
            for response, advantage in zip(responses, advantages, strict=True):
                response["advantage"] = advantage
            attempt_id = f"{rollout_step + 1}-{time.time_ns()}"
            append_jsonl(
                run_dir / "rollout-events.jsonl",
                [
                    {
                        "attempt_id": attempt_id,
                        "rollout_step": rollout_step + 1,
                        "sample_id": row["sample_id"],
                        "response_index": response_index,
                        "completion": response["text"],
                        "completion_tokens": len(response["completion_ids"]),
                        "reward": response["reward"],
                        "advantage": response["advantage"],
                        "verifier_status": response["verification"]["outcome_status"],
                        "output_contract_valid": response["verification"]["output_contract_valid"],
                        "reason_codes": response["verification"]["reason_codes"],
                        "predicted_action_name": response["verification"]["predicted_action_name"],
                    }
                    for response_index, response in enumerate(responses)
                ],
            )
            nonzero = sum(value != 0.0 for value in advantages)
            epoch_metrics, applied_steps = run_update_epochs(
                model,
                optimizer,
                scheduler,
                scaler,
                responses,
                prompt_ids,
                update_epochs=args.update_epochs,
                dtype=dtype,
                device=device,
            )
            optimizer_steps += applied_steps
            step_record = {
                "rollout_step": rollout_step + 1,
                "sample_id": row["sample_id"],
                "attempt_id": attempt_id,
                "rewards": rewards,
                "advantages": advantages,
                "rur_nonzero_advantage": nonzero / len(responses),
                "flat_reward_group": len(set(rewards)) == 1,
                "sas": sas_metrics,
                "update_epochs": epoch_metrics,
                "optimizer_steps_applied": applied_steps,
                "prompt_history_entries": len(prompt_history),
                "learning_rate": scheduler.get_last_lr()[0],
            }
            log_history.append(step_record)
            print(json.dumps(step_record, ensure_ascii=False, default=str))

            completed_steps = rollout_step + 1
            if completed_steps % args.save_steps == 0 or completed_steps == args.max_steps:
                state = {
                    "identity": identity,
                    "rollout_step": completed_steps,
                    "optimizer_steps": optimizer_steps,
                    "prompt_history": prompt_history,
                    "prompt_order": prompt_order,
                    "prompt_cursor": prompt_cursor,
                    "sampler_rng_state": sampler_rng.getstate(),
                    "log_history": log_history,
                    "state_version": SAS_STATE_VERSION,
                }
                saved_path = save_checkpoint(
                    checkpoint_root,
                    completed_steps,
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    scaler,
                    state,
                )
                last_checkpoint = str(saved_path)

        elapsed = time.perf_counter() - training_started
        model.config.use_cache = True
        final_model_dir = run_dir / "final_model"
        if final_model_dir.exists():
            raise FileExistsError(f"Final adapter output already exists: {final_model_dir}")
        model.save_pretrained(final_model_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_model_dir)
        lineage = {
            "method": "DCPO-LoRA project adaptation",
            "script_version": SCRIPT_VERSION,
            "target_mode": "raw_action_event",
            "base_model_name_or_path": model_lineage.get("base_model_name_or_path"),
            "base_revision": model_lineage.get("base_revision"),
            "source_sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
            "source_sft_run_report_sha256": model_identity["report_sha256"],
            "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
            "ontology_sha256": ONTOLOGY_SHA256,
            "epsilon_low": EPSILON_LOW,
            "epsilon_high": EPSILON_HIGH,
            "ratio_cap": RATIO_CAP,
            "loss_aggregation": config["loss_aggregation"],
            "cumulative_reward_state_version": SAS_STATE_VERSION,
            "completion_contract_version": COMPLETION_CONTRACT_VERSION,
            "verifier_version": VERIFIER_VERSION,
        }
        write_json(final_model_dir / "model_lineage.json", lineage)
        predictions_path = run_dir / "dev-dcpo-verifier-predictions.jsonl"
        greedy_report = render_predictions(
            model,
            tokenizer,
            eval_model_rows,
            predictions_path,
            allowed_actions,
            args.eval_batch_size,
            args.max_new_tokens,
        )
        report = {
            "status": "trained_and_scored",
            "script_version": SCRIPT_VERSION,
            "script_sha256": preflight["script_sha256"],
            "requirements_sha256": preflight["requirements_sha256"],
            "method": "DCPO-LoRA project adaptation",
            "target_mode": "raw_action_event",
            "reference_basis_type": "source_event_observation",
            "promotion_eligible": False,
            "data": {
                "input_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
                "dataset_manifest_sha256": dataset_manifest["_manifest_sha256"],
                "source_sft_manifest_sha256": dataset_manifest["source_sft_manifest_sha256"],
                "train_selected_rows": len(train_model_rows),
                "dev_selected_rows": len(eval_model_rows),
                "train_sample_id_subset_sha256": selected_id_hash(train_model_rows),
                "dev_sample_id_subset_sha256": selected_id_hash(eval_model_rows),
                "test_used": False,
                "train_history_turns_removed": train_token_report["history_turns_removed"],
                "dev_history_turns_removed": eval_token_report["history_turns_removed"],
                "dev_final_turn_contents_trimmed": eval_token_report["final_turn_contents_trimmed"],
            },
            "model": {
                "start_checkpoint_dir": str(model_dir),
                "start_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "final_adapter_dir": str(final_model_dir),
                "final_adapter_sha256": tree_sha256(final_model_dir),
                "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
                "last_checkpoint": last_checkpoint,
                "rollout_events_path": str(run_dir / "rollout-events.jsonl"),
            },
            "training": {
                **config,
                "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
                "rollout_steps": len(log_history),
                "optimizer_steps": optimizer_steps,
                "log_history": log_history,
                "elapsed_seconds": round(elapsed, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
                "package_versions": package_versions,
            },
            "greedy_dev_verifier": greedy_report,
            "artifacts": {"checkpoint_dir": str(final_model_dir)},
            "interpretation_limit": (
                "This result measures exact reproduction of pinned ABCD source-event labels only. "
                "The runner is a small single-GPU LoRA adaptation of the DCPO equations, not the "
                "authors' distributed Verl code or their math benchmark experiment. It does not "
                "measure whether an action is safe, approved, appropriate, or helpful to a customer."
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
                "method": "DCPO-LoRA project adaptation",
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
