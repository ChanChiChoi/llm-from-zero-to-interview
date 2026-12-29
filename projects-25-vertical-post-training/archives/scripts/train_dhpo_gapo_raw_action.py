#!/usr/bin/env python3
"""Run RLVR policy-optimization variants on prompt-only ABCD events.

This is a single-visible-GPU PyTorch adaptation of published objectives. It is
not the authors' distributed implementation or a reproduction of their
benchmarks. The binary reward only measures reproduction of the pinned ABCD
source-event action label.
"""

from __future__ import annotations

import argparse
import hashlib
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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

import train_dcpo_raw_action as rl_common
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


SCRIPT_VERSION = "raw-action-event-policy-variants-pytorch-v0.3"
MIN_TORCH_VERSION = Version("2.6.0")
TOKEN_CLIP_LOW = 0.20
TOKEN_CLIP_HIGH = 0.28
DHPO_SEQUENCE_CLIP_LOW = 0.20
DHPO_SEQUENCE_CLIP_HIGH = 0.28
GSPO_SEQUENCE_CLIP_LOW = 0.003
GSPO_SEQUENCE_CLIP_HIGH = 0.005
LOG_RATIO_LIMIT = 20.0
SEQUENCE_LOG_RATIO_MAX = 10.0
DCPO_CLIP_LOW = 0.20
DCPO_CLIP_HIGH = 0.20
GRPO_TOKEN_CLIP_LOW = 0.20
GRPO_TOKEN_CLIP_HIGH = 0.20
STATE_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gspo_fixed", "gapo", "dhpo_avg", "dhpo_entropy", "distribution_dcpo", "grpo_token", "gapo_robust"), required=True)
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
    parser.add_argument("--max-steps", type=int, default=100, help="prompt rollout groups")
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dcpo-entropy-threshold", type=float, default=0.5)
    parser.add_argument("--dcpo-temperature-low", type=float, default=0.8)
    parser.add_argument("--dcpo-temperature-high", type=float, default=1.2)
    parser.add_argument("--dcpo-alpha-scale", type=float, default=0.1)
    parser.add_argument("--gapo-robust-tau", type=float, default=0.5)
    parser.add_argument("--reward-noise-rate", type=float, default=0.0,
                        help="synthetic train-only binary-reward flip rate for grpo_token/gapo_robust")
    return parser.parse_args()


def group_advantages(rewards: list[float], *, standardize: bool) -> list[float]:
    values = np.asarray(rewards, dtype=np.float64)
    mean = float(values.mean())
    centered = values - mean
    if not standardize:
        return [float(value) for value in centered]
    scale = float(values.std(ddof=1)) if values.size > 1 else 0.0
    if scale == 0.0:
        return [0.0] * len(rewards)
    return [float(value / scale) for value in centered]


def gapo_robust_group_advantages(
    rewards: list[float], *, tau: float
) -> tuple[list[float], dict[str, float | int]]:
    """Use the median of a shortest covering reward interval as adaptive Q.

    The sample-divisor denominator follows the authors' public median-div code;
    it is intentionally explicit because the paper's displayed equation uses G.
    """
    values = np.asarray(rewards, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Robust GAPO requires at least two scalar rewards per prompt")
    if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("Robust GAPO requires finite rewards in [0, 1]")
    if not 0.0 < tau <= 1.0:
        raise ValueError("gapo-robust-tau must be in (0, 1]")

    ordered = np.sort(values)
    group_size = int(values.size)
    interval_count = min(group_size, max(1, int(math.ceil(group_size * tau))))
    interval_widths = ordered[interval_count - 1 :] - ordered[: group_size - interval_count + 1]
    interval_start = int(np.argmin(interval_widths))
    interval = ordered[interval_start : interval_start + interval_count]
    adaptive_q = float(np.median(interval))
    centered = values - adaptive_q
    denominator = float(np.sqrt(np.square(centered).sum() / (group_size - 1)))
    if denominator <= np.finfo(np.float64).eps:
        advantages = [0.0] * group_size
    else:
        advantages = [float(value / denominator) for value in centered]
    return advantages, {
        "adaptive_q": adaptive_q,
        "interval_low": float(interval[0]),
        "interval_high": float(interval[-1]),
        "interval_width": float(interval[-1] - interval[0]),
        "interval_count": interval_count,
        "denominator_sample_rms": denominator,
    }


def apply_synthetic_binary_reward_noise(
    rewards: list[float],
    *,
    rate: float,
    seed: int,
    sample_id: str,
    rollout_step: int,
) -> tuple[list[float], list[bool]]:
    """Deterministically flip only training-time binary verifier rewards."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("reward-noise-rate must be in [0, 1]")
    noisy: list[float] = []
    flipped: list[bool] = []
    threshold = int(rate * (1 << 64))
    for response_index, reward in enumerate(rewards):
        if reward not in {0.0, 1.0}:
            raise ValueError("Synthetic reward corruption is defined only for binary rewards")
        payload = f"{seed}\0{sample_id}\0{rollout_step}\0{response_index}".encode("utf-8")
        draw = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        flip = draw < threshold
        noisy.append(1.0 - reward if flip else reward)
        flipped.append(flip)
    return noisy, flipped


def sequence_ratio(log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
    """GSPO length-normalized ratio with the token-wise straight-through path."""
    delta = log_prob.float() - old_log_prob.float()
    sequence_delta = delta.detach().mean()
    sequence_log_ratio = (log_prob.float() - log_prob.float().detach()) + sequence_delta
    return sequence_log_ratio.clamp(max=SEQUENCE_LOG_RATIO_MAX).exp()


def token_entropy_detached(logits: torch.Tensor, *, chunk_rows: int = 8) -> torch.Tensor:
    """Exact next-token entropy in small row chunks, without retaining its graph."""
    entropies: list[torch.Tensor] = []
    with torch.no_grad():
        detached = logits.detach()
        for start in range(0, detached.shape[0], chunk_rows):
            block = detached[start : start + chunk_rows].float()
            maximum = block.max(dim=-1, keepdim=True).values
            exp_shifted = torch.exp(block - maximum)
            partition = exp_shifted.sum(dim=-1)
            expected_shifted_logit = (exp_shifted * (block - maximum)).sum(dim=-1) / partition
            entropies.append(torch.log(partition) - expected_shifted_logit)
    return torch.cat(entropies, dim=0)


def current_log_probs_and_entropy(
    model: Any,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    *,
    dtype: torch.dtype,
    with_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    full_ids = torch.cat((prompt_ids, completion_ids), dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(full_ids)
    grad_context = torch.enable_grad() if with_grad else torch.no_grad()
    with grad_context, torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        outputs = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
        prompt_length = prompt_ids.numel()
        response_length = completion_ids.numel()
        response_logits = outputs.logits[
            0, prompt_length - 1 : prompt_length + response_length - 1, :
        ]
        logits_fp32 = response_logits.float()
        targets = completion_ids.unsqueeze(-1)
        selected = logits_fp32.gather(dim=-1, index=targets).squeeze(-1)
        log_probs = selected - torch.logsumexp(logits_fp32, dim=-1)
    entropy = token_entropy_detached(response_logits)
    return log_probs, entropy


def entropy_mixing_weight(entropy: torch.Tensor) -> torch.Tensor:
    low = entropy.amin()
    high = entropy.amax()
    normalized = (entropy - low) / (high - low).clamp_min(torch.finfo(entropy.dtype).eps)
    return torch.sigmoid(normalized - 0.5).detach()


def adaptive_upper_clip(
    rewards: list[float],
    *,
    eps_low: float,
    eps_high_max: float,
) -> tuple[list[float], int]:
    """Paper Eq. 11 linear clip schedule for binary verifier rewards."""
    if eps_high_max < eps_low:
        raise ValueError("GAPO upper clip maximum must be >= lower clip width")
    correct_count = sum(reward == 1.0 for reward in rewards)
    group_size = len(rewards)
    widths: list[float] = []
    for reward in rewards:
        if reward != 1.0 or correct_count == 0:
            widths.append(eps_low)
        elif group_size == 1:
            widths.append(eps_high_max)
        else:
            scarcity = (group_size - correct_count) / (group_size - 1)
            widths.append(eps_low + (eps_high_max - eps_low) * scarcity)
    return widths, correct_count


@torch.inference_mode()
def generate_distribution_dcpo_group(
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
    entropy_threshold: float,
    temperature_low: float,
    temperature_high: float,
) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Sample on-policy at T=1, then estimate the virtual target-distribution ratio."""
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
        return_dict_in_generate=True,
        output_scores=True,
    )
    if not generated.scores:
        raise ValueError("DCPO generation did not return per-token policy scores")

    response_ids = [
        rl_common.completion_token_ids(
            sequence[model_input.shape[1] :],
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        for sequence in generated.sequences
    ]
    old_log_probs: list[list[float]] = [[] for _ in response_ids]
    token_entropies: list[list[float]] = [[] for _ in response_ids]

    for step, step_scores in enumerate(generated.scores):
        active = [index for index, ids in enumerate(response_ids) if step < len(ids)]
        if not active:
            break
        logits = step_scores.float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probabilities = log_probs.exp()
        finite_log_probs = torch.where(
            torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs)
        )
        entropies = -(probabilities * finite_log_probs).sum(dim=-1)
        step_token_ids = torch.tensor(
            [response_ids[index][step] for index in active],
            dtype=torch.long,
            device=device,
        )
        active_tensor = torch.tensor(active, dtype=torch.long, device=device)
        selected = log_probs.index_select(0, active_tensor).gather(
            dim=-1, index=step_token_ids.unsqueeze(-1)
        ).squeeze(-1)
        active_entropy = entropies.index_select(0, active_tensor)
        for offset, index in enumerate(active):
            old_log_probs[index].append(float(selected[offset].cpu()))
            token_entropies[index].append(float(active_entropy[offset].cpu()))

    if any(not entropies for entropies in token_entropies):
        raise ValueError("DCPO generation returned a completion without token entropy")
    completion_entropy_estimates = [
        sum(entropies) / len(entropies) for entropies in token_entropies
    ]
    policy_entropy = float(np.mean(completion_entropy_estimates))
    entropy_count = sum(len(entropies) for entropies in token_entropies)
    target_temperature = (
        temperature_high if policy_entropy < entropy_threshold else temperature_low
    )
    rho_by_response: list[list[float]] = [[] for _ in response_ids]
    for step, step_scores in enumerate(generated.scores):
        active = [index for index, ids in enumerate(response_ids) if step < len(ids)]
        if not active:
            break
        active_tensor = torch.tensor(active, dtype=torch.long, device=device)
        step_token_ids = torch.tensor(
            [response_ids[index][step] for index in active],
            dtype=torch.long,
            device=device,
        )
        target_log_probs = torch.log_softmax(
            step_scores.index_select(0, active_tensor).float() / target_temperature,
            dim=-1,
        ).gather(dim=-1, index=step_token_ids.unsqueeze(-1)).squeeze(-1)
        old_selected = torch.tensor(
            [old_log_probs[index][step] for index in active],
            dtype=torch.float32,
            device=device,
        )
        log_rho = target_log_probs - old_selected
        rho = torch.exp(log_rho)
        if not torch.isfinite(rho).all():
            raise FloatingPointError("DCPO target-distribution importance ratio is non-finite")
        for offset, index in enumerate(active):
            rho_by_response[index].append(float(rho[offset].cpu()))

    responses: list[dict[str, Any]] = []
    rewards: list[float] = []
    for index, ids in enumerate(response_ids):
        text = tokenizer.decode(ids, skip_special_tokens=True)
        verification = verify_completion(text, row["gold_action_name"], allowed_actions)
        if verification["outcome_status"] == "unknown":
            raise ValueError(f"Verifier returned unknown for {row['sample_id']}")
        reward = float(verification["reward"])
        rewards.append(reward)
        responses.append({
            "completion_ids": ids,
            "old_log_probs": old_log_probs[index],
            "policy_entropies": token_entropies[index],
            "policy_entropy_estimate": completion_entropy_estimates[index],
            "target_importance_ratios": rho_by_response[index],
            "text": text,
            "reward": reward,
            "verification": verification,
        })
    model.config.use_cache = False
    return responses, rewards, {
        "policy_entropy_estimate": policy_entropy,
        "target_temperature": target_temperature,
        "temperature_high_activated": policy_entropy < entropy_threshold,
        "sampled_temperature": 1.0,
        "entropy_tokens": entropy_count,
        "entropy_completions": len(response_ids),
    }


def objective_loss(
    method: str,
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantage: float,
    *,
    gapo_eps_high: float | None = None,
    entropy: torch.Tensor | None = None,
    effective_advantages: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute one response's mean-token clipped surrogate loss."""
    delta = (new_log_prob.float() - old_log_prob.float()).clamp(
        min=-LOG_RATIO_LIMIT, max=LOG_RATIO_LIMIT
    )
    token_ratio = delta.exp()
    seq_ratio = sequence_ratio(new_log_prob, old_log_prob)

    if method == "dhpo_avg":
        token_clip = token_ratio.clamp(1.0 - TOKEN_CLIP_LOW, 1.0 + TOKEN_CLIP_HIGH)
        seq_clip = seq_ratio.clamp(
            1.0 - DHPO_SEQUENCE_CLIP_LOW,
            1.0 + DHPO_SEQUENCE_CLIP_HIGH,
        )
        weight = torch.full_like(token_ratio, 0.5)
    elif method == "dhpo_entropy":
        token_clip = token_ratio.clamp(1.0 - TOKEN_CLIP_LOW, 1.0 + TOKEN_CLIP_HIGH)
        seq_clip = seq_ratio.clamp(
            1.0 - DHPO_SEQUENCE_CLIP_LOW,
            1.0 + DHPO_SEQUENCE_CLIP_HIGH,
        )
        if entropy is None or entropy.shape != token_ratio.shape:
            raise ValueError("DHPO entropy mode requires one entropy value per response token")
        weight = entropy_mixing_weight(entropy)
    else:
        weight = None

    if method == "distribution_dcpo":
        if effective_advantages is None or effective_advantages.shape != token_ratio.shape:
            raise ValueError("Distribution-Centric DCPO requires one effective advantage per token")
        clipped_ratio = token_ratio.clamp(
            1.0 - DCPO_CLIP_LOW, 1.0 + DCPO_CLIP_HIGH
        )
        raw_objective = token_ratio * effective_advantages
        clipped_objective = clipped_ratio * effective_advantages
        token_loss = -torch.minimum(raw_objective, clipped_objective)
    elif method in {"grpo_token", "gapo_robust"}:
        token_clip = token_ratio.clamp(
            1.0 - GRPO_TOKEN_CLIP_LOW,
            1.0 + GRPO_TOKEN_CLIP_HIGH,
        )
        raw_objective = token_ratio * float(advantage)
        clipped_objective = token_clip * float(advantage)
        token_loss = -torch.minimum(raw_objective, clipped_objective)
    elif method in {"dhpo_avg", "dhpo_entropy"}:
        mixed_ratio = weight * token_ratio + (1.0 - weight) * seq_ratio
        clipped_ratio = weight * token_clip + (1.0 - weight) * seq_clip
        raw_objective = mixed_ratio * float(advantage)
        clipped_objective = clipped_ratio * float(advantage)
        token_loss = -torch.minimum(raw_objective, clipped_objective)
    elif method in {"gspo_fixed", "gapo"}:
        # GAPO and its fixed-GSPO control share sequence IS, no-std centered
        # binary reward advantages, and the same lower clip.
        upper = 1.0 + (
            gapo_eps_high if method == "gapo" else GSPO_SEQUENCE_CLIP_HIGH
        )
        clipped_seq_ratio = seq_ratio.clamp(
            min=1.0 - GSPO_SEQUENCE_CLIP_LOW,
            max=upper,
        )
        raw_objective = seq_ratio * float(advantage)
        clipped_objective = clipped_seq_ratio * float(advantage)
        token_loss = -torch.minimum(raw_objective, clipped_objective)
    else:
        raise ValueError(f"Unsupported policy objective method: {method}")

    active_clip = clipped_objective < raw_objective
    if method == "distribution_dcpo":
        token_outside_clip = token_ratio != clipped_ratio
        sequence_outside_clip = torch.zeros_like(token_ratio, dtype=torch.bool)
    elif method in {"grpo_token", "gapo_robust"}:
        token_outside_clip = token_ratio != token_clip
        sequence_outside_clip = torch.zeros_like(token_ratio, dtype=torch.bool)
    elif method in {"dhpo_avg", "dhpo_entropy"}:
        token_outside_clip = token_ratio != token_clip
        sequence_outside_clip = seq_ratio != seq_clip
    else:
        token_outside_clip = torch.zeros_like(seq_ratio, dtype=torch.bool)
        sequence_outside_clip = seq_ratio != clipped_seq_ratio
    metrics = {
        "token_ratio_mean": token_ratio.detach().mean(),
        "sequence_ratio": seq_ratio.detach().mean(),
        "active_clip_fraction": active_clip.detach().float().mean(),
        "token_ratio_outside_clip_fraction": token_outside_clip.detach().float().mean(),
        "sequence_ratio_outside_clip_fraction": sequence_outside_clip.detach().float().mean(),
        "entropy_weight_mean": (
            weight.detach().mean()
            if weight is not None
            else torch.full((), float("nan"), device=token_ratio.device)
        ),
    }
    return token_loss, metrics


def run_group_updates(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    responses: list[dict[str, Any]],
    prompt_ids: list[int],
    *,
    method: str,
    update_epochs: int,
    dtype: torch.dtype,
    device: torch.device,
    gapo_eps_highs: list[float],
) -> tuple[list[dict[str, Any]], int]:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    epoch_logs: list[dict[str, Any]] = []
    steps_applied = 0
    prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    for epoch in range(update_epochs):
        rl_common.set_train_mode_without_dropout(model)
        model.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)
        group_loss = 0.0
        has_signal = False
        metric_sums = {
            "token_ratio_mean": 0.0,
            "sequence_ratio": 0.0,
            "active_clip_fraction": 0.0,
            "token_ratio_outside_clip_fraction": 0.0,
            "sequence_ratio_outside_clip_fraction": 0.0,
            "entropy_weight_mean": 0.0,
        }
        entropy_metric_count = 0
        for index, response in enumerate(responses):
            completion = torch.tensor(response["completion_ids"], dtype=torch.long, device=device)
            old = torch.tensor(response["old_log_probs"], dtype=torch.float32, device=device)
            advantage = float(response["advantage"])
            effective_advantages: torch.Tensor | None = None
            if method == "distribution_dcpo":
                effective_advantages = torch.tensor(
                    response["effective_advantages"], dtype=torch.float32, device=device
                )
                has_advantage = bool(torch.any(effective_advantages != 0.0).item())
                new = rl_common.token_log_probabilities(
                    model, prompt_tensor, completion, dtype=dtype, with_grad=has_advantage
                )
                entropy = None
            elif method == "dhpo_entropy":
                has_advantage = advantage != 0.0
                new, entropy = current_log_probs_and_entropy(
                    model,
                    prompt_tensor,
                    completion,
                    dtype=dtype,
                    with_grad=has_advantage,
                )
            else:
                has_advantage = advantage != 0.0
                new = rl_common.token_log_probabilities(
                    model, prompt_tensor, completion, dtype=dtype, with_grad=has_advantage
                )
                entropy = None
            per_token, metrics = objective_loss(
                method,
                new,
                old,
                advantage,
                gapo_eps_high=gapo_eps_highs[index],
                entropy=entropy,
                effective_advantages=effective_advantages,
            )
            response_loss = per_token.mean() / len(responses)
            if has_advantage:
                scaler.scale(response_loss).backward()
                has_signal = True
            group_loss += float(response_loss.detach().cpu())
            for key in metric_sums:
                value = metrics[key]
                if torch.isfinite(value):
                    metric_sums[key] += float(value.cpu())
                    if key == "entropy_weight_mean":
                        entropy_metric_count += 1

        grad_norm: float | None = None
        if has_signal:
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0).detach().cpu())
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            steps_applied += 1
        else:
            optimizer.zero_grad(set_to_none=True)

        denominator = len(responses)
        for key in metric_sums:
            if key == "entropy_weight_mean" and entropy_metric_count:
                metric_sums[key] /= entropy_metric_count
            else:
                metric_sums[key] /= denominator
        epoch_logs.append(
            {
                "update_epoch": epoch + 1,
                "loss_mean_over_responses": group_loss,
                "responses": len(responses),
                "optimizer_step_applied": has_signal,
                "gradient_norm_before_clip": grad_norm,
                **metric_sums,
            }
        )
    return epoch_logs, steps_applied


def main() -> int:
    args = parse_args()
    if args.max_steps <= 0 or args.save_steps <= 0 or args.num_generations < 2:
        raise ValueError("max-steps/save-steps must be positive and num-generations at least two")
    if args.update_epochs <= 0 or args.max_train_samples < 2 or args.eval_samples <= 0:
        raise ValueError("update-epochs must be positive; train samples >=2 and eval samples >0")
    if min(args.max_prompt_tokens, args.max_completion_length, args.max_new_tokens) <= 0:
        raise ValueError("Prompt and completion token budgets must be positive")
    if args.max_new_tokens > args.max_completion_length:
        raise ValueError("max-new-tokens cannot exceed max-completion-length")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps * args.update_epochs:
        raise ValueError("warmup-steps must be non-negative and smaller than the optimizer-step budget")
    if args.dcpo_entropy_threshold <= 0 or args.dcpo_temperature_low <= 0:
        raise ValueError("DCPO entropy threshold and temperatures must be positive")
    if args.dcpo_temperature_high < args.dcpo_temperature_low:
        raise ValueError("DCPO high temperature must be >= low temperature")
    if args.dcpo_alpha_scale < 0:
        raise ValueError("DCPO alpha scale must be non-negative")
    if not 0.0 < args.gapo_robust_tau <= 1.0:
        raise ValueError("gapo-robust-tau must be in (0, 1]")
    if not 0.0 <= args.reward_noise_rate <= 1.0:
        raise ValueError("reward-noise-rate must be in [0, 1]")
    synthetic_noise_methods = {"grpo_token", "gapo_robust"}
    if args.reward_noise_rate > 0.0 and args.method not in synthetic_noise_methods:
        raise ValueError("Synthetic reward noise is allowed only for grpo_token and gapo_robust")

    dataset_dir = outside_repository(args.dataset_dir, "Dialogue-bearing RLVR dataset")
    ontology_path = outside_repository(args.ontology, "Pinned ontology")
    model_dir = outside_repository(args.sft_checkpoint, "SFT checkpoint")
    report_path = outside_repository(args.sft_run_report, "SFT run report")
    run_dir = outside_repository(args.run_dir, "RLVR run output")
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
        allowed_existing.update({"checkpoints", "failure-report.json", "rollout-events.jsonl"})
    if run_dir.exists() and any(path.name not in allowed_existing for path in run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {run_dir}")
    if resume_path is not None and not (run_dir / "preflight-report.json").is_file():
        raise FileNotFoundError("Resume requires the original preflight report")
    run_dir.mkdir(parents=True, exist_ok=True)

    package_versions = expected_package_versions()
    torch_version = Version(torch.__version__.split("+", maxsplit=1)[0])
    if torch_version < MIN_TORCH_VERSION:
        raise RuntimeError(f"This runner requires torch >= {MIN_TORCH_VERSION}; found {torch.__version__}")
    if sha256_file(ontology_path) != ONTOLOGY_SHA256:
        raise ValueError("Ontology hash does not match the pinned ABCD revision")
    manifest, splits, allowed_actions = read_dataset(
        dataset_dir, ontology_path, {"train": args.max_train_samples, "dev": args.eval_samples}
    )
    model_identity, model_lineage = validate_start_checkpoint(model_dir, report_path, manifest)
    train_rows, dev_rows = splits["train"], splits["dev"]
    if not train_rows or not dev_rows:
        raise ValueError("Selected train/dev subset is empty")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a padding token nor EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_config = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    context_limit = getattr(model_config, "max_position_embeddings", None)
    if not isinstance(context_limit, int) or context_limit <= 0:
        context_limit = getattr(tokenizer, "model_max_length", None)
    prompt_budget = args.max_prompt_tokens
    if isinstance(context_limit, int) and context_limit < 100_000_000:
        prompt_budget = min(prompt_budget, context_limit - args.max_completion_length)
    if prompt_budget <= 0:
        raise ValueError("Completion budget leaves no room for prompt tokens")
    train_model_rows, train_tokens = prepare_model_rows(
        train_rows, tokenizer, prompt_budget, args.max_completion_length
    )
    dev_model_rows, dev_tokens = prepare_model_rows(
        dev_rows, tokenizer, prompt_budget, args.max_completion_length
    )

    requirements_path = Path(__file__).resolve().parents[1] / "requirements-dhpo-gapo.txt"
    if not requirements_path.is_file():
        raise FileNotFoundError(f"Missing dependency lock: {requirements_path}")
    base_dropout_overrides = {
        key: value for key, value in vars(model_config).items()
        if "dropout" in key.lower() and isinstance(value, (int, float))
        and not isinstance(value, bool) and value != 0
    }
    for key in base_dropout_overrides:
        setattr(model_config, key, 0.0)

    is_dhpo = args.method.startswith("dhpo")
    is_distribution_dcpo = args.method == "distribution_dcpo"
    is_token_grpo = args.method == "grpo_token"
    is_robust_gapo = args.method == "gapo_robust"
    uses_synthetic_noise = args.method in synthetic_noise_methods
    config = {
        "method": args.method,
        "implementation": "single-visible-GPU PyTorch + LoRA project adaptation",
        "advantage_rule": (
            "shortest covering reward interval median Q; sample RMS around Q with divisor G-1"
            if is_robust_gapo
            else "group mean/std (sample std)"
            if is_dhpo or is_distribution_dcpo or is_token_grpo
            else "binary reward minus group mean; no std normalization"
        ),
        "token_clip_low_high": [TOKEN_CLIP_LOW, TOKEN_CLIP_HIGH],
        "grpo_token_clip_low_high": (
            [GRPO_TOKEN_CLIP_LOW, GRPO_TOKEN_CLIP_HIGH]
            if is_token_grpo or is_robust_gapo else None
        ),
        "gapo_robust": ({
            "tau": args.gapo_robust_tau,
            "interval_size": "min(G, max(1, ceil(G * tau)))",
            "interval_selection": "shortest contiguous interval in sorted scalar rewards; first interval wins ties",
            "adaptive_baseline": "median of selected interval",
            "denominator": "sqrt(sum((reward - adaptive_Q)^2) / (G - 1))",
            "denominator_convention": "author public median-div code; paper displayed equation uses G",
            "zero_denominator": "all advantages set to zero",
        } if is_robust_gapo else None),
        "synthetic_reward_noise": ({
            "type": "binary verifier reward flips generated after clean verification",
            "rate": args.reward_noise_rate,
            "scope": "training rollout rewards only; source dataset is unchanged",
            "deterministic_key": "seed, sample_id, rollout_step, response_index via SHA-256",
            "clean_reward_retained": True,
            "dev_evaluation": "clean pinned verifier; no corruption",
        } if uses_synthetic_noise else None),
        "distribution_dcpo_clip_low_high": (
            [DCPO_CLIP_LOW, DCPO_CLIP_HIGH] if is_distribution_dcpo else None
        ),
        "distribution_dcpo": ({
            "sampled_temperature": 1.0,
            "target_temperature_low": args.dcpo_temperature_low,
            "target_temperature_high": args.dcpo_temperature_high,
            "target_entropy_threshold_nats": args.dcpo_entropy_threshold,
            "target_temperature_rule": "high if rollout-group sampled policy entropy < threshold, else low",
            "regularizer": "alpha * rho * binary reward is added per token to group-standardized advantage",
            "alpha_rule": "alpha_scale * (entropy_threshold - measured_policy_entropy) / group_accuracy",
            "zero_accuracy_guard": "alpha=0 when group accuracy is zero",
            "importance_ratio": "rho=pi_old_temperature(token)/pi_old(token); no ratio cap",
            "entropy_estimator": "mean across sampled completions of each completion's mean exact next-token entropy; completions are equally weighted",
            "implementation_boundary": "group-sampled entropy estimate approximates paper policy entropy; generation score tensors are retained until target ratios are computed",
        } if is_distribution_dcpo else None),
        "dhpo_sequence_clip_low_high": [
            DHPO_SEQUENCE_CLIP_LOW,
            DHPO_SEQUENCE_CLIP_HIGH,
        ],
        "gspo_sequence_clip_low_high": [
            GSPO_SEQUENCE_CLIP_LOW,
            GSPO_SEQUENCE_CLIP_HIGH,
        ],
        "gapo_adaptive_clip": (
            "linear paper Eq. 11; correct rollouts use group c; incorrect rollouts use eps_low"
            if args.method == "gapo" else None
        ),
        "sequence_ratio_definition": "length-normalized geometric mean with GSPO straight-through token gradient",
        "dhpo_mixing": "fixed 0.5" if args.method == "dhpo_avg" else "per-response min-max normalized entropy, sigmoid(norm - 0.5), detached" if args.method == "dhpo_entropy" else None,
        "dhpo_branch_specific_clipping": is_dhpo,
        "num_generations": args.num_generations,
        "update_epochs": args.update_epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "max_prompt_tokens": prompt_budget,
        "max_completion_length": args.max_completion_length,
        "max_new_tokens": args.max_new_tokens,
        "LoRA": {"r": 16, "alpha": 32, "dropout": 0.0},
        "base_dropout_overrides": base_dropout_overrides,
        "seed": args.seed,
        "kl_penalty": "disabled",
    }
    preflight = {
        "status": "preflight_only" if args.preflight_only else "preflight_passed",
        "script_version": SCRIPT_VERSION,
        "method": args.method,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "requirements_sha256": sha256_file(requirements_path),
        "dataset_manifest_sha256": manifest["_manifest_sha256"],
        "sft_run_report_sha256": model_identity["report_sha256"],
        "sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
        "ontology_sha256": ONTOLOGY_SHA256,
        "completion_contract_version": COMPLETION_CONTRACT_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "package_versions": package_versions,
        "torch_version": torch.__version__,
        "train": {**train_tokens, "sample_id_subset_sha256": rl_common.selected_id_hash(train_model_rows)},
        "dev": {**dev_tokens, "sample_id_subset_sha256": rl_common.selected_id_hash(dev_model_rows)},
        "model_context_limit": context_limit,
        "configuration": config,
        "interpretation_limit": "Verifier reward measures pinned ABCD source-event reproduction only, not business-policy correctness or customer outcomes.",
    }
    identity = {key: preflight[key] for key in (
        "script_version", "method", "script_sha256", "requirements_sha256",
        "dataset_manifest_sha256", "sft_run_report_sha256", "sft_checkpoint_sha256",
        "ontology_sha256", "train", "configuration",
    )}
    write_json(run_dir / "preflight-report.json", preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This project runner requires exactly one visible CUDA GPU")

    dtype, bf16, fp16 = choose_precision(args.precision)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir, config=model_config, torch_dtype=dtype, low_cpu_mem_usage=True,
        local_files_only=True, trust_remote_code=False,
    )
    if resume_path is None:
        model = get_peft_model(base_model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
        ))
    else:
        model = PeftModel.from_pretrained(base_model, resume_path / "adapter", is_trainable=True)
    model.to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable LoRA parameters were found")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, args.warmup_steps, args.max_steps * args.update_epochs
    )
    scaler = torch.cuda.amp.GradScaler(enabled=fp16)

    if resume_path is not None:
        saved = torch.load(resume_path / "training-state.pt", map_location="cpu", weights_only=False)
        if saved.get("state_version") != STATE_VERSION or saved.get("identity") != identity:
            raise ValueError("Resume checkpoint state version or run identity differs")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state_all(saved["cuda_rng_state_all"])
        start_step = int(saved["rollout_step"])
        optimizer_steps = int(saved["optimizer_steps"])
        prompt_order = saved["prompt_order"]
        prompt_cursor = int(saved["prompt_cursor"])
        sampler_rng = random.Random()
        sampler_rng.setstate(saved["sampler_rng_state"])
        logs = saved["logs"]
    else:
        start_step = 0
        optimizer_steps = 0
        prompt_order = list(range(len(train_model_rows)))
        sampler_rng = random.Random(args.seed + 1)
        sampler_rng.shuffle(prompt_order)
        prompt_cursor = 0
        logs: list[dict[str, Any]] = []

    checkpoint_root = run_dir / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    last_checkpoint: str | None = str(resume_path) if resume_path else None
    try:
        for rollout_step in range(start_step, args.max_steps):
            if prompt_cursor >= len(prompt_order):
                prompt_order = list(range(len(train_model_rows)))
                sampler_rng.shuffle(prompt_order)
                prompt_cursor = 0
            row = train_model_rows[prompt_order[prompt_cursor]]
            prompt_cursor += 1
            prompt_ids = encode_prompt(tokenizer, row["prompt"])
            distribution_stats: dict[str, Any] | None = None
            if args.method == "distribution_dcpo":
                responses, rewards, distribution_stats = generate_distribution_dcpo_group(
                    model,
                    tokenizer,
                    prompt_ids,
                    row,
                    allowed_actions,
                    num_generations=args.num_generations,
                    max_new_tokens=args.max_new_tokens,
                    dtype=dtype,
                    device=device,
                    entropy_threshold=args.dcpo_entropy_threshold,
                    temperature_low=args.dcpo_temperature_low,
                    temperature_high=args.dcpo_temperature_high,
                )
            else:
                responses, rewards = rl_common.generate_group(
                    model, tokenizer, prompt_ids, row, allowed_actions,
                    num_generations=args.num_generations,
                    max_new_tokens=args.max_new_tokens,
                    dtype=dtype,
                    device=device,
                )
            clean_rewards = list(rewards)
            reward_flip_flags = [False] * len(rewards)
            if uses_synthetic_noise:
                rewards, reward_flip_flags = apply_synthetic_binary_reward_noise(
                    clean_rewards,
                    rate=args.reward_noise_rate,
                    seed=args.seed,
                    sample_id=row["sample_id"],
                    rollout_step=rollout_step + 1,
                )
            for response, clean_reward, training_reward, reward_corrupted in zip(
                responses, clean_rewards, rewards, reward_flip_flags, strict=True
            ):
                response["clean_reward"] = clean_reward
                response["training_reward"] = training_reward
                response["reward"] = training_reward
                response["reward_corrupted"] = reward_corrupted

            robust_advantage_stats: dict[str, float | int] | None = None
            standardize = (
                args.method.startswith("dhpo")
                or args.method in {"distribution_dcpo", "grpo_token"}
            )
            if is_robust_gapo:
                advantages, robust_advantage_stats = gapo_robust_group_advantages(
                    rewards, tau=args.gapo_robust_tau
                )
            else:
                advantages = group_advantages(rewards, standardize=standardize)
            group_accuracy = float(np.mean(rewards))
            clean_group_accuracy = float(np.mean(clean_rewards))
            dcpo_alpha = 0.0
            if args.method == "distribution_dcpo":
                if distribution_stats is None:
                    raise RuntimeError("Distribution-Centric DCPO generation stats are missing")
                if group_accuracy > 0.0:
                    dcpo_alpha = (
                        args.dcpo_alpha_scale
                        * (args.dcpo_entropy_threshold - distribution_stats["policy_entropy_estimate"])
                        / group_accuracy
                    )
            if args.method == "gapo":
                gapo_eps_highs, correct_count = adaptive_upper_clip(
                    rewards,
                    eps_low=GSPO_SEQUENCE_CLIP_LOW,
                    eps_high_max=GSPO_SEQUENCE_CLIP_HIGH,
                )
            else:
                gapo_eps_highs = [GSPO_SEQUENCE_CLIP_HIGH] * len(responses)
                correct_count = sum(reward == 1.0 for reward in rewards)
            clean_correct_count = sum(reward == 1.0 for reward in clean_rewards)
            for response, advantage in zip(responses, advantages, strict=True):
                response["advantage"] = advantage
                if args.method == "distribution_dcpo":
                    ratios = response["target_importance_ratios"]
                    if len(ratios) != len(response["old_log_probs"]):
                        raise ValueError("DCPO importance ratios and response tokens are misaligned")
                    reward = float(response["reward"])
                    response["effective_advantages"] = [
                        float(advantage + dcpo_alpha * rho * reward) for rho in ratios
                    ]
            rl_common.append_jsonl(
                run_dir / "rollout-events.jsonl",
                [{
                    "rollout_step": rollout_step + 1,
                    "sample_id": row["sample_id"],
                    "response_index": index,
                    "completion": response["text"],
                    "completion_tokens": len(response["completion_ids"]),
                    "reward": response["reward"],
                    "clean_reward": response["clean_reward"],
                    "training_reward": response["training_reward"],
                    "reward_corrupted": response["reward_corrupted"],
                    "advantage": response["advantage"],
                    "correct_count": correct_count,
                    "clean_correct_count": clean_correct_count,
                    "synthetic_reward_flip_rate": (
                        args.reward_noise_rate if uses_synthetic_noise else 0.0
                    ),
                    "gapo_eps_hi": (
                        gapo_eps_highs[index] if args.method == "gapo" else None
                    ),
                    "gapo_robust_adaptive_q": (
                        robust_advantage_stats["adaptive_q"]
                        if robust_advantage_stats is not None else None
                    ),
                    "gapo_robust_interval_low": (
                        robust_advantage_stats["interval_low"]
                        if robust_advantage_stats is not None else None
                    ),
                    "gapo_robust_interval_high": (
                        robust_advantage_stats["interval_high"]
                        if robust_advantage_stats is not None else None
                    ),
                    "gapo_robust_interval_width": (
                        robust_advantage_stats["interval_width"]
                        if robust_advantage_stats is not None else None
                    ),
                    "gapo_robust_interval_count": (
                        robust_advantage_stats["interval_count"]
                        if robust_advantage_stats is not None else None
                    ),
                    "gapo_robust_denominator_sample_rms": (
                        robust_advantage_stats["denominator_sample_rms"]
                        if robust_advantage_stats is not None else None
                    ),
                    "dcpo_policy_entropy": (
                        response["policy_entropies"]
                        if args.method == "distribution_dcpo" else None
                    ),
                    "dcpo_completion_entropy_estimate": (
                        response["policy_entropy_estimate"]
                        if args.method == "distribution_dcpo" else None
                    ),
                    "dcpo_target_importance_ratios": (
                        response["target_importance_ratios"]
                        if args.method == "distribution_dcpo" else None
                    ),
                    "dcpo_effective_advantages": (
                        response["effective_advantages"]
                        if args.method == "distribution_dcpo" else None
                    ),
                    "dcpo_target_temperature": (
                        distribution_stats["target_temperature"]
                        if distribution_stats is not None else None
                    ),
                    "dcpo_alpha": dcpo_alpha if args.method == "distribution_dcpo" else None,
                    "reason_codes": response["verification"]["reason_codes"],
                } for index, response in enumerate(responses)],
            )
            epoch_logs, applied = run_group_updates(
                model, optimizer, scheduler, scaler, responses, prompt_ids,
                method=args.method, update_epochs=args.update_epochs,
                dtype=dtype, device=device, gapo_eps_highs=gapo_eps_highs,
            )
            optimizer_steps += applied
            record = {
                "rollout_step": rollout_step + 1,
                "sample_id": row["sample_id"],
                "method": args.method,
                "rewards": rewards,
                "clean_rewards": clean_rewards,
                "training_rewards": rewards,
                "reward_flip_flags": reward_flip_flags,
                "synthetic_reward_flip_count": sum(reward_flip_flags),
                "synthetic_reward_flip_rate_configured": (
                    args.reward_noise_rate if uses_synthetic_noise else 0.0
                ),
                "advantages": advantages,
                "correct_count": correct_count,
                "clean_correct_count": clean_correct_count,
                "reward_variance": float(np.var(rewards)),
                "clean_reward_variance": float(np.var(clean_rewards)),
                "flat_reward_group": len(set(rewards)) == 1,
                "clean_flat_reward_group": len(set(clean_rewards)) == 1,
                "gapo_eps_hi": gapo_eps_highs if args.method == "gapo" else None,
                "group_accuracy": group_accuracy,
                "clean_group_accuracy": clean_group_accuracy,
                "gapo_robust": (
                    {"tau": args.gapo_robust_tau, **robust_advantage_stats}
                    if robust_advantage_stats is not None else None
                ),
                "distribution_dcpo": (
                    {
                        **distribution_stats,
                        "alpha": dcpo_alpha,
                        "rho_mean": float(np.mean([
                            rho for response in responses
                            for rho in response["target_importance_ratios"]
                        ])),
                        "rho_max": float(max(
                            rho for response in responses
                            for rho in response["target_importance_ratios"]
                        )),
                        "mean_effective_advantage": float(np.mean([
                            value for response in responses
                            for value in response["effective_advantages"]
                        ])),
                    } if distribution_stats is not None else None
                ),
                "update_epochs": epoch_logs,
                "optimizer_steps_applied": applied,
                "learning_rate": scheduler.get_last_lr()[0],
            }
            logs.append(record)
            print(json.dumps(record, ensure_ascii=False))

            completed = rollout_step + 1
            if completed % args.save_steps == 0 or completed == args.max_steps:
                state = {
                    "identity": identity,
                    "state_version": STATE_VERSION,
                    "rollout_step": completed,
                    "optimizer_steps": optimizer_steps,
                    "prompt_order": prompt_order,
                    "prompt_cursor": prompt_cursor,
                    "sampler_rng_state": sampler_rng.getstate(),
                    "logs": logs,
                }
                saved_path = rl_common.save_checkpoint(
                    checkpoint_root, completed, model, tokenizer, optimizer,
                    scheduler, scaler, state,
                )
                last_checkpoint = str(saved_path)

        elapsed = time.perf_counter() - started
        model.config.use_cache = True
        final_dir = run_dir / "final_model"
        if final_dir.exists():
            raise FileExistsError(f"Final adapter already exists: {final_dir}")
        model.save_pretrained(final_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_dir)
        write_json(final_dir / "model_lineage.json", {
            "method": args.method,
            "script_version": SCRIPT_VERSION,
            "source_sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
            "dataset_manifest_sha256": manifest["_manifest_sha256"],
            "ontology_sha256": ONTOLOGY_SHA256,
            "completion_contract_version": COMPLETION_CONTRACT_VERSION,
            "verifier_version": VERIFIER_VERSION,
        })
        predictions = run_dir / f"dev-{args.method}-verifier-predictions.jsonl"
        dev_report = render_predictions(
            model, tokenizer, dev_model_rows, predictions,
            allowed_actions, args.eval_batch_size, args.max_new_tokens,
        )
        report = {
            "status": "trained_and_scored",
            "method": args.method,
            "script_version": SCRIPT_VERSION,
            "script_sha256": preflight["script_sha256"],
            "requirements_sha256": preflight["requirements_sha256"],
            "promotion_eligible": False,
            "data": {
                "dataset_manifest_sha256": manifest["_manifest_sha256"],
                "train_sample_id_subset_sha256": rl_common.selected_id_hash(train_model_rows),
                "dev_sample_id_subset_sha256": rl_common.selected_id_hash(dev_model_rows),
                "train_selected_rows": len(train_model_rows),
                "dev_selected_rows": len(dev_model_rows),
            },
            "model": {
                "start_checkpoint_sha256": model_identity["checkpoint_sha256"],
                "final_adapter_sha256": tree_sha256(final_dir),
                "last_checkpoint": last_checkpoint,
                "rollout_events_path": str(run_dir / "rollout-events.jsonl"),
            },
            "training": {
                **config,
                "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
                "rollout_steps": len(logs),
                "optimizer_steps": optimizer_steps,
                "elapsed_seconds": round(elapsed, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                "logs": logs,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
                "package_versions": package_versions,
            },
            "greedy_dev_verifier": dev_report,
            "interpretation_limit": "This is a small project adaptation measuring only exact reproduction of pinned ABCD source-event labels. It does not validate customer-policy correctness or reproduce the authors' math/code benchmark results.",
        }
        write_json(run_dir / "run-report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    except Exception as error:
        write_json(run_dir / "failure-report.json", {
            "status": "failed",
            "method": args.method,
            "script_version": SCRIPT_VERSION,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "dataset_manifest_sha256": manifest["_manifest_sha256"],
            "sft_checkpoint_sha256": model_identity["checkpoint_sha256"],
            "promotion_eligible": False,
        })
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
