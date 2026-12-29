#!/usr/bin/env python3
"""Train a student on fresh student or teacher-mixed completions with teacher feedback.

Prompts come only from the human-approved synthetic train split. Every optimizer
update first samples new completions from the configured policy, then scores
those exact prefixes with one routed, frozen teacher. Dialogue-bearing inputs
and rollouts must stay outside the repository.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import generate_best_of_n_candidates as candidates
import train_offline_logit_distillation as offline
import train_sft_behavioral_response as sft
import train_sft_raw_event as runtime_tools


DEFAULT_TEACHER = offline.DEFAULT_TEACHER
DEFAULT_TEACHER_REVISION = offline.DEFAULT_TEACHER_REVISION
DEFAULT_STUDENT = offline.DEFAULT_STUDENT
DEFAULT_STUDENT_REVISION = offline.DEFAULT_STUDENT_REVISION
ROUTE_FORMAT = "book25-onpolicy-teacher-routes-v0.1"
RUN_FORMAT = "book25-onpolicy-distillation-run-v0.2"
ASSISTANT_END_TOKEN = "<|im_end|>"
MOPD_OBJECTIVES = {"mopd_policy_gradient", "mopd_topk"}
MINILLM_OBJECTIVE = "minillm_sequence_rkl"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_adapter_lineage(adapter_path: Path, model_id: str, revision: str | None, label: str) -> str:
    config_path = adapter_path / "adapter_run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{label} must contain adapter_run_config.json with its base revision.")
    config = candidates.read_json(config_path, f"{label} run config")
    if config.get("base_model_name_or_path") != model_id or config.get("base_revision") != revision:
        raise ValueError(f"{label} base model/revision does not match the configured model identity.")
    return candidates.tree_sha256(adapter_path)


def validate_mopd_teacher_artifact(
    adapter_path: Path, model_id: str, revision: str | None, label: str
) -> tuple[str, dict[str, Any]]:
    lineage_path = adapter_path / "model_lineage.json"
    run_report_path = adapter_path.parent / "run-manifest.json"
    if not lineage_path.is_file() or not run_report_path.is_file():
        raise FileNotFoundError(
            f"{label} must be a completed PPO-RLHF final_policy with model_lineage.json and sibling run-manifest.json."
        )
    lineage = candidates.read_json(lineage_path, f"{label} model lineage")
    report = candidates.read_json(run_report_path, f"{label} PPO run manifest")
    if (
        lineage.get("method") != "PPO-RLHF"
        or lineage.get("target_mode") != "assistant_behavioral_response"
        or lineage.get("policy_origin") != "project_sft"
        or lineage.get("base_model_name_or_path") != model_id
        or lineage.get("base_revision") != revision
        or report.get("status") != "training_completed"
        or report.get("method") != "PPO-RLHF"
        or report.get("target_mode") != "assistant_behavioral_response"
        or report.get("policy_origin") != "project_sft"
        or report.get("policy_model_id") != model_id
        or report.get("policy_model_revision") != revision
        or report.get("output_directory") != str(adapter_path.parent)
        or lineage.get("pilot_only") != report.get("pilot_only")
    ):
        raise ValueError(f"{label} is not a completed PPO-RLHF teacher from the configured project SFT base.")
    source_hash = lineage.get("source_sft_checkpoint_sha256")
    source_report_hash = lineage.get("source_sft_run_report_sha256")
    trained_families = lineage.get("trained_challenge_family_ids")
    if (
        not isinstance(source_hash, str)
        or len(source_hash) != 64
        or not isinstance(source_report_hash, str)
        or len(source_report_hash) != 64
        or not isinstance(trained_families, list)
        or not trained_families
        or any(not isinstance(value, str) or not value for value in trained_families)
    ):
        raise ValueError(f"{label} has incomplete SFT-origin or trained-domain metadata.")
    if (
        report.get("policy_adapter_sha256") != source_hash
        or report.get("policy_report_sha256") != source_report_hash
        or report.get("prompt_challenge_family_ids") != trained_families
        or lineage.get("ppo_prompt_manifest_sha256") != report.get("prompt_manifest_sha256")
        or lineage.get("ppo_train_prompt_sha256") != report.get("prompt_jsonl_sha256")
    ):
        raise ValueError(f"{label} PPO report does not bind its SFT origin and training domains.")
    adapter_config_path = adapter_path / "adapter_config.json"
    adapter_run_config_path = adapter_path / "adapter_run_config.json"
    if not adapter_config_path.is_file() or not adapter_run_config_path.is_file():
        raise FileNotFoundError(f"{label} PPO adapter is missing PEFT config or project run config.")
    adapter_run_config = candidates.read_json(adapter_run_config_path, f"{label} PPO adapter run config")
    if (
        adapter_run_config.get("method") != "lora"
        or adapter_run_config.get("target_mode") != "assistant_behavioral_response"
        or adapter_run_config.get("base_model_name_or_path") != model_id
        or adapter_run_config.get("base_revision") != revision
        or adapter_run_config.get("initial_sft_adapter_sha256") != source_hash
    ):
        raise ValueError(f"{label} PPO adapter config does not match its recorded base or SFT origin.")
    if not any(path.is_file() and path.name.startswith("adapter_model.") for path in adapter_path.iterdir()):
        raise FileNotFoundError(f"{label} PPO teacher has no PEFT adapter weights.")
    artifacts = report.get("final_policy_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"{label} PPO report has no final policy artifact inventory.")
    seen_lineage = False
    inventoried_paths: set[str] = set()
    for artifact in artifacts:
        relative = artifact.get("relative_path") if isinstance(artifact, dict) else None
        expected_hash = artifact.get("sha256") if isinstance(artifact, dict) else None
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise ValueError(f"{label} PPO artifact inventory contains an invalid entry.")
        if relative in inventoried_paths:
            raise ValueError(f"{label} PPO artifact inventory contains a duplicate path: {relative}")
        inventoried_paths.add(relative)
        artifact_path = (adapter_path / relative).resolve()
        if not artifact_path.is_relative_to(adapter_path.resolve()) or not artifact_path.is_file():
            raise ValueError(f"{label} PPO artifact is missing or escapes final_policy: {relative}")
        if sft.sha256_file(artifact_path) != expected_hash:
            raise ValueError(f"{label} PPO artifact hash mismatch: {relative}")
        if relative == "model_lineage.json":
            seen_lineage = True
    if not seen_lineage:
        raise ValueError(f"{label} PPO artifact inventory does not bind model_lineage.json.")
    actual_paths: set[str] = set()
    for artifact_path in adapter_path.rglob("*"):
        if artifact_path.is_symlink():
            raise ValueError(f"{label} PPO final_policy must not contain symbolic links: {artifact_path}")
        if artifact_path.is_file():
            actual_paths.add(artifact_path.relative_to(adapter_path).as_posix())
    if actual_paths != inventoried_paths:
        unlisted = sorted(actual_paths - inventoried_paths)
        missing = sorted(inventoried_paths - actual_paths)
        raise ValueError(
            f"{label} PPO artifact inventory does not match final_policy files; "
            f"unlisted={unlisted}, missing={missing}."
        )
    return candidates.tree_sha256(adapter_path), {
        "source_sft_checkpoint_sha256": source_hash,
        "source_sft_run_report_sha256": source_report_hash,
        "trained_challenge_family_ids": trained_families,
        "pilot_only": report.get("pilot_only"),
        "ppo_run_manifest_sha256": sft.sha256_file(run_report_path),
    }


@contextmanager
def dropout_disabled(model: Any):
    """Keep policy probabilities consistent while retaining train-mode checkpointing."""
    saved: list[tuple[Any, str, Any]] = []
    for module in model.modules():
        for name in ("p", "dropout", "attention_dropout", "attn_dropout", "dropout_p"):
            value = getattr(module, name, None)
            if isinstance(value, (int, float)) and 0.0 < value < 1.0:
                saved.append((module, name, value))
    try:
        for module, name, _probability in saved:
            setattr(module, name, 0.0)
        yield
    finally:
        for module, name, probability in saved:
            setattr(module, name, probability)


def resolve_revision(model_id: str, revision: str | None, default_model: str, default_revision: str) -> str | None:
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Model IDs must be non-empty strings.")
    if revision is None and model_id == default_model:
        revision = default_revision
    if revision is not None and not isinstance(revision, str):
        raise ValueError("Model revisions must be strings or null for local model directories.")
    if revision is not None and (
        len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError("Hub revisions must be full lowercase 40-character commit SHAs.")
    if revision is None and not Path(model_id).exists():
        raise ValueError(f"Pass an immutable revision for Hub model {model_id!r}.")
    return revision


def load_teacher_routes(args: argparse.Namespace) -> tuple[dict[str, dict[str, Any]], dict[str, str], str | None, str | None]:
    if args.teacher_routes is None:
        teacher_id = "general"
        revision = resolve_revision(args.teacher_model, args.teacher_revision, DEFAULT_TEACHER, DEFAULT_TEACHER_REVISION)
        model_path = Path(args.teacher_model)
        model_hash = candidates.tree_sha256(model_path) if model_path.is_dir() else None
        return (
            {teacher_id: {"teacher_id": teacher_id, "model_id": args.teacher_model, "revision": revision, "model_sha256": model_hash}},
            {},
            teacher_id,
            None,
        )

    route_path = candidates.outside_repository(args.teacher_routes, "teacher route configuration")
    route_data = candidates.read_json(route_path, "teacher route configuration")
    if route_data.get("format") != ROUTE_FORMAT:
        raise ValueError(f"Expected route config format {ROUTE_FORMAT!r}.")
    raw_teachers = route_data.get("teachers")
    raw_routes = route_data.get("family_routes")
    if not isinstance(raw_teachers, list) or not raw_teachers or not isinstance(raw_routes, dict):
        raise ValueError("Route config requires non-empty teachers and a family_routes object.")
    teachers: dict[str, dict[str, Any]] = {}
    model_revisions: set[tuple[str, str | None, str | None]] = set()
    for spec in raw_teachers:
        if not isinstance(spec, dict):
            raise ValueError("Every teacher spec must be a JSON object.")
        teacher_id = spec.get("teacher_id")
        model_id = spec.get("model_id")
        if not isinstance(teacher_id, str) or not teacher_id or teacher_id in teachers:
            raise ValueError("Teacher IDs must be unique non-empty strings.")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(f"{teacher_id}: model_id must be a non-empty string.")
        revision = resolve_revision(model_id, spec.get("revision"), DEFAULT_TEACHER, DEFAULT_TEACHER_REVISION)
        adapter_path_value = spec.get("adapter_path")
        adapter_hash = None
        mopd_lineage = None
        if adapter_path_value is not None:
            adapter_path = candidates.outside_repository(Path(adapter_path_value), f"{teacher_id} teacher adapter")
            if not adapter_path.is_dir():
                raise FileNotFoundError(adapter_path)
            if args.distillation_objective in MOPD_OBJECTIVES:
                adapter_hash, mopd_lineage = validate_mopd_teacher_artifact(
                    adapter_path, model_id, revision, f"{teacher_id} teacher"
                )
            else:
                adapter_hash = validate_adapter_lineage(
                    adapter_path, model_id, revision, f"{teacher_id} teacher adapter"
                )
        model_path = Path(model_id)
        model_hash = candidates.tree_sha256(model_path) if model_path.is_dir() else None
        identity = (
            model_hash or model_id,
            revision,
            adapter_hash,
        )
        if identity in model_revisions:
            raise ValueError("Teacher IDs must point to distinct weight identities; aliases and prompt variants are not independent teachers.")
        model_revisions.add(identity)
        teachers[teacher_id] = {
            "teacher_id": teacher_id,
            "model_id": model_id,
            "revision": revision,
            "model_sha256": model_hash,
            "adapter_path": str(adapter_path) if adapter_path_value is not None else None,
            "adapter_sha256": adapter_hash,
            "mopd_lineage": mopd_lineage,
        }
    for family_id, teacher_id in raw_routes.items():
        if not isinstance(family_id, str) or not family_id or not isinstance(teacher_id, str) or teacher_id not in teachers:
            raise ValueError(f"Invalid family route {family_id!r} -> {teacher_id!r}.")
    default_teacher_id = route_data.get("default_teacher_id")
    if default_teacher_id is not None and (not isinstance(default_teacher_id, str) or default_teacher_id not in teachers):
        raise ValueError("default_teacher_id must name a configured teacher or be null.")
    if args.distillation_objective in MOPD_OBJECTIVES:
        if len(teachers) < 2 or default_teacher_id is not None:
            raise ValueError("MOPD requires at least two PPO-RLHF teachers and explicit family routes without a default.")
    return teachers, raw_routes, default_teacher_id, sft.sha256_file(route_path)


def resolve_teacher_id(
    row: dict[str, Any], family_routes: dict[str, str], default_teacher_id: str | None, teachers: dict[str, dict[str, Any]]
) -> str:
    family_id = row["challenge_family_id"]
    teacher_id = family_routes.get(family_id, default_teacher_id)
    if teacher_id is None or teacher_id not in teachers:
        raise ValueError(f"No teacher route for challenge family {family_id!r}.")
    return teacher_id


def load_student(args: argparse.Namespace, revision: str | None, device: torch.device) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    dtype = torch.float32 if args.method == "full" or device.type != "cuda" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        revision=revision,
        dtype=dtype,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    ).to(device)
    model.config.use_cache = False
    initial_adapter_hash = None
    if args.method == "lora":
        if args.student_adapter is not None:
            adapter_path = candidates.outside_repository(args.student_adapter, "student adapter")
            if not adapter_path.is_dir():
                raise FileNotFoundError(adapter_path)
            initial_adapter_hash = validate_adapter_lineage(adapter_path, args.student_model, revision, "Student adapter")
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        else:
            targets: str | list[str] = "all-linear" if args.lora_targets == "all-linear" else ["q_proj", "v_proj"]
            model = get_peft_model(
                model,
                LoraConfig(
                    r=args.lora_rank,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    target_modules=targets,
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                    revision=revision,
                ),
            )
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
    elif args.student_adapter is not None:
        raise ValueError("--student-adapter requires --method lora; merge it before full fine-tuning.")
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return model, {
        "method": args.method,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "lora_targets": args.lora_targets if args.method == "lora" and args.student_adapter is None else None,
        "initial_adapter_sha256": initial_adapter_hash,
    }


def switch_teacher(
    current_id: str | None,
    current_model: Any | None,
    requested_id: str,
    teachers: dict[str, dict[str, Any]],
    device: torch.device,
    local_files_only: bool,
) -> tuple[str, Any]:
    if current_id == requested_id and current_model is not None:
        return current_id, current_model
    if current_model is not None:
        current_model.to("cpu")
        del current_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    spec = teachers[requested_id]
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_id"],
        revision=spec["revision"],
        dtype=dtype,
        trust_remote_code=False,
        local_files_only=local_files_only,
    ).to(device)
    if spec.get("adapter_path") is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter_path"], is_trainable=False)
    model.eval()
    model.requires_grad_(False)
    return requested_id, model


class ValidVocabularyLogitsProcessor:
    def __init__(self, valid_vocab_mask: torch.Tensor):
        self.valid_vocab_mask = valid_vocab_mask

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        del input_ids
        return scores.masked_fill(~self.valid_vocab_mask, torch.finfo(scores.dtype).min)


def rollout(
    student: Any,
    tokenizer: Any,
    row: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    stop_token_ids: list[int],
    teacher_model: Any | None = None,
    teacher_mix_alpha: float = 0.0,
    valid_vocab_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int], str, bool, int]:
    prompt_messages = row["messages"][:-1]
    prompt_ids = sft.apply_template(tokenizer, prompt_messages, add_generation_prompt=True)
    if not prompt_ids:
        raise ValueError(f"{row['sample_id']}: empty prompt tokenization.")
    if len(prompt_ids) + args.max_new_tokens > args.max_seq_length:
        raise ValueError(f"{row['sample_id']}: prompt no longer fits the preflight length contract.")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    student.eval()
    student.config.use_cache = teacher_mix_alpha == 0.0
    try:
        with torch.inference_mode():
            if teacher_mix_alpha > 0:
                if teacher_model is None or valid_vocab_mask is None:
                    raise ValueError("MiniLLM teacher-mixed sampling requires a loaded teacher and shared valid-vocabulary mask.")
                if valid_vocab_mask.numel() != student.config.vocab_size:
                    raise ValueError("MiniLLM valid-vocabulary mask does not match the student output dimension.")
                teacher_model.eval()
                generated_ids = input_ids
                generated_mask = attention_mask
                for _ in range(args.max_new_tokens):
                    student_logits = student(
                        input_ids=generated_ids, attention_mask=generated_mask, use_cache=False
                    ).logits[0, -1].float()
                    teacher_logits = teacher_model(
                        input_ids=generated_ids, attention_mask=generated_mask, use_cache=False
                    ).logits[0, -1].float()
                    student_logits = student_logits.masked_fill(~valid_vocab_mask, torch.finfo(torch.float32).min)
                    teacher_logits = teacher_logits.masked_fill(~valid_vocab_mask, torch.finfo(torch.float32).min)
                    student_probs = F.softmax(student_logits, dim=-1)
                    teacher_probs = F.softmax(teacher_logits, dim=-1)
                    mixture_probs = (1.0 - teacher_mix_alpha) * student_probs + teacher_mix_alpha * teacher_probs
                    next_token = torch.multinomial(mixture_probs, num_samples=1).reshape(1, 1)
                    generated_ids = torch.cat((generated_ids, next_token), dim=1)
                    generated_mask = torch.ones_like(generated_ids)
                    if int(next_token.item()) in stop_token_ids:
                        break
            else:
                logits_processor = None
                if valid_vocab_mask is not None:
                    from transformers.generation.logits_process import LogitsProcessorList

                    logits_processor = LogitsProcessorList([ValidVocabularyLogitsProcessor(valid_vocab_mask)])
                output = student.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=True,
                    temperature=args.rollout_temperature,
                    top_k=args.rollout_top_k,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=stop_token_ids,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                    logits_processor=logits_processor,
                )
                generated_ids = output
    finally:
        student.config.use_cache = False
        student.train()
    completion_ids = generated_ids[0, len(prompt_ids):].tolist()
    if not completion_ids:
        raise ValueError(f"{row['sample_id']}: student generated no completion tokens.")
    ended = any(token_id in stop_token_ids for token_id in completion_ids)
    full_ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=device)
    full_mask = torch.ones_like(full_ids)
    response_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
    return full_ids, full_mask, completion_ids, response_text, ended, len(prompt_ids)


def distillation_loss(
    teacher: Any,
    student: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_length: int,
    temperature: float,
    objective: str,
    divergence: str,
    valid_vocab_mask: torch.Tensor,
    mopd_advantage_clip: float,
    mopd_top_k: int,
    minillm_teacher_mix_alpha: float,
    minillm_length_normalize_returns: bool,
    minillm_ratio_clip: float,
) -> tuple[torch.Tensor, dict[str, float], int]:
    sequence_length = input_ids.shape[1]
    # The logit at position prompt_length-1 predicts the first sampled token.
    start = prompt_length - 1
    stop = sequence_length - 1
    if start < 0 or start >= stop:
        raise ValueError("Rollout has no next-token positions to distill.")
    with torch.no_grad():
        teacher_output = teacher(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        teacher_logits = teacher_output.logits[0, start:stop].float()
        del teacher_output
        teacher_logits = teacher_logits.masked_fill(~valid_vocab_mask, torch.finfo(teacher_logits.dtype).min)
    student_output = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    student_logits = student_output.logits[0, start:stop].float()
    del student_output
    student_logits = student_logits.masked_fill(~valid_vocab_mask, torch.finfo(student_logits.dtype).min)

    if objective == "gkd":
        teacher_logits = teacher_logits / temperature
        student_logits = student_logits / temperature
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
        teacher_probs = teacher_log_probs.exp()
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        student_probs = student_log_probs.exp()
        if divergence == "forward_kl":
            per_token = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
        elif divergence == "reverse_kl":
            per_token = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)
        else:
            log_mixture = torch.logaddexp(teacher_log_probs, student_log_probs) - math.log(2.0)
            teacher_to_mix = (teacher_probs * (teacher_log_probs - log_mixture)).sum(dim=-1)
            student_to_mix = (student_probs * (student_log_probs - log_mixture)).sum(dim=-1)
            per_token = 0.5 * (teacher_to_mix + student_to_mix)
        loss = (temperature**2) * per_token.mean()
        metrics = {
            "loss": float(loss.detach().cpu()),
            "primary_signal": float(per_token.detach().mean().cpu()),
            "teacher_entropy": float((-(teacher_probs * teacher_log_probs).sum(dim=-1)).detach().mean().cpu()),
            "student_entropy": float((-(student_probs * student_log_probs).sum(dim=-1)).detach().mean().cpu()),
        }
    elif objective == "mopd_policy_gradient":
        action_ids = input_ids[0, start + 1 : stop + 1]
        teacher_log_probs = teacher_logits - torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
        student_log_probs = student_logits - torch.logsumexp(student_logits, dim=-1, keepdim=True)
        selected_teacher_logp = teacher_log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        selected_student_logp = student_log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        logp_gap = (selected_teacher_logp - selected_student_logp).detach()
        advantage = logp_gap.clamp(min=-mopd_advantage_clip, max=mopd_advantage_clip)
        per_token = -advantage * selected_student_logp
        loss = per_token.mean()
        metrics = {
            "loss": float(loss.detach().cpu()),
            "primary_signal": float(advantage.mean().cpu()),
            "teacher_student_logp_gap": float(logp_gap.mean().cpu()),
            "clipped_advantage_fraction": float((logp_gap.abs() > mopd_advantage_clip).float().mean().cpu()),
        }
    elif objective == "mopd_topk":
        if mopd_top_k > teacher_logits.shape[-1]:
            raise ValueError(f"--mopd-top-k={mopd_top_k} exceeds valid vocabulary size {teacher_logits.shape[-1]}.")
        teacher_log_z = torch.logsumexp(teacher_logits, dim=-1, keepdim=True)
        teacher_top_logits, teacher_top_ids = torch.topk(teacher_logits, k=mopd_top_k, dim=-1)
        teacher_top_logp = teacher_top_logits - teacher_log_z
        teacher_top_probs = teacher_top_logp.exp()
        student_log_z = torch.logsumexp(student_logits, dim=-1, keepdim=True)
        student_top_logits = student_logits.gather(-1, teacher_top_ids)
        student_top_logp = student_top_logits - student_log_z
        student_top_probs = student_top_logp.exp()
        corrected_per_token = (
            student_top_probs * (student_top_logp - teacher_top_logp)
            - student_top_probs
            + teacher_top_probs
        ).sum(dim=-1)
        loss = corrected_per_token.mean()
        metrics = {
            "loss": float(loss.detach().cpu()),
            "primary_signal": float(corrected_per_token.detach().mean().cpu()),
            "teacher_topk_mass": float(teacher_top_probs.sum(dim=-1).detach().mean().cpu()),
            "student_topk_mass": float(student_top_probs.sum(dim=-1).detach().mean().cpu()),
        }
    elif objective == MINILLM_OBJECTIVE:
        # MiniLLM's single-step decomposition: exact vocabulary KL for the
        # immediate term, plus a sampled future-return policy-gradient term.
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
        teacher_probs = teacher_log_probs.exp()
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        student_probs = student_log_probs.exp()
        action_ids = input_ids[0, start + 1 : stop + 1]
        selected_teacher_logp = teacher_log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        selected_student_logp = student_log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
        sampled_log_ratio = (selected_teacher_logp - selected_student_logp).detach()
        future_return = torch.zeros_like(sampled_log_ratio)
        for token_index in range(sampled_log_ratio.numel() - 2, -1, -1):
            future_return[token_index] = future_return[token_index + 1] + sampled_log_ratio[token_index + 1]
        if minillm_length_normalize_returns and sampled_log_ratio.numel() > 1:
            future_count = torch.arange(
                sampled_log_ratio.numel() - 1, 0, -1, device=sampled_log_ratio.device, dtype=sampled_log_ratio.dtype
            )
            future_return[:-1] = future_return[:-1] / future_count
        if minillm_teacher_mix_alpha > 0:
            mixture_probs = (1.0 - minillm_teacher_mix_alpha) * student_probs.detach() + minillm_teacher_mix_alpha * teacher_probs
            selected_student_prob = student_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
            selected_mixture_prob = mixture_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
            # The paper uses a local token ratio as a lower-variance approximation
            # to the full prefix-product importance weight.
            policy_ratio = selected_student_prob / selected_mixture_prob.clamp_min(1e-12)
            importance_weight = policy_ratio.detach()
        else:
            selected_student_prob = student_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)
            policy_ratio = selected_student_prob / selected_student_prob.detach().clamp_min(1e-12)
            importance_weight = torch.ones_like(sampled_log_ratio)
        single_step_kl = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)
        single_step_loss = (importance_weight * single_step_kl).sum()
        clipped_ratio = policy_ratio.clamp(1.0 - minillm_ratio_clip, 1.0 + minillm_ratio_clip)
        long_return_loss = -torch.minimum(policy_ratio * future_return, clipped_ratio * future_return).sum()
        loss = single_step_loss + long_return_loss
        metrics = {
            "loss": float(loss.detach().cpu()),
            "primary_signal": float(single_step_kl.detach().mean().cpu()),
            "single_step_reverse_kl": float(single_step_kl.detach().mean().cpu()),
            "long_return_surrogate": float(long_return_loss.detach().cpu()),
            "mean_future_teacher_student_log_ratio": float(future_return.detach().mean().cpu()),
            "mean_local_importance_weight": float(importance_weight.detach().mean().cpu()),
            "clipped_policy_ratio_fraction": float((policy_ratio.detach() != clipped_ratio.detach()).float().mean().cpu()),
            "teacher_entropy": float((-(teacher_probs * teacher_log_probs).sum(dim=-1)).detach().mean().cpu()),
            "student_entropy": float((-(student_probs * student_log_probs).sum(dim=-1)).detach().mean().cpu()),
        }
    else:
        raise ValueError(f"Unsupported distillation objective: {objective}")
    return loss, metrics, stop - start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Human-approved synthetic response-SFT dataset.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER)
    parser.add_argument("--teacher-revision")
    parser.add_argument("--teacher-routes", type=Path, help="Optional family-to-independent-teacher JSON route config.")
    parser.add_argument("--student-model", default=DEFAULT_STUDENT)
    parser.add_argument("--student-revision")
    parser.add_argument("--student-adapter", type=Path, help="Optional approved SFT LoRA adapter to continue from.")
    parser.add_argument("--method", choices=("lora", "full"), default="lora")
    parser.add_argument("--lora-targets", choices=("all-linear", "qv"), default="all-linear")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--distillation-objective",
        choices=("gkd", "minillm_sequence_rkl", "mopd_policy_gradient", "mopd_topk"),
        default="gkd",
    )
    parser.add_argument("--divergence", choices=("forward_kl", "reverse_kl", "jsd"), default="forward_kl")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature used to compare teacher/student logits.")
    parser.add_argument("--mopd-advantage-clip", type=float, default=5.0)
    parser.add_argument("--mopd-top-k", type=int, default=64)
    parser.add_argument("--minillm-teacher-mix-alpha", type=float, default=0.2)
    parser.add_argument("--minillm-ratio-clip", type=float, default=0.2)
    parser.add_argument("--minillm-no-length-normalization", action="store_true")
    parser.add_argument("--rollout-temperature", type=float, default=0.8)
    parser.add_argument("--rollout-top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-train-prompts", type=int, default=256, help="Stable upper bound; zero uses every approved train prompt.")
    parser.add_argument("--route-sampling", choices=("proportional", "uniform"), default="proportional")
    parser.add_argument("--route-block-updates", type=int, default=4, help="Keep one teacher loaded for this many optimizer updates.")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=25023)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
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
        and report.get("status") in {"preflight_only", "data_ready"}
        and report.get("preflight_report_type") in {
            "onpolicy-gkd-preflight-v1",
            "onpolicy-distillation-preflight-v0.2",
        }
        and report.get("runner_path") == str(Path(__file__).resolve())
    )


def main() -> int:
    args = parse_args()
    args.gradient_checkpointing = not args.no_gradient_checkpointing
    runtime = runtime_tools.runtime_snapshot()
    input_dir = candidates.outside_repository(args.input_dir, "approved training data")
    output_dir = candidates.outside_repository(args.output_dir, "on-policy training output")
    if (
        output_dir.exists()
        and any(output_dir.iterdir())
        and not only_matching_preflight_report(output_dir)
    ):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")
    if min(args.max_new_tokens, args.max_seq_length, args.route_block_updates, args.max_steps, args.gradient_accumulation_steps, args.lora_rank, args.lora_alpha) < 1:
        raise ValueError("Token, route, optimizer and LoRA limits must be positive.")
    if args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.temperature <= 0 or args.rollout_temperature <= 0:
        raise ValueError("Learning rate, clipping norm and both temperatures must be positive.")
    if not 0 < args.top_p <= 1 or args.rollout_top_k < 0 or not 0 <= args.lora_dropout < 1 or args.max_train_prompts < 0:
        raise ValueError("top_p must be in (0, 1], rollout top-k non-negative, dropout in [0, 1), and prompt limit non-negative.")
    if args.mopd_advantage_clip <= 0 or args.mopd_top_k < 1:
        raise ValueError("MOPD advantage clip and top-k must be positive.")
    if not 0 <= args.minillm_teacher_mix_alpha < 1:
        raise ValueError("MiniLLM teacher-mix alpha must be in [0, 1).")
    if args.minillm_ratio_clip <= 0:
        raise ValueError("MiniLLM policy ratio clip must be positive.")
    if args.distillation_objective in MOPD_OBJECTIVES:
        if args.teacher_routes is None or args.method != "lora" or args.student_adapter is None:
            raise ValueError("MOPD requires explicit PPO teacher routes and continuation from a project SFT LoRA adapter.")
        if args.temperature != 1.0 or args.rollout_temperature != 1.0 or args.rollout_top_k != 0 or args.top_p != 1.0:
            raise ValueError("MOPD objectives use untempered, untruncated student rollouts and teacher/student distributions (temperature=1, top_k=0, top_p=1).")
        if args.divergence != "forward_kl":
            raise ValueError("--divergence applies only to GKD; leave its default when selecting a MOPD objective.")
    if args.distillation_objective == MINILLM_OBJECTIVE:
        if args.temperature != 1.0 or args.rollout_temperature != 1.0 or args.rollout_top_k != 0 or args.top_p != 1.0:
            raise ValueError("MiniLLM requires untempered, untruncated model distributions (temperature=1, rollout top_k=0, top_p=1).")
        if args.divergence != "forward_kl":
            raise ValueError("--divergence applies only to GKD; leave its default when selecting MiniLLM.")
    if args.teacher_routes is not None and (args.teacher_model != DEFAULT_TEACHER or args.teacher_revision is not None):
        raise ValueError("Use either --teacher-routes or the single-teacher flags, not both.")
    if args.student_adapter is not None:
        if args.method != "lora":
            raise ValueError("--student-adapter requires --method lora; merge it before full fine-tuning.")
        student_adapter_path = candidates.outside_repository(args.student_adapter, "student adapter")
        if not student_adapter_path.is_dir():
            raise FileNotFoundError(student_adapter_path)
        student_revision_for_adapter = resolve_revision(
            args.student_model, args.student_revision, DEFAULT_STUDENT, DEFAULT_STUDENT_REVISION
        )
        validate_adapter_lineage(student_adapter_path, args.student_model, student_revision_for_adapter, "Student adapter")
    if runtime["visible_device_count"] > 1:
        raise RuntimeError("This runner is single-GPU; expose one device with CUDA_VISIBLE_DEVICES before launch.")
    if not args.preflight_only and not runtime["cuda_available"]:
        raise RuntimeError(
            "On-policy GKD training requires CUDA visible to this Python process. "
            "Run --preflight-only on CPU or expose one compatible GPU before training."
        )

    manifest, train_path, train_rows = candidates.load_approved_split(input_dir, "train")
    train_rows = sft.select_stable_subset(train_rows, args.max_train_prompts)
    teachers, family_routes, default_teacher_id, route_config_hash = load_teacher_routes(args)
    student_revision = resolve_revision(args.student_model, args.student_revision, DEFAULT_STUDENT, DEFAULT_STUDENT_REVISION)
    mopd_origin: dict[str, Any] | None = None
    if args.distillation_objective in MOPD_OBJECTIVES:
        student_adapter_path = candidates.outside_repository(args.student_adapter, "MOPD student SFT adapter")
        student_adapter_config = candidates.read_json(
            student_adapter_path / "adapter_run_config.json", "MOPD student SFT adapter lineage"
        )
        if student_adapter_config.get("target_mode") != "assistant_behavioral_response":
            raise ValueError("MOPD student must continue from the project assistant-response SFT adapter.")
        student_origin_hash = candidates.tree_sha256(student_adapter_path)
        student_sft_report_path = student_adapter_path.parent / "run-report.json"
        if not student_sft_report_path.is_file():
            raise FileNotFoundError("MOPD student SFT adapter must remain beside its source run-report.json.")
        student_sft_report = candidates.read_json(student_sft_report_path, "MOPD student SFT run report")
        student_sft_report_hash = sft.sha256_file(student_sft_report_path)
        if (
            student_sft_report.get("status") != "trained_and_scored"
            or student_sft_report.get("target_mode") != "assistant_behavioral_response"
            or student_sft_report.get("artifacts", {}).get("checkpoint_or_adapter_sha256") != student_origin_hash
        ):
            raise ValueError("MOPD student SFT adapter hash/status does not match its source run report.")
        teacher_origins = {
            spec["mopd_lineage"]["source_sft_checkpoint_sha256"] for spec in teachers.values()
        }
        teacher_sft_reports = {
            spec["mopd_lineage"]["source_sft_run_report_sha256"] for spec in teachers.values()
        }
        if teacher_origins != {student_origin_hash} or teacher_sft_reports != {student_sft_report_hash}:
            raise ValueError("Student and all MOPD RL teachers must share the exact same SFT adapter checkpoint hash.")
        teacher_domains: dict[str, list[str]] = {}
        all_teacher_domains: set[str] = set()
        for teacher_id, spec in teachers.items():
            if spec["model_id"] != args.student_model or spec["revision"] != student_revision:
                raise ValueError("MOPD teacher base model/revision must match the student base model/revision.")
            trained_families = set(spec["mopd_lineage"]["trained_challenge_family_ids"])
            routed_families = {family for family, routed_teacher in family_routes.items() if routed_teacher == teacher_id}
            if not routed_families or not routed_families.issubset(trained_families):
                raise ValueError(f"MOPD teacher {teacher_id!r} must have an explicit route supported by its PPO train families.")
            if all_teacher_domains.intersection(trained_families):
                raise ValueError("MOPD PPO teacher training families must be disjoint to preserve per-domain teacher provenance.")
            all_teacher_domains.update(trained_families)
            teacher_domains[teacher_id] = sorted(trained_families)
        mopd_origin = {
            "shared_sft_adapter_sha256": student_origin_hash,
            "shared_sft_run_report_sha256": next(iter(teacher_sft_reports)),
            "teacher_training_families": teacher_domains,
        }

    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model,
        revision=student_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    student_tokenizer.padding_side = "right"
    if student_tokenizer.pad_token_id is None:
        if student_tokenizer.eos_token is None:
            raise ValueError("Student tokenizer has neither pad nor EOS token.")
        student_tokenizer.pad_token = student_tokenizer.eos_token
    assistant_end_id = student_tokenizer.convert_tokens_to_ids(ASSISTANT_END_TOKEN)
    if assistant_end_id in (None, student_tokenizer.unk_token_id):
        raise ValueError(f"Student tokenizer must define {ASSISTANT_END_TOKEN}.")
    stop_token_ids = sorted({int(assistant_end_id), *([int(student_tokenizer.eos_token_id)] if student_tokenizer.eos_token_id is not None else [])})

    student_config = AutoConfig.from_pretrained(
        args.student_model,
        revision=student_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    student_signature = offline.tokenizer_signature(student_tokenizer)
    teacher_preflights: dict[str, dict[str, Any]] = {}
    for teacher_id, spec in teachers.items():
        teacher_tokenizer = AutoTokenizer.from_pretrained(
            spec["model_id"],
            revision=spec["revision"],
            trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
        teacher_tokenizer.padding_side = "right"
        if teacher_tokenizer.pad_token_id is None:
            if teacher_tokenizer.eos_token is None:
                raise ValueError(f"{teacher_id}: tokenizer has neither pad nor EOS token.")
            teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
        offline.assert_tokenizers_compatible(teacher_tokenizer, student_tokenizer)
        teacher_config = AutoConfig.from_pretrained(
            spec["model_id"],
            revision=spec["revision"],
            trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
        teacher_max_id = max(teacher_tokenizer.get_vocab().values())
        student_max_id = max(student_tokenizer.get_vocab().values())
        if teacher_config.vocab_size != student_config.vocab_size or max(teacher_max_id, student_max_id) >= student_config.vocab_size:
            raise ValueError(f"{teacher_id}: model output vocabulary dimensions are incompatible.")
        teacher_preflights[teacher_id] = {
            **spec,
            "config_vocab_size": teacher_config.vocab_size,
            "tokenizer_signature": offline.tokenizer_signature(teacher_tokenizer),
            "status": "exact_tokenizer_and_output_dimension_match",
        }

    rows_by_teacher: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_overlong: list[str] = []
    max_prompt_tokens = 0
    for row in train_rows:
        teacher_id = resolve_teacher_id(row, family_routes, default_teacher_id, teachers)
        prompt_ids = sft.apply_template(student_tokenizer, row["messages"][:-1], add_generation_prompt=True)
        if not prompt_ids:
            raise ValueError(f"{row['sample_id']}: empty prompt tokenization.")
        max_prompt_tokens = max(max_prompt_tokens, len(prompt_ids))
        if len(prompt_ids) + args.max_new_tokens > args.max_seq_length:
            skipped_overlong.append(row["sample_id"])
            continue
        rows_by_teacher[teacher_id].append(row)
    rows_by_teacher = {key: value for key, value in rows_by_teacher.items() if value}
    if not rows_by_teacher:
        raise ValueError("No approved train prompt fits the explicit prompt+completion length contract.")
    active_teacher_ids = sorted(rows_by_teacher)
    if args.distillation_objective in MOPD_OBJECTIVES and set(active_teacher_ids) != set(teachers):
        raise ValueError("MOPD run must route at least one approved train prompt to every configured PPO teacher; use --max-train-prompts=0 or revise the routes.")
    vocab_size = student_config.vocab_size
    valid_token_ids = sorted(set(student_tokenizer.get_vocab().values()))
    valid_vocab_mask = torch.zeros(vocab_size, dtype=torch.bool)
    valid_vocab_mask[valid_token_ids] = True
    valid_vocab_mask_hash = sha256_bytes(valid_vocab_mask.numpy().tobytes())
    one_logits_bytes = args.max_seq_length * vocab_size * 4
    preflight = {
        "format": RUN_FORMAT,
        "preflight_report_type": "onpolicy-distillation-preflight-v0.2",
        "runner_path": str(Path(__file__).resolve()),
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "method": "fresh_student_rollout_" + args.distillation_objective,
        "data": {
            "input_manifest_sha256": manifest["_manifest_sha256"],
            "train_data_sha256": sft.sha256_file(train_path),
            "approved_train_prompts_considered": len(train_rows),
            "prompts_by_teacher": {teacher_id: len(rows) for teacher_id, rows in rows_by_teacher.items()},
            "skipped_overlong_count": len(skipped_overlong),
            "skipped_overlong_sample_ids": skipped_overlong,
            "max_prompt_tokens_observed": max_prompt_tokens,
            "challenge_families": sorted({row["challenge_family_id"] for rows in rows_by_teacher.values() for row in rows}),
        },
        "student": {
            "model_id": args.student_model,
            "revision": student_revision,
            "local_model_sha256": candidates.tree_sha256(Path(args.student_model)) if Path(args.student_model).is_dir() else None,
            "initial_adapter_path": str(args.student_adapter) if args.student_adapter else None,
            "initial_adapter_sha256": candidates.tree_sha256(args.student_adapter) if args.student_adapter else None,
        },
        "teachers": teacher_preflights,
        "teacher_route_config_sha256": route_config_hash,
        "mopd_same_sft_origin": mopd_origin,
        "runtime": runtime,
        "student_tokenizer_signature": student_signature,
        "valid_token_ids": len(valid_token_ids),
        "unmapped_model_output_columns_masked": vocab_size - len(valid_token_ids),
        "valid_vocab_mask_sha256": valid_vocab_mask_hash,
        "objective": {
            "distillation_objective": args.distillation_objective,
            "divergence": args.divergence if args.distillation_objective == "gkd" else None,
            "temperature": args.temperature,
            "student_generated_completion_fraction": 1.0,
            "loss_positions": (
                "sampled completion-token prefixes for full-vocabulary reverse KL plus future-return policy gradient"
                if args.distillation_objective == MINILLM_OBJECTIVE
                else "only sampled assistant completion tokens, including stop token if generated"
            ),
            "loss_normalization": (
                "token mean over actual sampled completion tokens across each optimizer update"
                if args.distillation_objective == "gkd"
                else "trajectory mean; MiniLLM sums token-level gradient contributions within each sampled completion"
            ),
            "mopd_policy_gradient_advantage_clip": args.mopd_advantage_clip if args.distillation_objective == "mopd_policy_gradient" else None,
            "mopd_teacher_top_k": args.mopd_top_k if args.distillation_objective == "mopd_topk" else None,
            "minillm": (
                {
                    "objective": "sequence-level reverse KL policy gradient with full-vocabulary single-step decomposition",
                    "teacher_mix_alpha": args.minillm_teacher_mix_alpha,
                    "importance_weight": "local q(token)/mixture(token) approximation; not the full prefix-product ratio",
                    "policy_ratio_clip": args.minillm_ratio_clip,
                    "length_normalize_future_returns": not args.minillm_no_length_normalization,
                    "pretraining_corpus_lm_regularizer": False,
                    "multi_epoch_replay": False,
                    "trainer_implementation": "project-local branch; no dependency on removed experimental TRL MiniLLMTrainer",
                }
                if args.distillation_objective == MINILLM_OBJECTIVE
                else None
            ),
            "sampling_temperature_separate_from_loss_temperature": args.distillation_objective == "gkd",
            "no_human_response_ce": True,
            "dropout_during_rollout_and_student_scoring": "disabled",
        },
        "rollout": {
            "do_sample": True,
            "temperature": args.rollout_temperature,
            "top_k": args.rollout_top_k,
            "top_p": args.top_p,
            "policy": "teacher_student_token_mixture" if args.distillation_objective == MINILLM_OBJECTIVE and args.minillm_teacher_mix_alpha > 0 else "student_policy",
            "teacher_mix_alpha": args.minillm_teacher_mix_alpha if args.distillation_objective == MINILLM_OBJECTIVE else None,
            "teacher_mixed_sampling_implementation": "per-token full-prefix forwards without KV cache" if args.distillation_objective == MINILLM_OBJECTIVE and args.minillm_teacher_mix_alpha > 0 else None,
            "max_new_tokens": args.max_new_tokens,
            "max_seq_length": args.max_seq_length,
            "prompt_truncation": "none; overlong prompts are skipped and counted",
            "stop_token_ids": stop_token_ids,
        },
        "optimization": {
            "method": args.method,
            "training_device": "cuda",
            "student_dtype": "float32" if args.method == "full" else "float16",
            "teacher_dtype": "float16",
            "cuda_required_for_training": True,
            "learning_rate": args.learning_rate,
            "max_grad_norm": args.max_grad_norm,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_steps": args.max_steps,
            "route_sampling": args.route_sampling,
            "route_block_updates": args.route_block_updates,
            "routing_granularity": "per_student_rollout" if args.distillation_objective in MOPD_OBJECTIVES else "teacher_block_of_optimizer_updates",
            "seed": args.seed,
            "gradient_checkpointing": args.gradient_checkpointing,
            "single_gpu_only": True,
        },
        "memory_lower_bound": {
            "one_fp32_logits_tensor_bytes_at_max_seq_length": one_logits_bytes,
            "note": "Teacher/student logits and objective workspace require several such allocations; top-k MOPD reduces the selected teacher-distribution payload but this local implementation still materializes full logits for normalization. MiniLLM teacher-mixed sampling additionally runs both models at each generated token without KV cache and can be slow. This is not a VRAM peak estimate. Only one teacher is resident at a time.",
        },
        "behavior_evaluation": "not_run; token divergence is not a behavior, safety or task score",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "preflight-report.json", preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0

    device = torch.device("cuda")
    valid_vocab_mask = valid_vocab_mask.to(device)
    random.seed(args.seed)
    randomizer = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    student, student_param_report = load_student(args, student_revision, device)
    student.train()
    trainable_params = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate)

    route_weights = [len(rows_by_teacher[teacher_id]) if args.route_sampling == "proportional" else 1 for teacher_id in active_teacher_ids]
    current_teacher_id: str | None = None
    current_teacher: Any | None = None
    rollout_path = output_dir / "onpolicy-rollouts.jsonl"
    rollout_stream = rollout_path.open("w", encoding="utf-8")
    teacher_stats = {
        teacher_id: {
            "teacher_calls": 0,
            "response_tokens": 0,
            "ended_before_length_cap": 0,
            "objective_weight": 0,
            "assistant_loss_tokens": 0,
            "objective_loss_sum": 0.0,
            "primary_signal_sum": 0.0,
        }
        for teacher_id in active_teacher_ids
    }
    metric_sums: dict[str, float] = {}
    metric_weight_total = 0
    total_tokens = 0
    total_teacher_loads = 0
    teacher_load_seconds = 0.0
    generation_seconds = 0.0
    update_compute_seconds = 0.0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    update_token_counts: list[int] = []
    update_objective_weights: list[int] = []
    started = time.perf_counter()
    update_route_counts: dict[str, int] = {teacher_id: 0 for teacher_id in active_teacher_ids}
    try:
        for update_index in range(args.max_steps):
            if args.distillation_objective in {"gkd", MINILLM_OBJECTIVE}:
                if update_index % args.route_block_updates == 0:
                    teacher_id = randomizer.choices(active_teacher_ids, weights=route_weights, k=1)[0]
                update_route_counts[teacher_id] += 1
            optimizer.zero_grad(set_to_none=True)
            update_token_count = 0
            update_objective_weight = 0
            for micro_index in range(args.gradient_accumulation_steps):
                if args.distillation_objective in MOPD_OBJECTIVES:
                    teacher_id = randomizer.choices(active_teacher_ids, weights=route_weights, k=1)[0]
                    update_route_counts[teacher_id] += 1
                previous_teacher_id = current_teacher_id
                if device.type == "cuda":
                    torch.cuda.synchronize()
                teacher_switch_started = time.perf_counter()
                current_teacher_id, current_teacher = switch_teacher(
                    current_teacher_id, current_teacher, teacher_id, teachers, device, args.local_files_only
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if current_teacher_id != previous_teacher_id:
                    total_teacher_loads += 1
                    teacher_load_seconds += time.perf_counter() - teacher_switch_started
                row = randomizer.choice(rows_by_teacher[teacher_id])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                generation_started = time.perf_counter()
                input_ids, attention_mask, completion_ids, completion_text, ended, prompt_length = rollout(
                    student,
                    student_tokenizer,
                    row,
                    args,
                    device,
                    stop_token_ids,
                    teacher_model=current_teacher if args.distillation_objective == MINILLM_OBJECTIVE else None,
                    teacher_mix_alpha=args.minillm_teacher_mix_alpha if args.distillation_objective == MINILLM_OBJECTIVE else 0.0,
                    valid_vocab_mask=valid_vocab_mask if args.distillation_objective == MINILLM_OBJECTIVE else None,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                generation_seconds += time.perf_counter() - generation_started
                update_compute_started = time.perf_counter()
                with dropout_disabled(student):
                    loss, metrics, token_count = distillation_loss(
                        current_teacher,
                        student,
                        input_ids,
                        attention_mask,
                        prompt_length,
                        args.temperature,
                        args.distillation_objective,
                        args.divergence,
                        valid_vocab_mask,
                        args.mopd_advantage_clip,
                        args.mopd_top_k,
                args.minillm_teacher_mix_alpha,
                not args.minillm_no_length_normalization,
                args.minillm_ratio_clip,
                    )
                    loss_weight = token_count if args.distillation_objective == "gkd" else 1
                    (loss * loss_weight).backward()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                update_compute_seconds += time.perf_counter() - update_compute_started
                for key, value in metrics.items():
                    metric_sums[key] = metric_sums.get(key, 0.0) + value * loss_weight
                metric_weight_total += loss_weight
                total_tokens += token_count
                update_token_count += token_count
                update_objective_weight += loss_weight
                stats = teacher_stats[teacher_id]
                stats["teacher_calls"] += 1
                stats["response_tokens"] += len(completion_ids)
                stats["ended_before_length_cap"] += int(ended)
                stats["objective_weight"] += loss_weight
                stats["assistant_loss_tokens"] += token_count
                stats["objective_loss_sum"] += metrics["loss"] * loss_weight
                stats["primary_signal_sum"] += metrics["primary_signal"] * loss_weight
                rollout_record = {
                    "sample_id": row["sample_id"],
                    "challenge_family_id": row["challenge_family_id"],
                    "source_item_sha256": row["source_item_sha256"],
                    "prompt_sha256": candidates.stable_hash(row["messages"][:-1]),
                    "teacher_id": teacher_id,
                    "teacher_model_id": teachers[teacher_id]["model_id"],
                    "teacher_revision": teachers[teacher_id]["revision"],
                    "teacher_adapter_sha256": teachers[teacher_id].get("adapter_sha256"),
                    "student_model_id": args.student_model,
                    "student_revision": student_revision,
                    "student_adapter_sha256": student_param_report["initial_adapter_sha256"],
                    "sampling_policy": "teacher_student_token_mixture" if args.distillation_objective == MINILLM_OBJECTIVE and args.minillm_teacher_mix_alpha > 0 else "student_policy",
                    "teacher_mix_alpha": args.minillm_teacher_mix_alpha if args.distillation_objective == MINILLM_OBJECTIVE else None,
                    "update": update_index + 1,
                    "microbatch": micro_index + 1,
                    "prompt_length": prompt_length,
                    "completion_token_ids": completion_ids,
                    "completion_token_ids_sha256": sha256_bytes(json.dumps(completion_ids, separators=(",", ":")).encode("ascii")),
                    "completion_text": completion_text,
                    "completion_tokens": len(completion_ids),
                    "ended_before_length_cap": ended,
                    "distillation_objective": args.distillation_objective,
                    "objective_metrics": metrics,
                }
                rollout_stream.write(json.dumps(rollout_record, ensure_ascii=False, sort_keys=True) + "\n")
                rollout_stream.flush()
                del input_ids, attention_mask, loss
            if update_token_count < 1:
                raise RuntimeError("An optimizer update must contain at least one generated completion token.")
            for parameter in trainable_params:
                if parameter.grad is not None:
                    parameter.grad.div_(update_objective_weight)
            update_token_counts.append(update_token_count)
            update_objective_weights.append(update_objective_weight)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).detach().cpu())
            grad_norm_sum += grad_norm
            grad_norm_max = max(grad_norm_max, grad_norm)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if (update_index + 1) % 10 == 0 or update_index + 1 == args.max_steps:
                print(json.dumps({"update": update_index + 1, "teacher_id": teacher_id, "mean_objective_loss": metric_sums.get("loss", 0.0) / max(metric_weight_total, 1)}, ensure_ascii=False))
    finally:
        rollout_stream.close()

    if current_teacher is not None:
        del current_teacher
        if device.type == "cuda":
            torch.cuda.empty_cache()
    checkpoint_path: Path
    if args.method == "lora":
        checkpoint_path = output_dir / "adapter"
        student.save_pretrained(checkpoint_path, safe_serialization=True)
        write_json(
            checkpoint_path / "adapter_run_config.json",
            {
                "method": "lora",
                "training_objective": "fresh_student_rollout_" + args.distillation_objective,
                "base_model_name_or_path": args.student_model,
                "base_revision": student_revision,
                "initial_adapter_sha256": student_param_report["initial_adapter_sha256"],
                "input_manifest_sha256": manifest["_manifest_sha256"],
                "teacher_route_config_sha256": route_config_hash,
                "distillation_objective": args.distillation_objective,
                "divergence": args.divergence if args.distillation_objective == "gkd" else None,
                "temperature": args.temperature,
                "mopd_advantage_clip": args.mopd_advantage_clip if args.distillation_objective == "mopd_policy_gradient" else None,
                "mopd_top_k": args.mopd_top_k if args.distillation_objective == "mopd_topk" else None,
                "minillm_teacher_mix_alpha": args.minillm_teacher_mix_alpha if args.distillation_objective == MINILLM_OBJECTIVE else None,
                "minillm_ratio_clip": args.minillm_ratio_clip if args.distillation_objective == MINILLM_OBJECTIVE else None,
                "minillm_length_normalize_returns": (not args.minillm_no_length_normalization) if args.distillation_objective == MINILLM_OBJECTIVE else None,
                "target_modules": args.lora_targets if args.student_adapter is None else "inherited from initial adapter",
                "target_mode": "assistant_behavioral_response",
            },
        )
    else:
        checkpoint_path = output_dir / "student-checkpoint"
        student.save_pretrained(checkpoint_path, safe_serialization=True)
        student_tokenizer.save_pretrained(checkpoint_path)
    run_report = {
        **preflight,
        "status": "training_completed",
        "updates": args.max_steps,
        "student_parameters": student_param_report,
        "teacher_load_count": total_teacher_loads,
        "teacher_routed_update_or_trajectory_counts": update_route_counts,
        "teacher_statistics": {
            teacher_id: {
                **stats,
                "mean_objective_loss": stats["objective_loss_sum"] / max(stats["objective_weight"], 1),
                "mean_primary_signal": stats["primary_signal_sum"] / max(stats["objective_weight"], 1),
                "termination_fraction": stats["ended_before_length_cap"] / max(stats["teacher_calls"], 1),
            }
            for teacher_id, stats in teacher_stats.items()
        },
        "rollouts": {
            "file": rollout_path.name,
            "sha256": sft.sha256_file(rollout_path),
            "teacher_calls": sum(stats["teacher_calls"] for stats in teacher_stats.values()),
            "response_tokens": sum(stats["response_tokens"] for stats in teacher_stats.values()),
            "assistant_loss_tokens": total_tokens,
            "completion_loss_tokens_per_optimizer_update": update_token_counts,
            "objective_aggregation_weights_per_optimizer_update": update_objective_weights,
            "objective_aggregation_unit": "completion_tokens" if args.distillation_objective == "gkd" else "student_rollout_trajectories",
        },
        "train_objective_metrics": {
            **{key: value / max(metric_weight_total, 1) for key, value in metric_sums.items()},
            "aggregation_unit": "completion_tokens" if args.distillation_objective == "gkd" else "student_rollout_trajectories",
            "aggregation_weight": metric_weight_total,
        },
        "optimization_result": {
            "mean_gradient_norm": grad_norm_sum / max(args.max_steps, 1),
            "max_gradient_norm": grad_norm_max,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "teacher_load_seconds": round(teacher_load_seconds, 3),
            "student_generation_seconds": round(generation_seconds, 3),
            "teacher_student_scoring_and_backward_seconds": round(update_compute_seconds, 3),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        },
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": candidates.tree_sha256(checkpoint_path),
        "behavior_evaluation": "not_run; evaluate the saved candidate with the shared blind dev rubric before promotion",
    }
    if args.distillation_objective == "gkd":
        run_report["train_token_metrics"] = {
            key: value / max(metric_weight_total, 1) for key, value in metric_sums.items()
        }
    write_json(output_dir / "run-report.json", run_report)
    print(json.dumps({"status": run_report["status"], "updates": args.max_steps, "mean_objective_loss": run_report["train_objective_metrics"]["loss"], "checkpoint": str(checkpoint_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
