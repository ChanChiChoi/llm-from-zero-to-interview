#!/usr/bin/env python3
"""Train a student against an offline teacher's full-vocabulary distributions.

The teacher is evaluated on the exact approved prompt/response token sequence;
only assistant next-token positions contribute to KL and hard-target CE. The
teacher is frozen, and all dialogue-bearing inputs and outputs stay outside Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import train_sft_behavioral_response as sft


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEACHER = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_TEACHER_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DEFAULT_STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_STUDENT_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
ASSISTANT_END_TOKEN = "<|im_end|>"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def resolve_revision(model_id: str, requested: str | None, default_model: str, default_revision: str) -> str | None:
    revision = requested
    if revision is None and model_id == default_model:
        revision = default_revision
    if revision is not None and (
        len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError("Hub revisions must be full lowercase 40-character commit SHAs.")
    if revision is None and not Path(model_id).exists():
        raise ValueError("Pass an immutable --*-revision for any unpinned Hub model.")
    return revision


def tokenizer_signature(tokenizer: Any) -> dict[str, Any]:
    vocab = tokenizer.get_vocab()
    vocab_hash = hashlib.sha256(
        json.dumps(vocab, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    if backend_tokenizer is None:
        raise ValueError("Full-vocabulary KD preflight requires a fast tokenizer backend for exact comparison.")
    backend = backend_tokenizer.to_str()
    backend_hash = hashlib.sha256(backend.encode("utf-8")).hexdigest()
    template = tokenizer.chat_template
    template_payload = template if isinstance(template, str) else json.dumps(template, ensure_ascii=False, sort_keys=True, default=str)
    template_hash = hashlib.sha256((template_payload or "").encode("utf-8")).hexdigest()
    special_tokens: dict[str, Any] = {}
    for key, value in tokenizer.special_tokens_map.items():
        special_tokens[key] = [str(item) for item in value] if isinstance(value, (list, tuple)) else str(value)
    return {
        "vocab_size": len(vocab),
        "vocab_sha256": vocab_hash,
        "backend_tokenizer_sha256": backend_hash,
        "chat_template_sha256": template_hash,
        "special_tokens_map": special_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "assistant_end_token_id": tokenizer.convert_tokens_to_ids(ASSISTANT_END_TOKEN),
    }


def assert_tokenizers_compatible(teacher: Any, student: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    teacher_sig = tokenizer_signature(teacher)
    student_sig = tokenizer_signature(student)
    for key in (
        "vocab_size",
        "vocab_sha256",
        "backend_tokenizer_sha256",
        "chat_template_sha256",
        "special_tokens_map",
        "pad_token_id",
        "eos_token_id",
        "assistant_end_token_id",
    ):
        if teacher_sig[key] != student_sig[key]:
            raise ValueError(
                f"Teacher/student tokenizers differ at {key}; full-vocabulary KL is invalid for this pair."
            )
    if teacher_sig["assistant_end_token_id"] in (None, teacher.unk_token_id):
        raise ValueError(f"Tokenizer does not define {ASSISTANT_END_TOKEN}.")
    if not teacher.chat_template or not student.chat_template:
        raise ValueError("Both chat models must expose a chat template.")
    return teacher_sig, student_sig


def load_rows(input_dir: Path, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest, paths = sft.verify_input_manifest(input_dir)
    rows = sft.validate_rows(sft.read_jsonl(paths[split]), split, manifest)
    if not rows:
        raise ValueError(f"{split} split is empty.")
    return manifest, rows


def compare_row_tokenization(
    rows: list[dict[str, Any]], teacher_tokenizer: Any, student_tokenizer: Any
) -> None:
    for row in rows:
        for messages, label in ((row["messages"][:-1], "prompt"), (row["messages"], "full sequence")):
            teacher_ids = sft.apply_template(teacher_tokenizer, messages, add_generation_prompt=label == "prompt")
            student_ids = sft.apply_template(student_tokenizer, messages, add_generation_prompt=label == "prompt")
            if teacher_ids != student_ids:
                raise ValueError(f"{row['sample_id']}: teacher/student {label} token IDs differ.")


def make_student_model(args: argparse.Namespace, revision: str | None, device: torch.device) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, TaskType, get_peft_model

    dtype = torch.float32 if args.method == "full" or device.type != "cuda" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.student_model,
        revision=revision,
        dtype=dtype,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    ).to(device)
    model.config.use_cache = False
    if args.method == "lora":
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
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return model, {"method": args.method, "trainable_parameters": trainable, "total_parameters": total, "lora_targets": args.lora_targets if args.method == "lora" else None}


def batch_losses(
    teacher: Any,
    student: Any,
    batch: dict[str, torch.Tensor],
    valid_vocab_mask: torch.Tensor,
    temperature: float,
    distill_weight: float,
) -> tuple[torch.Tensor, dict[str, float], int]:
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    target_ids = labels[:, 1:]
    token_mask = target_ids.ne(-100)
    token_count = int(token_mask.sum().item())
    if token_count < 1:
        raise ValueError("Batch has no assistant target tokens after causal shift.")
    with torch.no_grad():
        teacher_logits_full = teacher(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
        teacher_logits = teacher_logits_full[token_mask]
        del teacher_logits_full
        teacher_logits = teacher_logits.masked_fill(~valid_vocab_mask, torch.finfo(teacher_logits.dtype).min)
        teacher_log_probs = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
        teacher_probs = teacher_log_probs.exp()
        del teacher_logits, teacher_log_probs
    student_logits_full = student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
    student_logits = student_logits_full[token_mask]
    del student_logits_full
    student_logits = student_logits.masked_fill(~valid_vocab_mask, torch.finfo(student_logits.dtype).min)
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    kl_per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    kl_loss = kl_per_token.mean()
    if distill_weight < 1.0:
        hard_ce = F.cross_entropy(
            student_logits.float(),
            target_ids[token_mask],
        )
    else:
        hard_ce = torch.zeros((), dtype=kl_loss.dtype, device=kl_loss.device)
    total = distill_weight * (temperature**2) * kl_loss + (1.0 - distill_weight) * hard_ce
    metrics = {
        "loss": float(total.detach().cpu()),
        "kl_teacher_to_student": float(kl_loss.detach().cpu()),
        "hard_target_ce": float(hard_ce.detach().cpu()),
    }
    del teacher_probs, student_logits, student_log_probs
    return total, metrics, token_count


def evaluate(
    teacher: Any,
    student: Any,
    dataset: Any,
    collator: Any,
    args: argparse.Namespace,
    device: torch.device,
    valid_vocab_mask: torch.Tensor,
) -> dict[str, Any]:
    teacher.eval()
    student.eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    sums = {"loss": 0.0, "kl_teacher_to_student": 0.0, "hard_target_ce": 0.0}
    tokens = 0
    batches = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if args.eval_limit > 0 and batch_index >= args.eval_limit:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            _loss, metrics, count = batch_losses(teacher, student, batch, valid_vocab_mask, args.temperature, args.distill_weight)
            for key, value in metrics.items():
                sums[key] += value * count
            tokens += count
            batches += 1
    if tokens == 0:
        raise ValueError("No development target tokens were evaluated.")
    student.train()
    return {
        "batches": batches,
        "assistant_target_tokens": tokens,
        "loss": sums["loss"] / tokens,
        "kl_teacher_to_student": sums["kl_teacher_to_student"] / tokens,
        "hard_target_ce": sums["hard_target_ce"] / tokens,
        "split": "dev",
        "selection_note": "Token losses are diagnostics; they are not behavior, policy or safety scores.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER)
    parser.add_argument("--teacher-revision")
    parser.add_argument("--student-model", default=DEFAULT_STUDENT)
    parser.add_argument("--student-revision")
    parser.add_argument("--method", choices=("lora", "full"), default="lora")
    parser.add_argument("--lora-targets", choices=("all-linear", "qv"), default="all-linear")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--distill-weight", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=0, help="Zero evaluates the full dev split.")
    parser.add_argument("--seed", type=int, default=25022)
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
        and report.get("preflight_report_type") == "offline-logit-distillation-preflight-v1"
        and report.get("runner_path") == str(Path(__file__).resolve())
    )


def main() -> int:
    args = parse_args()
    args.gradient_checkpointing = not args.no_gradient_checkpointing
    input_dir = sft.path_outside_repo(args.input_dir, "input")
    output_dir = sft.path_outside_repo(args.output_dir, "output")
    if (
        output_dir.exists()
        and any(output_dir.iterdir())
        and not only_matching_preflight_report(output_dir)
    ):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    if min(args.batch_size, args.gradient_accumulation_steps, args.max_seq_length, args.max_steps, args.epochs, args.lora_rank, args.lora_alpha) < 1:
        raise ValueError("Batch, sequence, optimizer and epoch limits must be positive.")
    if args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.temperature <= 0 or not 0 < args.distill_weight <= 1:
        raise ValueError("Learning rate/temperature must be positive and distill weight must be in (0, 1].")
    if not 0 <= args.lora_dropout < 1:
        raise ValueError("LoRA dropout must be in [0, 1).")
    teacher_revision = resolve_revision(args.teacher_model, args.teacher_revision, DEFAULT_TEACHER, DEFAULT_TEACHER_REVISION)
    student_revision = resolve_revision(args.student_model, args.student_revision, DEFAULT_STUDENT, DEFAULT_STUDENT_REVISION)
    if torch.cuda.device_count() > 1:
        raise RuntimeError("This runner is single-GPU; expose one device with CUDA_VISIBLE_DEVICES before launch.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest, train_rows = load_rows(input_dir, "train")
    _dev_manifest, dev_rows = load_rows(input_dir, "dev")
    train_rows = sft.select_stable_subset(train_rows, args.max_train_samples)
    if not train_rows:
        raise ValueError("Training selection is empty.")
    teacher_tokenizer = AutoTokenizer.from_pretrained(
        args.teacher_model,
        revision=teacher_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model,
        revision=student_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    teacher_tokenizer.padding_side = "right"
    student_tokenizer.padding_side = "right"
    if teacher_tokenizer.pad_token_id is None:
        if teacher_tokenizer.eos_token is None:
            raise ValueError("Teacher tokenizer has neither pad nor EOS token.")
        teacher_tokenizer.pad_token = teacher_tokenizer.eos_token
    if student_tokenizer.pad_token_id is None:
        if student_tokenizer.eos_token is None:
            raise ValueError("Student tokenizer has neither pad nor EOS token.")
        student_tokenizer.pad_token = student_tokenizer.eos_token
    teacher_sig, student_sig = assert_tokenizers_compatible(teacher_tokenizer, student_tokenizer)
    teacher_config = AutoConfig.from_pretrained(
        args.teacher_model,
        revision=teacher_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    student_config = AutoConfig.from_pretrained(
        args.student_model,
        revision=student_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    teacher_max_id = max(teacher_tokenizer.get_vocab().values())
    student_max_id = max(student_tokenizer.get_vocab().values())
    if (
        teacher_config.vocab_size != student_config.vocab_size
        or teacher_max_id >= teacher_config.vocab_size
        or student_max_id >= student_config.vocab_size
    ):
        raise ValueError("Model output vocab dimensions are incompatible with each other or their token IDs.")
    valid_token_ids = set(teacher_tokenizer.get_vocab().values())
    valid_vocab_mask = torch.zeros(teacher_config.vocab_size, dtype=torch.bool)
    valid_vocab_mask[list(valid_token_ids)] = True
    valid_vocab_mask_sha256 = hashlib.sha256(valid_vocab_mask.numpy().tobytes()).hexdigest()
    compare_row_tokenization(train_rows + dev_rows, teacher_tokenizer, student_tokenizer)
    train_dataset = sft.BehavioralResponseDataset(train_rows, student_tokenizer, args.max_seq_length, "assistant_only", False)
    dev_dataset = sft.BehavioralResponseDataset(dev_rows, student_tokenizer, args.max_seq_length, "assistant_only", False)
    vocab_size = teacher_config.vocab_size
    one_logits_tensor_bytes = args.batch_size * args.max_seq_length * vocab_size * 4
    preflight = {
        "preflight_report_type": "offline-logit-distillation-preflight-v1",
        "runner_path": str(Path(__file__).resolve()),
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "method": "offline_full_vocabulary_logit_distillation",
        "student_update": args.method,
        "teacher": {"model_id": args.teacher_model, "revision": teacher_revision},
        "student": {"model_id": args.student_model, "revision": student_revision},
        "input_manifest_sha256": manifest["_manifest_sha256"],
        "train": {"rows": len(train_dataset), "assistant_target_tokens": train_dataset.supervised_token_count, "max_observed_sequence": train_dataset.max_observed_length},
        "dev": {"rows": len(dev_dataset), "assistant_target_tokens": dev_dataset.supervised_token_count, "max_observed_sequence": dev_dataset.max_observed_length},
        "tokenizer_compatibility": {"status": "exact_vocab_backend_template_and_sample_token_ids_match", "teacher": teacher_sig, "student": student_sig, "model_output_vocab_size": teacher_config.vocab_size, "tokenizer_vocab_entry_count_may_be_smaller_than_model_output_vocab": True, "valid_token_id_count": len(valid_token_ids), "unmapped_output_columns_masked": teacher_config.vocab_size - len(valid_token_ids), "valid_token_id_mask_sha256": valid_vocab_mask_sha256},
        "model_config_vocab_sizes": {"teacher": teacher_config.vocab_size, "student": student_config.vocab_size},
        "objective": {"temperature": args.temperature, "teacher_to_student_kl_weight": args.distill_weight, "human_hard_target_ce_weight": 1.0 - args.distill_weight, "assistant_only_mask": True, "causal_shift": "logits[t] predict labels[t+1]", "kl_temperature_multiplier": "T^2"},
        "optimization": {"method": args.method, "learning_rate": args.learning_rate, "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation_steps, "max_steps": args.max_steps, "epochs": args.epochs, "max_train_samples": args.max_train_samples, "max_grad_norm": args.max_grad_norm, "seed": args.seed, "gradient_checkpointing": args.gradient_checkpointing},
        "memory_lower_bound": {"one_fp32_logits_tensor_bytes_at_max_seq_length": one_logits_tensor_bytes, "note": "Teacher and student logits plus softmax/KL workspace require several such tensors; this is not a peak VRAM estimate. Lower sequence length/batch size or use a smaller teacher if preflight/run OOMs."},
        "holdout": {"loaded": False, "selection_used": False},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "preflight-report.json", preflight)
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0

    run_config = {
        "status": "training_started",
        "preflight_report_sha256": sha256_file(output_dir / "preflight-report.json"),
        "teacher_model_id": args.teacher_model,
        "teacher_revision": teacher_revision,
        "student_model_id": args.student_model,
        "student_revision": student_revision,
        "input_manifest_sha256": manifest["_manifest_sha256"],
        "method": args.method,
        "temperature": args.temperature,
        "distill_weight": args.distill_weight,
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_seq_length": args.max_seq_length,
        "max_steps": args.max_steps,
        "epochs": args.epochs,
        "max_train_samples": args.max_train_samples,
        "seed": args.seed,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    write_json(output_dir / "run-config.json", run_config)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dtype_teacher = torch.float16 if device.type == "cuda" else torch.float32
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        revision=teacher_revision,
        dtype=dtype_teacher,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    ).to(device)
    teacher.eval()
    teacher.requires_grad_(False)
    valid_vocab_mask = valid_vocab_mask.to(device)
    student, student_param_report = make_student_model(args, student_revision, device)
    student.train()
    collator = sft.SFTDataCollator(student_tokenizer.pad_token_id)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in student.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    randomizer = random.Random(args.seed)
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    update_steps = 0
    pending_microbatches = 0
    loss_total = 0.0
    kl_total = 0.0
    ce_total = 0.0
    seen_tokens = 0
    microbatches_seen = 0
    gradient_norm_total = 0.0
    gradient_norm_max = 0.0
    train_loader: DataLoader[Any] | None = None
    for epoch in range(args.epochs):
        order = list(range(len(train_dataset)))
        randomizer.shuffle(order)
        train_loader = DataLoader(Subset(train_dataset, order), batch_size=args.batch_size, shuffle=False, collate_fn=collator)
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, metrics, count = batch_losses(teacher, student, batch, valid_vocab_mask, args.temperature, args.distill_weight)
            (loss / args.gradient_accumulation_steps).backward()
            pending_microbatches += 1
            loss_total += metrics["loss"]
            kl_total += metrics["kl_teacher_to_student"]
            ce_total += metrics["hard_target_ce"]
            seen_tokens += count
            microbatches_seen += 1
            if pending_microbatches >= args.gradient_accumulation_steps:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm).detach().cpu())
                gradient_norm_total += grad_norm
                gradient_norm_max = max(gradient_norm_max, grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_steps += 1
                pending_microbatches = 0
                if update_steps >= args.max_steps:
                    break
        if pending_microbatches:
            scale = args.gradient_accumulation_steps / pending_microbatches
            for parameter in student.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(scale)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm).detach().cpu())
            gradient_norm_total += grad_norm
            gradient_norm_max = max(gradient_norm_max, grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_steps += 1
            pending_microbatches = 0
        if update_steps >= args.max_steps:
            break
    if update_steps == 0:
        raise ValueError("No optimizer updates completed.")

    dev_metrics = evaluate(teacher, student, dev_dataset, collator, args, device, valid_vocab_mask)
    checkpoint_path: Path
    if args.method == "lora":
        checkpoint_path = output_dir / "adapter"
        student.save_pretrained(checkpoint_path, safe_serialization=True)
        write_json(
            checkpoint_path / "adapter_run_config.json",
            {
                "method": "lora",
                "training_objective": "offline_full_vocabulary_logit_distillation",
                "target_mode": sft.TARGET_MODE,
                "base_model_name_or_path": args.student_model,
                "base_revision": student_revision,
                "input_manifest_sha256": manifest["_manifest_sha256"],
                "teacher_model_name_or_path": args.teacher_model,
                "teacher_revision": teacher_revision,
                "temperature": args.temperature,
                "distill_weight": args.distill_weight,
                "target_modules": args.lora_targets,
            },
        )
    else:
        checkpoint_path = output_dir / "student-checkpoint"
        student.save_pretrained(checkpoint_path, safe_serialization=True)
        student_tokenizer.save_pretrained(checkpoint_path)
    run_report = {
        **preflight,
        "status": "training_completed",
        "updates": update_steps,
        "epochs_requested": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "student_parameters": student_param_report,
        "gradient_norm": {"mean_preclip_norm": gradient_norm_total / max(1, update_steps), "max_preclip_norm": gradient_norm_max, "clip_limit": args.max_grad_norm},
        "train_average_per_microbatch": {
            "loss": loss_total / max(1, microbatches_seen),
            "kl_teacher_to_student": kl_total / max(1, microbatches_seen),
            "hard_target_ce": ce_total / max(1, microbatches_seen),
            "assistant_target_tokens_seen": seen_tokens,
        },
        "dev_token_losses": dev_metrics,
        "checkpoint": str(checkpoint_path.resolve()),
        "training_elapsed_seconds": round(time.perf_counter() - started, 3),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "peft_version": __import__("peft").__version__,
        "device": str(device),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "behavior_score": None,
        "holdout_used": False,
    }
    write_json(output_dir / "run-report.json", run_report)
    print(json.dumps({"status": run_report["status"], "updates": update_steps, "dev_kl": dev_metrics["kl_teacher_to_student"], "checkpoint": str(checkpoint_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
