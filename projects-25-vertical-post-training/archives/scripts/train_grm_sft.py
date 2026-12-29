#!/usr/bin/env python3
"""Train a project GRM baseline by assistant-only SFT on human rubric reviews.

This is a small LoRA adaptation, not DeepSeek-GRM's SPCT online RL recipe.
Training inputs, labels, checkpoints and reports must stay outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
TARGET_MODE = "assistant_behavioral_response"
REQUIREMENTS_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-grm.txt"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep GRM {label} outside the repository; use /tmp or a private model/data volume.")
    return resolved


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    return rows


def verify_bundle(input_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != "generative-reward-sft-v0.1":
        raise ValueError("Unexpected GRM data format.")
    if manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("GRM target mode mismatch.")
    if manifest.get("feedback_source") != "human_pointwise_rubric_review":
        raise ValueError("This training entrypoint only accepts human pointwise rubric reviews.")
    if manifest.get("promotion_eligible") is not False:
        raise ValueError("GRM data must remain non-promotion-eligible until independent audit.")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("GRM manifest is missing split_reports.")
    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation"):
        report = reports.get(split)
        if not isinstance(report, dict):
            raise ValueError(f"Missing {split} split report.")
        data_name = report.get("data_file")
        if not isinstance(data_name, str) or Path(data_name).name != data_name:
            raise ValueError(f"Invalid {split} data filename.")
        data_path = input_dir / data_name
        if not data_path.is_file() or sha256_file(data_path) != report.get("data_sha256"):
            raise ValueError(f"{split} data hash mismatch or file missing.")
        rows = read_jsonl(data_path)
        if len(rows) != report.get("rows") or not rows:
            raise ValueError(f"{split} row count mismatch or empty split.")
        ids = {row.get("sample_id") for row in rows}
        families = {row.get("challenge_family_id") for row in rows}
        if ids != set(report.get("sample_ids", [])):
            raise ValueError(f"{split} sample IDs do not match the manifest.")
        if families != set(report.get("challenge_families", [])):
            raise ValueError(f"{split} challenge families do not match the manifest.")
        for row in rows:
            if row.get("target_mode") != TARGET_MODE:
                raise ValueError(f"{split}:{row.get('sample_id')}: unexpected target mode")
            if row.get("review_provenance", {}).get("review_status") != "approved":
                raise ValueError(f"{split}:{row.get('sample_id')}: annotation is not approved")
            if row.get("review_provenance", {}).get("training_authorized") is not True:
                raise ValueError(f"{split}:{row.get('sample_id')}: training authorization is missing")
        split_rows[split] = rows
    train_families = set(reports["train"].get("challenge_families", []))
    validation_families = set(reports["validation"].get("challenge_families", []))
    if train_families & validation_families:
        raise ValueError("Challenge family leakage between train and validation.")
    manifest["_sha256"] = sha256_bytes(manifest_bytes)
    return manifest, split_rows


def resolve_revision(model: str, revision: str | None) -> str | None:
    result = revision
    if result is None and model == DEFAULT_MODEL:
        result = DEFAULT_REVISION
    if result is not None and (
        len(result) != 40 or any(character not in "0123456789abcdef" for character in result)
    ):
        raise ValueError("--revision must be a full lowercase 40-character commit SHA.")
    if result is None and not Path(model).exists():
        raise ValueError("Pass --revision when using an unpinned Hub model.")
    return result


def template_ids(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=False,
    )
    if isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("Expected one conversation from apply_chat_template.")
        encoded = encoded[0]
    return [int(token_id) for token_id in encoded]


class GRMDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> None:
        self.features: list[dict[str, torch.Tensor]] = []
        self.token_count = 0
        self.supervised_token_count = 0
        self.family_ids: set[str] = set()
        for row in rows:
            sample_id = row["sample_id"]
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) < 3
                or not isinstance(messages[-1], dict)
                or messages[-1].get("role") != "assistant"
            ):
                raise ValueError(f"{sample_id}: expected prompt messages followed by an assistant target.")
            prompt_ids = template_ids(tokenizer, messages[:-1], add_generation_prompt=True)
            full_ids = template_ids(tokenizer, messages, add_generation_prompt=False)
            if not prompt_ids or full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(f"{sample_id}: prompt tokens are not a strict prefix; refusing to guess loss mask.")
            if len(full_ids) <= len(prompt_ids):
                raise ValueError(f"{sample_id}: empty target after chat-template rendering.")
            if len(full_ids) > max_length:
                raise ValueError(f"{sample_id}: {len(full_ids)} tokens exceed --max-seq-length={max_length}; no silent truncation.")
            labels = full_ids.copy()
            labels[: len(prompt_ids)] = [-100] * len(prompt_ids)
            if not any(token != -100 for token in labels[1:]):
                raise ValueError(f"{sample_id}: no supervised next-token target remains.")
            self.features.append({"input_ids": torch.tensor(full_ids), "labels": torch.tensor(labels)})
            self.token_count += len(full_ids)
            self.supervised_token_count += sum(token != -100 for token in labels[1:])
            self.family_ids.add(row["challenge_family_id"])

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.features[index]


class GRMCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_length = max(feature["input_ids"].numel() for feature in features)
        input_ids = torch.full((len(features), max_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(features), max_length), dtype=torch.long)
        labels = torch.full((len(features), max_length), -100, dtype=torch.long)
        for index, feature in enumerate(features):
            length = feature["input_ids"].numel()
            input_ids[index, :length] = feature["input_ids"]
            attention_mask[index, :length] = 1
            labels[index, :length] = feature["labels"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Full Hub commit SHA; defaults to the 0.5B Instruct pin.")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = outside_repository(args.input_dir, "input data")
    output_dir = outside_repository(args.output_dir, "training output")
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    if args.max_seq_length < 128 or args.max_steps < 1:
        raise ValueError("--max-seq-length must be >=128 and --max-steps must be positive")
    manifest, rows_by_split = verify_bundle(input_dir)
    revision = resolve_revision(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither pad_token nor eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    train_dataset = GRMDataset(rows_by_split["train"], tokenizer, args.max_seq_length)
    validation_dataset = GRMDataset(rows_by_split["validation"], tokenizer, args.max_seq_length)
    if train_dataset.family_ids & validation_dataset.family_ids:
        raise ValueError("Rendered train and validation sets share challenge families.")
    output_dir.mkdir(parents=True, exist_ok=True)
    preflight = {
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "target_mode": TARGET_MODE,
        "training_method": "LoRA + assistant-only next-token SFT of human rubric outputs",
        "algorithm_boundary": "not SPCT online RL; not actor/GRM shared-role training",
        "input_manifest_sha256": manifest["_sha256"],
        "model": {"id_or_path": args.model, "revision": revision},
        "train": {"rows": len(train_dataset), "families": len(train_dataset.family_ids), "tokens": train_dataset.token_count, "supervised_tokens": train_dataset.supervised_token_count},
        "validation": {"rows": len(validation_dataset), "families": len(validation_dataset.family_ids), "tokens": validation_dataset.token_count, "supervised_tokens": validation_dataset.supervised_token_count},
        "sequence_policy": "reject overlength rows; never silently truncate a reviewed example",
        "promotion_eligible": False,
    }
    (output_dir / "preflight-report.json").write_text(json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0
    if torch.cuda.device_count() > 1:
        raise RuntimeError("This starter runner is single-GPU; expose one card with CUDA_VISIBLE_DEVICES=0.")
    fp16 = torch.cuda.is_available()
    set_seed(args.seed)
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": args.local_files_only,
    }
    if fp16:
        model_kwargs["dtype"] = torch.float16
    model_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    from peft import LoraConfig, TaskType, get_peft_model

    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules="all-linear", bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lora)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    if not 0 < trainable < total:
        raise RuntimeError("Expected LoRA to train a strict subset of model parameters.")
    model_load_seconds = round(time.perf_counter() - model_started, 3)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer-output"),
        do_train=True,
        do_eval=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 20),
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=max(1, min(10, args.max_steps)),
        eval_strategy="steps",
        eval_steps=max(1, args.max_steps // 2),
        save_strategy="steps",
        save_steps=max(1, args.max_steps // 2),
        save_total_limit=2,
        fp16=fp16,
        bf16=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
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
        eval_dataset=validation_dataset,
        data_collator=GRMCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    training_started = time.perf_counter()
    train_result = trainer.train()
    train_seconds = round(time.perf_counter() - training_started, 3)
    validation_metrics = trainer.evaluate()
    final_dir = output_dir / "final"
    if final_dir.exists():
        raise FileExistsError(final_dir)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(final_dir)
    run_manifest = {
        "status": "trained_sft_grm_baseline",
        "training_started": True,
        "target_mode": TARGET_MODE,
        "model": {"base_model": args.model, "base_revision": revision, "adapter": str(final_dir)},
        "method": "LoRA assistant-only next-token SFT on human-authored rubric criteria, evidence and assessments",
        "not_reproduced": ["DeepSeek-GRM SPCT online RL", "DeepSeek-V4 actor/GRM shared-role optimization"],
        "input_manifest_sha256": manifest["_sha256"],
        "train_data_sha256": manifest["split_reports"]["train"]["data_sha256"],
        "validation_data_sha256": manifest["split_reports"]["validation"]["data_sha256"],
        "requested_family_ids": {
            "train": sorted(manifest["split_reports"]["train"]["challenge_families"]),
            "validation": sorted(manifest["split_reports"]["validation"]["challenge_families"]),
        },
        "train_families": sorted(train_dataset.family_ids),
        "validation_families": sorted(validation_dataset.family_ids),
        "max_seq_length": args.max_seq_length,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": "all-linear"},
        "trainable_parameters": trainable,
        "total_parameters": total,
        "dtype": "fp16" if fp16 else "fp32",
        "model_load_seconds": model_load_seconds,
        "train_seconds": train_seconds,
        "train_metrics": train_result.metrics,
        "validation_metrics": validation_metrics,
        "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else None,
        "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3) if torch.cuda.is_available() else None,
        "promotion_eligible": False,
    }
    (final_dir / "grm-run-manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    report_path = output_dir / "run-report.json"
    report_path.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": run_manifest["status"], "report": str(report_path), "final": str(final_dir), "validation_loss": validation_metrics.get("eval_loss"), "promotion_eligible": False}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
