#!/usr/bin/env python3
"""Preflight and run a small LoRA SFT branch on approved support screenshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
import trl
import peft
import datasets
import PIL
from datasets import Dataset
from PIL import Image
from peft import LoraConfig
from transformers import AutoProcessor
from trl import SFTConfig, SFTTrainer


SCRIPT_VERSION = "0.1.0"
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
MIN_IMAGE_PIXELS = 224 * 224
MAX_IMAGE_PIXELS = 1024 * 1024
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "trl": "1.19.0",
    "peft": "0.22.0",
    "datasets": "4.6.0",
    "Pillow": "12.1.0",
}
REPO_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(file_path.relative_to(path).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(file_path)))
    return digest.hexdigest()


def require_external(path: Path, *, create: bool = False) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"data, checkpoints and reports must stay outside the repository: {REPO_ROOT}")
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def read_jsonl(path: Path, expected_split: str) -> list[dict[str, Any]]:
    path = require_external(path)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or sample_id in seen_ids:
                raise ValueError(f"missing or duplicate sample_id at {path}:{line_number}")
            seen_ids.add(sample_id)
            if row.get("split") != expected_split or row.get("label_status") != "human_approved":
                raise ValueError(f"{sample_id} is not an approved {expected_split} record")
            if row.get("source_type") != "synthetic_manual":
                raise ValueError(f"{sample_id} has an unsupported source_type")
            for field in ("question", "target", "system_policy", "image_path", "image_sha256"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{sample_id} is missing {field}")
            image_path = require_external(Path(row["image_path"]))
            if not image_path.is_file() or sha256_file(image_path) != row["image_sha256"]:
                raise ValueError(f"image missing or changed for {sample_id}")
            with Image.open(image_path) as image:
                image.verify()
            rows.append(row)
    if not rows:
        raise ValueError(f"no approved rows in {path}")
    return rows


def dataset_rows(rows: list[dict[str, Any]]) -> Dataset:
    prepared: list[dict[str, Any]] = []
    for row in rows:
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB").copy()
        prompt = [
            {"role": "system", "content": row["system_policy"]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": row["question"]},
                ],
            },
        ]
        completion = [{"role": "assistant", "content": row["target"]}]
        prepared.append({"prompt": prompt, "completion": completion, "images": [image]})
    return Dataset.from_list(prepared)


def check_versions() -> dict[str, str]:
    actual = {
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "Pillow": PIL.__version__,
    }
    mismatches = {key: (expected, actual[key]) for key, expected in EXPECTED_VERSIONS.items() if actual[key] != expected}
    if mismatches:
        detail = ", ".join(f"{name}: expected {want}, got {got}" for name, (want, got) in mismatches.items())
        raise RuntimeError(f"dependency pin mismatch: {detail}")
    return actual


def processor_preflight(rows: list[dict[str, Any]], output: Path) -> dict[str, Any]:
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        min_pixels=MIN_IMAGE_PIXELS,
        max_pixels=MAX_IMAGE_PIXELS,
    )
    sample_reports: list[dict[str, Any]] = []
    max_sequence_length = 0
    for row in rows:
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB").copy()
        messages = [
            {"role": "system", "content": row["system_policy"]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": row["question"]}]},
        ]
        encoded = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        sequence_length = int(encoded["input_ids"].shape[-1])
        max_sequence_length = max(max_sequence_length, sequence_length)
        sample_reports.append(
            {
                "sample_id": row["sample_id"],
                "image_sha256": row["image_sha256"],
                "image_size": list(image.size),
                "input_token_count": sequence_length,
                "pixel_values_shape": list(encoded["pixel_values"].shape) if "pixel_values" in encoded else None,
                "image_grid_thw": encoded["image_grid_thw"].tolist() if "image_grid_thw" in encoded else None,
            }
        )
    report = {
        "report_version": "multimodal-sft-preflight-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "processor_preflight_only",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "python": platform.python_version(),
        "dependencies": check_versions(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "train_count": sum(1 for row in rows if row["split"] == "train"),
        "sample_count": len(rows),
        "max_input_token_count": max_sequence_length,
        "processor_image_pixel_budget": {"min_pixels": MIN_IMAGE_PIXELS, "max_pixels": MAX_IMAGE_PIXELS},
        "samples": sample_reports,
        "warning": "Processor success does not verify model loading, training memory, target quality, or visual grounding.",
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "sample_count": len(rows), "max_input_token_count": max_sequence_length, "report": str(output)}, ensure_ascii=False))
    return report


def lora_injection_report(model: Any) -> dict[str, Any]:
    parameter_names = [name for name, _ in model.named_parameters()]
    adapter_modules = sorted(
        {
            name.split(".lora_A.", 1)[0].split(".lora_B.", 1)[0]
            for name in parameter_names
            if ".lora_A." in name or ".lora_B." in name
        }
    )
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    if not adapter_modules or trainable_parameters <= 0:
        raise RuntimeError("LoRA injection produced no adapter modules or trainable parameters")
    return {
        "adapter_module_names": adapter_modules,
        "adapter_module_count": len(adapter_modules),
        "trainable_parameter_count": trainable_parameters,
        "total_parameter_count": total_parameters,
        "trainable_fraction": trainable_parameters / total_parameters if total_parameters else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True, help="Approved external train.jsonl")
    parser.add_argument("--dev-file", type=Path, required=True, help="Approved external dev.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="External report/checkpoint directory")
    parser.add_argument("--max-steps", type=int, default=30, help="Short pilot run; not a production training budget")
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--preflight-only", action="store_true", help="Load processor and inspect train/dev images without loading model weights")
    args = parser.parse_args()
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    output_dir = require_external(args.output_dir, create=True)
    train_rows = read_jsonl(args.train_file, "train")
    dev_rows = read_jsonl(args.dev_file, "dev")
    train_families = {row["challenge_family_id"] for row in train_rows}
    dev_families = {row["challenge_family_id"] for row in dev_rows}
    if train_families & dev_families:
        raise ValueError(f"train/dev family overlap: {sorted(train_families & dev_families)}")
    versions = check_versions()
    if args.preflight_only:
        processor_preflight(train_rows + dev_rows, output_dir / "processor-preflight.json")
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("training requires a CUDA device; use --preflight-only for data/processor inspection")

    train_dataset = dataset_rows(train_rows)
    dev_dataset = dataset_rows(dev_rows)
    training_args = SFTConfig(
        output_dir=str(output_dir / "trainer-output"),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        logging_steps=1,
        save_steps=10,
        eval_steps=10,
        save_strategy="steps",
        eval_strategy="steps",
        save_total_limit=2,
        max_length=None,
        completion_only_loss=True,
        packing=False,
        fp16=True,
        bf16=False,
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        model_init_kwargs={
            "revision": MODEL_REVISION,
            "dtype": torch.float16,
            "attn_implementation": "sdpa",
        },
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        min_pixels=MIN_IMAGE_PIXELS,
        max_pixels=MAX_IMAGE_PIXELS,
    )
    trainer = SFTTrainer(
        model=MODEL_ID,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=processor,
        peft_config=lora,
    )
    injection_report = lora_injection_report(trainer.model)
    (output_dir / "lora-injection-report.json").write_text(
        json.dumps(
            {
                "report_version": "multimodal-lora-injection-v0.1",
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "requested_target_modules": lora.target_modules,
                **injection_report,
                "warning": "Inspect actual module paths before interpreting this run as language-only or vision-adapted.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    torch.cuda.reset_peak_memory_stats()
    started_at = datetime.now(timezone.utc)
    train_result = trainer.train()
    finished_at = datetime.now(timezone.utc)
    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(adapter_dir)
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    report = {
        "report_version": "multimodal-sft-run-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "training_completed",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "method": "LoRA SFT",
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.05,
            "requested_target_modules": lora.target_modules,
            **injection_report,
        },
        "dtype": "float16",
        "attention_implementation": "sdpa",
        "max_length": None,
        "processor_image_pixel_budget": {"min_pixels": MIN_IMAGE_PIXELS, "max_pixels": MAX_IMAGE_PIXELS},
        "completion_only_loss": True,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "train_file_sha256": sha256_file(args.train_file.resolve()),
        "dev_file_sha256": sha256_file(args.dev_file.resolve()),
        "train_manifest_count": len(train_rows),
        "dev_manifest_count": len(dev_rows),
        "train_family_count": len(train_families),
        "dev_family_count": len(dev_families),
        "dependencies": versions,
        "torch": torch.__version__,
        "cuda_device": properties.name,
        "cuda_compute_capability": list(torch.cuda.get_device_capability(device)),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "train_metrics": train_result.metrics,
        "trainer_log_history": trainer.state.log_history,
        "adapter_tree_sha256": tree_sha256(adapter_dir),
        "adapter_dir": str(adapter_dir),
        "warning": "A short synthetic pilot verifies an execution path only; it is not evidence of generalization or safety.",
    }
    report_path = output_dir / "run-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "adapter_tree_sha256": report["adapter_tree_sha256"], "report": str(report_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
