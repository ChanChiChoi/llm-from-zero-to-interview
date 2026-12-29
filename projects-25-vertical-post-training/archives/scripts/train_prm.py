#!/usr/bin/env python3
"""Train a small discriminative process/outcome scorer on approved PRM pilot data."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
PINNED_PACKAGES = {"transformers": "5.27.0", "accelerate": "1.16.0", "peft": "0.22.0"}
DATASET_SCHEMA = "prm-training-data-v0.1"
LABEL_NAMES = {0: "incorrect", 1: "correct"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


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


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository: {resolved}")
    return resolved


def check_packages() -> dict[str, str]:
    actual: dict[str, str] = {}
    for package, expected in PINNED_PACKAGES.items():
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(f"Required package is not installed: {package}=={expected}") from error
        actual[package] = version
        if version != expected:
            raise RuntimeError(f"Expected {package}=={expected}; found {version}")
    return actual


def validate_data(data_dir: Path, supervision: str) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest_path = data_dir / "dataset-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = read_json(manifest_path)
    if (
        manifest.get("schema_version") != DATASET_SCHEMA
        or manifest.get("status") != "approved_synthetic_pilot"
        or manifest.get("synthetic_only") is not True
        or manifest.get("promotion_eligible") is not False
    ):
        raise ValueError("Input manifest is not the approved, non-promotable synthetic PRM pilot")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("Dataset manifest lacks split_reports")
    role_map = manifest.get("family_roles")
    if not isinstance(role_map, dict):
        raise ValueError("Dataset manifest lacks family_roles")

    loaded: dict[str, list[dict[str, Any]]] = {}
    seen_ids: dict[str, set[str]] = {}
    for split in ("train", "dev"):
        key = f"{supervision}_{split}"
        report = reports.get(key)
        if not isinstance(report, dict):
            raise ValueError(f"Dataset manifest lacks {key}")
        filename = report.get("data_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"Invalid {key} data filename")
        path = data_dir / filename
        rows = read_jsonl(path)
        if len(rows) != report.get("rows") or sha256_file(path) != report.get("sha256"):
            raise ValueError(f"{key} file differs from the approved manifest")
        if not rows:
            raise ValueError(f"{key} is empty")
        ids: set[str] = set()
        for index, row in enumerate(rows, start=1):
            if not isinstance(row.get("input_text"), str) or not row["input_text"].strip():
                raise ValueError(f"{key} row {index} has empty input_text")
            if row.get("label") not in {0, 1} or row.get("split") != split or row.get("synthetic") is not True:
                raise ValueError(f"{key} row {index} has invalid label, split, or provenance")
            family = row.get("challenge_family_id")
            if not isinstance(family, str) or not family or role_map.get(family) != split:
                raise ValueError(f"{key} row {index} has a family/split mismatch")
            example_id = row.get("example_id")
            if not isinstance(example_id, str) or not example_id or example_id in ids:
                raise ValueError(f"{key} row {index} has a duplicate or missing example_id")
            ids.add(example_id)
        loaded[split] = rows
        seen_ids[split] = ids
    train_families = {row["challenge_family_id"] for row in loaded["train"]}
    dev_families = {row["challenge_family_id"] for row in loaded["dev"]}
    if train_families & dev_families:
        raise ValueError(f"Train/dev family leakage: {sorted(train_families & dev_families)}")
    if any({row["label"] for row in loaded[split]} != {0, 1} for split in ("train", "dev")):
        raise ValueError("Train and dev must each include both process/outcome labels")
    return manifest, loaded


def model_revision(model_id: str, revision: str | None) -> str | None:
    selected = revision
    if selected is None and model_id == DEFAULT_MODEL_ID:
        selected = DEFAULT_MODEL_REVISION
    if selected is not None and (
        len(selected) != 40 or any(character not in "0123456789abcdef" for character in selected)
    ):
        raise ValueError("--revision must be a full lowercase 40-character commit SHA")
    if selected is None and not Path(model_id).exists():
        raise ValueError("Pass --revision for an unpinned Hub model")
    return selected


def metric_counts(predictions: Any, labels: Any) -> dict[str, float]:
    import numpy as np

    pred = np.asarray(predictions).argmax(axis=-1).astype(int)
    gold = np.asarray(labels).astype(int)
    tp = int(((pred == 1) & (gold == 1)).sum())
    tn = int(((pred == 0) & (gold == 0)).sum())
    fp = int(((pred == 1) & (gold == 0)).sum())
    fn = int(((pred == 0) & (gold == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    negative_recall = tn / max(1, tn + fp)
    return {
        "accuracy": (tp + tn) / max(1, len(gold)),
        "precision_correct": precision,
        "recall_correct": recall,
        "f1_correct": f1,
        "recall_incorrect": negative_recall,
        "balanced_accuracy": (recall + negative_recall) / 2,
    }


def load_tokenized_rows(rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded_rows = []
    token_counts = []
    truncated = 0
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["input_text"]}],
            tokenize=False,
            add_generation_prompt=False,
        )
        full = tokenizer(rendered, add_special_tokens=False, truncation=False)
        ids = full["input_ids"]
        if len(ids) > max_length:
            truncated += 1
            ids = ids[:max_length]
        token_counts.append(len(ids))
        encoded_rows.append({"input_ids": ids, "label": int(row["label"])})
    return encoded_rows, {
        "examples": len(rows),
        "token_count_mean": sum(token_counts) / max(1, len(token_counts)),
        "token_count_max_after_truncation": max(token_counts, default=0),
        "truncated_examples": truncated,
        "truncation_rate": truncated / max(1, len(rows)),
    }


def class_weights(rows: list[dict[str, Any]]) -> list[float]:
    counts = [sum(row["label"] == index for row in rows) for index in (0, 1)]
    if min(counts) == 0:
        raise ValueError("Training split must contain both classes")
    total = sum(counts)
    weights = [total / (2 * count) for count in counts]
    scale = sum(weights) / len(weights)
    return [value / scale for value in weights]


def device_summary(torch: Any) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu"}
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    return {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(device),
        "device_index": device,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_bytes": int(props.total_memory),
    }


def instantiate_model(args: argparse.Namespace, tokenizer: Any, torch: Any) -> tuple[Any, int, int]:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        revision=model_revision(args.model_id, args.revision),
        num_labels=2,
        id2label={0: "incorrect", 1: "correct"},
        label2id={"incorrect": 0, "correct": 1},
        problem_type="single_label_classification",
        pad_token_id=tokenizer.pad_token_id,
        ignore_mismatched_sizes=True,
        torch_dtype=dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if args.training_mode == "lora":
        if not hasattr(model, "score"):
            raise ValueError("Expected a newly initialized 'score' classification head for Qwen sequence classification")
        config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["score"],
        )
        model = get_peft_model(model, config)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    if trainable <= 0:
        raise RuntimeError("No trainable parameters were found")
    if args.training_mode == "lora" and not any(
        "score" in name and parameter.requires_grad for name, parameter in model.named_parameters()
    ):
        raise RuntimeError("The classification head was not made trainable; refusing to train an unsaved/random score head")
    return model, trainable, total


def run(args: argparse.Namespace) -> int:
    data_dir = outside_repository(args.data_dir, "approved PRM data")
    manifest, raw = validate_data(data_dir, args.supervision)
    package_versions = check_packages()
    revision = model_revision(args.model_id, args.revision)
    if args.max_length < 64 or args.max_steps < 0 or args.num_train_epochs <= 0:
        raise ValueError("Invalid max length, max steps, or epoch count")
    if min(args.batch_size, args.eval_batch_size, args.gradient_accumulation_steps) < 1:
        raise ValueError("Batch sizes and gradient accumulation must be positive")
    output_dir = outside_repository(args.output_dir, "PRM run output")
    if not args.preflight_only and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run directory: {output_dir}")

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as error:
        raise RuntimeError("PRM training requires the pinned Transformers, PEFT, Accelerate, and PyTorch packages") from error

    if args.preflight_only:
        result = {
            "status": "data_and_dependency_preflight_passed",
            "supervision": args.supervision,
            "training_mode": args.training_mode,
            "model_id": args.model_id,
            "model_revision": revision,
            "dataset_manifest_sha256": sha256_file(data_dir / "dataset-manifest.json"),
            "train_rows": len(raw["train"]),
            "dev_rows": len(raw["dev"]),
            "train_families": sorted({row["challenge_family_id"] for row in raw["train"]}),
            "dev_families": sorted({row["challenge_family_id"] for row in raw["dev"]}),
            "packages": package_versions,
            "device": device_summary(torch),
            "model_weights_loaded": False,
            "promotion_eligible": False,
        }
        if args.preflight_load_model:
            tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            model, trainable, total = instantiate_model(args, tokenizer, torch)
            result["model_weights_loaded"] = True
            result["trainable_parameters"] = trainable
            result["total_parameters"] = total
            result["lora_score_head_trainable"] = args.training_mode != "lora" or any(
                "score" in name and parameter.requires_grad for name, parameter in model.named_parameters()
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model, trainable_parameters, total_parameters = instantiate_model(args, tokenizer, torch)
    tokenized_train, train_token_report = load_tokenized_rows(raw["train"], tokenizer, args.max_length)
    tokenized_dev, dev_token_report = load_tokenized_rows(raw["dev"], tokenizer, args.max_length)
    if not args.allow_truncation and (train_token_report["truncated_examples"] or dev_token_report["truncated_examples"]):
        raise ValueError("Some examples exceed --max-length; inspect token counts or pass --allow-truncation explicitly")

    class TokenizedDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict[str, Any]:
            item = self.items[index]
            return {"input_ids": item["input_ids"], "labels": item["label"]}

    weights = torch.tensor(class_weights(raw["train"]), dtype=torch.float32)

    class WeightedTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits.float(), labels, weight=weights.to(outputs.logits.device)
            )
            return (loss, outputs) if return_outputs else loss

    def metrics(eval_prediction: Any) -> dict[str, float]:
        return metric_counts(eval_prediction.predictions, eval_prediction.label_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    def collate(features: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.tensor([int(item["labels"]) for item in features], dtype=torch.long)
        model_inputs = [{key: value for key, value in item.items() if key != "labels"} for item in features]
        batch = tokenizer.pad(
            model_inputs,
            padding=True,
            pad_to_multiple_of=8 if torch.cuda.is_available() else None,
            return_tensors="pt",
        )
        batch["labels"] = labels
        return batch

    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer-checkpoints"),
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_correct",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        report_to="none",
        fp16=torch.cuda.is_available(),
        bf16=False,
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=True,
        dataloader_num_workers=0,
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=TokenizedDataset(tokenized_train),
        eval_dataset=TokenizedDataset(tokenized_dev),
        data_collator=collate,
        compute_metrics=metrics,
    )
    start = time.monotonic()
    train_result = trainer.train()
    dev_metrics = trainer.evaluate()
    model_dir = output_dir / "model"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    elapsed = time.monotonic() - start
    if torch.cuda.is_available():
        peak_memory = int(torch.cuda.max_memory_allocated())
        reserved_memory = int(torch.cuda.max_memory_reserved())
    else:
        peak_memory = None
        reserved_memory = None
    report = {
        "schema_version": "prm-training-run-v0.1",
        "status": "completed_non_promotable_synthetic_pilot",
        "supervision": args.supervision,
        "training_mode": args.training_mode,
        "model": {"id_or_path": args.model_id, "revision": revision, "num_labels": 2, "label_names": LABEL_NAMES},
        "dataset": {
            "manifest_sha256": sha256_file(data_dir / "dataset-manifest.json"),
            "approval_sha256": manifest["approval_sha256"],
            "train_rows": len(raw["train"]),
            "dev_rows": len(raw["dev"]),
            "train_families": sorted({row["challenge_family_id"] for row in raw["train"]}),
            "dev_families": sorted({row["challenge_family_id"] for row in raw["dev"]}),
            "class_weights_incorrect_correct": [round(value, 6) for value in class_weights(raw["train"])],
        },
        "tokenization": {"max_length": args.max_length, "train": train_token_report, "dev": dev_token_report},
        "configuration": {
            "learning_rate": args.learning_rate,
            "num_train_epochs": args.num_train_epochs,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "eval_steps": args.eval_steps,
            "seed": args.seed,
            "lora_rank": args.lora_rank if args.training_mode == "lora" else None,
            "lora_alpha": args.lora_alpha if args.training_mode == "lora" else None,
            "lora_dropout": args.lora_dropout if args.training_mode == "lora" else None,
        },
        "parameters": {"trainable": trainable_parameters, "total": total_parameters, "trainable_fraction": trainable_parameters / max(1, total_parameters)},
        "train_metrics": train_result.metrics,
        "dev_metrics": dev_metrics,
        "device": device_summary(torch),
        "runtime_seconds": elapsed,
        "peak_cuda_allocated_bytes": peak_memory,
        "peak_cuda_reserved_bytes": reserved_memory,
        "packages": package_versions,
        "artifacts": {"model_tree_sha256": tree_sha256(model_dir), "model_dir": "model"},
        "promotion_eligible": False,
        "scope_note": "A discriminative sequence-classification adaptation trained on fictional template-generated traces; not a PRM800K reproduction or enterprise-valid scorer.",
    }
    write_json(output_dir / "run-report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--supervision", choices=("process", "outcome"), required=True)
    parser.add_argument("--training-mode", choices=("lora", "full"), default="lora")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision")
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-truncation", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-load-model", action="store_true")
    args = parser.parse_args()
    if args.preflight_load_model and not args.preflight_only:
        parser.error("--preflight-load-model requires --preflight-only")
    if args.eval_steps < 1 or args.logging_steps < 1 or args.lora_rank < 1:
        parser.error("eval/logging intervals and LoRA rank must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
