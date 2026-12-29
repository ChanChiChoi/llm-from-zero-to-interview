#!/usr/bin/env python3
"""Train a KTO branch from audited absolute feedback and response SFT."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.19.0",
    "datasets": "4.7.0",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository: {resolved}")
    return resolved


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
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


def validate_messages(value: Any, label: str, roles: set[str]) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty conversational message list")
    for index, message in enumerate(value):
        if (
            not isinstance(message, dict)
            or message.get("role") not in roles
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(f"{label}[{index}] has an invalid role or empty text")


def load_bundle(data_dir: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest_path = data_dir / "kto-dataset-manifest.json"
    manifest = read_json(manifest_path, "KTO dataset manifest")
    if manifest.get("schema_version") != "kto-unpaired-dataset-v0.1":
        raise ValueError("Unsupported KTO dataset schema")
    if manifest.get("status") != "split_from_approved_absolute_judgments":
        raise ValueError("KTO dataset is not marked as split from approved absolute judgments")
    if manifest.get("target_mode") != TARGET_MODE or manifest.get("feedback_source") != "human_absolute_judgment":
        raise ValueError("KTO dataset target mode or feedback source is incompatible")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("KTO dataset manifest lacks split reports")
    splits: dict[str, list[dict[str, Any]]] = {}
    family_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    for split in ("train", "validation"):
        path = data_dir / f"{split}.jsonl"
        report = reports.get(split)
        if not isinstance(report, dict) or report.get("data_sha256") != sha256_file(path):
            raise ValueError(f"{split}.jsonl hash does not match the KTO manifest")
        rows = read_jsonl(path)
        if not rows or len(rows) != report.get("rows"):
            raise ValueError(f"{split} is empty or has a row-count mismatch")
        expected_families = report.get("families")
        if not isinstance(expected_families, list):
            raise ValueError(f"{split} manifest lacks family IDs")
        ids: set[str] = set()
        families: set[str] = set()
        prompts: set[str] = set()
        label_counts = Counter()
        for index, row in enumerate(rows, 1):
            meta = row.get("source_meta")
            if not isinstance(meta, dict):
                raise ValueError(f"{split} row {index}: source_meta is required")
            sample_id = meta.get("sample_id")
            family_id = meta.get("challenge_family_id")
            if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
                raise ValueError(f"{split} row {index}: sample_id must be present and unique")
            ids.add(sample_id)
            if meta.get("target_mode") != TARGET_MODE or meta.get("feedback_source") != "human_absolute_judgment":
                raise ValueError(f"{split}:{sample_id}: target mode or feedback source mismatch")
            if meta.get("review_status") not in {"single_rater_absolute_judgment", "unanimous_absolute_judgment"}:
                raise ValueError(f"{split}:{sample_id}: unresolved absolute labels are not trainable")
            if not isinstance(family_id, str) or family_id not in expected_families:
                raise ValueError(f"{split}:{sample_id}: family ID is missing from manifest")
            if not isinstance(row.get("label"), bool):
                raise ValueError(f"{split}:{sample_id}: label must be a JSON boolean")
            validate_messages(row.get("prompt"), f"{split}:{sample_id} prompt", {"system", "developer", "user"})
            validate_messages(row.get("completion"), f"{split}:{sample_id} completion", {"assistant"})
            prompt_hash = hashlib.sha256(
                json.dumps(row["prompt"], ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            prompts.add(prompt_hash)
            families.add(family_id)
            label_counts[row["label"]] += 1
        if families != set(expected_families):
            raise ValueError(f"{split} family IDs differ from the manifest")
        if set(label_counts) != {True, False}:
            raise ValueError(f"{split} must contain both desirable=True and undesirable=False")
        expected_counts = report.get("label_counts", {})
        if (
            expected_counts.get("desirable_true") != label_counts[True]
            or expected_counts.get("undesirable_false") != label_counts[False]
        ):
            raise ValueError(f"{split} class counts differ from the manifest")
        splits[split] = rows
        family_sets[split] = families
        prompt_sets[split] = prompts
    if family_sets["train"] & family_sets["validation"]:
        raise ValueError("Challenge families leak between KTO train and validation")
    if prompt_sets["train"] & prompt_sets["validation"]:
        raise ValueError("Exact prompts leak between KTO train and validation")
    manifest["_manifest_sha256"] = sha256_file(manifest_path)
    manifest["_manifest_path"] = str(manifest_path)
    return manifest, splits


def validate_sft_start(path: Path) -> dict[str, Any]:
    checkpoint = outside_repository(path, "full assistant-response SFT checkpoint")
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    lineage = read_json(checkpoint / "model_lineage.json", "SFT model lineage")
    if lineage.get("target_mode") != TARGET_MODE or lineage.get("method") != "full":
        raise ValueError("KTO start must be a full assistant_behavioral_response SFT checkpoint")
    base_model = lineage.get("base_model_name_or_path")
    revision = lineage.get("base_revision")
    if not isinstance(base_model, str) or not base_model or not isinstance(revision, str) or not revision:
        raise ValueError("SFT lineage lacks base model ID or revision")
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": tree_sha256(checkpoint),
        "base_model_name_or_path": base_model,
        "base_revision": revision,
        "lineage": lineage,
    }


def check_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {name: (expected, versions[name]) for name, expected in EXPECTED_VERSIONS.items() if versions[name] != expected}
    if mismatches:
        detail = ", ".join(f"{name}: expected {expected}, found {actual}" for name, (expected, actual) in mismatches.items())
        raise RuntimeError(f"Runtime does not match requirements-kto.txt: {detail}")
    return versions


def choose_weights(positive: int, negative: int, desired: float | None, undesired: float | None) -> tuple[float, float, str]:
    if (desired is None) != (undesired is None):
        raise ValueError("Pass both class weights or neither")
    if desired is not None and undesired is not None:
        if desired <= 0 or undesired <= 0:
            raise ValueError("Class weights must be positive")
        return desired, undesired, "explicit"
    ratio = positive / negative
    if ratio < 1:
        return negative / positive, 1.0, "auto_normalized_to_1_to_1"
    if ratio > 4 / 3:
        return 1.0, (3 * positive) / (4 * negative), "auto_normalized_to_4_to_3"
    return 1.0, 1.0, "balanced_default"


def token_audit(tokenizer: Any, rows_by_split: dict[str, list[dict[str, Any]]], max_length: int) -> dict[str, Any]:
    from trl.data_utils import _tokenize, common_prefix_length

    report: dict[str, Any] = {}
    overlength: dict[str, list[str]] = {"train": [], "validation": []}
    boundary_errors: dict[str, list[str]] = {"train": [], "validation": []}
    for split, rows in rows_by_split.items():
        prompt_lengths = []
        completion_lengths = []
        sequence_lengths = []
        for row in rows:
            sample_id = row["source_meta"]["sample_id"]
            prompt_ids = list(_tokenize(tokenizer, row["prompt"], add_generation_prompt=True)["input_ids"])
            full_ids = list(_tokenize(tokenizer, row["prompt"] + row["completion"])["input_ids"])
            shared = common_prefix_length(prompt_ids, full_ids)
            if shared != len(prompt_ids):
                boundary_errors[split].append(sample_id)
            completion_tokens = len(full_ids) - shared
            if completion_tokens < 1:
                raise ValueError(f"{sample_id}: tokenization produced an empty completion")
            sequence_length = shared + completion_tokens
            prompt_lengths.append(shared)
            completion_lengths.append(completion_tokens)
            sequence_lengths.append(sequence_length)
            if sequence_length > max_length:
                overlength[split].append(sample_id)
        report[split] = {
            "rows": len(rows),
            "families": len({row["source_meta"]["challenge_family_id"] for row in rows}),
            "label_counts": {
                "desirable_true": sum(row["label"] is True for row in rows),
                "undesirable_false": sum(row["label"] is False for row in rows),
            },
            "prompt_tokens_max": max(prompt_lengths),
            "completion_tokens_max": max(completion_lengths),
            "combined_sequence_tokens_max": max(sequence_lengths),
            "overlength_rows": len(overlength[split]),
            "prompt_boundary_mismatch_rows": len(boundary_errors[split]),
        }
    report["errors"] = {"overlength": overlength, "prompt_boundary_mismatch": boundary_errors}
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sft-model", type=Path, required=True, help="Full assistant_behavioral_response SFT checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("full", "lora"), default="lora")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--desirable-weight", type=float)
    parser.add_argument("--undesirable-weight", type=float)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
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
        and report.get("preflight_report_type") == "kto-preflight-v1"
        and report.get("runner_path") == str(Path(__file__).resolve())
    )


def main() -> int:
    args = parse_args()
    data_dir = outside_repository(args.data_dir, "KTO data")
    output_dir = outside_repository(args.output_dir, "KTO output")
    sft_start = validate_sft_start(args.sft_model)
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if output_dir.exists() and not only_matching_preflight_report(output_dir):
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if min(
        args.max_length,
        args.max_steps,
        args.eval_steps,
        args.save_steps,
        args.batch_size,
        args.eval_batch_size,
        args.gradient_accumulation_steps,
    ) < 1:
        raise ValueError("Length, step, batch, and accumulation values must be positive")
    if args.batch_size < 2:
        raise ValueError("KTO loss with KL estimation requires per-device batch size > 1")
    if args.eval_batch_size < 2:
        raise ValueError("KTO validation with KL estimation requires per-device eval batch size > 1")
    if args.beta <= 0 or args.learning_rate <= 0:
        raise ValueError("beta and learning rate must be positive")
    if args.method == "lora" and (args.lora_rank < 1 or args.lora_alpha < 1 or not 0 <= args.lora_dropout < 1):
        raise ValueError("Invalid LoRA rank, alpha, or dropout")
    manifest, splits = load_bundle(data_dir)
    if len(splits["train"]) < args.batch_size:
        raise ValueError("KTO train split is smaller than per-device batch size; add reviewed families first")
    if len(splits["validation"]) < args.eval_batch_size:
        raise ValueError("KTO validation split is smaller than --eval-batch-size")
    train_remainder = len(splits["train"]) % args.batch_size
    validation_remainder = len(splits["validation"]) % args.eval_batch_size
    if train_remainder == 1:
        raise ValueError("The final KTO train batch would contain one row; change --batch-size or add reviewed rows")
    if validation_remainder == 1:
        raise ValueError("The final KTO validation batch would contain one row; change --eval-batch-size or add reviewed rows")
    positive = sum(row["label"] is True for row in splits["train"])
    negative = sum(row["label"] is False for row in splits["train"])
    desired_weight, undesired_weight, weighting_policy = choose_weights(
        positive, negative, args.desirable_weight, args.undesirable_weight
    )
    effective_batch = args.batch_size * args.gradient_accumulation_steps
    batch_warnings = []
    if args.batch_size < 4:
        batch_warnings.append("per-device batch is below the TRL v1.19.0 recommendation of 4; gradient accumulation does not enlarge the in-batch KL estimate")
    if 1 < train_remainder < 4:
        batch_warnings.append(
            f"the final train batch has {train_remainder} rows, below the TRL v1.19.0 recommendation of 4"
        )
    if args.eval_batch_size < 4:
        batch_warnings.append(
            "per-device eval batch is below the TRL v1.19.0 recommendation of 4; treat trainer eval metrics as diagnostics"
        )
    if not 16 <= effective_batch <= 128:
        batch_warnings.append("effective batch is outside the TRL v1.19.0 suggested range 16–128")
    versions = check_versions()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        sft_start["checkpoint_path"], local_files_only=args.local_files_only
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("KTO tokenizer needs a pad token or an EOS token that can be used for padding")
        tokenizer.pad_token = tokenizer.eos_token
    sequence_report = token_audit(tokenizer, splits, args.max_length)
    sequence_errors = sequence_report["errors"]
    if any(sequence_errors[kind][split] for kind in sequence_errors for split in ("train", "validation")):
        output_dir.mkdir(parents=True, exist_ok=True)
        rejected = {
            "preflight_report_type": "kto-preflight-v1",
            "runner_path": str(Path(__file__).resolve()),
            "status": "rejected",
            "objective": "kto",
            "method": args.method,
            "data_manifest_sha256": manifest["_manifest_sha256"],
            "sft_artifact_sha256": sft_start["checkpoint_sha256"],
            "sequence_audit": sequence_report,
            "errors": sequence_errors,
        }
        (output_dir / "preflight-report.json").write_text(
            json.dumps(rejected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise ValueError("KTO preflight rejected prompt-boundary mismatch or overlength rows; see preflight-report.json")

    preflight = {
        "preflight_report_type": "kto-preflight-v1",
        "runner_path": str(Path(__file__).resolve()),
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "objective": "kto",
        "method": args.method,
        "target_mode": TARGET_MODE,
        "data_manifest_sha256": manifest["_manifest_sha256"],
        "sft_start": {
            "checkpoint_path": sft_start["checkpoint_path"],
            "checkpoint_sha256": sft_start["checkpoint_sha256"],
            "base_model_name_or_path": sft_start["base_model_name_or_path"],
            "base_revision": sft_start["base_revision"],
        },
        "training_signal": "human absolute desirable/undesirable judgment; not converted from pairwise preference unless each completion received an independent absolute label",
        "train_rows": len(splits["train"]),
        "validation_rows": len(splits["validation"]),
        "train_label_counts": {"desirable_true": positive, "undesirable_false": negative},
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "desirable_weight": desired_weight,
        "undesirable_weight": undesired_weight,
        "weighting_policy": weighting_policy,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": effective_batch,
        "train_rows_in_final_partial_batch": train_remainder,
        "validation_rows_in_final_partial_batch": validation_remainder,
        "train_sampling_strategy": "sequential",
        "batch_warnings": batch_warnings,
        "sequence_audit": sequence_report,
        "package_versions": versions,
        "interpretation_boundary": "Preflight proves data/config compatibility only; it does not prove that training fits the target GPU or improves behavior.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "preflight-report.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.preflight_only:
        print(json.dumps({"status": "preflight_only", "report": str(output_dir / "preflight-report.json")}))
        return 0

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, set_seed
    from trl import KTOConfig, KTOTrainer

    set_seed(args.seed)
    use_fp16 = args.precision == "fp16" or (args.precision == "auto" and torch.cuda.is_available())
    if args.precision == "fp16" and not torch.cuda.is_available():
        raise RuntimeError("--precision fp16 requires CUDA")
    dtype = torch.float16 if use_fp16 else torch.float32
    model_kwargs: dict[str, Any] = {"dtype": dtype, "local_files_only": args.local_files_only}
    policy = AutoModelForCausalLM.from_pretrained(sft_start["checkpoint_path"], **model_kwargs)
    policy.config.use_cache = False
    reference = None
    peft_config = None
    if args.method == "full":
        reference = AutoModelForCausalLM.from_pretrained(sft_start["checkpoint_path"], **model_kwargs)
        reference.config.use_cache = False
    else:
        from peft import LoraConfig, TaskType

        peft_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
    training_rows = [{key: row[key] for key in ("prompt", "completion", "label")} for row in splits["train"]]
    validation_rows = [{key: row[key] for key in ("prompt", "completion", "label")} for row in splits["validation"]]
    train_dataset = Dataset.from_list(training_rows)
    eval_dataset = Dataset.from_list(validation_rows)
    config = KTOConfig(
        output_dir=str(output_dir / "trainer-output"),
        beta=args.beta,
        loss_type="kto",
        desirable_weight=desired_weight,
        undesirable_weight=undesired_weight,
        max_length=args.max_length,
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
        fp16=use_fp16,
        bf16=False,
        train_sampling_strategy="sequential",
        dataloader_drop_last=False,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        load_best_model_at_end=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = KTOTrainer(
        model=policy,
        ref_model=reference,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        train_result = trainer.train()
        eval_metrics = trainer.evaluate()
    except Exception as error:
        failure = {
            "status": "training_failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "objective": "kto",
            "method": args.method,
            "data_manifest_sha256": manifest["_manifest_sha256"],
            "sft_artifact_sha256": sft_start["checkpoint_sha256"],
        }
        (output_dir / "failure-report.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise
    train_seconds = round(time.perf_counter() - started, 3)
    final_dir = output_dir / "final_model"
    if final_dir.exists():
        raise FileExistsError(final_dir)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(final_dir)
    lineage = {
        "target_mode": TARGET_MODE,
        "method": f"kto_{args.method}",
        "objective": "kto",
        "base_model_name_or_path": sft_start["base_model_name_or_path"],
        "base_revision": sft_start["base_revision"],
        "starting_sft_checkpoint_sha256": sft_start["checkpoint_sha256"],
        "kto_dataset_manifest_sha256": manifest["_manifest_sha256"],
        "reference_policy": (
            "separate full copy of the response SFT checkpoint"
            if args.method == "full"
            else "TRL v1.19.0 disables the newly added KTO LoRA adapter to recover the original response SFT policy"
        ),
    }
    (final_dir / "model_lineage.json").write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.method == "lora":
        (final_dir / "kto_adapter_run_config.json").write_text(
            json.dumps(
                {
                    **lineage,
                    "method": "kto_lora",
                    "lora_rank": args.lora_rank,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "target_modules": ["q_proj", "v_proj"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    allocated = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else None
    reserved = round(torch.cuda.max_memory_reserved() / (1024**3), 3) if torch.cuda.is_available() else None
    report = {
        "status": "trained_pending_independent_behavior_review",
        "objective": "kto",
        "method": args.method,
        "target_mode": TARGET_MODE,
        "lineage": lineage,
        "data_manifest_sha256": manifest["_manifest_sha256"],
        "training": {
            "loss_type": "kto",
            "beta": args.beta,
            "desirable_weight": desired_weight,
            "undesirable_weight": undesired_weight,
            "weighting_policy": weighting_policy,
            "learning_rate": args.learning_rate,
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.batch_size,
            "per_device_eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size": effective_batch,
            "train_rows_in_final_partial_batch": train_remainder,
            "validation_rows_in_final_partial_batch": validation_remainder,
            "train_sampling_strategy": "sequential",
            "max_length": args.max_length,
            "precision": "fp16" if use_fp16 else "fp32",
            "train_seconds": train_seconds,
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
            "log_history": trainer.state.log_history,
        },
        "resources": {
            "cuda_available": torch.cuda.is_available(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "peak_allocated_gib": allocated,
            "peak_reserved_gib": reserved,
        },
        "package_versions": versions,
        "final_model_sha256": tree_sha256(final_dir),
        "behavior_review_required": True,
        "batch_warnings": batch_warnings,
        "interpretation_boundary": "KTO training loss and trainer metrics describe optimization on this labeled split; only independent blind behavior review can assess project behavior.",
    }
    (output_dir / "run-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "report": str(output_dir / "run-report.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
