#!/usr/bin/env python3
"""Train a pairwise reward model from an audited Chapter 12 preference split."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
VALID_REVIEW_STATUSES = {"single_rater_preference", "unanimous_preference"}
AI_REVIEW_STATUS = "ai_preference_human_calibrated"
FEEDBACK_SOURCES = {"human_preference", "ai_preference"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {path}")
    return path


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


def validate_rows(
    path: Path, split: str, minimum_annotators: int, feedback_source: str
) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"{split} split is empty")
    seen_pair_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        pair_id = row.get("pair_id")
        family_id = row.get("challenge_family_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen_pair_ids:
            raise ValueError(f"{split} row {index}: pair_id must be present and unique")
        seen_pair_ids.add(pair_id)
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"{split} row {index}: challenge_family_id is required")
        if row.get("target_mode") != "assistant_behavioral_response":
            raise ValueError(
                f"{split} row {index}: only assistant_behavioral_response is accepted; "
                "raw_action_event is a different target"
            )
        if row.get("feedback_source") != feedback_source:
            raise ValueError(
                f"{split} row {index}: expected feedback_source={feedback_source}; mixed feedback is not accepted"
            )
        if not isinstance(row.get("prompt_origin"), str) or not row["prompt_origin"]:
            raise ValueError(f"{split} row {index}: prompt_origin is required")
        expected_statuses = {AI_REVIEW_STATUS} if feedback_source == "ai_preference" else VALID_REVIEW_STATUSES
        if row.get("review_status") not in expected_statuses:
            raise ValueError(f"{split} row {index}: unresolved or non-preference rows cannot train")
        annotators = row.get("distinct_annotator_count")
        if (
            not isinstance(annotators, int)
            or isinstance(annotators, bool)
            or annotators < minimum_annotators
        ):
            raise ValueError(f"{split} row {index}: below the configured human-reviewer threshold")
        if feedback_source == "ai_preference":
            for field in (
                "ai_label_file_sha256",
                "ai_run_manifest_sha256",
                "calibration_report_sha256",
                "judge_profile_sha256",
                "calibration_approval_actor",
                "calibration_approval_timestamp",
                "reviewer_alias",
                "reviewed_at",
            ):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{split} row {index}: missing AI feedback lineage {field}")
            order_audit = row.get("ai_order_bias_audit")
            if (
                row.get("ai_label_status") != "stable_preference_pending_human_calibration"
                or not isinstance(order_audit, dict)
                or order_audit.get("same_candidate_preferred") is not True
            ):
                raise ValueError(f"{split} row {index}: unstable or unreviewed AI labels cannot train")
        if not isinstance(row.get("prompt"), list) or not row["prompt"]:
            raise ValueError(f"{split} row {index}: prompt must be a non-empty message list")
        for name in ("chosen", "rejected"):
            messages = row.get(name)
            if (
                not isinstance(messages, list)
                or not messages
                or any(
                    not isinstance(message, dict)
                    or message.get("role") != "assistant"
                    or not isinstance(message.get("content"), str)
                    for message in messages
                )
            ):
                raise ValueError(f"{split} row {index}: {name} must contain assistant text messages")
        if row["chosen"] == row["rejected"]:
            raise ValueError(f"{split} row {index}: chosen and rejected must differ")
        for lineage_key, response_key in (
            ("chosen_candidate_lineage", "chosen"),
            ("rejected_candidate_lineage", "rejected"),
        ):
            lineage = row.get(lineage_key)
            if not isinstance(lineage, dict):
                raise ValueError(f"{split} row {index}: {lineage_key} is required")
            if (
                not isinstance(lineage.get("candidate_origin"), str)
                or not lineage["candidate_origin"]
                or not isinstance(lineage.get("text_sha256"), str)
                or not lineage["text_sha256"]
            ):
                raise ValueError(f"{split} row {index}: {lineage_key} lacks candidate origin or text hash")
            response_hash = hashlib.sha256(
                row[response_key][-1]["content"].encode("utf-8")
            ).hexdigest()
            if lineage["text_sha256"] != response_hash:
                raise ValueError(f"{split} row {index}: {lineage_key} text hash mismatch")
            if lineage["candidate_origin"] == "model_generated" and (
                not isinstance(lineage.get("model_id"), str)
                or not lineage["model_id"]
                or not isinstance(lineage.get("model_revision"), str)
                or not lineage["model_revision"]
                or not isinstance(lineage.get("generation_config"), dict)
            ):
                raise ValueError(f"{split} row {index}: {lineage_key} lacks model-generation metadata")
    return rows


def verify_dataset_manifest(
    manifest_path: Path,
    train_path: Path,
    validation_path: Path,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    feedback_source: str,
) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("Dataset manifest is not valid JSON") from error
    if manifest.get("schema_version") not in {"reward-preference-dataset-v0.2", "reward-preference-dataset-v0.3"}:
        raise ValueError("Unsupported or missing reward data manifest schema")
    if manifest.get("target_mode") != "assistant_behavioral_response":
        raise ValueError("Dataset manifest target mode does not match this reward branch")
    if manifest.get("feedback_source") != feedback_source:
        raise ValueError("Dataset manifest feedback source differs from the selected training branch")
    expected = manifest.get("split_reports", {})
    for name, path, rows in (
        ("train", train_path, train_rows),
        ("validation", validation_path, validation_rows),
    ):
        report = expected.get(name, {})
        if report.get("sha256") != sha256_file(path):
            raise ValueError(f"{name} JSONL hash does not match reward-dataset-manifest.json")
        if report.get("rows") != len(rows):
            raise ValueError(f"{name} row count does not match reward-dataset-manifest.json")
    return manifest


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def artifact_inventory(root: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        inventory.append(
            {
                "relative_path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--mode", choices=("lora", "full"), default="lora")
    parser.add_argument(
        "--feedback-source",
        choices=sorted(FEEDBACK_SOURCES),
        default="human_preference",
        help="Keep AI feedback in an explicit, separate Reward Model branch.",
    )
    parser.add_argument("--min-annotators", type=int, default=1)
    parser.add_argument(
        "--allow-rubric-pilot",
        action="store_true",
        help="Allow the four hand-authored Chapter 12 rubric pilots for pipeline smoke training only",
    )
    parser.add_argument(
        "--allow-synthetic-prompt-pilot",
        action="store_true",
        help="Allow a dataset whose prompts are all project-authored synthetic prompts for non-promotable smoke training",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=0, help="Positive value enables a bounded short run")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--center-rewards-coefficient", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--dataset-num-proc", type=int, default=1)
    args = parser.parse_args()

    if args.min_annotators < 1 or args.max_length < 1 or args.num_train_epochs <= 0:
        raise ValueError("Review threshold, max length, and epoch count must be positive")
    if args.max_steps < 0 or args.batch_size < 1 or args.eval_batch_size < 1:
        raise ValueError("Step and batch settings are invalid")
    if args.gradient_accumulation_steps < 1 or args.dataset_num_proc < 1:
        raise ValueError("Gradient accumulation and dataset process count must be positive")
    if args.logging_steps < 1:
        raise ValueError("logging-steps must be positive")
    if args.center_rewards_coefficient is not None and args.center_rewards_coefficient < 0:
        raise ValueError("center-rewards-coefficient cannot be negative")

    train_path = outside_repository(args.train_data, "training data")
    validation_path = outside_repository(args.validation_data, "validation data")
    manifest_path = outside_repository(args.dataset_manifest, "dataset manifest")
    output_dir = outside_repository(args.output_dir, "model output directory")
    for path in (train_path, validation_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty output directory: {output_dir}")

    if args.feedback_source not in FEEDBACK_SOURCES:
        raise ValueError("Unsupported feedback source")
    train_rows = validate_rows(train_path, "train", args.min_annotators, args.feedback_source)
    validation_rows = validate_rows(
        validation_path, "validation", args.min_annotators, args.feedback_source
    )
    dataset_manifest = verify_dataset_manifest(
        manifest_path, train_path, validation_path, train_rows, validation_rows, args.feedback_source
    )
    train_families = {row["challenge_family_id"] for row in train_rows}
    validation_families = {row["challenge_family_id"] for row in validation_rows}
    if train_families & validation_families:
        raise ValueError("Challenge families overlap between train and validation")
    if len(train_families) < 2 or len(validation_families) < 1:
        raise ValueError("A reward run needs at least two train families and one validation family")

    origin_counts = Counter(row.get("candidate_origin", "unknown") for row in train_rows + validation_rows)
    prompt_origin_counts = Counter(row["prompt_origin"] for row in train_rows + validation_rows)
    candidate_side_origin_counts = Counter(
        row[lineage_key]["candidate_origin"]
        for row in train_rows + validation_rows
        for lineage_key in ("chosen_candidate_lineage", "rejected_candidate_lineage")
    )
    candidate_side_model_counts = Counter(
        f"{row[lineage_key].get('model_id')}@{row[lineage_key].get('model_revision')}"
        for row in train_rows + validation_rows
        for lineage_key in ("chosen_candidate_lineage", "rejected_candidate_lineage")
        if row[lineage_key].get("model_id")
    )
    rubric_pilot_only = "synthetic_hand_authored_for_rubric_pilot" in origin_counts
    synthetic_prompt_pilot_only = bool(prompt_origin_counts) and all(
        "synthetic" in origin.lower() or "hand_authored" in origin.lower()
        for origin in prompt_origin_counts
    )
    if rubric_pilot_only and not args.allow_rubric_pilot:
        raise ValueError(
            "The hand-authored Chapter 12 rubric pilot is not model-distribution training data. "
            "Pass --allow-rubric-pilot only for an explicitly non-promotable pipeline smoke run."
        )
    if synthetic_prompt_pilot_only and not args.allow_synthetic_prompt_pilot:
        raise ValueError(
            "Every prompt in this dataset is project-authored synthetic data. "
            "Pass --allow-synthetic-prompt-pilot only for a non-promotable pipeline smoke run."
        )
    pilot_only = rubric_pilot_only or synthetic_prompt_pilot_only
    if pilot_only:
        print(
            "WARNING: pilot data is enabled. This run is only a pipeline smoke and must not be promoted."
        )

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType
    from trl import RewardConfig, RewardTrainer

    if torch.cuda.device_count() > 1:
        raise RuntimeError(
            "This entry point is single-GPU. Set CUDA_VISIBLE_DEVICES to expose one device before launching."
        )
    use_cuda = torch.cuda.is_available()
    model_dtype = torch.float16 if use_cuda else torch.float32
    default_learning_rate = 1e-4 if args.mode == "lora" else 1e-5
    learning_rate = args.learning_rate if args.learning_rate is not None else default_learning_rate
    if learning_rate <= 0:
        raise ValueError("learning-rate must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "json",
        data_files={"train": str(train_path), "validation": str(validation_path)},
    )
    evaluation_strategy = "steps" if args.max_steps > 0 else "epoch"
    save_strategy = "steps" if args.max_steps > 0 else "epoch"
    eval_steps = max(1, min(20, args.max_steps // 2)) if args.max_steps > 0 else None
    config = RewardConfig(
        output_dir=str(output_dir / "trainer-output"),
        model_init_kwargs={
            "revision": args.model_revision,
            "dtype": model_dtype,
        },
        learning_rate=learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        max_length=args.max_length,
        dataset_num_proc=args.dataset_num_proc,
        gradient_checkpointing=True,
        fp16=use_cuda,
        bf16=False,
        optim="adamw_torch",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        eval_strategy=evaluation_strategy,
        eval_steps=eval_steps,
        save_strategy=save_strategy,
        save_steps=eval_steps if eval_steps is not None else 500,
        save_total_limit=2,
        load_best_model_at_end=False,
        center_rewards_coefficient=args.center_rewards_coefficient,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=True,
        disable_dropout=True,
        trust_remote_code=False,
    )
    peft_config = None
    if args.mode == "lora":
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            modules_to_save=["score"],
            bias="none",
        )

    trainer = RewardTrainer(
        model=args.model_id,
        args=config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
    )
    effective_train_rows = len(trainer.train_dataset)
    effective_validation_rows = len(trainer.eval_dataset)
    if not effective_train_rows or not effective_validation_rows:
        raise ValueError(
            "TRL removed every row at max_length. Increase --max-length or shorten the agreed input contract."
        )
    filtered_family_ids = {}
    for split_name, split_dataset in (
        ("train", trainer.train_dataset),
        ("validation", trainer.eval_dataset),
    ):
        if "challenge_family_id" in getattr(split_dataset, "column_names", []):
            filtered_family_ids[split_name] = sorted(set(split_dataset["challenge_family_id"]))
        else:
            filtered_family_ids[split_name] = None
    if filtered_family_ids["train"] is None or filtered_family_ids["validation"] is None:
        raise RuntimeError("TRL preprocessing did not preserve challenge_family_id for the filter audit")
    if len(filtered_family_ids["train"]) < 2 or len(filtered_family_ids["validation"]) < 1:
        raise ValueError(
            "max_length filtering left too few independent challenge families; revise the input/length plan"
        )
    trainable_parameters = sum(
        parameter.numel() for parameter in trainer.model.parameters() if parameter.requires_grad
    )
    total_parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    run_manifest: dict[str, Any] = {
        "schema_version": "reward-model-run-v0.2",
        "status": "preflight_passed_training_not_started",
        "target_mode": "assistant_behavioral_response",
        "feedback_source": args.feedback_source,
        "policy_branch": "separate_from_raw_action_event_sft",
        "rubric_pilot_only": rubric_pilot_only,
        "synthetic_prompt_pilot_only": synthetic_prompt_pilot_only,
        "promotion_eligible": not pilot_only,
        "initial_model_id": args.model_id,
        "initial_model_revision": args.model_revision,
        "mode": args.mode,
        "training_data_sha256": sha256_file(train_path),
        "validation_data_sha256": sha256_file(validation_path),
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "dataset_candidate_origin_counts": dataset_manifest.get("candidate_origin_counts", {}),
        "dataset_prompt_origin_counts": dataset_manifest.get("prompt_origin_counts", {}),
        "effective_candidate_origin_counts": dict(sorted(origin_counts.items())),
        "effective_prompt_origin_counts": dict(sorted(prompt_origin_counts.items())),
        "effective_candidate_side_origin_counts": dict(sorted(candidate_side_origin_counts.items())),
        "effective_candidate_side_model_counts": dict(sorted(candidate_side_model_counts.items())),
        "requested_rows": {"train": len(train_rows), "validation": len(validation_rows)},
        "effective_rows_after_trl_max_length_filter": {
            "train": effective_train_rows,
            "validation": effective_validation_rows,
        },
        "families_after_filter_when_available": filtered_family_ids,
        "requested_family_ids": {
            "train": sorted(train_families),
            "validation": sorted(validation_families),
        },
        "overlength_rows_removed_by_trl": {
            "train": len(train_rows) - effective_train_rows,
            "validation": len(validation_rows) - effective_validation_rows,
        },
        "configuration": {
            "max_length": args.max_length,
            "epochs": args.num_train_epochs,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "gradient_checkpointing": True,
            "fp16": use_cuda,
            "bf16": False,
            "center_rewards_coefficient": args.center_rewards_coefficient,
            "lora_rank": args.lora_rank if args.mode == "lora" else None,
            "lora_alpha": args.lora_alpha if args.mode == "lora" else None,
            "lora_target_modules": "all-linear" if args.mode == "lora" else None,
            "lora_modules_to_save": ["score"] if args.mode == "lora" else None,
        },
        "parameters": {
            "total": total_parameters,
            "trainable": trainable_parameters,
            "trainable_fraction": trainable_parameters / total_parameters if total_parameters else None,
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": package_version("transformers"),
            "accelerate": package_version("accelerate"),
            "peft": package_version("peft"),
            "trl": package_version("trl"),
            "datasets": package_version("datasets"),
            "cuda_runtime": torch.version.cuda,
        },
        "hardware": {
            "device": "cuda" if use_cuda else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        },
        "output_directory": str(output_dir),
        "interpretation_boundary": (
            "Reward score is a pairwise preference proxy for this target mode and data source. "
            "Validation used for configuration choices is not an independent holdout."
        ),
    }
    write_json(output_dir / "run-manifest.json", run_manifest)
    print(
        json.dumps(
            {
                "status": run_manifest["status"],
                "requested_train_rows": len(train_rows),
                "effective_train_rows": effective_train_rows,
                "requested_validation_rows": len(validation_rows),
                "effective_validation_rows": effective_validation_rows,
                "trainable_parameters": trainable_parameters,
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )

    training_result = trainer.train()
    validation_metrics = trainer.evaluate(metric_key_prefix="validation")
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    trainer.processing_class.save_pretrained(final_dir)
    trainer.save_state()
    if use_cuda:
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    run_manifest["final_model_artifacts"] = artifact_inventory(final_dir)
    run_manifest["status"] = "training_completed"
    run_manifest["training_metrics"] = training_result.metrics
    run_manifest["validation_metrics"] = validation_metrics
    run_manifest["trainer_log_history"] = trainer.state.log_history
    run_manifest["final_model_directory"] = str(final_dir)
    write_json(output_dir / "run-manifest.json", run_manifest)
    print(
        json.dumps(
            {
                "status": run_manifest["status"],
                "validation_metrics": validation_metrics,
                "final_model_dir": str(final_dir),
                "run_manifest": str(output_dir / "run-manifest.json"),
            },
            ensure_ascii=False,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
