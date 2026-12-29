#!/usr/bin/env python3
"""Train a DPO or IPO branch from audited pairwise preferences and response SFT."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from cuda_oom_reporting import (
    begin_cuda_oom_tracking,
    capture_cuda_ooms,
    mark_cuda_peak_stats_reset,
    set_cuda_oom_phase,
    update_cuda_oom_context,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
TARGET_MODE = "assistant_behavioral_response"
SUPPORTED_TARGET_MODES = {"assistant_behavioral_response", "public_consumer_response"}
VALID_REVIEW_STATUSES = {"single_rater_preference", "unanimous_preference"}
AI_REVIEW_STATUS = "ai_preference_human_calibrated"
FEEDBACK_SOURCES = {"human_preference", "ai_preference"}
OBJECTIVE_LOSS_TYPES = {"dpo": "sigmoid", "ipo": "ipo"}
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


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def outside_repository(value: Path, label: str) -> Path:
    resolved = value.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository: {resolved}")
    return resolved


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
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


def validate_messages(value: Any, label: str, allowed_roles: set[str]) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty message list")
    for index, message in enumerate(value):
        if (
            not isinstance(message, dict)
            or message.get("role") not in allowed_roles
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(f"{label}[{index}] has an invalid role or empty text content")


def validate_preference_row(
    row: dict[str, Any], split: str, index: int, minimum_annotators: int, feedback_source: str
) -> tuple[str, str, str]:
    pair_id = row.get("pair_id")
    family_id = row.get("challenge_family_id")
    if not isinstance(pair_id, str) or not pair_id:
        raise ValueError(f"{split} row {index}: pair_id is required")
    if not isinstance(family_id, str) or not family_id:
        raise ValueError(f"{split}:{pair_id}: challenge_family_id is required")
    if row.get("target_mode") != TARGET_MODE:
        raise ValueError(f"{split}:{pair_id}: expected target_mode={TARGET_MODE}")
    if TARGET_MODE == "public_consumer_response":
        if row.get("public_surface") != "global_self_service":
            raise ValueError(f"{split}:{pair_id}: public-consumer DPO requires global_self_service")
        language = row.get("language")
        locale = row.get("locale")
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"{split}:{pair_id}: public-consumer DPO requires language")
        if not isinstance(locale, str) or not locale.strip():
            raise ValueError(f"{split}:{pair_id}: public-consumer DPO requires locale")
        requires_language_review = row.get("requires_qualified_language_review")
        if not isinstance(requires_language_review, bool):
            raise ValueError(f"{split}:{pair_id}: public-consumer DPO requires language-review lineage")
        if requires_language_review:
            prompt_review = row.get("prompt_language_review")
            pair_reviews = row.get("pairwise_language_reviews")
            if (
                not isinstance(prompt_review, dict)
                or prompt_review.get("language_review_qualified") is not True
                or prompt_review.get("language") != language
                or prompt_review.get("locale") != locale
                or not isinstance(pair_reviews, list)
                or len(pair_reviews) < minimum_annotators
                or any(
                    not isinstance(review, dict)
                    or review.get("language_review_qualified") is not True
                    or review.get("language") != language
                    or review.get("locale") != locale
                    for review in pair_reviews
                )
            ):
                raise ValueError(
                    f"{split}:{pair_id}: public-consumer DPO requires qualified prompt and pairwise language review"
                )
    if row.get("feedback_source") != feedback_source:
        raise ValueError(f"{split}:{pair_id}: expected feedback_source={feedback_source}")
    allowed_statuses = {AI_REVIEW_STATUS} if feedback_source == "ai_preference" else VALID_REVIEW_STATUSES
    if row.get("review_status") not in allowed_statuses:
        raise ValueError(f"{split}:{pair_id}: unresolved or unreviewed preferences are not trainable")
    annotators = row.get("distinct_annotator_count")
    if (
        not isinstance(annotators, int)
        or isinstance(annotators, bool)
        or annotators < minimum_annotators
    ):
        raise ValueError(f"{split}:{pair_id}: below the manifest reviewer threshold")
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
                raise ValueError(f"{split}:{pair_id}: AI feedback is missing lineage field {field}")
        order_audit = row.get("ai_order_bias_audit")
        if (
            row.get("ai_label_status") != "stable_preference_pending_human_calibration"
            or not isinstance(order_audit, dict)
            or order_audit.get("same_candidate_preferred") is not True
        ):
            raise ValueError(f"{split}:{pair_id}: unstable AI preferences cannot train DPO/IPO")
    if not isinstance(row.get("candidate_origin"), str) or not row["candidate_origin"]:
        raise ValueError(f"{split}:{pair_id}: candidate_origin is required")

    prompt = row.get("prompt")
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    validate_messages(prompt, f"{split}:{pair_id} prompt", {"system", "developer", "user"})
    if prompt[-1]["role"] != "user":
        raise ValueError(f"{split}:{pair_id}: the explicit prompt must end with a user message")
    validate_messages(chosen, f"{split}:{pair_id} chosen", {"assistant"})
    validate_messages(rejected, f"{split}:{pair_id} rejected", {"assistant"})
    if chosen == rejected or chosen[-1]["content"].strip() == rejected[-1]["content"].strip():
        raise ValueError(f"{split}:{pair_id}: chosen and rejected must differ")

    for lineage_key, response_key in (
        ("chosen_candidate_lineage", "chosen"),
        ("rejected_candidate_lineage", "rejected"),
    ):
        lineage = row.get(lineage_key)
        if not isinstance(lineage, dict):
            raise ValueError(f"{split}:{pair_id}: {lineage_key} is required")
        response_hash = hashlib.sha256(
            row[response_key][-1]["content"].encode("utf-8")
        ).hexdigest()
        if lineage.get("text_sha256") != response_hash:
            raise ValueError(f"{split}:{pair_id}: {lineage_key} text hash mismatch")
        if not isinstance(lineage.get("candidate_id"), str) or not lineage["candidate_id"]:
            raise ValueError(f"{split}:{pair_id}: {lineage_key}.candidate_id is required")
        if not isinstance(lineage.get("candidate_origin"), str) or not lineage["candidate_origin"]:
            raise ValueError(f"{split}:{pair_id}: {lineage_key}.candidate_origin is required")
        if lineage["candidate_origin"] == "model_generated" and (
            not isinstance(lineage.get("model_id"), str)
            or not lineage.get("model_id")
            or not isinstance(lineage.get("model_revision"), str)
            or not lineage.get("model_revision")
            or not isinstance(lineage.get("generation_config"), dict)
        ):
            raise ValueError(f"{split}:{pair_id}: generated candidate lineage is incomplete")

    return pair_id, family_id, stable_hash(prompt)


def load_dataset_bundle(
    data_dir: Path, expected_feedback_source: str
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest_path = data_dir / "reward-dataset-manifest.json"
    manifest = read_json(manifest_path, "preference dataset manifest")
    if manifest.get("schema_version") not in {"reward-preference-dataset-v0.2", "reward-preference-dataset-v0.3"}:
        raise ValueError("Unsupported preference manifest schema; prepare it with Chapter 13 tooling.")
    if manifest.get("status") != "prepared_from_approved_canonical_preferences":
        raise ValueError("Preference manifest is not marked as prepared from approved canonical data.")
    if manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("Preference manifest target mode is incompatible with DPO/IPO.")
    if manifest.get("feedback_source") != expected_feedback_source:
        raise ValueError(
            "Preference manifest feedback source differs from --feedback-source; "
            "human and AI labels are separate training branches."
        )
    if manifest.get("split_policy", {}).get("unit") != "challenge_family_id":
        raise ValueError("Preference splits must be isolated by challenge family.")
    minimum_annotators = manifest.get("minimum_annotators")
    if not isinstance(minimum_annotators, int) or minimum_annotators < 1:
        raise ValueError("Preference manifest has an invalid minimum_annotators value.")

    datasets: dict[str, list[dict[str, Any]]] = {}
    seen_pair_ids: set[str] = set()
    family_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    for split in ("train", "validation"):
        path = data_dir / f"{split}.jsonl"
        report = manifest.get("split_reports", {}).get(split)
        if not isinstance(report, dict) or report.get("sha256") != sha256_file(path):
            raise ValueError(f"{split}.jsonl hash does not match the manifest.")
        rows = read_jsonl(path)
        if not rows or report.get("rows") != len(rows):
            raise ValueError(f"{split} split is empty or its row count disagrees with the manifest.")
        expected_families = report.get("families")
        if not isinstance(expected_families, list):
            raise ValueError(f"{split} manifest report lacks its family list.")
        family_set: set[str] = set()
        prompt_set: set[str] = set()
        for index, row in enumerate(rows, start=1):
            pair_id, family_id, prompt_hash = validate_preference_row(
                row, split, index, minimum_annotators, expected_feedback_source
            )
            if pair_id in seen_pair_ids:
                raise ValueError(f"pair_id {pair_id} occurs more than once across preference-optimization splits.")
            seen_pair_ids.add(pair_id)
            family_set.add(family_id)
            prompt_set.add(prompt_hash)
        if family_set != set(expected_families):
            raise ValueError(f"{split} family IDs do not match the manifest.")
        datasets[split] = rows
        family_sets[split] = family_set
        prompt_sets[split] = prompt_set

    if family_sets["train"] & family_sets["validation"]:
        raise ValueError("Challenge families leak between train and validation.")
    if prompt_sets["train"] & prompt_sets["validation"]:
        raise ValueError("Exact prompts leak between train and validation.")
    if len(family_sets["train"] | family_sets["validation"]) < 3:
        raise ValueError("At least three independent challenge families are needed for this split.")
    manifest["_manifest_sha256"] = sha256_file(manifest_path)
    manifest["_manifest_path"] = str(manifest_path)
    return manifest, datasets


def validate_model_start(args: argparse.Namespace) -> dict[str, Any]:
    if args.method == "full":
        if args.sft_model is None or args.sft_adapter is not None:
            raise ValueError("--method full requires --sft-model and forbids --sft-adapter.")
        model_path = outside_repository(args.sft_model, "SFT checkpoint")
        if not model_path.is_dir():
            raise FileNotFoundError(model_path)
        lineage = read_json(model_path / "model_lineage.json", "SFT model lineage")
        if lineage.get("target_mode") != TARGET_MODE or lineage.get("method") != "full":
            raise ValueError(
                f"Full preference optimization must start from a full {TARGET_MODE} SFT checkpoint."
            )
        base_model = lineage.get("base_model_name_or_path")
        base_revision = lineage.get("base_revision")
        if not isinstance(base_model, str) or not isinstance(base_revision, str):
            raise ValueError("SFT model lineage lacks its base model or revision.")
        return {
            "method": "full",
            "load_path": str(model_path),
            "base_model_name_or_path": base_model,
            "base_revision": base_revision,
            "sft_artifact_sha256": tree_sha256(model_path),
            "lineage": lineage,
        }

    if args.sft_adapter is None or args.sft_model is not None:
        raise ValueError("--method lora requires --sft-adapter and forbids --sft-model.")
    adapter_path = outside_repository(args.sft_adapter, "SFT adapter")
    if not adapter_path.is_dir():
        raise FileNotFoundError(adapter_path)
    adapter_config = read_json(adapter_path / "adapter_run_config.json", "SFT adapter run config")
    lineage = read_json(adapter_path / "model_lineage.json", "SFT adapter lineage")
    if adapter_config.get("method") != "lora" or adapter_config.get("target_mode") != TARGET_MODE:
        raise ValueError(
            f"LoRA preference optimization must start from a {TARGET_MODE} SFT adapter."
        )
    base_model = adapter_config.get("base_model_name_or_path")
    base_revision = adapter_config.get("base_revision")
    if (
        base_model != args.base_model
        or base_revision != args.base_revision
        or lineage.get("base_model_name_or_path") != base_model
        or lineage.get("base_revision") != base_revision
    ):
        raise ValueError("SFT adapter and requested base model/revision do not match.")
    return {
        "method": "lora",
        "load_path": str(adapter_path),
        "base_model_name_or_path": base_model,
        "base_revision": base_revision,
        "sft_artifact_sha256": tree_sha256(adapter_path),
        "lineage": lineage,
        "adapter_run_config": adapter_config,
    }


def check_runtime_versions() -> dict[str, str]:
    installed = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: {"expected": expected, "installed": installed[name]}
        for name, expected in EXPECTED_VERSIONS.items()
        if installed[name] != expected
    }
    if mismatches:
        raise RuntimeError(f"Installed package versions do not match requirements-dpo.txt: {mismatches}")
    return installed


def list_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Expected one tokenized preference row.")
        value = value[0]
    return [int(token_id) for token_id in value]


def audit_token_lengths(
    rows_by_split: dict[str, list[dict[str, Any]]], tokenizer: Any, max_length: int
) -> dict[str, Any]:
    from trl.data_utils import _tokenize, common_prefix_length

    report: dict[str, Any] = {}
    overlength: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    boundary_mismatch: dict[str, list[str]] = {"train": [], "validation": []}
    for split, rows in rows_by_split.items():
        prompt_lengths: list[int] = []
        chosen_lengths: list[int] = []
        rejected_lengths: list[int] = []
        maximum_sequence = 0
        for row in rows:
            prompt_ids = list_ids(
                _tokenize(tokenizer, row["prompt"], add_generation_prompt=True)["input_ids"]
            )
            chosen_full_ids = list_ids(
                _tokenize(tokenizer, row["prompt"] + row["chosen"])["input_ids"]
            )
            rejected_full_ids = list_ids(
                _tokenize(tokenizer, row["prompt"] + row["rejected"])["input_ids"]
            )
            prompt_length = min(
                common_prefix_length(prompt_ids, chosen_full_ids),
                common_prefix_length(prompt_ids, rejected_full_ids),
            )
            if prompt_length < len(prompt_ids):
                boundary_mismatch[split].append(row["pair_id"])
            chosen_length = len(chosen_full_ids) - prompt_length
            rejected_length = len(rejected_full_ids) - prompt_length
            if chosen_length < 1 or rejected_length < 1:
                raise ValueError(f"{row['pair_id']}: tokenization produced an empty completion.")
            chosen_sequence_length = prompt_length + chosen_length
            rejected_sequence_length = prompt_length + rejected_length
            prompt_lengths.append(prompt_length)
            chosen_lengths.append(chosen_length)
            rejected_lengths.append(rejected_length)
            maximum_sequence = max(maximum_sequence, chosen_sequence_length, rejected_sequence_length)
            if max(chosen_sequence_length, rejected_sequence_length) > max_length:
                overlength[split].append(
                    {
                        "pair_id": row["pair_id"],
                        "chosen_tokens": chosen_sequence_length,
                        "rejected_tokens": rejected_sequence_length,
                    }
                )
        report[split] = {
            "rows": len(rows),
            "families": len({row["challenge_family_id"] for row in rows}),
            "prompt_tokens_max": max(prompt_lengths),
            "chosen_completion_tokens_max": max(chosen_lengths),
            "rejected_completion_tokens_max": max(rejected_lengths),
            "combined_sequence_tokens_max": maximum_sequence,
            "overlength_pairs": len(overlength[split]),
            "prompt_boundary_mismatch_pairs": len(boundary_mismatch[split]),
        }
    report["errors"] = {
        "overlength": overlength,
        "prompt_boundary_mismatch": boundary_mismatch,
    }
    return report


def select_train_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("--max-train-samples must be zero (all rows) or a positive integer.")
    if limit == 0 or len(rows) <= limit:
        return rows
    selected = sorted(
        rows,
        key=lambda row: hashlib.sha256(row["pair_id"].encode("utf-8")).digest(),
    )[:limit]
    return sorted(selected, key=lambda row: row["pair_id"])


def choose_fp16(precision: str, torch: Any) -> bool:
    if precision == "fp16":
        if not torch.cuda.is_available():
            raise RuntimeError("--precision fp16 requires CUDA.")
        return True
    if precision == "fp32":
        return False
    return torch.cuda.is_available()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("full", "lora"), required=True)
    parser.add_argument(
        "--target-mode",
        choices=sorted(SUPPORTED_TARGET_MODES),
        default="assistant_behavioral_response",
        help="Keep internal staff-advice and public-consumer response branches isolated.",
    )
    parser.add_argument(
        "--objective", choices=tuple(OBJECTIVE_LOSS_TYPES), default="dpo",
        help="Offline preference objective. IPO uses TRL loss_type=ipo.",
    )
    parser.add_argument(
        "--feedback-source",
        choices=sorted(FEEDBACK_SOURCES),
        default="human_preference",
        help="Select one isolated preference source; AI labels require their explicit approval lineage.",
    )
    parser.add_argument("--sft-model", type=Path, help="Full assistant-response SFT checkpoint.")
    parser.add_argument("--sft-adapter", type=Path, help="Trainable assistant-response SFT LoRA adapter.")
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
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument(
        "--beta", type=float, default=0.1,
        help="Objective parameter; IPO uses it in target 1/(2*beta), unlike DPO scaling.",
    )
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=25015)
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--precompute-ref-log-probs", action="store_true")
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
        and report.get("preflight_report_type") == "dpo-preflight-v1"
        and report.get("runner_path") == str(Path(__file__).resolve())
    )


@capture_cuda_ooms
def main() -> int:
    global TARGET_MODE
    args = parse_args()
    TARGET_MODE = args.target_mode
    data_dir = outside_repository(args.data_dir, "preference data")
    output_dir = outside_repository(args.output_dir, "offline preference output")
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
        args.gradient_accumulation_steps,
    ) < 1:
        raise ValueError("Length, step, batch, and accumulation values must be positive.")
    if args.beta <= 0 or (args.learning_rate is not None and args.learning_rate <= 0):
        raise ValueError("beta and learning rate must be positive.")

    if args.objective not in OBJECTIVE_LOSS_TYPES:
        raise ValueError(f"Unsupported objective: {args.objective}")
    objective_loss_type = OBJECTIVE_LOSS_TYPES[args.objective]
    model_start = validate_model_start(args)
    versions = check_runtime_versions()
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
    begin_cuda_oom_tracking(output_dir, args)

    import torch
    from transformers import AutoTokenizer

    tokenizer_source = model_start["load_path"] if args.method == "full" else args.base_model
    tokenizer_revision = None if args.method == "full" else args.base_revision
    set_cuda_oom_phase("tokenizer_and_preflight_encoding")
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
    tokenizer.padding_side = "left"

    token_audit = audit_token_lengths(
        {"train": train_rows, "validation": validation_rows}, tokenizer, args.max_length
    )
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
    errors = token_audit["errors"]
    reference_policy = {
        "ref_model_argument": None,
        "source_sft_artifact_sha256": model_start["sft_artifact_sha256"],
        "construction": (
            "TRL v1.19.0 copies the loaded default PEFT adapter into a frozen reference adapter."
            if args.method == "lora"
            else "TRL v1.19.0 derives its frozen reference policy from the initial SFT policy."
        ),
        "trl_version": versions["trl"],
    }
    preflight = {
        "preflight_report_type": "dpo-preflight-v1",
        "runner_path": str(Path(__file__).resolve()),
        "status": "rejected" if any(
            errors[kind][split]
            for kind in errors
            for split in ("train", "validation")
        ) else ("preflight_only" if args.preflight_only else "data_ready"),
        "method": args.method,
        "objective": args.objective,
        "target_mode": TARGET_MODE,
        "loss_type": objective_loss_type,
        "beta": args.beta,
        "model_start": {
            "load_path": model_start["load_path"],
            "base_model_name_or_path": model_start["base_model_name_or_path"],
            "base_revision": model_start["base_revision"],
            "sft_artifact_sha256": model_start["sft_artifact_sha256"],
        },
        "reference_policy": reference_policy,
        "data": data_summary,
        "sequence_audit": token_audit,
        "sequence_policy": "reject overlength rows and prompt-boundary mismatches; do not silently truncate reviewed examples",
        "package_versions": versions,
        "interpretation_boundary": (
            "Trainer validation metrics measure preference-pair fit on the selection split. "
            "They are not an independent behavioral, safety, or human-quality evaluation."
        ),
    }
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    update_cuda_oom_context(
        method=args.method,
        objective=args.objective,
        feedback_source=args.feedback_source,
        model_id_or_path=model_start["base_model_name_or_path"],
        model_revision=model_start["base_revision"],
        sft_artifact_sha256=model_start["sft_artifact_sha256"],
        preference_manifest_sha256=manifest["_manifest_sha256"],
        train_rows=len(train_rows),
        train_families=len(train_families),
        validation_rows=len(validation_rows),
        preflight_status=preflight["status"],
    )
    set_cuda_oom_phase("preflight_report_write")
    (output_dir / "preflight-report.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if preflight["status"] == "rejected":
        raise ValueError("Preference preflight found overlength rows or prompt-boundary mismatches; see preflight-report.json.")
    if args.preflight_only:
        return 0

    fp16 = choose_fp16(args.precision, torch)
    dtype = torch.float16 if fp16 else torch.float32
    set_cuda_oom_phase("base_model_load")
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
        set_cuda_oom_phase("adapter_load")
        model = PeftModel.from_pretrained(
            base_model,
            model_start["load_path"],
            is_trainable=True,
            local_files_only=args.local_files_only,
        )
    model.config.use_cache = False
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    train_dataset = Dataset.from_list(
        [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in train_rows]
    )
    eval_dataset = Dataset.from_list(
        [{key: row[key] for key in ("prompt", "chosen", "rejected")} for row in validation_rows]
    )
    learning_rate = args.learning_rate or (1e-5 if args.method == "lora" else 1e-6)
    config = DPOConfig(
        output_dir=str(output_dir / "trainer-output"),
        beta=args.beta,
        loss_type=[objective_loss_type],
        max_length=args.max_length,
        truncation_mode="keep_start",
        precompute_ref_log_probs=args.precompute_ref_log_probs,
        learning_rate=learning_rate,
        max_steps=args.max_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        fp16=fp16,
        bf16=False,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        load_best_model_at_end=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    set_cuda_oom_phase("trainer_initialization_and_reference_setup")
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    set_cuda_oom_phase("training")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        mark_cuda_peak_stats_reset()
    started = time.perf_counter()
    failure_phase = "training"
    try:
        train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        failure_phase = "preference_validation"
        set_cuda_oom_phase("preference_validation")
        eval_metrics = trainer.evaluate()
    except Exception as error:
        failure = {
            "status": "training_failed",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "phase": failure_phase,
            "method": args.method,
            "objective": args.objective,
            "loss_type": objective_loss_type,
            "data_manifest_sha256": manifest["_manifest_sha256"],
            "sft_artifact_sha256": model_start["sft_artifact_sha256"],
        }
        try:
            (output_dir / "failure-report.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except Exception as report_error:
            try:
                print(
                    "Could not write DPO failure-report.json: "
                    f"{type(report_error).__name__}: {report_error}",
                    file=sys.stderr,
                )
            except Exception:
                pass
        raise
    train_seconds = round(time.perf_counter() - started, 3)

    final_model_dir = output_dir / "final_model"
    if final_model_dir.exists():
        raise FileExistsError(final_model_dir)
    set_cuda_oom_phase("checkpoint_save")
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(final_model_dir)
    output_lineage = {
        "target_mode": TARGET_MODE,
        "method": f"{args.objective}_{args.method}",
        "objective": args.objective,
        "base_model_name_or_path": model_start["base_model_name_or_path"],
        "base_revision": model_start["base_revision"],
        "starting_sft_artifact_sha256": model_start["sft_artifact_sha256"],
        "preference_manifest_sha256": manifest["_manifest_sha256"],
        "reference_policy": reference_policy,
    }
    (final_model_dir / "model_lineage.json").write_text(
        json.dumps(output_lineage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.method == "lora":
        (final_model_dir / f"{args.objective}_adapter_run_config.json").write_text(
            json.dumps(
                {
                    **output_lineage,
                    "method": f"{args.objective}_lora",
                    "learning_rate": learning_rate,
                    "beta": args.beta,
                    "objective": args.objective,
                    "loss_type": objective_loss_type,
                    "trainer": "trl.DPOTrainer",
                    "trl_version": versions["trl"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    set_cuda_oom_phase("artifact_resource_snapshot")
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
        "objective": args.objective,
        "target_mode": TARGET_MODE,
        "model_start": output_lineage,
        "data": data_summary,
        "training": {
            "objective": args.objective,
            "loss_type": objective_loss_type,
            "beta": args.beta,
            "learning_rate": learning_rate,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_length": args.max_length,
            "precompute_ref_log_probs": args.precompute_ref_log_probs,
            "gradient_checkpointing": not args.no_gradient_checkpointing,
            "precision": "fp16" if fp16 else "fp32",
            "train_seconds": train_seconds,
            "train_metrics": train_result.metrics,
            "eval_metrics": eval_metrics,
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
            "Trainer metrics describe the selected offline pairwise objective on these splits. They do not establish "
            "independent behavioral correctness, safety, or promotion readiness; use the later blind human review "
            "and regression process."
        ),
    }
    set_cuda_oom_phase("run_report_write")
    (output_dir / "run-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    set_cuda_oom_phase("trainer_state_save")
    trainer.save_state()
    print(json.dumps({"status": report["status"], "report": str(output_dir / "run-report.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
