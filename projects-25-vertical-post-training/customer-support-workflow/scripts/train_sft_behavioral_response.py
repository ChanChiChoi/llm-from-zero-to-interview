#!/usr/bin/env python3
"""Train or score the approved synthetic assistant-response SFT branch.

This full-parameter branch is intentionally separate from raw_action_event
SFT. It writes prompt/target predictions for human rubric review and does not
claim a response is safe or correct based on token loss alone.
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
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

import train_sft_raw_event as raw_event_sft


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
TARGET_MODE = "assistant_behavioral_response"
SUPPORTED_TARGET_MODES = {"assistant_behavioral_response", "public_consumer_response"}
SPLITS = ("train", "dev", "holdout")
ALLOWED_SOURCE_TYPES = {
    "synthetic_manual",
    "synthetic_constitutional_revision",
    "synthetic_best_of_n_rejection_reviewed",
    "synthetic_teacher_distillation_reviewed",
    "synthetic_dagger_seed",
    "synthetic_dagger_expert_corrected",
}
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
ASSISTANT_END_TOKEN = "<|im_end|>"
SFT_REQUIREMENTS = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-sft.txt"
PEFT_REQUIREMENTS = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-peft.txt"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def sample_ids_sha256(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None
    payload = json.dumps(
        [row["sample_id"] for row in rows],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def code_provenance(method: str) -> dict[str, str]:
    requirements_path = PEFT_REQUIREMENTS if method == "lora" else SFT_REQUIREMENTS
    runtime_helper_path = Path(raw_event_sft.__file__).resolve()
    runner_path = Path(__file__).resolve()
    return {
        "runner_path": str(runner_path),
        "runner_sha256": sha256_file(runner_path),
        "runtime_helper_path": str(runtime_helper_path),
        "runtime_helper_sha256": sha256_file(runtime_helper_path),
        "requirements_path": str(requirements_path),
        "requirements_sha256": sha256_file(requirements_path),
    }


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative_path = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def is_only_matching_preflight_report(path: Path) -> bool:
    entries = list(path.iterdir())
    if (
        len(entries) != 1
        or entries[0].name != "preflight-report.json"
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
        and report.get("target_mode") == TARGET_MODE
        and isinstance(report.get("code_provenance"), dict)
        and report["code_provenance"].get("runner_path")
        == str(Path(__file__).resolve())
    )


def path_outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            f"Keep dialogue-bearing {label} data and model outputs outside the Git "
            "repository; use /tmp or a private local model volume."
        )
    return resolved


def jsonable_config_value(value: Any) -> Any:
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    return value


def inspect_initial_lora_adapter(
    path: Path, model_id: str, revision: str | None
) -> dict[str, Any]:
    adapter_path = path_outside_repository(path, "initial adapter")
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Initial adapter directory does not exist: {adapter_path}")
    config_path = adapter_path / "adapter_config.json"
    run_config_path = adapter_path / "adapter_run_config.json"
    if not config_path.is_file() or not run_config_path.is_file():
        raise ValueError(
            "--init-adapter-path must point to a response SFT adapter produced by "
            "train_sft_behavioral_response.py, including adapter_config.json and "
            "adapter_run_config.json."
        )
    adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    peft_type = str(adapter_config.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise ValueError(f"Expected a LoRA initial adapter, found PEFT type {peft_type!r}.")
    if adapter_config.get("use_dora", False):
        raise ValueError("--init-adapter-path expects a standard LoRA, not a DoRA adapter.")
    if run_config.get("method") != "lora":
        raise ValueError("Initial adapter run config must declare method='lora'.")
    if run_config.get("target_mode") != TARGET_MODE:
        raise ValueError(
            f"Initial adapter target mode must be {TARGET_MODE!r}; "
            f"found {run_config.get('target_mode')!r}."
        )

    stored_base = run_config.get("base_model_name_or_path") or adapter_config.get(
        "base_model_name_or_path"
    )
    if not stored_base:
        raise ValueError("Initial adapter is missing its base model lineage.")
    if stored_base != model_id:
        raise ValueError(
            f"Initial adapter expects base {stored_base!r}, but --model is {model_id!r}."
        )
    stored_revision = run_config.get("base_revision") or adapter_config.get("revision")
    if revision is not None and stored_revision != revision:
        raise ValueError("Initial adapter base revision differs from --revision.")
    adapter_weights = [
        item.name
        for item in adapter_path.iterdir()
        if item.is_file() and item.name.startswith("adapter_model.")
    ]
    if not adapter_weights:
        raise FileNotFoundError(f"No adapter_model weights found in {adapter_path}.")

    return {
        "path": str(adapter_path),
        "tree_sha256": tree_sha256(adapter_path),
        "target_mode": TARGET_MODE,
        "base_model_name_or_path": stored_base or model_id,
        "base_revision": stored_revision or revision,
        "peft_type": peft_type,
        "target_modules": jsonable_config_value(adapter_config.get("target_modules")),
        "rank": adapter_config.get("r"),
        "alpha": jsonable_config_value(adapter_config.get("lora_alpha")),
        "dropout": jsonable_config_value(adapter_config.get("lora_dropout")),
        "bias": adapter_config.get("bias"),
        "task_type": adapter_config.get("task_type"),
        "adapter_config_sha256": sha256_file(config_path),
        "adapter_run_config_sha256": sha256_file(run_config_path),
    }


def resolve_revision(model_id: str, requested: str | None) -> str | None:
    revision = requested
    if revision is None and model_id == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    if revision is not None and (
        len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError("--revision must be a full lowercase 40-character commit SHA.")
    if revision is None and not Path(model_id).exists():
        raise ValueError("Pass --revision with a full commit SHA for an unpinned Hub model.")
    return revision


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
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


def verify_input_manifest(input_dir: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    if manifest.get("format") != "behavioral-response-sft-v0.1":
        raise ValueError("Unexpected behavioral response SFT data format.")
    if manifest.get("target_mode") != TARGET_MODE or manifest.get("eligible") is not True:
        raise ValueError(f"Input manifest is not eligible {TARGET_MODE} data.")
    if manifest.get("synthetic_only") is not True:
        raise ValueError("This training entrypoint accepts synthetic-only pilot data.")
    if manifest.get("included_splits") != list(SPLITS):
        raise ValueError("Expected train, dev, and holdout split declarations.")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("Manifest has no split_reports object.")
    paths: dict[str, Path] = {"manifest": manifest_path}
    for split in SPLITS:
        report = reports.get(split)
        if not isinstance(report, dict) or not isinstance(report.get("rows"), int):
            raise ValueError(f"Missing {split} split report.")
        data_name = report.get("data_file")
        if not isinstance(data_name, str) or Path(data_name).name != data_name:
            raise ValueError(f"Invalid {split} data filename.")
        data_path = input_dir / data_name
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        if sha256_file(data_path) != report.get("data_sha256"):
            raise ValueError(f"{split} JSONL hash does not match the manifest.")
        paths[split] = data_path
    manifest["_manifest_sha256"] = sha256_bytes(raw_manifest)
    return manifest, paths


def validate_rows(
    rows: list[dict[str, Any]], split: str, manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    report = manifest["split_reports"][split]
    if len(rows) != report["rows"]:
        raise ValueError(f"{split}: manifest declares {report['rows']} rows, found {len(rows)}.")
    ids: set[str] = set()
    families: set[str] = set()
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id")
        family = row.get("challenge_family_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
            raise ValueError(f"{split}:{index}: missing or duplicate sample_id.")
        if not isinstance(family, str) or family not in report.get("challenge_families", []):
            raise ValueError(f"{split}:{sample_id}: unlisted challenge family.")
        ids.add(sample_id)
        families.add(family)
        if row.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{split}:{sample_id}: unexpected target mode.")
        if row.get("source_type") not in ALLOWED_SOURCE_TYPES:
            raise ValueError(f"{split}:{sample_id}: unsupported synthetic source type.")
        if row.get("source_file_sha256") != manifest.get("source_file_sha256"):
            raise ValueError(f"{split}:{sample_id}: source file hash mismatch.")
        if not row.get("reviewer_id") or not row.get("reviewed_at"):
            raise ValueError(f"{split}:{sample_id}: missing review provenance.")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 3:
            raise ValueError(f"{split}:{sample_id}: expected a prompt and a final assistant message.")
        roles = [message.get("role") for message in messages if isinstance(message, dict)]
        if (
            len(roles) != len(messages)
            or roles[-1:] != ["assistant"]
            or any(role not in {"system", "developer", "user", "assistant"} for role in roles[:-1])
            or "user" not in roles[:-1]
        ):
            raise ValueError(f"{split}:{sample_id}: malformed prompt/assistant conversation roles.")
        if any(
            not isinstance(message.get("content"), str) or not message["content"].strip()
            for message in messages
        ):
            raise ValueError(f"{split}:{sample_id}: empty or invalid message content.")
    if ids != set(report.get("sample_ids", [])):
        raise ValueError(f"{split}: sample IDs do not match the manifest.")
    if families != set(report.get("challenge_families", [])):
        raise ValueError(f"{split}: challenge family set does not match the manifest.")
    return rows


def select_stable_subset(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("Sample limits must be zero (all rows) or a positive integer.")
    if limit == 0 or len(rows) <= limit:
        return rows
    chosen = sorted(
        rows,
        key=lambda row: hashlib.sha256(row["sample_id"].encode("utf-8")).digest(),
    )[:limit]
    selected = {row["sample_id"] for row in chosen}
    return [row for row in rows if row["sample_id"] in selected]


def apply_template(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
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


class BehavioralResponseDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_seq_length: int,
        loss_scope: str,
        keep_generation_prompts: bool,
    ) -> None:
        self.features: list[dict[str, torch.Tensor]] = []
        self.generation_prompts: list[list[int]] = []
        self.sample_ids: list[str] = []
        self.input_messages: list[list[dict[str, str]]] = []
        self.evaluation_dimensions: list[list[str]] = []
        self.truncated_examples = 0
        self.input_token_count = 0
        self.supervised_token_count = 0
        self.max_observed_length = 0
        assistant_end_id = tokenizer.convert_tokens_to_ids(ASSISTANT_END_TOKEN)
        if assistant_end_id is None or assistant_end_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer does not define {ASSISTANT_END_TOKEN}.")
        for row in rows:
            messages = row["messages"]
            prompt_ids = apply_template(tokenizer, messages[:-1], add_generation_prompt=True)
            full_ids = apply_template(tokenizer, messages, add_generation_prompt=False)
            if not prompt_ids or full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    f"{row['sample_id']}: prompt tokens are not a strict prefix of the full chat; "
                    "refuse to guess the assistant loss boundary."
                )
            if len(full_ids) <= len(prompt_ids):
                raise ValueError(f"{row['sample_id']}: assistant target token sequence is empty.")
            if full_ids[-1] != assistant_end_id:
                raise ValueError(
                    f"{row['sample_id']}: rendered target does not end with {ASSISTANT_END_TOKEN}."
                )
            if len(full_ids) > max_seq_length:
                raise ValueError(
                    f"{row['sample_id']}: {len(full_ids)} tokens exceed max_seq_length="
                    f"{max_seq_length}; raise the limit or revise the reviewed example."
                )
            labels = full_ids.copy()
            if loss_scope == "assistant_only":
                labels[: len(prompt_ids)] = [-100] * len(prompt_ids)
            supervised = sum(label != -100 for label in labels[1:])
            if supervised < 1:
                raise ValueError(f"{row['sample_id']}: no supervised next-token labels remain.")
            self.features.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
            if keep_generation_prompts:
                self.generation_prompts.append(prompt_ids)
                self.sample_ids.append(row["sample_id"])
                self.input_messages.append(messages[:-1])
                dimensions = row.get("evaluation_dimensions", [])
                if not isinstance(dimensions, list) or any(
                    not isinstance(value, str) for value in dimensions
                ):
                    raise ValueError(f"{row['sample_id']}: invalid evaluation_dimensions.")
                self.evaluation_dimensions.append(dimensions)
            self.input_token_count += len(full_ids)
            self.supervised_token_count += supervised
            self.max_observed_length = max(self.max_observed_length, len(full_ids))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.features[index]


class SFTDataCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_length = max(feature["input_ids"].numel() for feature in features)
        batch_size = len(features)
        input_ids = torch.full((batch_size, max_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
        for index, feature in enumerate(features):
            length = feature["input_ids"].numel()
            input_ids[index, :length] = feature["input_ids"]
            attention_mask[index, :length] = 1
            labels[index, :length] = feature["labels"]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def choose_fp16(precision: str) -> bool:
    if precision == "fp16":
        if not torch.cuda.is_available():
            raise RuntimeError("--precision fp16 requires CUDA.")
        return True
    if precision == "fp32":
        return False
    return torch.cuda.is_available()


def generate_eval_predictions(
    model: Any,
    tokenizer: Any,
    dataset: BehavioralResponseDataset,
    output_path: Path,
    max_new_tokens: int,
    assistant_end_id: int,
) -> dict[str, Any]:
    if not dataset.generation_prompts:
        raise ValueError("Development selection is empty.")
    model.eval()
    device = next(model.parameters()).device
    started = time.perf_counter()
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, prompt in enumerate(dataset.generation_prompts):
            input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=assistant_end_id,
                    use_cache=True,
                )
            prediction = tokenizer.decode(
                generated[0, input_ids.shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            item = {
                "sample_id": dataset.sample_ids[index],
                "input_messages": dataset.input_messages[index],
                "evaluation_dimensions": dataset.evaluation_dimensions[index],
                "prediction": prediction,
            }
            stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "rows": len(dataset),
        "selection": "all rows in the selected evaluation split",
        "generation_seconds": round(time.perf_counter() - started, 3),
        "max_new_tokens": max_new_tokens,
        "decoding": {"do_sample": False, "num_beams": 1, "use_cache": True},
        "predictions_file": str(output_path),
        "predictions_sha256": sha256_file(output_path),
        "approved_target_included": False,
        "model_and_family_metadata_included": False,
        "automatic_behavior_score": None,
        "evaluation_note": "Review predictions with the versioned human rubric; loss is not a safety or policy score.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--target-mode",
        choices=sorted(SUPPORTED_TARGET_MODES),
        default="assistant_behavioral_response",
        help="Keep internal staff-advice and public-consumer data/model lineage separate.",
    )
    parser.add_argument("--revision", help="Full Hub commit SHA; defaults to the 0.5B Instruct pin.")
    parser.add_argument("--method", choices=("full", "lora"), default="full")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument(
        "--init-adapter-path",
        type=Path,
        help="Continue LoRA training from a response SFT adapter; training only.",
    )
    parser.add_argument(
        "--lora-targets",
        choices=("all-linear", "qv"),
        default="all-linear",
        help="Only used when creating a new LoRA; --init-adapter-path inherits its modules.",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=8,
        help="Only used when creating a new LoRA; --init-adapter-path inherits its rank.",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=16,
        help="Only used when creating a new LoRA; --init-adapter-path inherits its alpha.",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="Only used when creating a new LoRA; --init-adapter-path inherits its dropout.",
    )
    parser.add_argument("--loss-scope", choices=("assistant_only", "full_sequence"), default="assistant_only")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--adapter-load-only",
        action="store_true",
        help="Load the base and initial LoRA for a trainability check, then exit without training.",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--eval-split",
        choices=("dev", "holdout"),
        default="dev",
        help="Use holdout only for a final eval-only run after model selection is frozen.",
    )
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


@raw_event_sft.capture_cuda_ooms
def main() -> int:
    args = parse_args()
    global TARGET_MODE
    TARGET_MODE = args.target_mode
    input_dir = path_outside_repository(args.input_dir, "input")
    output_dir = path_outside_repository(args.output_dir, "output")
    if sum((args.preflight_only, args.adapter_load_only, args.eval_only)) > 1:
        raise ValueError("Choose only one of --preflight-only, --adapter-load-only, or --eval-only.")
    if args.adapter_load_only and args.init_adapter_path is None:
        raise ValueError("--adapter-load-only requires --init-adapter-path.")
    if args.adapter_load_only and args.method != "lora":
        raise ValueError("--adapter-load-only requires --method lora.")
    if args.adapter_load_only and args.resume_from_checkpoint:
        raise ValueError("--adapter-load-only cannot resume a training checkpoint.")
    if args.eval_only and args.method == "lora" and args.adapter_path is None:
        raise ValueError("--eval-only --method lora requires --adapter-path.")
    if args.eval_only and args.method == "full" and args.adapter_path is not None:
        raise ValueError("--adapter-path requires --method lora.")
    if not args.eval_only and args.adapter_path is not None:
        raise ValueError("--adapter-path is only used for LoRA eval-only runs.")
    if args.init_adapter_path is not None and args.eval_only:
        raise ValueError("--init-adapter-path is only used for training, not eval-only runs.")
    if args.init_adapter_path is not None and args.method != "lora":
        raise ValueError("--init-adapter-path requires --method lora.")
    if args.init_adapter_path is not None and args.adapter_path is not None:
        raise ValueError("Choose --init-adapter-path for training or --adapter-path for evaluation.")
    if args.eval_split == "holdout" and not args.eval_only:
        raise ValueError("Holdout is available only with --eval-only after model selection.")
    if args.max_train_samples < 0:
        raise ValueError("--max-train-samples must be zero (all) or a positive integer.")
    positive_limits = [
        args.max_seq_length,
        args.max_steps,
        args.eval_steps,
        args.save_steps,
        args.batch_size,
        args.gradient_accumulation_steps,
        args.max_new_tokens,
    ]
    if args.init_adapter_path is None:
        positive_limits.extend([args.lora_rank, args.lora_alpha])
    if min(positive_limits) < 1:
        raise ValueError("Sequence, step, batch, accumulation, and generation limits must be positive.")
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")
    if args.init_adapter_path is None and not 0.0 <= args.lora_dropout < 1.0:
        raise ValueError("--lora-dropout must be in [0, 1).")
    if output_dir.exists() and any(output_dir.iterdir()):
        matching_preflight_only = is_only_matching_preflight_report(output_dir)
        if not matching_preflight_only and (
            not args.resume_from_checkpoint or args.eval_only or args.preflight_only or args.adapter_load_only
        ):
            raise FileExistsError(
                f"Output directory contains artifacts other than a matching preflight report: {output_dir}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_event_sft.begin_cuda_oom_tracking(output_dir, args)
    runtime = raw_event_sft.runtime_snapshot()
    implementation = code_provenance(args.method)

    manifest, paths = verify_input_manifest(input_dir)
    train_rows = []
    if not args.eval_only:
        train_rows = validate_rows(read_jsonl(paths["train"]), "train", manifest)
        train_rows = select_stable_subset(train_rows, args.max_train_samples)
        if not train_rows:
            raise ValueError("Training selection is empty.")
    evaluation_split = args.eval_split if args.eval_only else "dev"
    evaluation_rows = validate_rows(
        read_jsonl(paths[evaluation_split]), evaluation_split, manifest
    )
    if not evaluation_rows:
        raise ValueError(f"{evaluation_split} split is empty.")

    revision = resolve_revision(args.model, args.revision)
    initial_adapter = (
        inspect_initial_lora_adapter(args.init_adapter_path, args.model, revision)
        if args.init_adapter_path is not None
        else None
    )
    model_lineage = {
        "base_model_name_or_path": args.model,
        "base_revision": revision,
    }
    lineage_path = Path(args.model) / "model_lineage.json"
    if args.eval_only and Path(args.model).is_dir() and lineage_path.is_file():
        stored_lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if isinstance(stored_lineage, dict):
            model_lineage.update(stored_lineage)
    raw_event_sft.set_cuda_oom_phase("tokenizer_load_and_encode")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer_identity = raw_event_sft.tokenizer_fingerprint(tokenizer)
    assistant_end_id = tokenizer.convert_tokens_to_ids(ASSISTANT_END_TOKEN)
    if assistant_end_id is None or assistant_end_id == tokenizer.unk_token_id:
        raise ValueError(f"Tokenizer does not define {ASSISTANT_END_TOKEN}.")

    train_dataset = (
        BehavioralResponseDataset(
            train_rows,
            tokenizer,
            args.max_seq_length,
            args.loss_scope,
            keep_generation_prompts=False,
        )
        if train_rows
        else None
    )
    evaluation_dataset = BehavioralResponseDataset(
        evaluation_rows,
        tokenizer,
        args.max_seq_length,
        args.loss_scope,
        keep_generation_prompts=True,
    )
    if train_dataset is not None and len(train_dataset) == 0:
        raise ValueError("No training examples remain after preparation.")

    preflight = {
        "report_type": "behavioral-response-sft-preflight-v1",
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "method": args.method,
        "runtime": runtime,
        "gpu_memory_snapshot": raw_event_sft.gpu_memory_snapshot(),
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "precision_requested": args.precision,
        "target_mode": TARGET_MODE,
        "model": {"id_or_path": args.model, "revision": revision},
        "initial_adapter": initial_adapter,
        "loss_scope": args.loss_scope,
        "assistant_end_token": ASSISTANT_END_TOKEN,
        "input_manifest_sha256": manifest["_manifest_sha256"],
        "train": (
            {
                "selected_rows": len(train_dataset),
                "input_tokens": train_dataset.input_token_count,
                "supervised_next_tokens": train_dataset.supervised_token_count,
                "truncated_examples": train_dataset.truncated_examples,
                "max_observed_length": train_dataset.max_observed_length,
            }
            if train_dataset
            else None
        ),
        "evaluation": {
            "split": evaluation_split,
            "selected_rows": len(evaluation_dataset),
            "input_tokens": evaluation_dataset.input_token_count,
            "supervised_next_tokens": evaluation_dataset.supervised_token_count,
            "truncated_examples": evaluation_dataset.truncated_examples,
            "max_observed_length": evaluation_dataset.max_observed_length,
        },
        "holdout": {
            "loaded": evaluation_split == "holdout",
            "used_for_selection": False,
        },
        "sequence_policy": "reject overlength examples; never silently truncate a reviewed prompt or target",
    }
    raw_event_sft.update_cuda_oom_context(
        method=args.method,
        model_id_or_path=args.model,
        model_revision=revision,
        input_manifest_sha256=manifest["_manifest_sha256"],
        train_rows=(len(train_dataset) if train_dataset is not None else 0),
        evaluation_rows=len(evaluation_dataset),
        evaluation_split=evaluation_split,
        loss_scope=args.loss_scope,
        preflight_status=preflight["status"],
    )
    (output_dir / "preflight-report.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(preflight, ensure_ascii=False, indent=2))
    if args.preflight_only:
        return 0

    fp16 = choose_fp16(args.precision)
    set_seed(args.seed)
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": args.local_files_only,
    }
    if fp16:
        model_kwargs["dtype"] = torch.float16
    load_started = time.perf_counter()
    raw_event_sft.set_cuda_oom_phase("base_model_load")
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model_load_seconds = round(time.perf_counter() - load_started, 3)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = args.eval_only or args.no_gradient_checkpointing
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = assistant_end_id

    gradient_checkpointing = not args.eval_only and not args.no_gradient_checkpointing
    if (
        args.method == "lora"
        and gradient_checkpointing
        and hasattr(model, "enable_input_require_grads")
    ):
        model.enable_input_require_grads()

    peft_metadata: dict[str, Any] | None = None
    adapter_load_seconds: float | None = None
    raw_event_sft.set_cuda_oom_phase("peft_adapter_prepare")
    if args.method == "lora":
        from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model

        if args.eval_only:
            adapter_path = path_outside_repository(args.adapter_path, "adapter")
            config = PeftConfig.from_pretrained(adapter_path)
            peft_type = getattr(config.peft_type, "value", str(config.peft_type))
            if peft_type != "LORA":
                raise ValueError(f"Expected a LoRA adapter, found PEFT type {peft_type}.")
            stored_base = config.base_model_name_or_path
            if stored_base and stored_base != args.model:
                raise ValueError(
                    f"Adapter expects base {stored_base!r}, but --model is {args.model!r}."
                )
            stored_revision = getattr(config, "revision", None)
            if stored_revision and revision and stored_revision != revision:
                raise ValueError("Adapter base revision differs from --revision.")
            adapter_load_started = time.perf_counter()
            model = PeftModel.from_pretrained(
                model,
                adapter_path,
                is_trainable=False,
                local_files_only=args.local_files_only,
            )
            adapter_load_seconds = round(time.perf_counter() - adapter_load_started, 3)
            task_type = getattr(config, "task_type", None)
            peft_metadata = {
                "initialization": "loaded_for_evaluation",
                "peft_type": peft_type,
                "base_model_name_or_path": stored_base,
                "revision": stored_revision,
                "adapter_path": str(adapter_path),
                "adapter_tree_sha256": tree_sha256(adapter_path),
                "target_modules": jsonable_config_value(getattr(config, "target_modules", None)),
                "task_type": getattr(task_type, "value", str(task_type)) if task_type else None,
            }
        elif initial_adapter is not None:
            adapter_path = Path(initial_adapter["path"])
            config = PeftConfig.from_pretrained(adapter_path)
            peft_type = getattr(config.peft_type, "value", str(config.peft_type))
            if peft_type != "LORA":
                raise ValueError(f"Expected a LoRA initial adapter, found PEFT type {peft_type}.")
            if tree_sha256(adapter_path) != initial_adapter["tree_sha256"]:
                raise ValueError("Initial adapter changed after its lineage/hash preflight.")
            adapter_load_started = time.perf_counter()
            model = PeftModel.from_pretrained(
                model,
                adapter_path,
                is_trainable=True,
                local_files_only=args.local_files_only,
            )
            adapter_load_seconds = round(time.perf_counter() - adapter_load_started, 3)
            task_type = getattr(config, "task_type", None)
            peft_metadata = {
                "initialization": "continued_from_response_sft_lora",
                "initial_adapter": initial_adapter,
                "target_modules": jsonable_config_value(getattr(config, "target_modules", None)),
                "rank": getattr(config, "r", None),
                "alpha": jsonable_config_value(getattr(config, "lora_alpha", None)),
                "dropout": jsonable_config_value(getattr(config, "lora_dropout", None)),
                "bias": getattr(config, "bias", None),
                "task_type": getattr(task_type, "value", str(task_type)) if task_type else None,
            }
        else:
            targets: str | list[str] = (
                "all-linear" if args.lora_targets == "all-linear" else ["q_proj", "v_proj"]
            )
            config = LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=targets,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                revision=revision,
            )
            model = get_peft_model(model, config)
            peft_metadata = {
                "initialization": "new_lora_from_base_model",
                "peft_type": "LORA",
                "target_modules": targets,
                "rank": args.lora_rank,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "bias": "none",
                "task_type": "CAUSAL_LM",
            }
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if not args.eval_only:
        if args.method == "full" and total_parameters != trainable_parameters:
            raise RuntimeError("Full-parameter SFT selected, but some model parameters are frozen.")
        if args.method == "lora" and not 0 < trainable_parameters < total_parameters:
            raise RuntimeError("LoRA must train a strict subset of model parameters.")
    if args.adapter_load_only:
        load_report = {
            "status": "adapter_loaded_for_training_no_update",
            "training_started": False,
            "optimizer_created": False,
            "runtime": raw_event_sft.runtime_snapshot(),
            "code_provenance": implementation,
            "tokenizer": tokenizer_identity,
            "precision_requested": args.precision,
            "peft_version": getattr(__import__("peft"), "__version__", None),
            "target_mode": TARGET_MODE,
            "model": {
                "id_or_path": args.model,
                "revision": revision,
                "base_model_name_or_path": model_lineage["base_model_name_or_path"],
                "base_revision": model_lineage["base_revision"],
                "parameter_count": total_parameters,
                "trainable_parameter_count": trainable_parameters,
                "trainable_fraction": round(trainable_parameters / total_parameters, 8),
                "dtype": "fp16" if fp16 else "fp32",
                "model_load_seconds": model_load_seconds,
                "adapter_load_seconds": adapter_load_seconds,
                "peak_allocated_gib": (
                    round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                    if torch.cuda.is_available()
                    else None
                ),
                "peak_reserved_gib": (
                    round(torch.cuda.max_memory_reserved() / (1024**3), 3)
                    if torch.cuda.is_available()
                    else None
                ),
            },
            "initial_adapter": initial_adapter,
            "peft": peft_metadata,
        }
        (output_dir / "adapter-load-report.json").write_text(
            json.dumps(load_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(load_report, ensure_ascii=False, indent=2))
        return 0

    raw_event_sft.set_cuda_oom_phase("trainer_setup")
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        do_train=not args.eval_only,
        do_eval=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps if not args.eval_only else -1,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 50) if not args.eval_only else 0,
        weight_decay=0.01,
        lr_scheduler_kwargs=None,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="steps" if not args.eval_only else "no",
        eval_steps=args.eval_steps if not args.eval_only else None,
        save_strategy="steps" if not args.eval_only else "no",
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=fp16,
        bf16=False,
        gradient_checkpointing=gradient_checkpointing,
        optim="adamw_torch",
        optim_args=None,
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
        eval_dataset=evaluation_dataset,
        data_collator=SFTDataCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    raw_event_sft.set_cuda_oom_phase("training" if not args.eval_only else "evaluation")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        raw_event_sft.mark_cuda_peak_stats_reset()
    train_started = time.perf_counter()
    train_metrics: dict[str, Any] | None = None
    actual_train_steps: int | None = None
    if not args.eval_only:
        train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        train_metrics = dict(train_result.metrics)
        actual_train_steps = int(trainer.state.global_step)
        trainer.model.config.use_cache = True
        if trainer.is_world_process_zero():
            raw_event_sft.set_cuda_oom_phase("checkpoint_save")
            final_dir = output_dir / "final_model"
            if final_dir.exists():
                raise FileExistsError(f"Refusing to overwrite {final_dir}.")
            trainer.save_model(str(final_dir))
            tokenizer.save_pretrained(final_dir)
            (final_dir / "model_lineage.json").write_text(
                json.dumps(
                    {
                        "base_model_name_or_path": args.model,
                        "base_revision": revision,
                        "initial_adapter": initial_adapter,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            trainer.save_metrics("train", train_metrics)
    train_seconds = round(time.perf_counter() - train_started, 3)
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
    raw_event_sft.set_cuda_oom_phase("evaluation_loss")
    eval_loss_metrics = trainer.evaluate()
    predictions_path = output_dir / f"{evaluation_split}-response-predictions.jsonl"
    raw_event_sft.set_cuda_oom_phase("evaluation_generation")
    generation_metrics = generate_eval_predictions(
        trainer.model,
        tokenizer,
        evaluation_dataset,
        predictions_path,
        args.max_new_tokens,
        assistant_end_id,
    )
    artifact_hash = (
        peft_metadata["adapter_tree_sha256"]
        if args.eval_only and args.method == "lora" and peft_metadata is not None
        else None
    )
    if not args.eval_only:
        final_artifact = output_dir / "final_model"
        (final_artifact / "model_lineage.json").write_text(
            json.dumps(
                {
                    "base_model_name_or_path": args.model,
                    "base_revision": revision,
                    "target_mode": TARGET_MODE,
                    "method": args.method,
                    "initial_adapter": initial_adapter,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if args.method == "lora":
            (final_artifact / "adapter_run_config.json").write_text(
                json.dumps(
                    {
                        "method": "lora",
                        "target_mode": TARGET_MODE,
                        "base_model_name_or_path": args.model,
                        "base_revision": revision,
                        "initial_adapter": initial_adapter,
                        "input_manifest_sha256": manifest["_manifest_sha256"],
                        "loss_scope": args.loss_scope,
                        "adapter": peft_metadata,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        artifact_hash = tree_sha256(final_artifact)
    report = {
        "status": "scored" if args.eval_only else "trained_and_scored",
        "method": args.method,
        "runtime": raw_event_sft.runtime_snapshot(),
        "training_runtime": runtime,
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "peft": peft_metadata,
        "target_mode": TARGET_MODE,
        "task_boundary": (
            "direct public-consumer self-service responses for synthetic project scenarios"
            if TARGET_MODE == "public_consumer_response"
            else "internal assistant suggestions for synthetic project scenarios"
        ),
        "model": {
            "id_or_path": args.model,
            "revision": revision,
            "base_model_name_or_path": model_lineage["base_model_name_or_path"],
            "base_revision": model_lineage["base_revision"],
            "parameter_count": total_parameters,
            "trainable_parameter_count": trainable_parameters,
            "full_parameter_update": (
                None if args.eval_only else trainable_parameters == total_parameters
            ),
            "trainable_fraction": round(trainable_parameters / total_parameters, 8),
            "dtype": "fp16" if fp16 else "fp32",
            "assistant_end_token": ASSISTANT_END_TOKEN,
            "assistant_end_token_id": assistant_end_id,
            "model_load_seconds": model_load_seconds,
            "adapter_load_seconds": adapter_load_seconds,
        },
        "data": {
            "input_manifest_sha256": manifest["_manifest_sha256"],
            "source_file_sha256": manifest["source_file_sha256"],
            "source_artifact_version": manifest["source_artifact_version"],
            "review_file_sha256": manifest["review_file_sha256"],
            "review_packet_contract_hashes": manifest["review_packet_contract_hashes"],
            "review_packet_reference_artifact_hashes": manifest[
                "review_packet_reference_artifact_hashes"
            ],
            "review_context_hashes_sha256": canonical_sha256(
                {
                    "train": sorted(
                        {row["review_context_hashes_sha256"] for row in train_rows}
                    ),
                    evaluation_split: sorted(
                        {
                            row["review_context_hashes_sha256"]
                            for row in evaluation_rows
                        }
                    ),
                }
            ),
            "train_rows": len(train_dataset) if train_dataset else None,
            "train_jsonl_sha256": manifest["split_reports"]["train"]["data_sha256"],
            "train_sample_ids_sha256": sample_ids_sha256(train_rows) if train_rows else None,
            "max_train_samples": args.max_train_samples if not args.eval_only else None,
            "evaluation_split": evaluation_split,
            "evaluation_rows": len(evaluation_dataset),
            "evaluation_jsonl_sha256": manifest["split_reports"][evaluation_split]["data_sha256"],
            "evaluation_sample_ids_sha256": sample_ids_sha256(evaluation_rows),
            "holdout_jsonl_sha256": manifest["split_reports"]["holdout"]["data_sha256"],
            "holdout_loaded": evaluation_split == "holdout",
            "holdout_used_for_selection": False,
            "loss_scope": args.loss_scope,
            "train_input_tokens": train_dataset.input_token_count if train_dataset else None,
            "train_supervised_next_tokens": train_dataset.supervised_token_count if train_dataset else None,
            "evaluation_input_tokens": evaluation_dataset.input_token_count,
            "evaluation_supervised_next_tokens": evaluation_dataset.supervised_token_count,
            "max_seq_length": args.max_seq_length,
            "train_truncated_examples": train_dataset.truncated_examples if train_dataset else None,
            "evaluation_truncated_examples": evaluation_dataset.truncated_examples,
            "test_used": False,
        },
        "training": {
            "initial_adapter": initial_adapter,
            "actual_train_steps": actual_train_steps,
            "max_steps": None if args.eval_only else args.max_steps,
            "max_train_samples": args.max_train_samples if not args.eval_only else None,
            "resumed_from_checkpoint": args.resume_from_checkpoint,
            "per_device_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_batch_size_per_process": (
                args.batch_size * args.gradient_accumulation_steps
                if not args.eval_only
                else None
            ),
            "learning_rate": None if args.eval_only else args.learning_rate,
            "seed": args.seed,
            "data_seed": args.seed,
            "optimizer": "adamw_torch" if not args.eval_only else None,
            "optimizer_args": None,
            "lr_scheduler_type": "cosine" if not args.eval_only else None,
            "lr_scheduler_kwargs": None,
            "warmup_steps": max(1, args.max_steps // 50) if not args.eval_only else None,
            "weight_decay": 0.01 if not args.eval_only else None,
            "adam_beta1": 0.9 if not args.eval_only else None,
            "adam_beta2": 0.999 if not args.eval_only else None,
            "adam_epsilon": 1e-8 if not args.eval_only else None,
            "max_grad_norm": 1.0 if not args.eval_only else None,
            "world_size": int(training_args.world_size) if not args.eval_only else None,
            "gradient_checkpointing": gradient_checkpointing,
            "precision_requested": args.precision,
            "precision_effective": "fp16" if fp16 else "fp32",
            "bf16": False,
            "max_seq_length": args.max_seq_length,
            "train_metrics": train_metrics,
            "evaluation_loss_metrics": eval_loss_metrics,
            "task_generation_metrics": generation_metrics,
            "elapsed_seconds": train_seconds,
            "peak_allocated_gib": peak_allocated,
            "peak_reserved_gib": peak_reserved,
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "accelerate_version": __import__("accelerate").__version__,
            "peft_version": (
                getattr(__import__("peft"), "__version__", None)
                if args.method == "lora"
                else None
            ),
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            ),
        },
        "interpretation_boundary": (
            "Dev token loss and generated text do not establish policy correctness, safety, "
            "or enterprise readiness. Review predictions with the versioned human rubric; "
            "this synthetic branch has no automatic behavior score."
        ),
        "artifacts": {
            "output_dir": str(output_dir),
            "checkpoint_dir": str(output_dir / "final_model") if not args.eval_only else None,
            "adapter_dir": (
                str(output_dir / "final_model")
                if args.method == "lora" and not args.eval_only
                else str(args.adapter_path.resolve())
                if args.method == "lora"
                else None
            ),
            "checkpoint_or_adapter_sha256": artifact_hash,
            "predictions_file": generation_metrics["predictions_file"],
        },
    }
    report_path = output_dir / "run-report.json"
    raw_event_sft.set_cuda_oom_phase("run_report_write")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "method": args.method,
                "loss_scope": args.loss_scope,
                "evaluation_split": evaluation_split,
                "eval_loss": eval_loss_metrics.get("eval_loss"),
                "dev_prediction_rows": generation_metrics["rows"],
                "report": str(report_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
