#!/usr/bin/env python3
"""Run full-parameter SFT or score a pinned raw-action-event checkpoint.

This branch reproduces the next recorded ABCD action-event name, conditional
on the target row already being known to be an action event. It is not an
approved customer-action recommendation model.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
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

from cuda_oom_reporting import (
    begin_cuda_oom_tracking,
    capture_cuda_ooms,
    mark_cuda_peak_stats_reset,
    set_cuda_oom_phase,
    update_cuda_oom_context,
)


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
SFT_FORMAT_VERSION = "raw-action-event-sft-v0.4"
ROW_SELECTION_POLICY = (
    "raw action rows with prior_customer_turn_count > 0; matches "
    "baseline_action_event.py eligibility"
)
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B"
DEFAULT_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
EXPECTED_ROWS = {"train": 29_186, "dev": 3_684}
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-sft.txt"
HISTORY_PREFIX = "目标之前的历史：\n"
ROLE_MARKER = re.compile(r"(?m)^<[^>\r\n]{1,64}> ")
GALORE_TORCH_VERSION = "1.0"
GALORE_TARGET_MODULES = [r".*self_attn.*", r".*mlp.*"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_ids_sha256(records: list[dict[str, Any]]) -> str | None:
    if not records:
        return None
    sample_ids = [record["sample_id"] for record in records]
    payload = json.dumps(sample_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def code_provenance() -> dict[str, str]:
    return {
        "runner_file": Path(__file__).name,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "requirements_file": REQUIREMENTS_PATH.name,
        "requirements_sha256": sha256_file(REQUIREMENTS_PATH),
    }


def tokenizer_fingerprint(tokenizer: Any) -> dict[str, Any]:
    vocabulary = tokenizer.get_vocab()
    vocabulary_payload = json.dumps(
        vocabulary, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    backend_payload = (
        backend_tokenizer.to_str().encode("utf-8")
        if backend_tokenizer is not None and hasattr(backend_tokenizer, "to_str")
        else b""
    )
    chat_template_payload = json.dumps(
        getattr(tokenizer, "chat_template", None),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    special_tokens_payload = json.dumps(
        tokenizer.special_tokens_map,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return {
        "tokenizer_class": tokenizer.__class__.__name__,
        "is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "vocabulary_sha256": hashlib.sha256(vocabulary_payload).hexdigest(),
        "backend_sha256": hashlib.sha256(backend_payload).hexdigest(),
        "chat_template_sha256": hashlib.sha256(chat_template_payload).hexdigest(),
        "special_tokens_sha256": hashlib.sha256(special_tokens_payload).hexdigest(),
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
    }


def runtime_snapshot() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    visible_devices = []
    if cuda_available:
        for visible_ordinal in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(visible_ordinal)
            visible_devices.append(
                {
                    "visible_ordinal": visible_ordinal,
                    "name": properties.name,
                    "compute_capability": f"{properties.major}.{properties.minor}",
                    "total_memory_gib": round(properties.total_memory / (1024**3), 3),
                }
            )
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "accelerate_version": __import__("accelerate").__version__,
        "torch_cuda_runtime_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": cuda_available,
        "visible_device_count": len(visible_devices),
        "visible_devices": visible_devices,
    }


def gpu_memory_snapshot() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    visible_devices = []
    if cuda_available:
        for visible_ordinal in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(visible_ordinal)
            visible_devices.append(
                {
                    "visible_ordinal": visible_ordinal,
                    "name": torch.cuda.get_device_name(visible_ordinal),
                    "free_memory_gib": round(free_bytes / (1024**3), 3),
                    "total_memory_gib": round(total_bytes / (1024**3), 3),
                }
            )
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source": "torch.cuda.mem_get_info",
        "scope": "global_device_memory",
        "cuda_available": cuda_available,
        "visible_device_count": len(visible_devices),
        "visible_devices": visible_devices,
    }


def galore_preflight(optimizer: str) -> dict[str, Any]:
    if optimizer != "galore_adamw":
        return {
            "optimizer": optimizer,
            "package_version": None,
            "target_modules": [],
            "optim_args": None,
        }
    try:
        package_version = importlib.metadata.version("galore-torch")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "GaLore requires galore-torch==1.0; install requirements-sft.txt in the target environment."
        ) from error
    if package_version != GALORE_TORCH_VERSION:
        raise RuntimeError(
            f"Expected galore-torch=={GALORE_TORCH_VERSION}, found {package_version}."
        )
    try:
        galore_module = importlib.import_module("galore_torch")
    except Exception as error:
        raise RuntimeError(f"galore-torch=={GALORE_TORCH_VERSION} cannot be imported: {error}") from error
    if not hasattr(galore_module, "GaLoreAdamW"):
        raise RuntimeError("galore-torch does not expose the expected GaLoreAdamW class.")
    try:
        from transformers.training_args import OptimizerNames
    except ImportError as error:
        raise RuntimeError("Transformers does not expose its optimizer registry.") from error
    supported_optimizers = {str(member.value) for member in OptimizerNames}
    if "galore_adamw" not in supported_optimizers:
        raise RuntimeError("Installed Transformers does not register the galore_adamw optimizer.")
    argument_names = set(inspect.signature(TrainingArguments).parameters)
    missing = {"optim_target_modules", "optim_args"} - argument_names
    if missing:
        raise RuntimeError(
            "Installed Transformers TrainingArguments does not expose required GaLore fields: "
            + ", ".join(sorted(missing))
        )
    return {
        "optimizer": optimizer,
        "package_version": package_version,
        "target_modules": list(GALORE_TARGET_MODULES),
        "optim_args": None,
    }


def find_galore_linear_targets(model: Any, rank: int) -> list[str]:
    patterns = [re.compile(pattern) for pattern in GALORE_TARGET_MODULES]
    names: list[str] = []
    for name, module in model.named_modules():
        if not name or not any(pattern.fullmatch(name) for pattern in patterns):
            continue
        if not isinstance(module, torch.nn.Linear):
            continue
        if module.weight.ndim != 2 or min(module.weight.shape) <= rank:
            raise ValueError(
                f"GaLore rank {rank} must be smaller than both dimensions of {name} "
                f"with weight shape {tuple(module.weight.shape)}."
            )
        names.append(name)
    if not names:
        raise ValueError(
            "The configured GaLore regexes matched no nn.Linear layers; inspect the model module names."
        )
    return names


def optimizer_state_tensor_bytes(state: Any) -> int:
    """Count unique tensor storage under optimizer state, including GaLore projector objects."""
    seen_objects: set[int] = set()
    seen_storage: set[tuple[str, int, int]] = set()
    total_bytes = 0

    def visit(value: Any) -> None:
        nonlocal total_bytes
        if torch.is_tensor(value):
            try:
                storage = value.untyped_storage()
                storage_bytes = storage.nbytes()
                storage_key = (str(value.device), storage.data_ptr(), storage_bytes)
            except (AttributeError, RuntimeError):
                storage_bytes = value.numel() * value.element_size()
                storage_key = (str(value.device), value.data_ptr(), storage_bytes)
            if storage_key not in seen_storage:
                seen_storage.add(storage_key)
                total_bytes += storage_bytes
            return
        object_id = id(value)
        if object_id in seen_objects:
            return
        if isinstance(value, dict):
            seen_objects.add(object_id)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, (list, tuple, set)):
            seen_objects.add(object_id)
            for nested in value:
                visit(nested)
        elif value.__class__.__module__.startswith("galore_torch"):
            seen_objects.add(object_id)
            try:
                attributes = vars(value).values()
            except TypeError:
                return
            for nested in attributes:
                visit(nested)

    visit(state)
    return total_bytes


def path_outside_repo(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            f"Dialogue-bearing {label} data and model outputs must stay outside "
            "the Git repository; use /tmp or a local model volume."
        )
    return resolved


def resolve_revision(model_id: str, requested: str | None) -> str | None:
    revision = requested
    if revision is None and model_id == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--revision must be a full lowercase 40-character commit SHA.")
    if revision is None and not Path(model_id).exists():
        raise ValueError(
            "Pass --revision with a full commit SHA for an unpinned Hub model."
        )
    return revision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory from prepare_sft_raw_event.py, stored outside the repo.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--revision",
        help="Full Hub commit SHA; the project's Qwen2.5-1.5B Base is pinned by default.",
    )
    parser.add_argument(
        "--loss-scope",
        choices=("full_sequence", "assistant_only"),
        default="assistant_only",
        help="Train on all chat tokens or mask the prompt and train the assistant completion only.",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--preflight-report",
        type=Path,
        help="Write the preflight JSON to a new path outside the input and run directories.",
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=256,
        help="Stable hash-selected dev subset for routine runs; use 0 for all dev rows.",
    )
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--generation-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--optimizer",
        choices=("adamw_torch", "galore_adamw"),
        default="adamw_torch",
        help="Full-parameter optimizer; GaLore applies low-rank gradient projection to selected Linear layers.",
    )
    parser.add_argument("--galore-rank", type=int, default=64)
    parser.add_argument("--galore-update-proj-gap", type=int, default=50)
    parser.add_argument("--galore-scale", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision", choices=("auto", "fp16", "fp32"), default="auto"
    )
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model/tokenizer only from the local Hugging Face cache.",
    )
    return parser.parse_args()


def verify_input_manifest(input_dir: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format_version") != SFT_FORMAT_VERSION:
        raise ValueError(f"Expected {SFT_FORMAT_VERSION} input.")
    if manifest.get("target_mode") != "raw_action_event":
        raise ValueError("Expected target_mode=raw_action_event.")
    if manifest.get("row_selection") != ROW_SELECTION_POLICY:
        raise ValueError("Unexpected raw-action row-selection policy.")
    if manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("Unexpected ABCD source revision.")
    if manifest.get("source_dataset_sha256") != SOURCE_SHA256:
        raise ValueError("Unexpected ABCD dataset hash.")
    if manifest.get("included_splits") != ["train", "dev"]:
        raise ValueError("SFT data must contain exactly the train and dev splits.")
    if manifest.get("test_policy") != "test was not exported":
        raise ValueError("Input manifest does not confirm test was excluded.")

    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("Input manifest has no split_reports object.")
    paths: dict[str, Path] = {"manifest": manifest_path}
    for split in ("train", "dev"):
        report = reports.get(split)
        if not isinstance(report, dict) or report.get("rows") != EXPECTED_ROWS[split]:
            raise ValueError(f"Unexpected {split} row count in SFT manifest.")
        data_name = report.get("data_file")
        lineage_name = report.get("lineage_file")
        if not isinstance(data_name, str) or not isinstance(lineage_name, str):
            raise ValueError(f"Missing {split} data or lineage filename.")
        data_path = input_dir / data_name
        lineage_path = input_dir / lineage_name
        if not data_path.is_file() or not lineage_path.is_file():
            raise FileNotFoundError(f"Missing {split} data or lineage file.")
        if sha256_file(data_path) != report.get("data_sha256"):
            raise ValueError(f"{split} data hash does not match the manifest.")
        if sha256_file(lineage_path) != report.get("lineage_sha256"):
            raise ValueError(f"{split} lineage hash does not match the manifest.")
        paths[f"{split}_data"] = data_path
        paths[f"{split}_lineage"] = lineage_path
    manifest["_manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    return manifest, paths


def decode_json_lines(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(item)
    return rows


def select_stable_subset(
    data_rows: list[dict[str, Any]],
    lineage_rows: list[dict[str, Any]],
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if limit < 0:
        raise ValueError("Sample limits must be zero (all rows) or a positive integer.")
    if limit == 0 or len(data_rows) <= limit:
        return data_rows, lineage_rows
    indexes = sorted(
        range(len(data_rows)),
        key=lambda index: hashlib.sha256(
            lineage_rows[index]["sample_id"].encode("utf-8")
        ).digest(),
    )[:limit]
    indexes.sort()
    return [data_rows[index] for index in indexes], [lineage_rows[index] for index in indexes]


def load_records(
    data_path: Path,
    lineage_path: Path,
    split: str,
    limit: int,
) -> list[dict[str, Any]]:
    data_rows = decode_json_lines(data_path)
    lineage_rows = decode_json_lines(lineage_path)
    expected = EXPECTED_ROWS[split]
    if len(data_rows) != expected or len(lineage_rows) != expected:
        raise ValueError(
            f"{split}: expected {expected} data and lineage rows, found "
            f"{len(data_rows)} and {len(lineage_rows)}."
        )
    seen_ids: set[str] = set()
    for index, (row, lineage) in enumerate(zip(data_rows, lineage_rows, strict=True)):
        sample_id = lineage.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
            raise ValueError(f"{split}:{index}: missing or duplicate source sample ID.")
        seen_ids.add(sample_id)
        if lineage.get("row_index") != index:
            raise ValueError(f"{split}:{index}: lineage row_index mismatch.")
        if lineage.get("split") != split or lineage.get("target_mode") != "raw_action_event":
            raise ValueError(f"{split}:{index}: lineage split/target mode mismatch.")
        if int(lineage.get("prior_customer_turn_count", -1)) <= 0:
            raise ValueError(f"{split}:{index}: row lacks prior customer context.")
    data_rows, lineage_rows = select_stable_subset(data_rows, lineage_rows, limit)

    records = []
    for row, lineage in zip(data_rows, lineage_rows, strict=True):
        prompt = row.get("prompt")
        completion = row.get("completion")
        if not isinstance(prompt, list) or not prompt or not isinstance(completion, list):
            raise ValueError("Each SFT row needs prompt and completion message lists.")
        if len(completion) != 1 or completion[0].get("role") != "assistant":
            raise ValueError("The raw-event SFT target must be one assistant completion.")
        if any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt + completion
        ):
            raise ValueError("Every message must contain string role and content fields.")
        if any(message.get("role") == "assistant" for message in prompt):
            raise ValueError("The raw-event prompt must not contain the target assistant answer.")
        try:
            target = json.loads(completion[0]["content"])
        except json.JSONDecodeError as error:
            raise ValueError("Assistant completion is not valid JSON.") from error
        action_name = target.get("action_name") if isinstance(target, dict) else None
        if not isinstance(action_name, str) or not action_name:
            raise ValueError("Expected a non-empty action_name in the assistant target.")
        records.append(
            {
                "sample_id": lineage["sample_id"],
                "row_index": lineage["row_index"],
                "prompt": prompt,
                "completion": completion,
                "gold_action_name": action_name,
            }
        )
    return records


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


def render_prompt_and_full(
    tokenizer: Any,
    prompt: list[dict[str, str]],
    completion: list[dict[str, str]],
) -> tuple[list[int], list[int]]:
    prefix_ids = apply_template(tokenizer, prompt, add_generation_prompt=True)
    full_ids = apply_template(tokenizer, prompt + completion, add_generation_prompt=False)
    return prefix_ids, full_ids


def truncate_oldest_history_turn(
    tokenizer: Any,
    prompt: list[dict[str, str]],
) -> tuple[list[dict[str, str]], int, bool]:
    adjusted = copy.deepcopy(prompt)
    user_messages = [message for message in adjusted if message.get("role") == "user"]
    if len(user_messages) != 1 or not user_messages[0]["content"].startswith(HISTORY_PREFIX):
        raise ValueError(
            "Overlength example cannot be safely trimmed: expected the project's "
            "single role-tagged history user message."
        )
    user_message = user_messages[0]
    history = user_message["content"][len(HISTORY_PREFIX) :]
    markers = list(ROLE_MARKER.finditer(history))
    if len(markers) > 1:
        user_message["content"] = (
            HISTORY_PREFIX
            + "[更早历史轮次已截断]\n"
            + history[markers[1].start() :]
        )
        return adjusted, 1, False
    if len(markers) == 1:
        marker = markers[0].group(0).rstrip()
        body = history[markers[0].end() :]
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        if len(body_ids) <= 1:
            raise ValueError("Cannot trim the final history turn without removing its role tag.")
        keep_count = max(1, len(body_ids) * 2 // 3)
        tail = tokenizer.decode(body_ids[-keep_count:], skip_special_tokens=False)
        user_message["content"] = HISTORY_PREFIX + marker + " [较早内容已截断]\n" + tail
        return adjusted, 0, True
    if history == "[此前没有历史轮次]":
        raise ValueError("Static system/prompt/target tokens already exceed max sequence length.")
    raise ValueError("Cannot identify role-tagged turn boundaries for safe truncation.")


class EncodedSFTDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_seq_length: int,
        loss_scope: str,
        assistant_end_id: int,
        keep_generation_prompts: bool,
    ) -> None:
        self.features: list[dict[str, torch.Tensor]] = []
        self.sample_ids: list[str] = []
        self.row_indexes: list[int] = []
        self.gold_action_names: list[str] = []
        self.truncated_flags: list[bool] = []
        self.generation_prompts: list[torch.Tensor] = []
        self.document_count = 0
        self.input_token_count = 0
        self.supervised_token_count = 0
        self.completion_token_count = 0
        self.truncated_examples = 0
        self.truncated_history_turns = 0
        self.truncated_turn_contents = 0
        self.max_observed_length = 0

        if loss_scope not in {"full_sequence", "assistant_only"}:
            raise ValueError(f"Unexpected loss scope: {loss_scope}")
        for record in records:
            prompt = copy.deepcopy(record["prompt"])
            completion = record["completion"]
            prefix_ids, full_ids = render_prompt_and_full(tokenizer, prompt, completion)
            if full_ids[: len(prefix_ids)] != prefix_ids:
                raise ValueError(
                    f"{record['sample_id']}: chat template is not prefix-preserving; "
                    "cannot create a safe assistant-only mask."
                )
            completion_ids = full_ids[len(prefix_ids) :]
            if not completion_ids or assistant_end_id not in completion_ids:
                raise ValueError(
                    f"{record['sample_id']}: assistant completion or configured "
                    "assistant end token is missing from the target span."
                )

            was_truncated = False
            while len(full_ids) > max_seq_length:
                prompt, removed_turns, trimmed_turn_content = truncate_oldest_history_turn(
                    tokenizer, prompt
                )
                self.truncated_history_turns += removed_turns
                self.truncated_turn_contents += int(trimmed_turn_content)
                was_truncated = True
                prefix_ids, full_ids = render_prompt_and_full(tokenizer, prompt, completion)
                if full_ids[: len(prefix_ids)] != prefix_ids:
                    raise ValueError(
                        f"{record['sample_id']}: prefix mismatch after history truncation."
                    )
                completion_ids = full_ids[len(prefix_ids) :]
                if not completion_ids or assistant_end_id not in completion_ids:
                    raise ValueError(
                        f"{record['sample_id']}: truncation changed the assistant target."
                    )
            self.truncated_examples += int(was_truncated)

            if loss_scope == "assistant_only":
                labels = [-100] * len(prefix_ids) + completion_ids
            else:
                labels = full_ids.copy()
            supervised_count = sum(label != -100 for label in labels[1:])
            if supervised_count == 0:
                raise ValueError(f"{record['sample_id']}: example has no supervised next token.")

            self.features.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.int32),
                    "labels": torch.tensor(labels, dtype=torch.int32),
                }
            )
            if keep_generation_prompts:
                self.generation_prompts.append(torch.tensor(prefix_ids, dtype=torch.int32))
                self.gold_action_names.append(record["gold_action_name"])
                self.sample_ids.append(record["sample_id"])
                self.row_indexes.append(record["row_index"])
                self.truncated_flags.append(was_truncated)
            self.document_count += 1
            self.input_token_count += len(full_ids)
            self.completion_token_count += len(completion_ids)
            self.supervised_token_count += supervised_count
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
        input_ids = torch.full(
            (batch_size, max_length), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
        for row, feature in enumerate(features):
            length = feature["input_ids"].numel()
            input_ids[row, :length] = feature["input_ids"].long()
            attention_mask[row, :length] = 1
            labels[row, :length] = feature["labels"].long()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def choose_fp16(precision: str) -> bool:
    if precision == "fp16":
        if not torch.cuda.is_available():
            raise RuntimeError("fp16 was requested but CUDA is unavailable.")
        return True
    if precision == "fp32":
        return False
    return torch.cuda.is_available()


def get_assistant_end_id(tokenizer: Any, token_text: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token_text)
    if token_id is None or token_id == tokenizer.unk_token_id:
        raise ValueError(f"Assistant end token {token_text!r} is not in the tokenizer.")
    if token_id not in tokenizer.all_special_ids:
        raise ValueError(f"Assistant end token {token_text!r} is not a special token.")
    return int(token_id)


def parse_action_name(text: str) -> str | None:
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or set(value) != {"action_name"}:
        return None
    action_name = value.get("action_name")
    return action_name if isinstance(action_name, str) and action_name else None


def metric_summary(gold: list[str], predicted: list[str | None]) -> dict[str, Any]:
    labels = sorted(set(gold) | {value if value is not None else "__INVALID__" for value in predicted})
    per_label = {}
    f1_values = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        denominator = 2 * tp + fp + fn
        f1 = (2 * tp / denominator) if denominator else 0.0
        per_label[label] = {"support": sum(value == label for value in gold), "f1": round(f1, 6)}
        f1_values.append(f1)
    sample_count = len(gold)
    valid_count = sum(value is not None for value in predicted)
    correct_count = sum(g == p for g, p in zip(gold, predicted, strict=True))
    return {
        "sample_count": sample_count,
        "valid_json_rate": round(valid_count / sample_count, 6) if sample_count else None,
        "exact_action_accuracy": round(correct_count / sample_count, 6) if sample_count else None,
        "macro_f1": round(sum(f1_values) / len(f1_values), 6) if f1_values else None,
        "labels_in_metric": len(labels),
        "per_label": per_label,
    }


def select_generation_indexes(dataset: EncodedSFTDataset, limit: int) -> list[int]:
    if limit < 0:
        raise ValueError("--eval-limit must be zero or a positive integer.")
    indexes = list(range(len(dataset)))
    if limit and len(indexes) > limit:
        indexes = sorted(
            indexes,
            key=lambda index: hashlib.sha256(
                dataset.sample_ids[index].encode("utf-8")
            ).digest(),
        )[:limit]
        indexes.sort(key=lambda index: dataset.row_indexes[index])
    return indexes


def generate_eval_predictions(
    model: Any,
    tokenizer: Any,
    dataset: EncodedSFTDataset,
    output_path: Path,
    eval_limit: int,
    batch_size: int,
    max_new_tokens: int,
    assistant_end_id: int,
) -> dict[str, Any]:
    indexes = select_generation_indexes(dataset, eval_limit)
    if not indexes:
        raise ValueError("Development set selection is empty.")
    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    all_gold: list[str] = []
    all_predictions: list[str | None] = []
    started = time.perf_counter()
    verifier_predictions_path = output_path.with_name("verifier-predictions.jsonl")
    with (
        output_path.open("w", encoding="utf-8", newline="\n") as stream,
        verifier_predictions_path.open("w", encoding="utf-8", newline="\n") as verifier_stream,
    ):
        for offset in range(0, len(indexes), batch_size):
            batch_indexes = indexes[offset : offset + batch_size]
            prompts = [dataset.generation_prompts[index] for index in batch_indexes]
            padded_length = max(prompt.numel() for prompt in prompts)
            input_ids = torch.full(
                (len(prompts), padded_length), pad_id, dtype=torch.long
            )
            attention_mask = torch.zeros((len(prompts), padded_length), dtype=torch.long)
            for row, prompt in enumerate(prompts):
                length = prompt.numel()
                input_ids[row, padded_length - length :] = prompt.long()
                attention_mask[row, padded_length - length :] = 1
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                    eos_token_id=assistant_end_id,
                    use_cache=True,
                )
            generated_tokens = generated[:, padded_length:]
            decoded = tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for index, text in zip(batch_indexes, decoded, strict=True):
                predicted_action = parse_action_name(text)
                gold_action = dataset.gold_action_names[index]
                all_gold.append(gold_action)
                all_predictions.append(predicted_action)
                verifier_stream.write(
                    json.dumps(
                        {
                            "sample_id": dataset.sample_ids[index],
                            "completion": text,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
                stream.write(
                    json.dumps(
                        {
                            "sample_id": dataset.sample_ids[index],
                            "row_index": dataset.row_indexes[index],
                            "gold_action_name": gold_action,
                            "predicted_action_name": predicted_action,
                            "valid_json": predicted_action is not None,
                            "exact_match": predicted_action == gold_action,
                            "truncated_for_max_seq_length": dataset.truncated_flags[index],
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
    return {
        **metric_summary(all_gold, all_predictions),
        "selection": (
            "all dev rows"
            if len(indexes) == len(dataset)
            else "stable SHA-256 sample_id subset, then source-row order"
        ),
        "selected_rows": len(indexes),
        "generation_seconds": round(time.perf_counter() - started, 3),
        "max_new_tokens": max_new_tokens,
        "decoding": {
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "eos_token_id": assistant_end_id,
        },
        "predictions_file": str(output_path),
        "predictions_sha256": sha256_file(output_path),
        "verifier_predictions_file": str(verifier_predictions_path),
        "verifier_predictions_sha256": sha256_file(verifier_predictions_path),
    }


@capture_cuda_ooms
def main() -> int:
    args = parse_args()
    input_dir = path_outside_repo(args.input_dir, "input")
    output_dir = path_outside_repo(args.output_dir, "output")
    preflight_report_path = None
    if args.preflight_report is not None:
        if not args.preflight_only:
            raise ValueError("--preflight-report can only be used with --preflight-only.")
        if args.preflight_report.expanduser().is_symlink():
            raise ValueError("--preflight-report must not be a symbolic link.")
        preflight_report_path = path_outside_repo(
            args.preflight_report, "preflight report"
        )
        if (
            preflight_report_path.is_relative_to(input_dir)
            or input_dir.is_relative_to(preflight_report_path)
        ):
            raise ValueError("--preflight-report must not overlap with --input-dir.")
        if (
            preflight_report_path.is_relative_to(output_dir)
            or output_dir.is_relative_to(preflight_report_path)
        ):
            raise ValueError("--preflight-report must stay outside --output-dir.")
        if preflight_report_path.exists():
            raise FileExistsError(
                f"Preflight report already exists: {preflight_report_path}. "
                "Choose a new path to preserve each preflight result."
            )
    if min(args.max_seq_length, args.batch_size, args.gradient_accumulation_steps,
           args.generation_batch_size, args.max_new_tokens) < 1:
        raise ValueError("Sequence, batch, accumulation, and generation sizes must be positive.")
    if not args.eval_only and not args.preflight_only and min(
        args.max_steps, args.eval_steps, args.save_steps
    ) < 1:
        raise ValueError("Training and checkpoint step counts must be positive.")
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")
    if args.galore_rank < 1 or args.galore_update_proj_gap < 1 or args.galore_scale <= 0:
        raise ValueError("GaLore rank, projection update gap, and scale must be positive.")
    if args.max_train_samples < 0 or args.eval_limit < 0:
        raise ValueError("Sample limits must be zero (all) or a positive integer.")
    if args.preflight_only and args.eval_only:
        raise ValueError("Choose either --preflight-only or --eval-only.")
    if not args.preflight_only and output_dir.exists() and any(output_dir.iterdir()):
        if not args.resume_from_checkpoint or args.eval_only:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Use a new path; "
                "training resume is the only mode that reuses a run directory."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    begin_cuda_oom_tracking(output_dir, args)
    runtime = runtime_snapshot()
    implementation = code_provenance()
    optimizer_runtime = galore_preflight(args.optimizer)
    if args.optimizer == "galore_adamw":
        optimizer_runtime["optim_args"] = (
            f"rank={args.galore_rank}, update_proj_gap={args.galore_update_proj_gap}, "
            f"scale={args.galore_scale}"
        )

    manifest, paths = verify_input_manifest(input_dir)
    train_records: list[dict[str, Any]] = []
    if not args.eval_only:
        train_records = load_records(
            paths["train_data"],
            paths["train_lineage"],
            "train",
            args.max_train_samples,
        )
    train_sample_ids_sha256 = sample_ids_sha256(train_records)
    eval_records = load_records(
        paths["dev_data"],
        paths["dev_lineage"],
        "dev",
        args.eval_limit,
    )

    revision = resolve_revision(args.model, args.revision)
    model_lineage = {
        "base_model_name_or_path": args.model,
        "base_revision": revision,
    }
    model_lineage_path = Path(args.model) / "model_lineage.json"
    if args.eval_only and Path(args.model).is_dir() and model_lineage_path.is_file():
        stored_lineage = json.loads(model_lineage_path.read_text(encoding="utf-8"))
        if isinstance(stored_lineage, dict):
            model_lineage.update(stored_lineage)
    set_cuda_oom_phase("tokenizer_load_and_encode")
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
    assistant_end_token = "<|im_end|>"
    assistant_end_id = get_assistant_end_id(tokenizer, assistant_end_token)
    tokenizer_identity = tokenizer_fingerprint(tokenizer)

    train_dataset = None
    if train_records:
        train_dataset = EncodedSFTDataset(
            train_records,
            tokenizer,
            args.max_seq_length,
            args.loss_scope,
            assistant_end_id,
            keep_generation_prompts=False,
        )
    eval_dataset = EncodedSFTDataset(
        eval_records,
        tokenizer,
        args.max_seq_length,
        args.loss_scope,
        assistant_end_id,
        keep_generation_prompts=True,
    )
    del train_records, eval_records
    if train_dataset is not None and not len(train_dataset):
        raise ValueError("No train examples remain after selection.")

    preflight = {
        "status": "preflight_only" if args.preflight_only else "data_ready",
        "runtime": runtime,
        "gpu_memory_snapshot": gpu_memory_snapshot(),
        "code_provenance": implementation,
        "tokenizer": tokenizer_identity,
        "model": {"id_or_path": args.model, "revision": revision},
        "target_mode": "raw_action_event",
        "loss_scope": args.loss_scope,
        "optimizer": optimizer_runtime,
        "assistant_end_token": assistant_end_token,
        "input_manifest_sha256": manifest["_manifest_sha256"],
        "input_hashes": {
            "train_jsonl_gz": manifest["split_reports"]["train"]["data_sha256"],
            "train_lineage": manifest["split_reports"]["train"]["lineage_sha256"],
            "dev_jsonl_gz": manifest["split_reports"]["dev"]["data_sha256"],
            "dev_lineage": manifest["split_reports"]["dev"]["lineage_sha256"],
        },
        "train": (
            {
                "selected_rows": train_dataset.document_count,
                "sample_ids_sha256": train_sample_ids_sha256,
                "input_tokens": train_dataset.input_token_count,
                "completion_tokens": train_dataset.completion_token_count,
                "supervised_next_tokens": train_dataset.supervised_token_count,
                "truncated_examples": train_dataset.truncated_examples,
                "truncated_history_turns": train_dataset.truncated_history_turns,
                "truncated_turn_contents": train_dataset.truncated_turn_contents,
                "max_observed_sequence_length": train_dataset.max_observed_length,
            }
            if train_dataset
            else None
        ),
        "dev": {
            "selected_rows": eval_dataset.document_count,
            "input_tokens": eval_dataset.input_token_count,
            "completion_tokens": eval_dataset.completion_token_count,
            "supervised_next_tokens": eval_dataset.supervised_token_count,
            "truncated_examples": eval_dataset.truncated_examples,
            "truncated_history_turns": eval_dataset.truncated_history_turns,
            "truncated_turn_contents": eval_dataset.truncated_turn_contents,
            "max_observed_sequence_length": eval_dataset.max_observed_length,
            "selection": (
                "all dev rows"
                if args.eval_limit == 0 or args.eval_limit >= EXPECTED_ROWS["dev"]
                else "lowest SHA-256 sample_id values, then source-row order"
            ),
        },
        "truncation_policy": (
            "drop oldest complete role-tagged history turns; if a single turn remains "
            "overlength, retain its most recent token tail and keep the role marker; "
            "system prompt and target completion are preserved"
        ),
    }
    if preflight_report_path is not None:
        preflight["preflight_report_path"] = str(preflight_report_path)
        preflight_report_path.parent.mkdir(parents=True, exist_ok=True)
    update_cuda_oom_context(
        input_manifest_sha256=manifest["_manifest_sha256"],
        train_rows=(train_dataset.document_count if train_dataset is not None else 0),
        dev_rows=eval_dataset.document_count,
        model_id_or_path=args.model,
        model_revision=revision,
        optimizer=args.optimizer,
        loss_scope=args.loss_scope,
        preflight_status=preflight["status"],
    )
    preflight_json = json.dumps(preflight, ensure_ascii=False, indent=2)
    if preflight_report_path is not None:
        with preflight_report_path.open("x", encoding="utf-8") as report_file:
            report_file.write(preflight_json + "\n")
    print(preflight_json)
    if args.preflight_only:
        return 0

    fp16 = choose_fp16(args.precision)
    set_seed(args.seed)
    load_started = time.perf_counter()
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": args.local_files_only,
    }
    requested_dtype = torch.float16 if fp16 else torch.float32
    model_kwargs["dtype"] = requested_dtype
    set_cuda_oom_phase("base_model_load")
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    parameter_dtypes = {parameter.dtype for parameter in model.parameters()}
    if parameter_dtypes != {requested_dtype}:
        raise RuntimeError(f"Requested {requested_dtype}, loaded parameters with {parameter_dtypes}")
    model_load_seconds = round(time.perf_counter() - load_started, 3)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = not (not args.eval_only and not args.no_gradient_checkpointing)
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        model.generation_config.eos_token_id = assistant_end_id
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    galore_target_names = (
        find_galore_linear_targets(model, args.galore_rank)
        if not args.eval_only and args.optimizer == "galore_adamw"
        else []
    )
    if not args.eval_only and trainable_parameters != total_parameters:
        raise RuntimeError(
            "This chapter's branch must be full-parameter SFT; some model parameters are frozen."
        )

    training_args_kwargs: dict[str, Any] = {
        "optim": args.optimizer,
        "optim_args": optimizer_runtime["optim_args"],
    }
    if args.optimizer == "galore_adamw":
        training_args_kwargs["optim_target_modules"] = GALORE_TARGET_MODULES
    set_cuda_oom_phase("trainer_setup")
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
        lr_scheduler_kwargs=None,
        weight_decay=0.01,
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
        gradient_checkpointing=(
            not args.no_gradient_checkpointing and not args.eval_only
        ),
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        push_to_hub=False,
        **training_args_kwargs,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SFTDataCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
    )

    set_cuda_oom_phase("training" if not args.eval_only else "evaluation")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        mark_cuda_peak_stats_reset()
    train_started = time.perf_counter()
    train_metrics: dict[str, Any] | None = None
    actual_train_steps: int | None = None
    if not args.eval_only:
        train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        train_metrics = dict(train_result.metrics)
        actual_train_steps = int(train_result.global_step)
        trainer.model.config.use_cache = True
        if trainer.is_world_process_zero():
            set_cuda_oom_phase("checkpoint_save")
            final_model_dir = output_dir / "final_model"
            if final_model_dir.exists():
                raise FileExistsError(f"Refusing to overwrite {final_model_dir}.")
            trainer.save_model(str(final_model_dir))
            tokenizer.save_pretrained(final_model_dir)
            (final_model_dir / "model_lineage.json").write_text(
                json.dumps(model_lineage, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            trainer.save_metrics("train", train_metrics)
    train_seconds = round(time.perf_counter() - train_started, 3)
    training_optimizer_state_bytes = (
        optimizer_state_tensor_bytes(trainer.optimizer.state)
        if not args.eval_only and trainer.optimizer is not None
        else None
    )
    training_peak_allocated_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    training_peak_reserved_gib = (
        round(torch.cuda.max_memory_reserved() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )

    set_cuda_oom_phase("evaluation_loss")
    eval_loss_metrics = trainer.evaluate()
    predictions_path = output_dir / "dev-action-predictions.jsonl"
    set_cuda_oom_phase("evaluation_generation")
    generation_metrics = generate_eval_predictions(
        trainer.model,
        tokenizer,
        eval_dataset,
        predictions_path,
        eval_limit=args.eval_limit,
        batch_size=args.generation_batch_size,
        max_new_tokens=args.max_new_tokens,
        assistant_end_id=assistant_end_id,
    )
    checkpoint_path: Path | None = None
    if args.eval_only:
        model_path = Path(args.model).expanduser()
        if model_path.is_dir():
            checkpoint_path = model_path.resolve()
    else:
        checkpoint_path = (output_dir / "final_model").resolve()
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"Expected trained checkpoint directory: {checkpoint_path}")
    set_cuda_oom_phase("artifact_hashing")
    checkpoint_hash_started = time.perf_counter()
    checkpoint_sha256 = tree_sha256(checkpoint_path) if checkpoint_path is not None else None
    checkpoint_hash_seconds = (
        round(time.perf_counter() - checkpoint_hash_started, 3)
        if checkpoint_path is not None
        else None
    )
    source_training_report_path: Path | None = None
    source_training_report: dict[str, Any] | None = None
    if args.eval_only and Path(args.model).is_dir():
        candidate_report_path = Path(args.model).resolve().parent / "run-report.json"
        if candidate_report_path.is_file():
            candidate_report = json.loads(
                candidate_report_path.read_text(encoding="utf-8")
            )
            candidate_checkpoint = candidate_report.get("artifacts", {}).get("checkpoint_dir")
            candidate_model = candidate_report.get("model", {})
            same_checkpoint = (
                isinstance(candidate_checkpoint, str)
                and Path(candidate_checkpoint).expanduser().resolve()
                == Path(args.model).resolve()
            )
            same_base = (
                candidate_model.get("base_model_name_or_path")
                == model_lineage["base_model_name_or_path"]
                and candidate_model.get("base_revision") == model_lineage["base_revision"]
            )
            same_checkpoint_hash = (
                checkpoint_sha256 is not None
                and candidate_report.get("artifacts", {}).get("checkpoint_sha256")
                == checkpoint_sha256
            )
            if (
                candidate_report.get("status") == "trained_and_scored"
                and same_checkpoint
                and same_checkpoint_hash
                and same_base
                and candidate_report.get("code_provenance") == implementation
                and candidate_report.get("target_mode") == manifest["target_mode"]
                and candidate_report.get("data", {}).get("input_manifest_sha256")
                == manifest["_manifest_sha256"]
            ):
                source_training_report_path = candidate_report_path
                source_training_report = candidate_report
    source_training = source_training_report.get("training", {}) if source_training_report else {}
    source_training_data = source_training_report.get("data", {}) if source_training_report else {}

    def source_or_current(key: str, current_value: Any) -> Any:
        if key in source_training:
            return source_training[key]
        return current_value if not args.eval_only else None

    def source_data_or_current(key: str, current_value: Any) -> Any:
        if key in source_training_data:
            return source_training_data[key]
        return current_value if not args.eval_only else None

    training_provenance = (
        {
            "status": "linked_source_run",
            "source_run_report": str(source_training_report_path),
            "source_run_report_sha256": sha256_file(source_training_report_path),
        }
        if source_training_report_path is not None
        else {"status": "unavailable" if args.eval_only else "current_run"}
    )
    current_runtime = runtime_snapshot()
    report = {
        "status": "scored" if args.eval_only else "trained_and_scored",
        "runtime": current_runtime,
        "target_mode": manifest["target_mode"],
        "task_boundary": manifest["task"],
        "tokenizer": tokenizer_identity,
        "model": {
            "id_or_path": args.model,
            "revision": revision,
            "base_model_name_or_path": model_lineage["base_model_name_or_path"],
            "base_revision": model_lineage["base_revision"],
            "parameter_count": total_parameters,
            "trainable_parameter_count": trainable_parameters,
            "full_parameter_update": trainable_parameters == total_parameters,
            "dtype": "fp16" if requested_dtype == torch.float16 else "fp32",
            "verified_parameter_dtypes": sorted(map(str, parameter_dtypes)),
            "assistant_end_token": assistant_end_token,
            "assistant_end_token_id": assistant_end_id,
            "model_load_seconds": model_load_seconds,
        },
        "data": {
            "input_manifest_sha256": manifest["_manifest_sha256"],
            "train_sample_ids_sha256": source_data_or_current(
                "train_sample_ids_sha256", train_sample_ids_sha256
            ),
            "train_rows": source_data_or_current(
                "train_rows", train_dataset.document_count if train_dataset else None
            ),
            "train_jsonl_sha256": manifest["split_reports"]["train"]["data_sha256"],
            "train_lineage_sha256": manifest["split_reports"]["train"]["lineage_sha256"],
            "eval_rows": eval_dataset.document_count,
            "eval_jsonl_sha256": manifest["split_reports"]["dev"]["data_sha256"],
            "eval_lineage_sha256": manifest["split_reports"]["dev"]["lineage_sha256"],
            "loss_scope": args.loss_scope,
            "train_input_tokens": train_dataset.input_token_count if train_dataset else None,
            "train_supervised_next_tokens": (
                train_dataset.supervised_token_count if train_dataset else None
            ),
            "eval_input_tokens": eval_dataset.input_token_count,
            "eval_supervised_next_tokens": eval_dataset.supervised_token_count,
            "max_seq_length": args.max_seq_length,
            "train_truncated_examples": train_dataset.truncated_examples if train_dataset else None,
            "train_truncated_history_turns": (
                train_dataset.truncated_history_turns if train_dataset else None
            ),
            "train_truncated_turn_contents": (
                train_dataset.truncated_turn_contents if train_dataset else None
            ),
            "eval_truncated_examples": eval_dataset.truncated_examples,
            "eval_truncated_history_turns": eval_dataset.truncated_history_turns,
            "eval_truncated_turn_contents": eval_dataset.truncated_turn_contents,
            "eval_subset_policy": preflight["dev"]["selection"],
            "test_used": False,
        },
        "training": {
            "actual_train_steps": source_or_current(
                "actual_train_steps", actual_train_steps
            ),
            "max_steps": source_or_current("max_steps", args.max_steps),
            "max_train_samples": source_or_current(
                "max_train_samples", args.max_train_samples
            ),
            "resumed_from_checkpoint": source_or_current(
                "resumed_from_checkpoint", args.resume_from_checkpoint
            ),
            "per_device_batch_size": source_or_current(
                "per_device_batch_size", args.batch_size
            ),
            "gradient_accumulation_steps": source_or_current(
                "gradient_accumulation_steps", args.gradient_accumulation_steps
            ),
            "effective_batch_size_single_gpu": source_or_current(
                "effective_batch_size_single_gpu",
                args.batch_size * args.gradient_accumulation_steps,
            ),
            "learning_rate": source_or_current("learning_rate", args.learning_rate),
            "optimizer": source_or_current("optimizer", args.optimizer),
            "lr_scheduler_type": source_or_current("lr_scheduler_type", "cosine"),
            "lr_scheduler_kwargs": source_or_current("lr_scheduler_kwargs", None),
            "warmup_steps": source_or_current(
                "warmup_steps", max(1, args.max_steps // 50)
            ),
            "weight_decay": source_or_current("weight_decay", 0.01),
            "adam_beta1": source_or_current("adam_beta1", 0.9),
            "adam_beta2": source_or_current("adam_beta2", 0.999),
            "adam_epsilon": source_or_current("adam_epsilon", 1e-8),
            "max_grad_norm": source_or_current("max_grad_norm", 1.0),
            "optim_args": source_or_current("optim_args", optimizer_runtime["optim_args"]),
            "optimizer_package_version": source_or_current(
                "optimizer_package_version", optimizer_runtime["package_version"]
            ),
            "optimizer_target_modules": source_or_current(
                "optimizer_target_modules",
                list(GALORE_TARGET_MODULES) if args.optimizer == "galore_adamw" else [],
            ),
            "optimizer_target_module_names": source_or_current(
                "optimizer_target_module_names", galore_target_names
            ),
            "optimizer_target_module_count": source_or_current(
                "optimizer_target_module_count", len(galore_target_names)
            ),
            "optimizer_state_tensor_bytes": source_or_current(
                "optimizer_state_tensor_bytes", training_optimizer_state_bytes
            ),
            "training_samples_per_second": source_or_current(
                "training_samples_per_second",
                train_metrics.get("train_samples_per_second") if train_metrics else None,
            ),
            "precision_requested": source_or_current(
                "precision_requested", args.precision
            ),
            "seed": source_or_current("seed", args.seed),
            "data_seed": source_or_current("data_seed", args.seed),
            "gradient_checkpointing": source_or_current(
                "gradient_checkpointing", not args.no_gradient_checkpointing
            ),
            "runtime": source_or_current("runtime", current_runtime),
            "train_metrics": source_training.get("train_metrics", train_metrics),
            "dev_loss_metrics": eval_loss_metrics,
            "task_generation_metrics": generation_metrics,
            "elapsed_seconds": source_or_current("elapsed_seconds", train_seconds),
            "peak_allocated_gib": source_or_current(
                "peak_allocated_gib", training_peak_allocated_gib
            ),
            "peak_reserved_gib": source_or_current(
                "peak_reserved_gib", training_peak_reserved_gib
            ),
            "optimizer_state_tensor_bytes_scope": (
                "Unique tensor storage recursively found in optimizer.state, including GaLore package objects; "
                "excludes model parameters, gradients, activations, Python scalar state, and transient workspaces."
            ),
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available()
                else None
            ),
        },
        "interpretation_boundary": (
            "This branch predicts the action name recorded in a benchmark row, conditional "
            "on the next row already being an action event. It does not evaluate whether "
            "an action is approved, safe, or the best customer-support recommendation. "
            "Full-sequence and assistant-only average losses use different token denominators."
        ),
        "code_provenance": implementation,
        "training_provenance": training_provenance,
        "artifacts": {
            "output_dir": str(output_dir),
            "checkpoint_dir": str(checkpoint_path) if checkpoint_path is not None else None,
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_hash_seconds": checkpoint_hash_seconds,
            "predictions_file": generation_metrics["predictions_file"],
            "verifier_predictions_file": generation_metrics["verifier_predictions_file"],
        },
    }
    report_path = output_dir / "run-report.json"
    set_cuda_oom_phase("run_report_write")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "loss_scope": args.loss_scope,
                "eval_loss": eval_loss_metrics.get("eval_loss"),
                "exact_action_accuracy": generation_metrics["exact_action_accuracy"],
                "macro_f1": generation_metrics["macro_f1"],
                "valid_json_rate": generation_metrics["valid_json_rate"],
                "report": str(report_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
