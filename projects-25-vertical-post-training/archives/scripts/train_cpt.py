#!/usr/bin/env python3
"""Train or score a small causal LM on a locally prepared support corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

from cuda_oom_reporting import (
    begin_cuda_oom_tracking,
    capture_cuda_ooms,
    mark_cuda_peak_stats_reset,
    set_cuda_oom_phase,
    update_cuda_oom_context,
)


MODEL_REVISIONS = {
    "Qwen/Qwen2.5-3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
}
SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-dapt.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        file_size = path.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(file_size.to_bytes(8, "big"))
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
    vocabulary_payload = json.dumps(
        tokenizer.get_vocab(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    backend_payload = (
        backend_tokenizer.to_str().encode("utf-8")
        if backend_tokenizer is not None and hasattr(backend_tokenizer, "to_str")
        else b""
    )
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
        "special_tokens_sha256": hashlib.sha256(special_tokens_payload).hexdigest(),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "padding_side": tokenizer.padding_side,
    }


def runtime_snapshot() -> dict[str, Any]:
    import torch

    cuda_available = torch.cuda.is_available()
    visible_devices = []
    if cuda_available:
        for ordinal in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(ordinal)
            visible_devices.append(
                {
                    "visible_ordinal": ordinal,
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


def external_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Dialogue-bearing {label} files must stay outside the Git repository.")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def load_corpus_manifest(
    manifest_path: Path, train_path: Path | None, eval_path: Path
) -> tuple[dict[str, Any], str]:
    manifest_path = external_file(manifest_path, "data manifest")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict)
        or manifest.get("artifact") != "book25-abcd-causal-lm-corpus"
        or manifest.get("schema_version") != "1.1.0"
    ):
        raise ValueError("Expected a Book 25 ABCD DAPT corpus manifest.")
    preparation = manifest.get("preparation_provenance")
    if not isinstance(preparation, dict):
        raise ValueError("The DAPT manifest is missing corpus-builder provenance.")
    for hash_name in ("builder_sha256", "requirements_sha256"):
        hash_value = preparation.get(hash_name)
        if (
            not isinstance(hash_value, str)
            or len(hash_value) != 64
            or any(character not in "0123456789abcdef" for character in hash_value)
        ):
            raise ValueError(f"The DAPT manifest has an invalid {hash_name}.")
    builder_path = Path(__file__).with_name("build_dapt_corpus.py").resolve()
    if (
        preparation.get("builder_file") != builder_path.name
        or preparation.get("builder_sha256") != sha256_file(builder_path)
        or preparation.get("requirements_file") != REQUIREMENTS_PATH.name
        or preparation.get("requirements_sha256") != sha256_file(REQUIREMENTS_PATH)
    ):
        raise ValueError(
            "The corpus was built with different preparation code or requirements; "
            "rebuild it before training or evaluation."
        )
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("The DAPT corpus manifest has no source identity.")
    if source.get("revision") != SOURCE_COMMIT or source.get("sha256") != SOURCE_SHA256:
        raise ValueError("The corpus manifest does not identify the pinned ABCD source.")
    selection = manifest.get("selection")
    expected_selection = {
        "source_field": "delexed",
        "included_speakers": ["agent", "customer"],
        "included_value": "turn.text only",
        "excluded": [
            "action events",
            "targets",
            "scenario",
            "flow/subflow",
            "test split",
        ],
        "train_split": "train",
        "validation_split": "dev",
    }
    if selection != expected_selection:
        raise ValueError("The DAPT corpus manifest has an incompatible data-selection contract.")
    if manifest.get("test_split_requested") is not False:
        raise ValueError("The DAPT corpus manifest must confirm that test was not requested.")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("The DAPT corpus manifest has no split reports.")
    expected_paths = {
        "train": (train_path, "train.jsonl"),
        "validation": (eval_path, "validation.jsonl"),
    }
    for split_name, (data_path, expected_file) in expected_paths.items():
        report = splits.get(split_name)
        if not isinstance(report, dict):
            raise ValueError(f"The DAPT corpus manifest is missing {split_name} metadata.")
        output_file = report.get("output_file")
        output_sha256 = report.get("output_sha256")
        if output_file != expected_file:
            raise ValueError(f"The DAPT corpus manifest has an invalid {split_name} file name.")
        if (
            not isinstance(output_sha256, str)
            or len(output_sha256) != 64
            or any(character not in "0123456789abcdef" for character in output_sha256)
        ):
            raise ValueError(f"The DAPT corpus manifest has an invalid {split_name} hash.")
        if data_path is None:
            continue
        data_path = external_file(data_path, f"{split_name} corpus")
        if output_file != data_path.name:
            raise ValueError(f"The {split_name} file name does not match the manifest.")
        if output_sha256 != sha256_file(data_path):
            raise ValueError(f"The {split_name} corpus hash does not match the manifest.")
    return manifest, hashlib.sha256(manifest_bytes).hexdigest()


def resolve_model_lineage(model_id: str, revision: str | None) -> dict[str, Any]:
    model_path = Path(model_id).expanduser().resolve()
    lineage_path = model_path / "model_lineage.json"
    if model_path.is_dir() and lineage_path.is_file():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if not isinstance(lineage, dict):
            raise ValueError(f"Invalid model lineage file: {lineage_path}")
        base_model = lineage.get("base_model_name_or_path")
        base_revision = lineage.get("base_revision")
        if not isinstance(base_model, str) or not base_model:
            raise ValueError(f"Model lineage has no base model identity: {lineage_path}")
        return {
            "base_model_name_or_path": base_model,
            "base_revision": base_revision,
            "lineage_source": str(lineage_path),
        }
    if model_path.is_dir():
        return {
            "base_model_name_or_path": str(model_path),
            "base_revision": None,
            "lineage_source": "untracked_local_checkpoint",
        }
    return {
        "base_model_name_or_path": model_id,
        "base_revision": revision,
        "lineage_source": "pinned_model_revision",
    }


class CausalLMCollator:
    """Mask only padding positions so EOS can remain a supervised target."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        attention_mask = batch.get("attention_mask")
        if attention_mask is None:
            raise ValueError("Tokenizer padding must return an attention_mask.")
        labels = batch["input_ids"].clone()
        labels.masked_fill_(attention_mask == 0, -100)
        batch["labels"] = labels
        return batch


class PackedTokenDataset:
    """Concatenate documents with EOS boundaries, then emit fixed-size blocks."""

    def __init__(self, path: Path, tokenizer: Any, block_size: int) -> None:
        self.blocks: list[list[int]] = []
        self.document_token_lengths: list[int] = []
        self.document_count = 0
        self.token_count = 0
        self.dropped_tail_tokens = 0
        eos_token_id = tokenizer.eos_token_id
        if eos_token_id is None:
            raise ValueError("The tokenizer must define eos_token_id for document boundaries.")

        token_buffer: list[int] = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
                text = record.get("text") if isinstance(record, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{path.name}:{line_number}: expected non-empty text")
                input_ids = tokenizer.encode(text, add_special_tokens=False)
                if not input_ids:
                    continue
                self.document_count += 1
                self.token_count += len(input_ids)
                self.document_token_lengths.append(len(input_ids))
                token_buffer.extend(input_ids)
                token_buffer.append(eos_token_id)
                while len(token_buffer) >= block_size:
                    self.blocks.append(token_buffer[:block_size])
                    token_buffer = token_buffer[block_size:]

        if len(token_buffer) >= 2:
            self.blocks.append(token_buffer)
        else:
            # A single token cannot supply a causal next-token target.
            self.dropped_tail_tokens = len(token_buffer)
        if not self.blocks:
            raise ValueError(f"{path}: no token blocks were created")
        self.packed_token_count = sum(len(block) for block in self.blocks)
        self.next_token_target_count = sum(max(len(block) - 1, 0) for block in self.blocks)
        self.eos_inserted_count = self.document_count
        self.eos_next_token_target_count = sum(
            block[1:].count(eos_token_id) for block in self.blocks
        )

    def tokenization_summary(self, block_size: int) -> dict[str, Any]:
        lengths = sorted(self.document_token_lengths)
        if not lengths:
            raise ValueError("Cannot summarize an empty tokenized corpus.")

        def percentile(probability: float) -> int:
            rank = max(1, math.ceil(probability * len(lengths)))
            return lengths[rank - 1]

        long_documents = sum(length > block_size for length in lengths)
        return {
            "documents": self.document_count,
            "content_tokens": self.token_count,
            "document_tokens": {
                "min": lengths[0],
                "p50": percentile(0.50),
                "p90": percentile(0.90),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
                "max": lengths[-1],
                "mean": round(sum(lengths) / len(lengths), 2),
            },
            "documents_longer_than_block_size": long_documents,
            "fraction_documents_longer_than_block_size": round(
                long_documents / len(lengths), 6
            ),
            "eos_inserted": self.eos_inserted_count,
            "eos_next_token_targets": self.eos_next_token_target_count,
            "packed_tokens": self.packed_token_count,
            "next_token_targets": self.next_token_target_count,
            "blocks": len(self.blocks),
            "dropped_tail_tokens": self.dropped_tail_tokens,
        }

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {"input_ids": self.blocks[index]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small causal-LM continued-pretraining experiment, or score "
            "a Base/checkpoint on the same held-out text."
        )
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument(
        "--revision",
        help="Full Hub commit SHA; known Qwen2.5 Base candidates are pinned by default.",
    )
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Tokenize train/dev and write a profile without loading model weights.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        help="Resume from a Trainer checkpoint in the selected output directory.",
    )
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    return parser.parse_args()


def resolved_revision(model_id: str, requested: str | None) -> str | None:
    revision = requested or MODEL_REVISIONS.get(model_id)
    if revision and (len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision)):
        raise ValueError("--revision must be a full lowercase 40-character Hub commit SHA.")
    if revision is None and not Path(model_id).exists():
        raise ValueError(
            "Pass a full Hub commit SHA with --revision for an unlisted model."
        )
    return revision


def use_fp16(precision: str) -> bool:
    import torch

    if precision == "fp16":
        if not torch.cuda.is_available():
            raise RuntimeError("fp16 was requested, but CUDA is unavailable.")
        return True
    if precision == "fp32":
        return False
    return torch.cuda.is_available()


def ensure_output_outside_repo(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            "Model checkpoints and reports must stay outside the Git repository; "
            "use /tmp or a local model volume."
        )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


@capture_cuda_ooms
def main() -> int:
    run_started = time.perf_counter()
    args = parse_args()
    if args.profile_only and args.eval_only:
        raise ValueError("--profile-only and --eval-only cannot be used together.")
    if not args.eval_only and args.train_jsonl is None:
        raise ValueError("--train-jsonl is required unless --eval-only is set.")
    if args.profile_only and os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("Run --profile-only in a single process with plain python.")
    if args.block_size < 2 or min(args.batch_size, args.gradient_accumulation_steps) < 1:
        raise ValueError("block size must be at least 2; batch and accumulation sizes must be positive.")
    if min(args.max_steps, args.eval_steps, args.save_steps) < 1:
        raise ValueError("step counts must be positive.")
    if args.learning_rate <= 0:
        raise ValueError("learning rate must be positive.")
    args.eval_jsonl = external_file(args.eval_jsonl, "validation corpus")
    if args.train_jsonl is not None and not args.eval_only:
        args.train_jsonl = external_file(args.train_jsonl, "training corpus")
    data_manifest, data_manifest_sha256 = load_corpus_manifest(
        args.data_manifest,
        args.train_jsonl if not args.eval_only else None,
        args.eval_jsonl,
    )

    output_dir = ensure_output_outside_repo(args.output_dir)
    if any(output_dir.iterdir()):
        if args.eval_only or not args.resume_from_checkpoint:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Use a fresh directory; "
                "only a training resume may reuse its run directory."
            )
        checkpoint_path = Path(args.resume_from_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_relative_to(output_dir):
            raise ValueError("--resume-from-checkpoint must stay inside --output-dir.")
    revision = resolved_revision(args.model, args.revision)
    model_lineage = resolve_model_lineage(args.model, revision)
    begin_cuda_oom_tracking(output_dir, args)
    update_cuda_oom_context(
        run_mode=(
            "tokenizer_profile_only"
            if args.profile_only
            else "eval_only"
            if args.eval_only
            else "continued_pretraining"
        ),
        model_id_or_path=args.model,
        requested_revision=revision,
        base_model_name_or_path=model_lineage["base_model_name_or_path"],
        base_revision=model_lineage["base_revision"],
        data_manifest_sha256=data_manifest_sha256,
        train_jsonl_sha256=(
            data_manifest["splits"]["train"]["output_sha256"]
            if not args.eval_only
            else None
        ),
        eval_jsonl_sha256=sha256_file(args.eval_jsonl),
        process_rank=os.environ.get("RANK"),
        local_rank=os.environ.get("LOCAL_RANK"),
        world_size=os.environ.get("WORLD_SIZE"),
    )
    if args.profile_only:
        from transformers import AutoTokenizer

        transformers_module = __import__("transformers")
        torch_module = sys.modules.get("torch")
        runtime = {
            "python_version": platform.python_version(),
            "torch_version": getattr(torch_module, "__version__", None),
            "torch_imported": torch_module is not None,
            "transformers_version": transformers_module.__version__,
            "cuda_device_query": "not requested in profile-only mode",
        }
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

        set_cuda_oom_phase("runtime_snapshot")
        runtime = runtime_snapshot()
    implementation = code_provenance()
    set_cuda_oom_phase("tokenizer_load")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("The tokenizer must define a pad or EOS token.")
    tokenizer_identity = tokenizer_fingerprint(tokenizer)

    set_cuda_oom_phase("validation_corpus_tokenization")
    eval_dataset = PackedTokenDataset(args.eval_jsonl, tokenizer, args.block_size)
    train_dataset = None
    if not args.eval_only:
        set_cuda_oom_phase("training_corpus_tokenization")
        train_dataset = PackedTokenDataset(args.train_jsonl, tokenizer, args.block_size)
    update_cuda_oom_context(
        tokenizer=tokenizer_identity,
        block_size=args.block_size,
        train_documents=train_dataset.document_count if train_dataset else None,
        train_blocks=len(train_dataset) if train_dataset else None,
        train_packed_tokens=train_dataset.packed_token_count if train_dataset else None,
        eval_documents=eval_dataset.document_count,
        eval_blocks=len(eval_dataset),
        eval_packed_tokens=eval_dataset.packed_token_count,
    )

    if args.profile_only:
        profile_report = {
            "status": "tokenizer_profiled",
            "runtime": runtime,
            "model": {
                "id_or_path": args.model,
                "revision": revision,
                "base_model_name_or_path": model_lineage["base_model_name_or_path"],
                "base_revision": model_lineage["base_revision"],
                "lineage_source": model_lineage["lineage_source"],
            },
            "tokenizer": tokenizer_identity,
            "data": {
                "data_manifest_sha256": data_manifest_sha256,
                "preparation_provenance": data_manifest["preparation_provenance"],
                "source_revision": data_manifest["source"]["revision"],
                "source_sha256": data_manifest["source"]["sha256"],
                "train_jsonl_sha256": data_manifest["splits"]["train"]["output_sha256"],
                "eval_jsonl_sha256": sha256_file(args.eval_jsonl),
                "train": train_dataset.tokenization_summary(args.block_size),
                "validation": eval_dataset.tokenization_summary(args.block_size),
                "block_size": args.block_size,
                "test_split_requested": data_manifest["test_split_requested"],
            },
            "code_provenance": implementation,
            "interpretation_boundary": (
                "This profile tokenizes the corpus and applies the same EOS/block "
                "packing path as training; it does not load model weights or run a "
                "forward pass. Documents longer than block_size are split across "
                "fixed-size blocks, not truncated as individual rows; a short final "
                "tail may be dropped according to the recorded packing rule."
            ),
        }
        report_path = output_dir / "tokenization-report.json"
        set_cuda_oom_phase("tokenization_profile_report_write")
        report_path.write_text(
            json.dumps(profile_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "status": profile_report["status"],
                    "train_content_tokens": profile_report["data"]["train"][
                        "content_tokens"
                    ],
                    "validation_content_tokens": profile_report["data"][
                        "validation"
                    ]["content_tokens"],
                    "report": str(report_path),
                },
                ensure_ascii=False,
            )
        )
        return 0

    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
    }
    fp16 = use_fp16(args.precision)
    if fp16:
        model_kwargs["dtype"] = torch.float16
    set_cuda_oom_phase("base_model_load")
    model_load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model_load_seconds = round(time.perf_counter() - model_load_started, 3)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    configured_max_length = getattr(model.config, "max_position_embeddings", None)
    if configured_max_length and args.block_size > configured_max_length:
        raise ValueError(
            f"block size {args.block_size} exceeds model limit {configured_max_length}"
        )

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
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        push_to_hub=False,
    )
    data_collator = CausalLMCollator(tokenizer)
    set_cuda_oom_phase("trainer_initialization")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
    )

    train_metrics: dict[str, Any] | None = None
    training_seconds: float | None = None
    training_peak_allocated_gib: float | None = None
    training_peak_reserved_gib: float | None = None
    final_model_dir = output_dir / "final_model"
    if not args.eval_only:
        set_cuda_oom_phase("training")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            mark_cuda_peak_stats_reset()
        training_started = time.perf_counter()
        train_result = trainer.train(
            resume_from_checkpoint=args.resume_from_checkpoint
        )
        training_seconds = round(time.perf_counter() - training_started, 3)
        train_metrics = dict(train_result.metrics)
        if torch.cuda.is_available():
            training_peak_allocated_gib = round(
                torch.cuda.max_memory_allocated() / (1024**3), 3
            )
            training_peak_reserved_gib = round(
                torch.cuda.max_memory_reserved() / (1024**3), 3
            )
        if trainer.is_world_process_zero():
            trainer.save_metrics("train", train_metrics)
            set_cuda_oom_phase("checkpoint_save")
            trainer.save_model(str(final_model_dir))
            tokenizer.save_pretrained(final_model_dir)
            lineage_record = {
                **model_lineage,
                "parent_model_name_or_path": args.model,
                "parent_revision": revision,
                "adaptation_method": "causal_lm_continued_pretraining",
                "data_manifest_sha256": data_manifest_sha256,
                "preparation_provenance": data_manifest["preparation_provenance"],
                "runner_sha256": implementation["runner_sha256"],
                "requirements_sha256": implementation["requirements_sha256"],
            }
            (final_model_dir / "model_lineage.json").write_text(
                json.dumps(lineage_record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    set_cuda_oom_phase("evaluation")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        mark_cuda_peak_stats_reset()
    evaluation_started = time.perf_counter()
    eval_metrics = trainer.evaluate()
    evaluation_seconds = round(time.perf_counter() - evaluation_started, 3)
    evaluation_peak_allocated_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    evaluation_peak_reserved_gib = (
        round(torch.cuda.max_memory_reserved() / (1024**3), 3)
        if torch.cuda.is_available()
        else None
    )
    total_run_seconds = round(time.perf_counter() - run_started, 3)

    if trainer.is_world_process_zero():
        eval_loss = eval_metrics.get("eval_loss")
        if args.eval_only:
            loaded_model_dir = Path(args.model).expanduser().resolve()
            artifact_dir = loaded_model_dir if loaded_model_dir.is_dir() else None
        else:
            artifact_dir = final_model_dir.resolve()
        set_cuda_oom_phase("artifact_hash_and_source_report_check")
        checkpoint_hash_started = time.perf_counter()
        checkpoint_sha256 = (
            tree_sha256(artifact_dir) if artifact_dir is not None else None
        )
        checkpoint_hash_seconds = (
            round(time.perf_counter() - checkpoint_hash_started, 3)
            if artifact_dir is not None
            else None
        )

        source_training_report_path: Path | None = None
        source_training_report: dict[str, Any] | None = None
        if args.eval_only and artifact_dir is not None:
            candidate_report_path = artifact_dir.parent / "run-report.json"
            if candidate_report_path.is_file():
                candidate_report = json.loads(
                    candidate_report_path.read_text(encoding="utf-8")
                )
                candidate_artifacts = candidate_report.get("artifacts", {})
                candidate_data = candidate_report.get("data", {})
                candidate_model = candidate_report.get("model", {})
                same_artifact = (
                    candidate_artifacts.get("model_dir")
                    == str(artifact_dir)
                    and candidate_artifacts.get("checkpoint_sha256")
                    == checkpoint_sha256
                )
                same_lineage = (
                    candidate_model.get("base_model_name_or_path")
                    == model_lineage.get("base_model_name_or_path")
                    and candidate_model.get("base_revision")
                    == model_lineage.get("base_revision")
                )
                same_data = (
                    candidate_data.get("data_manifest_sha256")
                    == data_manifest_sha256
                    and candidate_data.get("eval_jsonl_sha256")
                    == sha256_file(args.eval_jsonl)
                    and candidate_data.get("block_size") == args.block_size
                )
                if (
                    candidate_report.get("status") == "trained_and_scored"
                    and same_artifact
                    and same_lineage
                    and same_data
                    and candidate_report.get("tokenizer") == tokenizer_identity
                    and candidate_report.get("code_provenance") == implementation
                ):
                    source_training_report_path = candidate_report_path
                    source_training_report = candidate_report

        source_training = (
            source_training_report.get("training", {}) if source_training_report else {}
        )

        def source_or_current(name: str, current_value: Any) -> Any:
            if name in source_training:
                return source_training[name]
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
        report = {
            "status": "scored" if args.eval_only else "trained_and_scored",
            "runtime": runtime,
            "model": {
                "id_or_path": args.model,
                "revision": revision,
                "base_model_name_or_path": model_lineage["base_model_name_or_path"],
                "base_revision": model_lineage["base_revision"],
                "lineage_source": model_lineage["lineage_source"],
                "model_load_seconds": model_load_seconds,
            },
            "tokenizer": tokenizer_identity,
            "data": {
                "data_manifest_sha256": data_manifest_sha256,
                "preparation_provenance": data_manifest["preparation_provenance"],
                "source_revision": data_manifest["source"]["revision"],
                "source_sha256": data_manifest["source"]["sha256"],
                "train_jsonl_sha256": data_manifest["splits"]["train"]["output_sha256"],
                "eval_jsonl_sha256": sha256_file(args.eval_jsonl),
                "train_documents": train_dataset.document_count if train_dataset else None,
                "train_content_tokens": train_dataset.token_count if train_dataset else None,
                "train_document_tokenization": (
                    train_dataset.tokenization_summary(args.block_size)
                    if train_dataset
                    else None
                ),
                "train_eos_inserted": train_dataset.eos_inserted_count if train_dataset else None,
                "train_eos_next_token_targets": (
                    train_dataset.eos_next_token_target_count if train_dataset else None
                ),
                "train_packed_tokens": train_dataset.packed_token_count if train_dataset else None,
                "train_next_token_targets": (
                    train_dataset.next_token_target_count if train_dataset else None
                ),
                "train_blocks": len(train_dataset) if train_dataset else None,
                "train_dropped_tail_tokens": (
                    train_dataset.dropped_tail_tokens if train_dataset else None
                ),
                "eval_documents": eval_dataset.document_count,
                "eval_content_tokens": eval_dataset.token_count,
                "eval_document_tokenization": eval_dataset.tokenization_summary(
                    args.block_size
                ),
                "eval_eos_inserted": eval_dataset.eos_inserted_count,
                "eval_eos_next_token_targets": eval_dataset.eos_next_token_target_count,
                "eval_packed_tokens": eval_dataset.packed_token_count,
                "eval_next_token_targets": eval_dataset.next_token_target_count,
                "eval_blocks": len(eval_dataset),
                "eval_dropped_tail_tokens": eval_dataset.dropped_tail_tokens,
                "block_size": args.block_size,
                "test_split_requested": data_manifest["test_split_requested"],
                "label_mask_policy": "ignore attention_mask=0 padding; preserve EOS targets",
            },
            "training": {
                "max_steps": source_or_current("max_steps", args.max_steps),
                "resumed_from_checkpoint": source_or_current(
                    "resumed_from_checkpoint", args.resume_from_checkpoint
                ),
                "per_device_batch_size": source_or_current(
                    "per_device_batch_size", args.batch_size
                ),
                "gradient_accumulation_steps": source_or_current(
                    "gradient_accumulation_steps", args.gradient_accumulation_steps
                ),
                "learning_rate": source_or_current("learning_rate", args.learning_rate),
                "seed": source_or_current("seed", args.seed),
                "precision": source_or_current("precision", "fp16" if fp16 else "fp32"),
                "gradient_checkpointing": source_or_current(
                    "gradient_checkpointing",
                    not args.no_gradient_checkpointing and not args.eval_only,
                ),
                "train_metrics": source_training.get("train_metrics", train_metrics),
                "eval_metrics": eval_metrics,
                "eval_loss": eval_loss,
                "eval_perplexity": (
                    math.exp(float(eval_loss))
                    if eval_loss is not None and float(eval_loss) < 30
                    else None
                ),
                "elapsed_seconds": source_or_current(
                    "elapsed_seconds", training_seconds
                ),
                "evaluation_seconds": evaluation_seconds,
                "total_run_seconds": total_run_seconds,
                "peak_allocated_gib": source_or_current(
                    "peak_allocated_gib", training_peak_allocated_gib
                ),
                "peak_reserved_gib": source_or_current(
                    "peak_reserved_gib", training_peak_reserved_gib
                ),
                "evaluation_peak_allocated_gib": evaluation_peak_allocated_gib,
                "evaluation_peak_reserved_gib": evaluation_peak_reserved_gib,
            },
            "code_provenance": implementation,
            "training_provenance": training_provenance,
            "artifacts": {
                "output_dir": str(output_dir),
                "model_dir": str(artifact_dir) if artifact_dir is not None else None,
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_hash_seconds": checkpoint_hash_seconds,
                "source_training_report": (
                    str(source_training_report_path)
                    if source_training_report_path is not None
                    else None
                ),
            },
            "interpretation_boundary": (
                "Held-out causal-LM loss measures continuation of this text corpus; "
                "it does not establish task correctness, policy learning, safety, or general capability."
            ),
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
                    "eval_loss": eval_loss,
                    "eval_perplexity": report["training"]["eval_perplexity"],
                    "report": str(report_path),
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
