#!/usr/bin/env python3
"""Build a provenance-checked uniform soup from full-parameter SFT checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_VERSION = "book25-model-soups-v0.2"
SAFETENSORS_VERSION = "0.8.0"
REQUIREMENTS_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-model-soups.txt"
METADATA_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "added_tokens.json",
    "chat_template.json",
)
TRAINING_CONTRACT_FIELDS = (
    "actual_train_steps",
    "max_steps",
    "max_train_samples",
    "per_device_batch_size",
    "gradient_accumulation_steps",
    "effective_batch_size_single_gpu",
    "learning_rate",
    "optimizer",
    "optimizer_package_version",
    "optim_args",
    "optimizer_target_modules",
    "lr_scheduler_type",
    "lr_scheduler_kwargs",
    "warmup_steps",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "max_grad_norm",
    "precision_requested",
    "gradient_checkpointing",
    "transformers_version",
    "torch_version",
    "cuda_version",
)
DATA_CONTRACT_FIELDS = (
    "input_manifest_sha256",
    "train_sample_ids_sha256",
    "train_rows",
    "train_jsonl_sha256",
    "train_lineage_sha256",
    "eval_jsonl_sha256",
    "eval_lineage_sha256",
    "loss_scope",
    "max_seq_length",
    "eval_subset_policy",
    "test_used",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_provenance() -> dict[str, str]:
    installed_safetensors = importlib.metadata.version("safetensors")
    if installed_safetensors != SAFETENSORS_VERSION:
        raise RuntimeError(
            f"Expected safetensors=={SAFETENSORS_VERSION}, found {installed_safetensors}. "
            "Install requirements-model-soups.txt in the target environment."
        )
    if not REQUIREMENTS_PATH.is_file():
        raise FileNotFoundError(f"Pinned Model Soups requirements are missing: {REQUIREMENTS_PATH}")
    runner_path = Path(__file__).resolve()
    return {
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "safetensors_version": installed_safetensors,
        "runner_sha256": sha256_file(runner_path),
        "requirements_sha256": sha256_file(REQUIREMENTS_PATH),
    }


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


def outside_repository(value: Path, label: str) -> Path:
    resolved = value.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the repository: {resolved}")
    return resolved


def reject_symlinks(root: Path, label: str) -> None:
    for item in root.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"{label} contains a symlink; refusing to follow it: {item}")


def load_report(path: Path) -> dict[str, Any]:
    path = outside_repository(path, "run report")
    if not path.is_file():
        raise FileNotFoundError(f"Run report does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Run report must be a JSON object: {path}")
    if value.get("status") != "trained_and_scored":
        raise ValueError(f"Expected a trained full-SFT report, got {value.get('status')!r}: {path}")
    model = value.get("model", {})
    if model.get("full_parameter_update") is not True:
        raise ValueError(f"Model is not a full-parameter update: {path}")
    if value.get("training", {}).get("resumed_from_checkpoint") is not None:
        raise ValueError(f"Soup inputs must start from the declared common base, not resume another run: {path}")
    checkpoint_value = value.get("artifacts", {}).get("checkpoint_dir")
    expected_hash = value.get("artifacts", {}).get("checkpoint_sha256")
    if not isinstance(checkpoint_value, str) or not checkpoint_value:
        raise ValueError(f"Run report has no checkpoint_dir: {path}")
    checkpoint = outside_repository(Path(checkpoint_value), "checkpoint")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint}")
    reject_symlinks(checkpoint, "checkpoint")
    actual_hash = tree_sha256(checkpoint)
    if not isinstance(expected_hash, str) or actual_hash != expected_hash:
        raise ValueError(f"Checkpoint tree hash differs from its run report: {checkpoint}")
    return {
        "report_path": path,
        "report_sha256": sha256_file(path),
        "report": value,
        "checkpoint": checkpoint,
        "checkpoint_sha256": actual_hash,
    }


def contract_signature(item: dict[str, Any]) -> dict[str, Any]:
    report = item["report"]
    model = report.get("model", {})
    data = report.get("data", {})
    training = report.get("training", {})
    code = report.get("code_provenance")
    if not isinstance(code, dict):
        raise ValueError(f"Run report has no code provenance: {item['report_path']}")
    if not isinstance(model.get("base_model_name_or_path"), str):
        raise ValueError(f"Run report has no base model identity: {item['report_path']}")
    if not model.get("base_revision"):
        raise ValueError(f"Run report has no pinned base revision: {item['report_path']}")
    if not isinstance(report.get("tokenizer"), dict):
        raise ValueError(f"Run report has no tokenizer fingerprint: {item['report_path']}")
    if not isinstance(report.get("target_mode"), str) or not isinstance(report.get("task_boundary"), dict):
        raise ValueError(f"Run report has no target mode or task boundary: {item['report_path']}")
    missing = []
    for label, container, required_fields in (
        ("model", model, ("base_model_name_or_path", "base_revision", "revision", "parameter_count", "dtype", "full_parameter_update")),
        ("data", data, DATA_CONTRACT_FIELDS),
        ("training", training, TRAINING_CONTRACT_FIELDS + ("seed", "data_seed", "resumed_from_checkpoint")),
    ):
        missing.extend(f"{label}.{key}" for key in required_fields if key not in container)
    if missing:
        raise ValueError(f"Run report is missing soup contract fields {missing}: {item['report_path']}")
    signature = {
        "target_mode": report.get("target_mode"),
        "task_boundary": report.get("task_boundary"),
        "base_model_name_or_path": model.get("base_model_name_or_path"),
        "base_revision": model.get("base_revision"),
        "model_revision": model.get("revision"),
        "parameter_count": model.get("parameter_count"),
        "dtype": model.get("dtype"),
        "tokenizer": report.get("tokenizer"),
        "data": {key: data.get(key) for key in DATA_CONTRACT_FIELDS},
        "training": {key: training.get(key) for key in TRAINING_CONTRACT_FIELDS},
        "code_provenance": code,
    }
    if signature["data"]["test_used"] is not False:
        raise ValueError(f"Soup source run reports test data use: {item['report_path']}")
    if not isinstance(training.get("seed"), int) or not isinstance(training.get("data_seed"), int):
        raise ValueError(f"Soup source run must record integer seed and data_seed: {item['report_path']}")
    if training.get("seed") != training.get("data_seed"):
        raise ValueError(f"This experiment requires seed and data_seed to match within each run: {item['report_path']}")
    item["seed"] = training["seed"]
    return signature


def checkpoint_weight_index(checkpoint: Path) -> tuple[dict[str, str], list[Path]]:
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid safetensors weight_map: {index_path}")
        mapping: dict[str, str] = {}
        for key, filename in weight_map.items():
            if not isinstance(key, str) or not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError(f"Unsafe key or shard name in {index_path}")
            if not (checkpoint / filename).is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {checkpoint / filename}")
            mapping[key] = filename
    else:
        files = sorted(checkpoint.glob("model*.safetensors"))
        if len(files) != 1:
            raise FileNotFoundError(
                f"Expected one model.safetensors or a valid model.safetensors.index.json: {checkpoint}"
            )
        mapping = {}
        with safe_open(files[0], framework="pt", device="cpu") as handle:
            mapping = {key: files[0].name for key in handle.keys()}
    if not mapping:
        raise ValueError(f"No tensors found in checkpoint: {checkpoint}")
    filenames = sorted(set(mapping.values()))
    return mapping, [checkpoint / filename for filename in filenames]


def copy_model_metadata(source: Path, destination: Path) -> None:
    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"Checkpoint is missing config.json: {source}")
    for name in METADATA_FILES:
        candidate = source / name
        if candidate.is_file():
            shutil.copy2(candidate, destination / name)


def write_uniform_soup(
    inputs: list[dict[str, Any]],
    output_model: Path,
    max_shard_size_bytes: int,
) -> dict[str, Any]:
    indices: list[dict[str, str]] = []
    handles_by_input: list[dict[str, Any]] = []
    with ExitStack() as stack:
        for item in inputs:
            weight_map, shard_paths = checkpoint_weight_index(item["checkpoint"])
            handles = {
                path.name: stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                for path in shard_paths
            }
            keys = sorted(weight_map)
            listed_keys = sorted(key for handle in handles.values() for key in handle.keys())
            if keys != listed_keys:
                raise ValueError(f"Index keys and shard keys differ: {item['checkpoint']}")
            indices.append(weight_map)
            handles_by_input.append(handles)

        expected_keys = sorted(indices[0])
        for index in indices[1:]:
            if sorted(index) != expected_keys:
                raise ValueError("Candidate checkpoints have different model tensor keys.")

        current: dict[str, torch.Tensor] = {}
        current_bytes = 0
        total_bytes = 0
        weight_map_out: dict[str, str] = {}
        shard_paths_out: list[Path] = []

        def flush() -> None:
            nonlocal current, current_bytes
            if not current:
                return
            shard_name = f"model-{len(shard_paths_out) + 1:05d}.safetensors"
            shard_path = output_model / shard_name
            save_file(current, str(shard_path), metadata={"format": "pt"})
            for tensor_name in current:
                weight_map_out[tensor_name] = shard_name
            shard_paths_out.append(shard_path)
            current = {}
            current_bytes = 0

        for key in expected_keys:
            tensors: list[torch.Tensor] = []
            for index, handles in zip(indices, handles_by_input, strict=True):
                tensor = handles[index[key]].get_tensor(key)
                if tensor.layout != torch.strided or tensor.is_quantized:
                    raise ValueError(f"Unsupported non-dense or quantized tensor {key!r}.")
                tensors.append(tensor.contiguous())
            first = tensors[0]
            for tensor in tensors[1:]:
                if tensor.shape != first.shape or tensor.dtype != first.dtype:
                    raise ValueError(f"Tensor shape or dtype differs for {key!r}.")
            if torch.is_floating_point(first):
                if any(not torch.isfinite(tensor).all().item() for tensor in tensors):
                    raise ValueError(f"Non-finite floating tensor found for {key!r}.")
                accumulator = torch.zeros_like(first, dtype=torch.float32)
                for tensor in tensors:
                    accumulator.add_(tensor.to(dtype=torch.float32))
                merged = (accumulator / len(tensors)).to(dtype=first.dtype).contiguous()
            else:
                if any(not torch.equal(first, tensor) for tensor in tensors[1:]):
                    raise ValueError(f"Non-floating tensor differs across candidates: {key!r}")
                merged = first
            tensor_bytes = merged.numel() * merged.element_size()
            if current and current_bytes + tensor_bytes > max_shard_size_bytes:
                flush()
            current[key] = merged
            current_bytes += tensor_bytes
            total_bytes += tensor_bytes
        flush()

    shard_count = len(shard_paths_out)
    for shard_index, shard_path in enumerate(shard_paths_out, start=1):
        shard_name = (
            "model.safetensors"
            if shard_count == 1
            else f"model-{shard_index:05d}-of-{shard_count:05d}.safetensors"
        )
        if shard_path.name != shard_name:
            shard_path.rename(output_model / shard_name)
            for key, filename in list(weight_map_out.items()):
                if filename == shard_path.name:
                    weight_map_out[key] = shard_name
            shard_paths_out[shard_index - 1] = output_model / shard_name

    index_path = output_model / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps(
            {"metadata": {"total_size": total_bytes}, "weight_map": weight_map_out},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "tensor_count": len(weight_map_out),
        "total_size_bytes": total_bytes,
        "shard_count": len(shard_paths_out),
        "shards": [path.name for path in shard_paths_out],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-report",
        action="append",
        type=Path,
        required=True,
        help="Full-parameter SFT run-report.json; pass at least two distinct seeds.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-shard-size-mib", type=int, default=1024)
    return parser.parse_args()


def build_uniform_soup(
    inputs: list[dict[str, Any]],
    signatures: list[dict[str, Any]],
    seeds: list[int],
    output_dir: Path,
    max_shard_size_mib: int,
    started: float,
    runtime: dict[str, str],
) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse an existing output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.building-", dir=output_dir.parent)
    )
    final_model_dir = output_dir / "final_model"
    staging_model_dir = staging_dir / "final_model"
    try:
        staging_model_dir.mkdir()
        copy_model_metadata(inputs[0]["checkpoint"], staging_model_dir)
        composition = write_uniform_soup(
            inputs,
            staging_model_dir,
            max_shard_size_mib * 1024 * 1024,
        )
        parent_model = inputs[0]["report"]["model"]
        lineage = {
            "base_model_name_or_path": parent_model["base_model_name_or_path"],
            "base_revision": parent_model["base_revision"],
            "artifact_type": "model_soup",
            "recipe": "uniform_weight_average",
            "runner_sha256": runtime["runner_sha256"],
            "requirements_sha256": runtime["requirements_sha256"],
            "python_version": runtime["python_version"],
            "torch_version": runtime["torch_version"],
            "safetensors_version": runtime["safetensors_version"],
            "parents": [
                {
                    "run_report_sha256": item["report_sha256"],
                    "checkpoint_sha256": item["checkpoint_sha256"],
                    "seed": item["seed"],
                }
                for item in inputs
            ],
        }
        (staging_model_dir / "model_lineage.json").write_text(
            json.dumps(lineage, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        artifact_hash = tree_sha256(staging_model_dir)
        artifact_bytes = sum(
            path.stat().st_size for path in staging_model_dir.rglob("*") if path.is_file()
        )
        report = {
            "status": "uniform_soup_created",
            "script_version": SCRIPT_VERSION,
            "runtime": runtime,
            "method": "uniform_weight_average",
            "weights": [1.0 / len(inputs)] * len(inputs),
            "seed_ids": seeds,
            "source_runs": [
                {
                    "run_report": str(item["report_path"]),
                    "run_report_sha256": item["report_sha256"],
                    "checkpoint_dir": str(item["checkpoint"]),
                    "checkpoint_sha256": item["checkpoint_sha256"],
                    "seed": item["seed"],
                }
                for item in inputs
            ],
            "base_model_name_or_path": parent_model["base_model_name_or_path"],
            "base_revision": parent_model["base_revision"],
            "target_mode": inputs[0]["report"]["target_mode"],
            "data_contract": signatures[0]["data"],
            "training_contract": signatures[0]["training"],
            "composition": composition,
            "model_artifact_dir": str(final_model_dir),
            "model_artifact_sha256": artifact_hash,
            "model_artifact_bytes": artifact_bytes,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "interpretation_boundary": (
                "The script creates a full-parameter uniform average only. It does not train, "
                "evaluate, infer quality gains, merge adapters, or establish compatibility beyond "
                "the checked reports and tensor structure."
            ),
        }
        (staging_dir / "soup-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            raise FileExistsError(f"Output directory appeared during the merge: {output_dir}")
        staging_dir.rename(output_dir)
        return {
            "status": report["status"],
            "source_checkpoints": len(inputs),
            "tensor_count": composition["tensor_count"],
            "shard_count": composition["shard_count"],
            "model_artifact_sha256": artifact_hash,
            "report": str(output_dir / "soup-report.json"),
            "model": str(final_model_dir),
        }
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def main() -> int:
    args = parse_args()
    if len(args.run_report) < 2:
        raise ValueError("A uniform model soup requires at least two SFT checkpoints.")
    if args.max_shard_size_mib < 1:
        raise ValueError("--max-shard-size-mib must be at least 1.")

    started = time.perf_counter()
    runtime = runtime_provenance()
    inputs = [load_report(path) for path in args.run_report]
    signatures = [contract_signature(item) for item in inputs]
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError(
            "SFT candidates differ in base, task/data/tokenizer, training configuration, or code/dependency provenance."
        )
    parent_torch_versions = {
        str(item["report"].get("training", {}).get("torch_version")) for item in inputs
    }
    if parent_torch_versions != {runtime["torch_version"]}:
        raise ValueError(
            "Merge PyTorch version must exactly match the PyTorch version recorded by every source SFT run."
        )
    seeds = [item["seed"] for item in inputs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Candidate seeds must be distinct.")
    checkpoint_hashes = [item["checkpoint_sha256"] for item in inputs]
    if len(set(checkpoint_hashes)) != len(checkpoint_hashes):
        raise ValueError("Candidate checkpoints are byte-identical; refusing a no-op soup.")

    output_dir = outside_repository(args.output_dir, "output directory")
    result = build_uniform_soup(
        inputs,
        signatures,
        seeds,
        output_dir,
        args.max_shard_size_mib,
        started,
        runtime,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        raise
