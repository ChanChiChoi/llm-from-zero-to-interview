#!/usr/bin/env python3
"""Combine compatible, provenance-checked LoRA adapters with PEFT merging methods."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, set_seed

import train_sft_raw_event as sft
import train_sft_behavioral_response as response_sft


SCRIPT_VERSION = "book25-task-vector-adapter-merge-v0.1"
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "safetensors": "0.8.0",
}
REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "requirements-task-vector-merge.txt"
METHOD_MAP = {
    "linear": "linear",
    "ties": "ties",
    "dare_linear": "dare_linear",
    "dare_ties": "dare_ties",
}
STRUCTURE_FIELDS = (
    "r",
    "lora_alpha",
    "lora_dropout",
    "target_modules",
    "rank_pattern",
    "alpha_pattern",
    "fan_in_fan_out",
    "bias",
    "task_type",
    "use_rslora",
    "use_dora",
    "modules_to_save",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def json_file(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def parse_named_path(value: str, label: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name or not raw_path:
        raise argparse.ArgumentTypeError(f"{label} must use NAME=/outside/repository/path.")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name):
        raise argparse.ArgumentTypeError(f"Invalid {label} name {name!r}.")
    try:
        resolved = sft.path_outside_repo(Path(raw_path), label)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return name, resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="A trained LoRA adapter directory; pass at least two distinct adapters.",
    )
    parser.add_argument(
        "--run-report",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Optional matching run-report.json override; default is adapter parent/run-report.json.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=response_sft.DEFAULT_MODEL)
    parser.add_argument(
        "--revision",
        default=response_sft.DEFAULT_REVISION,
        help="Full Hub commit SHA; defaults to the behavioral-response SFT pin.",
    )
    parser.add_argument(
        "--method",
        choices=tuple(METHOD_MAP),
        required=True,
        help="PEFT adapter combination: linear baseline, TIES, DARE-linear, or DARE-TIES.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="Per-adapter coefficients in the same order as --adapter; defaults to 1.0 each.",
    )
    parser.add_argument(
        "--density",
        type=float,
        help="Fraction of entries retained by TIES/DARE (0 < density <= 1); required for sparse methods.",
    )
    parser.add_argument(
        "--majority-sign-method",
        choices=("total", "frequency"),
        default="total",
    )
    parser.add_argument("--seed", type=int, default=42, help="Recorded and used for DARE sampling.")
    parser.add_argument("--merge-adapter-name", default="merged")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if len(args.adapter) < 2:
        parser.error("Pass at least two task-specific LoRA adapters.")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", args.merge_adapter_name):
        parser.error("--merge-adapter-name must be a short alphanumeric adapter name.")
    if args.merge_adapter_name == "default":
        parser.error("--merge-adapter-name cannot be 'default'; that name is reserved by PEFT.")
    if args.weights is not None and len(args.weights) != len(args.adapter):
        parser.error("--weights must contain exactly one coefficient per --adapter.")
    if args.weights is not None and any(not math.isfinite(x) for x in args.weights):
        parser.error("Every adapter coefficient must be finite.")
    sparse_method = args.method in {"ties", "dare_linear", "dare_ties"}
    if sparse_method and args.density is None:
        parser.error("--density is required for TIES and DARE methods.")
    if not sparse_method and args.density is not None:
        parser.error("--density only applies to TIES and DARE methods.")
    if args.density is not None and not 0 < args.density <= 1:
        parser.error("--density must be in (0, 1].")
    return args


def canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [canonical(item) for item in value]
    return value


def inspect_source(
    name: str,
    adapter_dir: Path,
    report_override: Path | None,
    model_id: str,
    revision: str | None,
) -> dict[str, Any]:
    if not adapter_dir.is_dir():
        raise NotADirectoryError(adapter_dir)
    adapter_config = json_file(adapter_dir / "adapter_config.json", f"{name} adapter config")
    adapter_run = json_file(adapter_dir / "adapter_run_config.json", f"{name} adapter lineage")
    if adapter_run.get("method") != "lora":
        raise ValueError(f"{name} must be a project LoRA adapter trained by method=lora.")
    if adapter_run.get("quantization") is not None:
        raise ValueError(f"{name} is quantization-aware; this runner only accepts ordinary LoRA.")
    if adapter_config.get("peft_type") != "LORA" or adapter_config.get("use_dora", False):
        raise ValueError(f"{name} must be a standard LoRA adapter; DoRA and other PEFT types are excluded.")
    if adapter_config.get("target_parameters"):
        raise ValueError(f"{name} targets raw parameters, which PEFT weighted-adapter merging excludes.")
    if adapter_config.get("modules_to_save"):
        raise ValueError(f"{name} saves full modules; this runner only merges standard LoRA factors.")
    if adapter_config.get("bias", "none") != "none":
        raise ValueError(f"{name} trains bias parameters; this runner only merges bias-free LoRA.")
    if adapter_config.get("task_type") not in {"CAUSAL_LM", "SEQ_CLS"}:
        raise ValueError(f"{name} uses an unsupported PEFT task type: {adapter_config.get('task_type')!r}.")
    if adapter_config.get("task_type") != "CAUSAL_LM":
        raise ValueError(f"{name} must target a causal language model.")

    stored_base = adapter_run.get("base_model_name_or_path")
    stored_revision = adapter_run.get("base_revision")
    if stored_base != model_id:
        raise ValueError(f"{name} base model {stored_base!r} does not match --model {model_id!r}.")
    if stored_revision != revision:
        raise ValueError(f"{name} base revision {stored_revision!r} does not match {revision!r}.")
    if adapter_config.get("base_model_name_or_path") not in {None, model_id}:
        raise ValueError(f"{name} adapter_config.json names a different base model.")
    config_revision = adapter_config.get("revision")
    if config_revision not in {None, revision}:
        raise ValueError(f"{name} adapter_config.json names a different base revision.")

    source_hash = tree_sha256(adapter_dir)
    report_path = report_override or adapter_dir.parent / "run-report.json"
    report_path = sft.path_outside_repo(report_path, f"{name} run report")
    report = json_file(report_path, f"{name} training report")
    if report.get("status") != "trained_and_scored" or report.get("method") != "lora":
        raise ValueError(f"{name} requires a successful project LoRA training-and-scoring report.")
    if report.get("model", {}).get("base_model_name_or_path") != model_id:
        raise ValueError(f"{name} run report has a different base model.")
    if report.get("model", {}).get("base_revision") != revision:
        raise ValueError(f"{name} run report has a different base revision.")
    report_artifacts = report.get("artifacts", {})
    reported_adapter_hash = report_artifacts.get("adapter_sha256") or report_artifacts.get(
        "checkpoint_or_adapter_sha256"
    )
    if reported_adapter_hash != source_hash:
        raise ValueError(f"{name} adapter hash does not match its parent run report.")
    if report.get("data", {}).get("test_used") is not False:
        raise ValueError(f"{name} report must explicitly record data.test_used=false.")
    if report.get("data", {}).get("input_manifest_sha256") != adapter_run.get("input_manifest_sha256"):
        raise ValueError(f"{name} report and adapter lineage disagree on the input manifest.")
    if report.get("training", {}).get("peft_version") != EXPECTED_VERSIONS["peft"]:
        raise ValueError(f"{name} was not trained with the pinned PEFT version {EXPECTED_VERSIONS['peft']}.")

    structure = {field: canonical(adapter_config.get(field)) for field in STRUCTURE_FIELDS}
    if structure["r"] is None or not structure["target_modules"]:
        raise ValueError(f"{name} adapter config lacks rank or target-module information.")
    return {
        "name": name,
        "path": adapter_dir,
        "adapter_config": adapter_config,
        "structure": structure,
        "run_config": adapter_run,
        "run_report": report,
        "run_report_path": report_path,
        "adapter_sha256": source_hash,
        "run_report_sha256": sha256_file(report_path),
    }


def runtime_versions() -> dict[str, str]:
    if not REQUIREMENTS_PATH.is_file():
        raise FileNotFoundError(f"Pinned task-vector merge requirements are missing: {REQUIREMENTS_PATH}")
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatches = {
        name: (EXPECTED_VERSIONS[name], actual)
        for name, actual in versions.items()
        if actual != EXPECTED_VERSIONS[name]
    }
    if mismatches:
        raise RuntimeError(
            f"Unexpected merge environment {mismatches}; install requirements-task-vector-merge.txt."
        )
    return versions


def main() -> int:
    args = parse_args()
    versions = runtime_versions()
    adapter_specs = [parse_named_path(value, "adapter") for value in args.adapter]
    if len({name for name, _ in adapter_specs}) != len(adapter_specs):
        raise ValueError("Adapter names must be unique.")
    if len({path for _, path in adapter_specs}) != len(adapter_specs):
        raise ValueError("The same adapter directory cannot be supplied more than once.")
    if args.merge_adapter_name in {name for name, _ in adapter_specs}:
        raise ValueError("--merge-adapter-name must differ from every source adapter name.")
    parsed_reports = [parse_named_path(value, "run-report") for value in args.run_report]
    if len({name for name, _ in parsed_reports}) != len(parsed_reports):
        raise ValueError("A source adapter can have at most one run-report override.")
    report_specs = dict(parsed_reports)
    unknown_report_names = set(report_specs) - {name for name, _ in adapter_specs}
    if unknown_report_names:
        raise ValueError(f"Run-report overrides refer to unknown adapters: {sorted(unknown_report_names)}.")

    output_dir = sft.path_outside_repo(args.output_dir, "model-merge output")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output path: {output_dir}.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    model_id = args.model
    revision = sft.resolve_revision(model_id, args.revision)
    sources = [
        inspect_source(name, path, report_specs.get(name), model_id, revision)
        for name, path in adapter_specs
    ]
    expected_structure = sources[0]["structure"]
    for source in sources[1:]:
        if source["structure"] != expected_structure:
            raise ValueError(
                f"Adapter {source['name']} has an incompatible LoRA structure. "
                "All adapters must match rank, scaling, target modules, task type, and module coverage."
            )
    tokenizer_identity = sources[0]["run_report"].get("tokenizer")
    if any(source["run_report"].get("tokenizer") != tokenizer_identity for source in sources[1:]):
        raise ValueError("Source adapters have different tokenizer identities.")

    weights = args.weights if args.weights is not None else [1.0] * len(sources)
    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": args.local_files_only,
        "dtype": dtype,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = {"": torch.cuda.current_device()}

    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    started = time.perf_counter()
    try:
        base_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(
            base_model,
            sources[0]["path"],
            adapter_name=sources[0]["name"],
            is_trainable=False,
            local_files_only=True,
            strict_adapter_check="error",
        )
        for source in sources[1:]:
            peft_model.load_adapter(
                source["path"],
                adapter_name=source["name"],
                is_trainable=False,
                local_files_only=True,
                strict_adapter_check="error",
            )

        merge_kwargs: dict[str, Any] = {
            "adapters": [source["name"] for source in sources],
            "weights": weights,
            "adapter_name": args.merge_adapter_name,
            "combination_type": METHOD_MAP[args.method],
        }
        if args.method in {"ties", "dare_linear", "dare_ties"}:
            merge_kwargs["density"] = args.density
        if args.method in {"ties", "dare_ties"}:
            merge_kwargs["majority_sign_method"] = args.majority_sign_method
        peft_model.add_weighted_adapter(**merge_kwargs)
        peft_model.set_adapter(args.merge_adapter_name, inference_mode=True)

        export_root = staging_dir / "peft-export"
        peft_model.save_pretrained(
            export_root,
            safe_serialization=True,
            selected_adapters=[args.merge_adapter_name],
            save_embedding_layers=False,
        )
        candidates = [export_root / args.merge_adapter_name, export_root]
        exported_adapter = next(
            (candidate for candidate in candidates if (candidate / "adapter_config.json").is_file()),
            None,
        )
        if exported_adapter is None:
            raise RuntimeError("PEFT save_pretrained did not create an adapter_config.json export.")
        adapter_output = staging_dir / "adapter"
        shutil.move(str(exported_adapter), adapter_output)
        shutil.rmtree(export_root, ignore_errors=True)

        source_summaries = [
            {
                "name": source["name"],
                "adapter_sha256": source["adapter_sha256"],
                "run_report_sha256": source["run_report_sha256"],
                "target_mode": source["run_report"].get("target_mode"),
                "task_boundary": source["run_report"].get("task_boundary"),
                "input_manifest_sha256": source["run_config"].get("input_manifest_sha256"),
                "train_sample_ids_sha256": source["run_report"].get("data", {}).get(
                    "train_sample_ids_sha256"
                ),
            }
            for source in sources
        ]
        lineage = {
            "method": "task_vector_adapter_merge",
            "peft_type": "LORA",
            "base_model_name_or_path": model_id,
            "base_revision": revision,
            "combination_type": METHOD_MAP[args.method],
            "source_adapters": source_summaries,
            "weights": weights,
            "density_retained": args.density,
            "majority_sign_method": (
                args.majority_sign_method if args.method in {"ties", "dare_ties"} else None
            ),
            "seed": args.seed,
            "peft_adapter_structure": expected_structure,
            "artifact_scope": "PEFT LoRA adapter factors; not full-model task-vector merging.",
        }
        (adapter_output / "adapter_run_config.json").write_text(
            json.dumps(lineage, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        elapsed = round(time.perf_counter() - started, 3)
        report = {
            "status": "merged_unscored",
            "script_version": SCRIPT_VERSION,
            "model": {"id_or_path": model_id, "revision": revision},
            "method": {
                "name": args.method,
                "combination_type": METHOD_MAP[args.method],
                "weights": weights,
                "density_retained": args.density,
                "majority_sign_method": (
                    args.majority_sign_method if args.method in {"ties", "dare_ties"} else None
                ),
                "seed": args.seed,
            },
            "sources": source_summaries,
            "structure": expected_structure,
            "tokenizer_identity": tokenizer_identity,
            "runtime": {
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "torch_cuda_version": torch.version.cuda,
                "transformers_version": versions["transformers"],
                "accelerate_version": versions["accelerate"],
                "peft_version": versions["peft"],
                "safetensors_version": versions["safetensors"],
                "cuda_device": (
                    torch.cuda.get_device_name(torch.cuda.current_device())
                    if torch.cuda.is_available()
                    else "cpu"
                ),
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
                "elapsed_seconds": elapsed,
                "runner_sha256": sha256_file(Path(__file__).resolve()),
                "requirements_sha256": sha256_file(REQUIREMENTS_PATH),
                "response_sft_defaults_source": str(Path(response_sft.__file__).resolve()),
                "response_sft_defaults_sha256": sha256_file(
                    Path(response_sft.__file__).resolve()
                ),
            },
            "artifacts": {
                "adapter_dir": str(output_dir / "adapter"),
                "adapter_sha256": tree_sha256(adapter_output),
                "merge_report": str(output_dir / "merge-report.json"),
            },
            "evaluation": {
                "status": "pending",
                "interpretation_boundary": (
                    "Artifact creation is not a behavior result. Evaluate every source-task "
                    "contract, mixed behavior, safety/general regression, and deployment cost."
                ),
            },
            "lineage_semantics": (
                "Hashes detect artifact changes; they do not authenticate the person who produced a report."
            ),
        }
        (staging_dir / "merge-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staging_dir, output_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
