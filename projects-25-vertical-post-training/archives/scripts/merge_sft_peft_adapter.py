#!/usr/bin/env python3
"""Merge a weight-compatible LoRA/DoRA/QLoRA/IA3 adapter into its pinned base."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import train_sft_raw_event as sft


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default=sft.DEFAULT_MODEL)
    parser.add_argument("--revision", help="Full Hub commit SHA; defaults to the project pin.")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    adapter_dir = sft.path_outside_repo(args.adapter_path, "adapter")
    output_dir = sft.path_outside_repo(args.output_dir, "output")
    if not adapter_dir.is_dir():
        raise NotADirectoryError(adapter_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}.")
    run_config_path = adapter_dir / "adapter_run_config.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(
            f"Missing {run_config_path}; merge only adapters with project provenance metadata."
        )
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    if run_config.get("method") not in {"lora", "dora", "qlora", "ia3"}:
        raise ValueError(
            "Only LoRA, DoRA, QLoRA, and IA3 weight adapters are accepted. "
            "Prompt Tuning and Prefix Tuning remain separate learned prompt/prefix artifacts."
        )

    revision = sft.resolve_revision(args.model, args.revision)
    if run_config.get("base_model_name_or_path") != args.model:
        raise ValueError(
            "The adapter was trained from a different model ID/path: "
            f"{run_config.get('base_model_name_or_path')!r} != {args.model!r}."
        )
    if run_config.get("base_revision") != revision:
        raise ValueError(
            "The adapter was trained from a different base revision: "
            f"{run_config.get('base_revision')!r} != {revision!r}."
        )

    from peft import PeftConfig, PeftModel

    peft_config = PeftConfig.from_pretrained(adapter_dir)
    stored_type = getattr(peft_config.peft_type, "value", str(peft_config.peft_type))
    if stored_type != run_config.get("peft_type"):
        raise ValueError("adapter_config.json and adapter_run_config.json disagree on PEFT type.")
    stored_use_dora = bool(getattr(peft_config, "use_dora", False))
    expected_use_dora = run_config.get("method") == "dora"
    if stored_use_dora != expected_use_dora:
        raise ValueError(
            "adapter_config.json and adapter_run_config.json disagree on the DoRA variant."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "trust_remote_code": False,
        "use_safetensors": True,
        "local_files_only": args.local_files_only,
        "dtype": torch.float16 if args.precision == "fp16" else torch.float32,
    }
    if torch.cuda.is_available():
        model_kwargs["device_map"] = {"": torch.cuda.current_device()}
    started = time.perf_counter()
    base_model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model = PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=False,
        local_files_only=True,
    )
    merged_model = model.merge_and_unload(safe_merge=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    merge_seconds = round(time.perf_counter() - started, 3)
    report = {
        "status": "merged",
        "method": run_config["method"],
        "peft_type": stored_type,
        "use_dora": stored_use_dora,
        "base_model_name_or_path": args.model,
        "base_revision": revision,
        "adapter_sha256": tree_sha256(adapter_dir),
        "adapter_quantization": run_config.get("quantization"),
        "merge_dtype": args.precision,
        "merged_model_sha256": tree_sha256(output_dir),
        "output_dir": str(output_dir),
        "merge_seconds": merge_seconds,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "peft_version": __import__("peft").__version__,
        "cuda_version": torch.version.cuda,
        "cuda_device": (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if torch.cuda.is_available()
            else "cpu"
        ),
        "interpretation_boundary": (
            "For a QLoRA adapter, this merges the trained adapter into the original "
            "full-precision base. It is not numerically identical to inference over the "
            "quantized base; evaluate both paths before selecting a deployment artifact."
            if run_config["method"] == "qlora"
            else (
                "DoRA has additional adapter-path inference overhead; this merged export can remove that path. "
                "The adapter checkpoint remains the reversible artifact, and merged/unmerged outputs still need comparison."
                if run_config["method"] == "dora"
                else "The merged model is a standalone export; the adapter checkpoint remains the reversible artifact."
            )
        ),
    }
    report_path = output_dir / "merge-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
