#!/usr/bin/env python3
"""Load a pinned causal LM and run one synthetic generation probe."""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


KNOWN_REVISIONS = {
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen/Qwen2.5-0.5B-Instruct": "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2",
}

SYNTHETIC_MESSAGES = [
    {
        "role": "system",
        "content": (
            "You assist a human customer-support agent. Do not claim to have "
            "taken an action or changed an order."
        ),
    },
    {
        "role": "user",
        "content": (
            "A customer says their package has not arrived. No order details "
            "have been verified yet. Give one concise next step for the human "
            "agent and identify the missing information."
        ),
    },
]


def package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def resolve_revision(model_id: str, requested_revision: str | None) -> str:
    revision = requested_revision or KNOWN_REVISIONS.get(model_id)
    if revision is None:
        raise ValueError(
            "This model is not in the pinned candidate list; pass its full "
            "40-character Hub commit SHA with --revision."
        )
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("--revision must be a full 40-character lowercase commit SHA.")
    return revision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load one pinned Hugging Face causal LM, generate a short response "
            "to a synthetic prompt, and save environment/resource evidence."
        )
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Hub model ID; known Qwen2.5 candidates have pinned default revisions.",
    )
    parser.add_argument(
        "--revision",
        help="Full 40-character Hub commit SHA. Required for unlisted models.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Execution device, usually cuda:0 inside a container or cpu.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "fp16", "fp32"),
        default="auto",
        help="auto selects fp16 on CUDA and fp32 on CPU; BF16 is deliberately omitted.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt-format", choices=("chat", "plain"), default="chat")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load only from the Hugging Face cache; do not request Hub downloads.",
    )
    return parser.parse_args()


def bytes_to_gib(value: int) -> float:
    return round(value / (1024**3), 3)


def environment_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            name: package_version(name)
            for name in ("torch", "transformers", "tokenizers", "huggingface-hub", "safetensors")
        },
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_cuda_device_count": torch.cuda.device_count(),
        "visible_cuda_devices": [],
    }
    for index in range(torch.cuda.device_count()):
        device = torch.device(f"cuda:{index}")
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        report["visible_cuda_devices"].append(
            {
                "visible_index": index,
                "name": torch.cuda.get_device_name(index),
                "compute_capability": ".".join(
                    str(part) for part in torch.cuda.get_device_capability(index)
                ),
                "free_gib_at_capture": bytes_to_gib(free_bytes),
                "total_gib": bytes_to_gib(total_bytes),
            }
        )
    return report


def choose_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    return torch.float16 if device.type == "cuda" else torch.float32


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_probe(args: argparse.Namespace, report: dict[str, Any]) -> None:
    revision = resolve_revision(args.model, args.revision)
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("--device must be cpu or cuda[:index].")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} CUDA devices are visible."
            )
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be at least 1.")

    dtype = choose_dtype(args.dtype, device)
    report["model"] = {
        "id": args.model,
        "revision": revision,
        "dtype": str(dtype).removeprefix("torch."),
        "device": str(device),
        "use_safetensors": True,
        "trust_remote_code": False,
        "max_new_tokens": args.max_new_tokens,
        "local_files_only": args.local_files_only,
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=revision,
        dtype=dtype,
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    model.to(device)
    model.eval()
    synchronize_if_cuda(device)
    report["model"]["load_seconds"] = round(time.perf_counter() - load_started, 3)
    report["model"]["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    if device.type == "cuda":
        report["model"]["allocated_gib_after_load"] = bytes_to_gib(
            torch.cuda.memory_allocated(device)
        )
        report["model"]["reserved_gib_after_load"] = bytes_to_gib(
            torch.cuda.memory_reserved(device)
        )
        report["model"]["load_peak_allocated_gib"] = bytes_to_gib(
            torch.cuda.max_memory_allocated(device)
        )
        torch.cuda.reset_peak_memory_stats(device)

    if args.prompt_format == "chat":
        rendered_prompt = tokenizer.apply_chat_template(
            SYNTHETIC_MESSAGES, tokenize=False, add_generation_prompt=True
        )
    else:
        rendered_prompt = "\n\n".join(message["content"] for message in SYNTHETIC_MESSAGES)
        rendered_prompt += "\n\nAnswer:"
    inputs = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
    inputs = inputs.to(device)
    synchronize_if_cuda(device)
    generation_started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    synchronize_if_cuda(device)
    generation_seconds = time.perf_counter() - generation_started
    generated_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    generated_token_count = int(generated_ids.numel())
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    report["generation"] = {
        "prompt_token_count": int(inputs["input_ids"].shape[1]),
        "generated_token_count": generated_token_count,
        "elapsed_seconds": round(generation_seconds, 3),
        "generated_tokens_per_second_including_prompt_processing": (
            round(generated_token_count / generation_seconds, 3)
            if generation_seconds > 0
            else None
        ),
        "synthetic_prompt": SYNTHETIC_MESSAGES,
        "prompt_format": args.prompt_format,
        "rendered_prompt": rendered_prompt,
        "do_sample": False,
        "response": response,
    }
    if device.type == "cuda":
        report["generation"]["peak_allocated_gib"] = bytes_to_gib(
            torch.cuda.max_memory_allocated(device)
        )
        report["generation"]["peak_reserved_gib"] = bytes_to_gib(
            torch.cuda.max_memory_reserved(device)
        )
    report["status"] = "success"


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {"status": "starting"}
    try:
        report.update(environment_report())
        run_probe(args, report)
        exit_code = 0
    except Exception as exc:  # Save failed-load evidence for container diagnosis.
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        exit_code = 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output)}, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
