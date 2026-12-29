#!/usr/bin/env python3
"""Best-effort CUDA OOM side reports shared by post-training runners.

This module deliberately delays its PyTorch import until a likely CUDA OOM is
handled, so importing the helper does not change a runner's preflight imports.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any


_CUDA_OOM_CONTEXT: dict[str, Any] = {}


def begin_cuda_oom_tracking(output_dir: Path, args: Any) -> None:
    """Start collecting small, non-sensitive run facts for an OOM side report."""
    global _CUDA_OOM_CONTEXT
    _CUDA_OOM_CONTEXT = {
        "output_dir": str(output_dir),
        "phase": "startup",
        "peak_memory_stats_reset_phase": None,
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "run_context": {},
    }


def set_cuda_oom_phase(phase: str) -> None:
    if _CUDA_OOM_CONTEXT:
        _CUDA_OOM_CONTEXT["phase"] = phase


def update_cuda_oom_context(**values: Any) -> None:
    if _CUDA_OOM_CONTEXT:
        _CUDA_OOM_CONTEXT["run_context"].update(values)


def mark_cuda_peak_stats_reset() -> None:
    if _CUDA_OOM_CONTEXT:
        _CUDA_OOM_CONTEXT["peak_memory_stats_reset_phase"] = _CUDA_OOM_CONTEXT.get(
            "phase"
        )


def _torch_module() -> Any | None:
    try:
        return importlib.import_module("torch")
    except Exception:
        return None


def _is_cuda_oom(error: Exception) -> bool:
    possible_oom_type = any(
        base.__name__ == "OutOfMemoryError" and base.__module__.startswith("torch")
        for base in type(error).__mro__
    )
    if not possible_oom_type:
        return False
    torch = _torch_module()
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return isinstance(oom_type, type) and isinstance(error, oom_type)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gpu_global_memory_snapshot(torch: Any) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source": "torch.cuda.mem_get_info",
        "scope": "global_device_memory",
        "cuda_available": False,
        "visible_devices": [],
    }
    try:
        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        if not snapshot["cuda_available"]:
            return snapshot
        for ordinal in range(torch.cuda.device_count()):
            item: dict[str, Any] = {"visible_ordinal": ordinal}
            try:
                item["name"] = torch.cuda.get_device_name(ordinal)
                free_bytes, total_bytes = torch.cuda.mem_get_info(ordinal)
                item["free_bytes"] = int(free_bytes)
                item["total_bytes"] = int(total_bytes)
            except Exception as error:
                item["capture_error"] = f"{type(error).__name__}: {error}"
            snapshot["visible_devices"].append(item)
    except Exception as error:
        snapshot["capture_error"] = f"{type(error).__name__}: {error}"
    return snapshot


def _cuda_allocator_snapshot(torch: Any) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source": "torch.cuda allocator counters",
        "cuda_available": False,
        "visible_devices": [],
    }
    try:
        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        if not snapshot["cuda_available"]:
            return snapshot
        try:
            snapshot["allocator_backend"] = torch.cuda.get_allocator_backend()
        except Exception as error:
            snapshot["allocator_backend_error"] = f"{type(error).__name__}: {error}"
        for ordinal in range(torch.cuda.device_count()):
            device: dict[str, Any] = {"visible_ordinal": ordinal}
            try:
                device["name"] = torch.cuda.get_device_name(ordinal)
            except Exception as error:
                device["name_error"] = f"{type(error).__name__}: {error}"
            counters = {
                "allocated_bytes": torch.cuda.memory_allocated,
                "reserved_bytes": torch.cuda.memory_reserved,
                "reported_peak_allocated_bytes": torch.cuda.max_memory_allocated,
                "reported_peak_reserved_bytes": torch.cuda.max_memory_reserved,
            }
            for name, getter in counters.items():
                try:
                    device[name] = int(getter(ordinal))
                except Exception as error:
                    device[f"{name}_error"] = f"{type(error).__name__}: {error}"
            try:
                memory_api = importlib.import_module("torch.cuda.memory")
                stats = memory_api.memory_stats(ordinal)
                selected_stats = (
                    "inactive_split_bytes.all.current",
                    "inactive_split_bytes.all.peak",
                    "num_alloc_retries",
                    "num_ooms",
                    "requested_bytes.all.current",
                )
                device["allocator_diagnostic_stats"] = {
                    name: int(stats[name]) for name in selected_stats if name in stats
                }
                device["allocator_diagnostic_stats_missing"] = [
                    name for name in selected_stats if name not in stats
                ]
            except Exception as error:
                device["allocator_diagnostic_stats_error"] = (
                    f"{type(error).__name__}: {error}"
                )
            snapshot["visible_devices"].append(device)
    except Exception as error:
        snapshot["capture_error"] = f"{type(error).__name__}: {error}"
    return snapshot


def _write_cuda_oom_report(error: Exception, runner_path: Path) -> Path | None:
    if not _CUDA_OOM_CONTEXT.get("output_dir"):
        return None
    output_dir = Path(_CUDA_OOM_CONTEXT["output_dir"])
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        torch = _torch_module()
        if torch is None:
            raise RuntimeError("PyTorch is unavailable while writing the CUDA OOM report.")
        report = {
            "report_type": "cuda-oom-failure-v1",
            "status": "failed",
            "captured_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "phase": _CUDA_OOM_CONTEXT.get("phase", "unknown"),
            "peak_memory_stats_reset_phase": _CUDA_OOM_CONTEXT.get(
                "peak_memory_stats_reset_phase"
            ),
            "error": {"type": type(error).__name__, "message": str(error)},
            "args": _CUDA_OOM_CONTEXT.get("args", {}),
            "run_context": _CUDA_OOM_CONTEXT.get("run_context", {}),
            "gpu_global_memory": _gpu_global_memory_snapshot(torch),
            "torch_allocator": _cuda_allocator_snapshot(torch),
            "runtime": {
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "torch_cuda_runtime_version": getattr(
                    getattr(torch, "version", None), "cuda", None
                ),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "pytorch_cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "pytorch_alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
            },
            "provenance": {
                "entrypoint_file": runner_path.name,
                "entrypoint_sha256": _sha256_file(runner_path),
                "oom_helper_file": Path(__file__).name,
                "oom_helper_sha256": _sha256_file(Path(__file__).resolve()),
            },
            "traceback": "The original exception is re-raised to stderr by the process.",
        }
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        report_path = output_dir / f"cuda-oom-failure-{stamp}-{os.getpid()}.json"
        with report_path.open("x", encoding="utf-8") as report_file:
            json.dump(report, report_file, ensure_ascii=False, indent=2, default=str)
            report_file.write("\n")
        return report_path
    except Exception as report_error:
        _safe_stderr(
            "Could not write CUDA OOM failure report: "
            f"{type(report_error).__name__}: {report_error}"
        )
        return None


def _safe_stderr(message: str) -> None:
    try:
        print(message, file=sys.stderr)
    except Exception:
        pass


def capture_cuda_ooms(function: Any) -> Any:
    """Write a side report for CUDA OOM, then re-raise the original exception."""

    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except Exception as error:
            if not _is_cuda_oom(error):
                raise
            try:
                runner_path = Path(function.__code__.co_filename).resolve()
                report_path = _write_cuda_oom_report(error, runner_path)
                if report_path is not None:
                    _safe_stderr(f"CUDA OOM failure report: {report_path}")
            except Exception as report_error:
                _safe_stderr(
                    "CUDA OOM failure diagnostics failed: "
                    f"{type(report_error).__name__}: {report_error}"
                )
            raise

    return wrapped
