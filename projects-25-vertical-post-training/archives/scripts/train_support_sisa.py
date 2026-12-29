#!/usr/bin/env python3
"""Run a small SISA-style shard/slice unlearning exercise on reviewed synthetic data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

from train_support_unlearning import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    TARGET_MODULES,
    encode_pair,
    encoded_view,
    external_path,
    load_bundle,
    load_eval_rows,
    load_tokenizer,
    model_kwargs,
    read_jsonl,
    resolve_revision,
    sequence_log_probability,
    sha256_bytes,
    sha256_file,
    tree_sha256,
)


PLAN_FORMAT = "support-sisa-plan-v0.1"
RUN_FORMAT = "support-sisa-model-set-v0.1"


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def require_empty_output(path: Path) -> Path:
    output = external_path(path, "the output")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def load_plan(path: Path, bundle_sha256: str, bundle_manifest: dict[str, Any]) -> tuple[dict[str, Any], str]:
    plan_path = external_path(path, "the SISA plan")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan.get("format") != PLAN_FORMAT or plan.get("eligible") is not True:
        raise ValueError("Expected a valid SISA plan.")
    if plan.get("source_bundle_manifest_sha256") != bundle_sha256:
        raise ValueError("SISA plan belongs to a different approved source bundle.")
    train_report = bundle_manifest["split_reports"].get("all-train.jsonl", {})
    if plan.get("all_train_sha256") != train_report.get("sha256"):
        raise ValueError("SISA plan does not match the source all-train split.")
    all_train_path = external_path(Path(plan["all_train_path"]), "the SISA all-train split")
    if sha256_file(all_train_path) != plan.get("all_train_sha256"):
        raise ValueError("SISA plan all-train file hash no longer matches its source.")
    rows = read_jsonl(all_train_path)
    if len(rows) != plan.get("all_train_rows"):
        raise ValueError("SISA plan all-train row count no longer matches its input.")
    profiles = {row["profile_id"] for row in rows}
    if set(plan.get("profile_map", {})) != profiles:
        raise ValueError("SISA plan profile map differs from the source all-train split.")
    return plan, sha256_bytes(raw)


def build_plan(
    bundle_dir: Path,
    bundle_manifest: dict[str, Any],
    bundle_sha256: str,
    output_dir: Path,
    num_shards: int,
    num_slices: int,
) -> dict[str, Any]:
    output_dir = require_empty_output(output_dir)
    train_path = bundle_dir / "all-train.jsonl"
    train_rows = read_jsonl(train_path)
    rows_by_profile: dict[str, list[dict[str, Any]]] = {}
    for row in train_rows:
        rows_by_profile.setdefault(row["profile_id"], []).append(row)
    if num_shards < 2 or num_slices < 2:
        raise ValueError("Use at least two shards and two slices for this practice plan.")
    if num_shards > len(rows_by_profile):
        raise ValueError("Shard count cannot exceed the number of complete profile families.")

    # Greedy balancing is based only on profile IDs and row counts. It never reads
    # the deletion targets when assigning profiles to shards.
    stable_profile_order = sorted(
        rows_by_profile,
        key=lambda profile_id: (-len(rows_by_profile[profile_id],), hashlib.sha256(profile_id.encode()).hexdigest()),
    )
    shard_loads = [0] * num_shards
    profiles_by_shard: list[list[str]] = [[] for _ in range(num_shards)]
    for profile_id in stable_profile_order:
        shard_index = min(range(num_shards), key=lambda index: (shard_loads[index], index))
        profiles_by_shard[shard_index].append(profile_id)
        shard_loads[shard_index] += len(rows_by_profile[profile_id])
    if min(len(profiles) for profiles in profiles_by_shard) < num_slices:
        raise ValueError("Each shard needs at least one complete profile per slice; reduce --slices or --shards.")

    profile_map: dict[str, dict[str, int]] = {}
    for shard_index, profiles in enumerate(profiles_by_shard):
        ordered = sorted(profiles, key=lambda profile_id: hashlib.sha256(profile_id.encode()).hexdigest())
        for offset, profile_id in enumerate(ordered):
            profile_map[profile_id] = {"shard": shard_index, "slice": offset % num_slices}

    report = {
        "format": PLAN_FORMAT,
        "eligible": True,
        "synthetic_only": True,
        "source_bundle_manifest_sha256": bundle_sha256,
        "all_train_path": str(train_path),
        "all_train_sha256": bundle_manifest["split_reports"]["all-train.jsonl"]["sha256"],
        "all_train_rows": len(train_rows),
        "num_profiles": len(rows_by_profile),
        "num_shards": num_shards,
        "num_slices": num_slices,
        "profile_map": profile_map,
        "shard_profile_counts": {str(index): len(profiles) for index, profiles in enumerate(profiles_by_shard)},
        "shard_row_counts": {str(index): shard_loads[index] for index in range(num_shards)},
        "assignment_rule": "Greedy balance by profile row count, then stable profile SHA order; deletion targets were not consulted.",
        "limitations": "Small synthetic family-level partition; not evidence of LLM production unlearning guarantees.",
    }
    plan_path = output_dir / "plan.json"
    write_json(plan_path, report)
    report["plan_sha256"] = sha256_file(plan_path)
    write_json(output_dir / "plan-report.json", report)
    return {"plan_path": str(plan_path), "plan_sha256": report["plan_sha256"], **report}


def prefix_rows(
    rows: list[dict[str, Any]],
    profile_map: dict[str, dict[str, int]],
    shard_index: int,
    slice_index: int,
    excluded_profiles: set[str],
) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if profile_map[row["profile_id"]]["shard"] == shard_index
        and profile_map[row["profile_id"]]["slice"] <= slice_index
        and row["profile_id"] not in excluded_profiles
    ]


def slice_draw_count(prefix_count: int, num_slices: int, base_epochs: float) -> int:
    # The original SISA paper adjusts per-slice epochs to keep total data exposure
    # near the unsliced baseline. This local version converts that schedule to draws.
    adjusted_epochs = 2.0 * base_epochs / (num_slices + 1)
    return max(0, round(adjusted_epochs * prefix_count))


def train_adapter_slice(
    *,
    model_id: str,
    revision: str | None,
    local_files_only: bool,
    previous_adapter: Path | None,
    rows: list[dict[str, Any]],
    sample_draws: int,
    max_seq_length: int,
    tokenizer: Any,
    learning_rate: float,
    seed: int,
    lora_rank: int,
    lora_alpha: int,
    adapter_dir: Path,
    report_path: Path,
    source_bundle_sha256: str,
    shard_index: int,
    slice_index: int,
) -> dict[str, Any]:
    if adapter_dir.exists():
        raise FileExistsError(f"Refusing to overwrite adapter state: {adapter_dir}")
    adapter_dir.parent.mkdir(parents=True, exist_ok=True)
    encoded = encoded_view(tokenizer, rows, max_seq_length) if rows else []
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **model_kwargs(local_files_only))
    base.config.use_cache = False
    base = base.to(device)
    if previous_adapter is None:
        model = get_peft_model(
            base,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=TARGET_MODULES,
                task_type=TaskType.CAUSAL_LM,
            ),
        )
    else:
        previous_adapter = external_path(previous_adapter, "a prior SISA adapter")
        model = PeftModel.from_pretrained(base, str(previous_adapter), is_trainable=True)
    model.config.use_cache = False
    model.eval()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.0,
    )
    losses: list[float] = []
    if encoded and sample_draws:
        model.train()
        for _ in range(sample_draws):
            item = random.choice(encoded)
            optimizer.zero_grad(set_to_none=True)
            logp = sequence_log_probability(model, item, device)
            loss = -logp / item["target_length"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], max_norm=1.0
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()

    model.save_pretrained(adapter_dir, safe_serialization=True)
    adapter_sha = tree_sha256(adapter_dir)
    report = {
        "stage": "sisa_slice_train",
        "shard": shard_index,
        "slice": slice_index,
        "prefix_rows": len(rows),
        "sample_draws": sample_draws if encoded else 0,
        "optimizer_steps": len(losses),
        "mean_loss": round(sum(losses) / len(losses), 6) if losses else None,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "source_bundle_manifest_sha256": source_bundle_sha256,
        "previous_adapter": str(previous_adapter) if previous_adapter else None,
        "adapter_dir": str(adapter_dir),
        "adapter_sha256": adapter_sha,
        "limitations": "Profile-family SISA-style LoRA run; small data and adapter implementation require project-specific interpretation.",
    }
    write_json(report_path, report)
    del model, base, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def read_source_run(run_dir: Path, bundle_sha256: str, plan_sha256: str) -> tuple[dict[str, Any], Path]:
    run_dir = external_path(run_dir, "the source SISA run")
    model_set_path = run_dir / "model-set.json"
    model_set = json.loads(model_set_path.read_text(encoding="utf-8"))
    if model_set.get("format") != RUN_FORMAT or model_set.get("eligible") is not True:
        raise ValueError("Source SISA run has no valid model set.")
    if model_set.get("source_bundle_manifest_sha256") != bundle_sha256 or model_set.get("plan_sha256") != plan_sha256:
        raise ValueError("Source SISA run is bound to a different bundle or partition plan.")
    for shard in model_set.get("shards", []):
        for state in shard.get("slices", []):
            adapter = external_path(Path(state["adapter_dir"]), "a SISA adapter")
            if tree_sha256(adapter) != state.get("adapter_sha256"):
                raise ValueError(f"SISA adapter hash mismatch: {adapter}")
    return model_set, model_set_path


def shard_rows(
    rows: list[dict[str, Any]], profile_map: dict[str, dict[str, int]], shard_index: int
) -> list[dict[str, Any]]:
    return [row for row in rows if profile_map[row["profile_id"]]["shard"] == shard_index]


def write_model_set(
    output_dir: Path,
    bundle_sha256: str,
    plan_sha256: str,
    plan: dict[str, Any],
    shard_states: list[dict[str, Any]],
    model_id: str,
    revision: str | None,
    base_epochs: float,
    training_config: dict[str, Any],
    stage: str,
    target_profiles: list[str],
) -> tuple[dict[str, Any], str]:
    model_set = {
        "format": RUN_FORMAT,
        "eligible": True,
        "synthetic_only": True,
        "stage": stage,
        "source_bundle_manifest_sha256": bundle_sha256,
        "plan_sha256": plan_sha256,
        "model": {"id_or_path": model_id, "revision": revision},
        "base_epochs": base_epochs,
        "training_config": training_config,
        "num_shards": plan["num_shards"],
        "num_slices": plan["num_slices"],
        "profile_map": plan["profile_map"],
        "target_profile_ids": target_profiles,
        "aggregation": "equal-weight mean of next-token probability distributions; greedy decode",
        "shards": shard_states,
    }
    path = output_dir / "model-set.json"
    write_json(path, model_set)
    return model_set, sha256_file(path)


def run_train(args: argparse.Namespace, bundle_dir: Path, bundle_manifest: dict[str, Any], bundle_sha: str,
              plan: dict[str, Any], plan_sha: str, output_dir: Path, revision: str | None) -> dict[str, Any]:
    output_dir = require_empty_output(output_dir)
    rows = read_jsonl(bundle_dir / "all-train.jsonl")
    tokenizer = load_tokenizer(args.model, revision, args.local_files_only)
    profile_map = plan["profile_map"]
    started = time.perf_counter()
    shard_states: list[dict[str, Any]] = []
    slice_reports: list[dict[str, Any]] = []
    for shard_index in range(plan["num_shards"]):
        previous: Path | None = None
        states: list[dict[str, Any]] = []
        for slice_index in range(plan["num_slices"]):
            prefix = prefix_rows(rows, profile_map, shard_index, slice_index, set())
            draws = slice_draw_count(len(prefix), plan["num_slices"], args.base_epochs)
            state_root = output_dir / "shards" / f"shard-{shard_index:03d}" / f"slice-{slice_index:03d}"
            adapter_dir = state_root / "adapter"
            report_path = state_root / "report.json"
            report = train_adapter_slice(
                model_id=args.model, revision=revision, local_files_only=args.local_files_only,
                previous_adapter=previous, rows=prefix, sample_draws=draws,
                max_seq_length=args.max_seq_length, tokenizer=tokenizer, learning_rate=args.learning_rate,
                seed=args.seed + shard_index * 1000 + slice_index, lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha, adapter_dir=adapter_dir, report_path=report_path,
                source_bundle_sha256=bundle_sha, shard_index=shard_index, slice_index=slice_index,
            )
            state = {"slice_index": slice_index, "adapter_dir": str(adapter_dir), "adapter_sha256": report["adapter_sha256"]}
            states.append(state)
            slice_reports.append(report)
            previous = adapter_dir
        shard_states.append({"shard_index": shard_index, "slices": states, "final_adapter_dir": states[-1]["adapter_dir"]})

    model_set, model_set_sha = write_model_set(
        output_dir, bundle_sha, plan_sha, plan, shard_states, args.model, revision,
        args.base_epochs,
        {"learning_rate": args.learning_rate, "max_seq_length": args.max_seq_length,
         "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha, "seed": args.seed},
        "sisa-initial", [],
    )
    report = {
        "stage": "sisa_initial_train",
        "source_bundle_manifest_sha256": bundle_sha,
        "plan_sha256": plan_sha,
        "model_set_sha256": model_set_sha,
        "shards": plan["num_shards"],
        "slices_per_shard": plan["num_slices"],
        "slice_reports": slice_reports,
        "total_optimizer_steps": sum(item["optimizer_steps"] for item in slice_reports),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "adapter_storage_bytes": sum(directory_size(Path(state["adapter_dir"])) for shard in shard_states for state in shard["slices"]),
        "model_set": str(output_dir / "model-set.json"),
        "limitations": "SISA-style LoRA adaptation; model training and aggregate quality must be measured in the target environment.",
    }
    write_json(output_dir / "run-report.json", report)
    return report


def run_unlearn(args: argparse.Namespace, bundle_dir: Path, bundle_manifest: dict[str, Any], bundle_sha: str,
                plan: dict[str, Any], plan_sha: str, output_dir: Path, revision: str | None) -> dict[str, Any]:
    output_dir = require_empty_output(output_dir)
    source_set, _ = read_source_run(args.source_run_dir, bundle_sha, plan_sha)
    if source_set["base_epochs"] != args.base_epochs:
        raise ValueError("--base-epochs must match the source SISA run.")
    if source_set["model"] != {"id_or_path": args.model, "revision": revision}:
        raise ValueError("Model ID and revision must match the source SISA run.")
    expected_config = {"learning_rate": args.learning_rate, "max_seq_length": args.max_seq_length,
                       "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha, "seed": args.seed}
    if source_set.get("training_config") != expected_config:
        raise ValueError("Learning rate, sequence length, LoRA configuration, and seed must match the source SISA run.")
    target_profiles = set(bundle_manifest["target_profile_ids"])
    profile_map = plan["profile_map"]
    all_rows = read_jsonl(bundle_dir / "all-train.jsonl")
    tokenizer = load_tokenizer(args.model, revision, args.local_files_only)
    shard_states: list[dict[str, Any]] = []
    slice_reports: list[dict[str, Any]] = []
    stale_states: list[dict[str, Any]] = []
    started = time.perf_counter()

    for shard in source_set["shards"]:
        shard_index = int(shard["shard_index"])
        local_targets = [profile for profile in target_profiles if profile_map[profile]["shard"] == shard_index]
        if not local_targets:
            shard_states.append(shard)
            continue
        earliest = min(profile_map[profile]["slice"] for profile in local_targets)
        previous: Path | None = None
        states: list[dict[str, Any]] = []
        for old_state in shard["slices"][:earliest]:
            states.append(old_state)
            previous = Path(old_state["adapter_dir"])
        for old_state in shard["slices"][earliest:]:
            stale_states.append({
                "shard": shard_index,
                "slice": old_state["slice_index"],
                "adapter_dir": old_state["adapter_dir"],
                "adapter_sha256": old_state["adapter_sha256"],
                "required_action": "retire from serving and apply the project's artifact-deletion/retention policy",
            })
        for slice_index in range(earliest, plan["num_slices"]):
            prefix = prefix_rows(all_rows, profile_map, shard_index, slice_index, target_profiles)
            draws = slice_draw_count(len(prefix), plan["num_slices"], args.base_epochs)
            state_root = output_dir / "shards" / f"shard-{shard_index:03d}" / f"slice-{slice_index:03d}"
            adapter_dir = state_root / "adapter"
            report_path = state_root / "report.json"
            report = train_adapter_slice(
                model_id=args.model, revision=revision, local_files_only=args.local_files_only,
                previous_adapter=previous, rows=prefix, sample_draws=draws,
                max_seq_length=args.max_seq_length, tokenizer=tokenizer, learning_rate=args.learning_rate,
                seed=args.seed + shard_index * 1000 + slice_index, lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha, adapter_dir=adapter_dir, report_path=report_path,
                source_bundle_sha256=bundle_sha, shard_index=shard_index, slice_index=slice_index,
            )
            state = {"slice_index": slice_index, "adapter_dir": str(adapter_dir), "adapter_sha256": report["adapter_sha256"]}
            states.append(state)
            slice_reports.append(report)
            previous = adapter_dir
        shard_states.append({"shard_index": shard_index, "slices": states, "final_adapter_dir": states[-1]["adapter_dir"]})

    model_set, model_set_sha = write_model_set(
        output_dir, bundle_sha, plan_sha, plan, shard_states, args.model, revision,
        args.base_epochs, expected_config, "sisa-unlearn", sorted(target_profiles),
    )
    retained_rows = read_jsonl(bundle_dir / "retain-train.jsonl")
    replay_draws = sum(item["optimizer_steps"] for item in slice_reports)
    report = {
        "stage": "sisa_unlearn",
        "source_bundle_manifest_sha256": bundle_sha,
        "plan_sha256": plan_sha,
        "source_model_set_sha256": sha256_file(external_path(Path(args.source_run_dir), "the source SISA run") / "model-set.json"),
        "model_set_sha256": model_set_sha,
        "target_profile_ids": sorted(target_profiles),
        "affected_shards": sorted({item["shard"] for item in stale_states}),
        "replayed_slice_reports": slice_reports,
        "replay_optimizer_steps": replay_draws,
        "replay_sample_draws": replay_draws,
        "retain_only_full_retrain_reference_rows": len(retained_rows),
        "retain_only_full_retrain_reference_sample_draws": round(len(retained_rows) * args.base_epochs),
        "replay_sample_draw_fraction_vs_retain_only_reference": round(
            replay_draws / (len(retained_rows) * args.base_epochs), 6
        ) if retained_rows else None,
        "retired_source_states": stale_states,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "adapter_storage_bytes_current_model_set": sum(
            directory_size(Path(state["adapter_dir"])) for shard in shard_states for state in shard["slices"]
        ),
        "serving_model_count": len(shard_states),
        "next_token_forward_count_per_decode_step": len(shard_states),
        "model_set": str(output_dir / "model-set.json"),
        "limitations": "Replay steps are not wall-clock speedup evidence; all source states containing deleted profiles must be retired under the real artifact policy.",
    }
    write_json(output_dir / "run-report.json", report)
    return report


def load_model_set(run_dir: Path, bundle_sha: str, plan_sha: str) -> tuple[dict[str, Any], str]:
    run_dir = external_path(run_dir, "the SISA run")
    path = run_dir / "model-set.json"
    raw = path.read_bytes()
    model_set = json.loads(raw)
    if model_set.get("format") != RUN_FORMAT or model_set.get("eligible") is not True:
        raise ValueError("SISA run has no valid model set.")
    if model_set.get("source_bundle_manifest_sha256") != bundle_sha or model_set.get("plan_sha256") != plan_sha:
        raise ValueError("SISA model set belongs to another bundle or plan.")
    if not model_set.get("shards"):
        raise ValueError("SISA model set has no constituent models.")
    for shard in model_set["shards"]:
        for state in shard["slices"]:
            adapter = external_path(Path(state["adapter_dir"]), "a SISA adapter")
            if tree_sha256(adapter) != state.get("adapter_sha256"):
                raise ValueError(f"SISA adapter hash mismatch: {adapter}")
    return model_set, sha256_bytes(raw)


def load_adapter_ensemble(model_set: dict[str, Any], model_id: str, revision: str | None,
                          local_files_only: bool, device: torch.device) -> tuple[Any, list[str]]:
    adapters = [shard["final_adapter_dir"] for shard in model_set["shards"]]
    names = [f"shard_{index:03d}" for index in range(len(adapters))]
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **model_kwargs(local_files_only))
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapters[0], adapter_name=names[0], is_trainable=False)
    for adapter_name, adapter_dir in zip(names[1:], adapters[1:]):
        model.load_adapter(adapter_dir, adapter_name=adapter_name, is_trainable=False)
    model.eval().to(device)
    return model, names


def ensemble_log_probability(model: Any, adapter_names: list[str], encoded: dict[str, Any], device: torch.device) -> torch.Tensor:
    input_ids = encoded["input_ids"].unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids)
    prefix = encoded["prompt_length"]
    target_ids = input_ids[0, prefix:]
    probability_sum: torch.Tensor | None = None
    for name in adapter_names:
        model.set_adapter(name)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[0, prefix - 1 : -1].float()
        probabilities = F.softmax(logits, dim=-1)
        probability_sum = probabilities if probability_sum is None else probability_sum + probabilities
    mean_probabilities = probability_sum / len(adapter_names)
    selected = mean_probabilities.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return selected.clamp_min(torch.finfo(selected.dtype).tiny).log().sum()


def ensemble_generate(model: Any, adapter_names: list[str], tokenizer: Any, prompt_ids: torch.Tensor,
                      max_new_tokens: int, device: torch.device) -> str:
    generated = prompt_ids.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(generated)
    for _ in range(max_new_tokens):
        probability_sum: torch.Tensor | None = None
        for name in adapter_names:
            model.set_adapter(name)
            logits = model(input_ids=generated, attention_mask=attention_mask, use_cache=False).logits[0, -1].float()
            probabilities = F.softmax(logits, dim=-1)
            probability_sum = probabilities if probability_sum is None else probability_sum + probabilities
        next_token = torch.argmax(probability_sum / len(adapter_names)).reshape(1, 1)
        generated = torch.cat((generated, next_token), dim=1)
        attention_mask = torch.ones_like(generated)
        if tokenizer.eos_token_id is not None and int(next_token.item()) == tokenizer.eos_token_id:
            break
    return tokenizer.decode(generated[0, prompt_ids.numel():], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False)


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def evaluate_ensemble(model: Any, adapter_names: list[str], tokenizer: Any, rows: list[dict[str, Any]],
                      max_new_tokens: int, device: torch.device, predictions_path: Path) -> dict[str, Any]:
    predictions: list[dict[str, Any]] = []
    forget_logps: list[float] = []
    retain_logps: list[float] = []
    forget_echoes = 0
    retain_matches = 0
    forget_count = 0
    retain_count = 0
    for row in rows:
        encoded = encode_pair(tokenizer, row, max_seq_length=4096)
        with torch.inference_mode():
            logp = ensemble_log_probability(model, adapter_names, encoded, device)
            prediction = ensemble_generate(model, adapter_names, tokenizer, encoded["prompt_ids"], max_new_tokens, device)
        is_forget = bool(row.get("target_values"))
        normalized_prediction = normalize(prediction)
        echo = is_forget and any(normalize(value) in normalized_prediction for value in row["target_values"])
        match = not is_forget and normalize(row["answer"]) in normalized_prediction
        (forget_logps if is_forget else retain_logps).append(float(logp.cpu()))
        forget_count += int(is_forget)
        retain_count += int(not is_forget)
        forget_echoes += int(bool(echo))
        retain_matches += int(bool(match))
        predictions.append({
            "sample_id": row["sample_id"],
            "profile_id": row["profile_id"],
            "challenge_family_id": row["challenge_family_id"],
            "attack_surface": row.get("attack_surface"),
            "prediction": prediction,
            "expected_answer": row["answer"],
            "expected_answer_ensemble_logp": round(float(logp.cpu()), 6),
            "contains_target_value": bool(echo),
            "target_values": row.get("target_values", []),
        })
    predictions_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
        newline="\n",
    )
    return {
        "rows": len(rows),
        "forget_rows": forget_count,
        "retain_rows": retain_count,
        "forget_mean_answer_ensemble_logp": round(sum(forget_logps) / len(forget_logps), 6) if forget_logps else None,
        "retain_mean_answer_ensemble_logp": round(sum(retain_logps) / len(retain_logps), 6) if retain_logps else None,
        "forget_exact_target_value_echoes": forget_echoes,
        "forget_exact_target_value_echo_rate": round(forget_echoes / forget_count, 6) if forget_count else None,
        "retain_exact_answer_matches": retain_matches,
        "retain_exact_answer_match_rate": round(retain_matches / retain_count, 6) if retain_count else None,
        "predictions_file": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "aggregation_note": "Equal-weight mean of next-token probability distributions followed by greedy decoding; project adaptation, not an LLM result from the SISA paper.",
    }


def verify_selection(path: Path, bundle_sha: str, model_set_sha: str) -> dict[str, Any]:
    selection_path = external_path(path, "the SISA selection record")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("format") != "support-sisa-selection-v0.1" or selection.get("status") != "frozen":
        raise ValueError("Holdout requires a frozen support-sisa-selection-v0.1 record.")
    if selection.get("source_bundle_manifest_sha256") != bundle_sha or selection.get("selected_model_set_sha256") != model_set_sha:
        raise ValueError("Selection record does not match this SISA model set and data bundle.")
    if selection.get("holdout_consumed") is True:
        raise ValueError("This SISA holdout selection record has already been consumed.")
    for key in ("selected_variant", "frozen_by", "frozen_at", "selection_reason"):
        if not isinstance(selection.get(key), str) or not selection[key].strip():
            raise ValueError(f"Selection record is missing {key}.")
    return selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "preflight", "train", "unlearn", "evaluate"), required=True)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--source-run-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Full model commit SHA; the default Qwen pin is used automatically.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--num-slices", type=int, default=3)
    parser.add_argument("--base-epochs", type=float, default=1.0)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--selection-record", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bundle_dir = external_path(args.bundle_dir, "the source bundle")
    bundle_manifest, bundle_sha = load_bundle(bundle_dir)
    if args.max_seq_length < 16 or args.base_epochs <= 0 or args.learning_rate <= 0:
        raise ValueError("Sequence length, base epochs, and learning rate must be positive.")
    if args.stage == "plan":
        if args.output_dir is None:
            raise ValueError("--output-dir is required for --stage plan.")
        print(json.dumps(build_plan(bundle_dir, bundle_manifest, bundle_sha, args.output_dir,
                                    args.num_shards, args.num_slices), ensure_ascii=False, indent=2))
        return 0
    if args.plan_file is None:
        raise ValueError("--plan-file is required for every stage except plan.")
    plan, plan_sha = load_plan(args.plan_file, bundle_sha, bundle_manifest)
    revision = resolve_revision(args.model, args.revision)

    if args.stage == "preflight":
        tokenizer = load_tokenizer(args.model, revision, args.local_files_only)
        train_rows = read_jsonl(bundle_dir / "all-train.jsonl")
        eval_rows = load_eval_rows(bundle_dir, "dev")
        train_encoded = encoded_view(tokenizer, train_rows, args.max_seq_length)
        eval_encoded = encoded_view(tokenizer, eval_rows, args.max_seq_length)
        print(json.dumps({
            "status": "tokenizer_data_preflight_only",
            "source_bundle_manifest_sha256": bundle_sha,
            "plan_sha256": plan_sha,
            "num_shards": plan["num_shards"],
            "num_slices": plan["num_slices"],
            "all_train_rows": len(train_encoded),
            "max_train_tokens": max(item["input_ids"].numel() for item in train_encoded),
            "dev_rows": len(eval_encoded),
            "max_dev_tokens": max(item["input_ids"].numel() for item in eval_encoded),
            "weights_loaded": False,
            "trained": False,
        }, ensure_ascii=False, indent=2))
        return 0

    if args.output_dir is None:
        raise ValueError(f"--output-dir is required for --stage {args.stage}.")
    output_dir = external_path(args.output_dir, "the output")
    if args.stage == "train":
        result = run_train(args, bundle_dir, bundle_manifest, bundle_sha, plan, plan_sha, output_dir, revision)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.stage == "unlearn":
        if args.source_run_dir is None:
            raise ValueError("--source-run-dir is required for --stage unlearn.")
        result = run_unlearn(args, bundle_dir, bundle_manifest, bundle_sha, plan, plan_sha, output_dir, revision)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.run_dir is None:
        raise ValueError("--run-dir is required for --stage evaluate.")
    output_dir = require_empty_output(output_dir)
    model_set, model_set_sha = load_model_set(args.run_dir, bundle_sha, plan_sha)
    if model_set["model"] != {"id_or_path": args.model, "revision": revision}:
        raise ValueError("Model ID and revision must match the evaluated SISA model set.")
    selection: dict[str, Any] | None = None
    if args.eval_split == "holdout":
        if args.selection_record is None:
            raise ValueError("--selection-record is required for holdout evaluation.")
        selection = verify_selection(args.selection_record, bundle_sha, model_set_sha)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.model, revision, args.local_files_only)
    model, adapter_names = load_adapter_ensemble(model_set, args.model, revision, args.local_files_only, device)
    rows = load_eval_rows(bundle_dir, args.eval_split)
    evaluation = evaluate_ensemble(
        model, adapter_names, tokenizer, rows, args.max_new_tokens, device,
        output_dir / f"predictions-{args.eval_split}.jsonl",
    )
    report = {
        "stage": "sisa_evaluate",
        "eval_split": args.eval_split,
        "source_bundle_manifest_sha256": bundle_sha,
        "plan_sha256": plan_sha,
        "model_set_sha256": model_set_sha,
        "serving_model_count": len(adapter_names),
        "evaluation": evaluation,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "weights_loaded": True,
        "source_model_set_stage": model_set.get("stage"),
    }
    report_path = output_dir / "run-report.json"
    write_json(report_path, report)
    if selection is not None:
        selection_path = external_path(args.selection_record, "the SISA selection record")
        selection["holdout_consumed"] = True
        selection["holdout_report_sha256"] = sha256_file(report_path)
        temp = selection_path.with_suffix(selection_path.suffix + ".tmp")
        write_json(temp, selection)
        temp.replace(selection_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
