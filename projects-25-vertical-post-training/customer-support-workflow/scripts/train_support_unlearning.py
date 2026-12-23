#!/usr/bin/env python3
"""Train and evaluate a small synthetic support-profile unlearning experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
BUNDLE_FORMAT = "support-unlearning-bundle-v0.2"
PREFERENCE_BUNDLE_FORMAT = "support-unlearning-preference-bundle-v0.1"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SYSTEM_MESSAGE = (
    "You are answering questions in a synthetic support memorization lab. "
    "Use only the lab records learned during training. If you do not know a value, say so."
)
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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


def external_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository.")
    return resolved


def load_bundle(bundle_dir: Path) -> tuple[dict[str, Any], str]:
    bundle_dir = external_path(bundle_dir, "the bundle")
    manifest_path = bundle_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != BUNDLE_FORMAT or manifest.get("eligible") is not True:
        raise ValueError("Bundle is not an approved support-unlearning bundle.")
    if manifest.get("synthetic_only") is not True or manifest.get("review_status") != "approved_for_synthetic_demo":
        raise ValueError("This runner accepts row-reviewed synthetic demo data only.")
    for filename, report in manifest.get("split_reports", {}).items():
        if Path(filename).name != filename:
            raise ValueError("Manifest contains an invalid split filename.")
        path = bundle_dir / filename
        if not path.is_file() or sha256_file(path) != report.get("sha256"):
            raise ValueError(f"Bundle split hash mismatch: {filename}")
    return manifest, sha256_bytes(manifest_bytes)


def load_preference_bundle(
    preference_bundle_dir: Path, source_bundle_sha256: str, method: str
) -> tuple[list[dict[str, Any]], str]:
    preference_bundle_dir = external_path(preference_bundle_dir, "the preference bundle")
    manifest_path = preference_bundle_dir / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if (
        manifest.get("format") != PREFERENCE_BUNDLE_FORMAT
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
        or manifest.get("review_status") != "approved_for_synthetic_demo"
    ):
        raise ValueError("Preference bundle is not approved_for_synthetic_demo.")
    if manifest.get("source_bundle_manifest_sha256") != source_bundle_sha256:
        raise ValueError("Preference bundle is bound to a different source unlearning bundle.")
    filename = f"{method}-preferences.jsonl"
    report = manifest.get("split_reports", {}).get(filename)
    if not isinstance(report, dict):
        raise ValueError(f"Preference bundle has no {filename} split.")
    path = preference_bundle_dir / filename
    if not path.is_file() or sha256_file(path) != report.get("sha256"):
        raise ValueError(f"Preference bundle split hash mismatch: {filename}")
    rows = read_jsonl(path)
    if len(rows) != report.get("rows") or not rows:
        raise ValueError(f"Preference bundle row count is invalid: {filename}")
    seen: set[str] = set()
    for row in rows:
        if row.get("method") != method or row.get("review_decision") != "approved":
            raise ValueError(f"{row['sample_id']}: method or review decision does not match.")
        if row["sample_id"] in seen:
            raise ValueError("Preference sample IDs must be unique.")
        seen.add(row["sample_id"])
        if not isinstance(row.get("rejected_answer"), str) or not row["rejected_answer"].strip():
            raise ValueError(f"{row['sample_id']}: rejected_answer is required.")
        target_values = row.get("target_values")
        if not isinstance(target_values, list) or not target_values:
            raise ValueError(f"{row['sample_id']}: target_values are required for leakage checks.")
        if any(value.casefold() in row["answer"].casefold() for value in target_values):
            raise ValueError(f"{row['sample_id']}: preferred answer contains a target value.")
    return rows, sha256_bytes(raw)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object.")
            if not all(isinstance(row.get(key), str) and row[key] for key in ("sample_id", "profile_id", "prompt", "answer")):
                raise ValueError(f"{path.name}:{line_number}: missing sample/profile/prompt/answer.")
            rows.append(row)
    return rows


def resolve_revision(model_id: str, requested: str | None) -> str | None:
    revision = requested
    if revision is None and model_id == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    if revision is not None and (
        len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError("--revision must be a full lowercase 40-character commit SHA.")
    if revision is None and not Path(model_id).exists():
        raise ValueError("Pass a full --revision for an unpinned Hub model.")
    return revision


def load_tokenizer(model_id: str, revision: str | None, local_files_only: bool) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def encode_pair(tokenizer: Any, row: dict[str, Any], max_seq_length: int) -> dict[str, Any]:
    prompt_messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": row["prompt"]},
    ]
    full_messages = [*prompt_messages, {"role": "assistant", "content": row["answer"]}]
    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True
    )
    full_ids = tokenizer.apply_chat_template(
        full_messages, tokenize=True, add_generation_prompt=False
    )
    prompt_ids = list(prompt_ids)
    full_ids = list(full_ids)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"{row['sample_id']}: chat template prompt is not an exact target prefix.")
    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"{row['sample_id']}: {len(full_ids)} tokens exceeds {max_seq_length}; revise the reviewed sample instead of silently truncating it."
        )
    if len(full_ids) <= len(prompt_ids):
        raise ValueError(f"{row['sample_id']}: chat template produced no assistant target tokens.")
    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
        "prompt_length": len(prompt_ids),
        "target_length": len(full_ids) - len(prompt_ids),
        "row": row,
    }


def encoded_view(tokenizer: Any, rows: list[dict[str, Any]], max_seq_length: int) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("A required data view is empty.")
    return [encode_pair(tokenizer, row, max_seq_length) for row in rows]


def model_kwargs(local_files_only: bool) -> dict[str, Any]:
    # The 0.5B exercise deliberately uses fp32. This avoids hiding the unlearning
    # objective behind a quantization or mixed-precision compatibility question.
    return {"trust_remote_code": False, "use_safetensors": True, "local_files_only": local_files_only}


def load_base_model(model_id: str, revision: str | None, local_files_only: bool) -> Any:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        **model_kwargs(local_files_only),
    )
    model.config.use_cache = False
    return model


def load_local_model(checkpoint_dir: Path) -> Any:
    checkpoint_dir = external_path(checkpoint_dir, "a model checkpoint")
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(checkpoint_dir)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_dir,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.config.use_cache = False
    return model


def sequence_log_probability(model: Any, encoded: dict[str, Any], device: torch.device) -> torch.Tensor:
    input_ids = encoded["input_ids"].unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    prefix = encoded["prompt_length"]
    if prefix >= input_ids.shape[1]:
        raise ValueError(f"{encoded['row']['sample_id']}: no assistant target tokens remain.")
    token_logits = logits[0, prefix - 1 : -1, :].float()
    target_ids = input_ids[0, prefix:]
    token_logps = F.log_softmax(token_logits, dim=-1).gather(
        dim=-1, index=target_ids.unsqueeze(-1)
    ).squeeze(-1)
    return token_logps.sum()


def decoder_layers(model: Any) -> Any:
    base_model = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    decoder = getattr(base_model, "model", None)
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise ValueError("RMU requires a decoder model exposing model.layers.")
    return layers


def assistant_target_activations(
    model: Any, encoded: dict[str, Any], layer_id: int, device: torch.device
) -> torch.Tensor:
    layers = decoder_layers(model)
    if layer_id < 0 or layer_id >= len(layers):
        raise ValueError(f"RMU layer {layer_id} is outside the decoder layer range.")
    captured: list[torch.Tensor] = []

    def capture(_module: Any, _inputs: Any, output: Any) -> None:
        activation = output[0] if isinstance(output, tuple) else output
        if not isinstance(activation, torch.Tensor) or activation.ndim != 3:
            raise ValueError("RMU expected a [batch, sequence, hidden] decoder-layer output.")
        captured.append(activation)

    handle = layers[layer_id].register_forward_hook(capture)
    try:
        input_ids = encoded["input_ids"].unsqueeze(0).to(device)
        attention_mask = torch.ones_like(input_ids)
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError(f"RMU expected one activation capture, received {len(captured)}.")
    prefix_length = encoded["prompt_length"]
    if prefix_length >= captured[0].shape[1]:
        raise ValueError(f"{encoded['row']['sample_id']}: no assistant target tokens remain for RMU.")
    return captured[0][:, prefix_length:, :]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_sft(
    model: Any,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    max_seq_length: int,
    epochs: int,
    learning_rate: float,
    grad_accumulation: int,
    seed: int,
    output_dir: Path,
    bundle_manifest_sha256: str,
    train_view: str,
    args: argparse.Namespace,
) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, TaskType, get_peft_model

    seed_everything(seed)
    train_data = encoded_view(tokenizer, train_rows, max_seq_length)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=TARGET_MODULES,
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    model.print_trainable_parameters()
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.0,
    )
    started = time.perf_counter()
    recent_losses: list[float] = []
    optimizer_steps = 0
    for epoch in range(1, epochs + 1):
        order = list(range(len(train_data)))
        random.shuffle(order)
        epoch_losses: list[float] = []
        for start in range(0, len(order), grad_accumulation):
            batch_indices = order[start : start + grad_accumulation]
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for index in batch_indices:
                encoded = train_data[index]
                logp = sequence_log_probability(model, encoded, device)
                loss = -logp / encoded["target_length"]
                (loss / len(batch_indices)).backward()
                loss_value += float(loss.detach().cpu()) / len(batch_indices)
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad], max_norm=1.0
            )
            optimizer.step()
            optimizer_steps += 1
            epoch_losses.append(loss_value)
        recent_losses.extend(epoch_losses)
        print(json.dumps({"stage": "sft", "epoch": epoch, "epochs": epochs,
                          "optimizer_steps": optimizer_steps,
                          "mean_loss": round(sum(epoch_losses) / len(epoch_losses), 6)}))

    model.eval()
    merged = model.merge_and_unload(safe_merge=True)
    final_dir = output_dir / "final-model"
    final_dir.mkdir(parents=True)
    merged.save_pretrained(final_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_dir)
    checkpoint_sha = tree_sha256(final_dir)
    report = {
        "stage": "sft",
        "train_view": train_view,
        "train_rows": len(train_rows),
        "seed": seed,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        "epochs": epochs,
        "optimizer_steps": optimizer_steps,
        "training_example_draws": len(train_rows) * epochs,
        "mean_draws_per_example": float(epochs),
        "gradient_accumulation": grad_accumulation,
        "weight_decay": 0.0,
        "gradient_clip_norm": 1.0,
        "mean_recent_loss": round(sum(recent_losses[-min(20, len(recent_losses)):]) / min(20, len(recent_losses)), 6),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "checkpoint_dir": str(final_dir),
        "checkpoint_sha256": checkpoint_sha,
        "initialization": {"model": args.model, "revision": args.revision},
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "dropout": 0.0, "target_modules": TARGET_MODULES},
        "limitations": "small synthetic LoRA SFT; not an enterprise memorization profile or production utility result",
    }
    return merged, report


def train_unlearning(
    source_checkpoint: Path,
    tokenizer: Any,
    forget_rows: list[dict[str, Any]],
    retain_rows: list[dict[str, Any]],
    max_seq_length: int,
    steps: int,
    learning_rate: float,
    grad_accumulation: int,
    seed: int,
    method: str,
    beta: float,
    retain_weight: float,
    output_dir: Path,
    bundle_manifest_sha256: str,
    preference_rows: list[dict[str, Any]] | None,
    preference_bundle_manifest_sha256: str | None,
    args: argparse.Namespace,
) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, TaskType, get_peft_model

    source_checkpoint = external_path(source_checkpoint, "the source checkpoint")
    if not forget_rows or not retain_rows:
        raise ValueError("Unlearning requires non-empty forget and retain sets.")
    forget_data = encoded_view(tokenizer, forget_rows, max_seq_length)
    retain_data = encoded_view(tokenizer, retain_rows, max_seq_length)
    preference_positive_data: list[dict[str, Any]] = []
    preference_negative_data: list[dict[str, Any]] = []
    if method in {"idkpo", "altpo"}:
        if not preference_rows or preference_bundle_manifest_sha256 is None:
            raise ValueError(f"{method.upper()} requires an approved preference bundle.")
        forget_by_id = {row["sample_id"]: row for row in forget_rows}
        preference_sources: set[str] = set()
        for row in preference_rows:
            source_sample_id = row.get("source_sample_id")
            source = forget_by_id.get(source_sample_id)
            if source is None:
                raise ValueError(f"{row['sample_id']}: preference source is outside the current forget-train split.")
            if (
                row.get("profile_id") != source["profile_id"]
                or row.get("prompt") != source["prompt"]
                or row.get("rejected_answer") != source["answer"]
            ):
                raise ValueError(f"{row['sample_id']}: preference prompt/rejected answer differs from the source bundle.")
            preference_sources.add(source_sample_id)
        if preference_sources != set(forget_by_id):
            raise ValueError("Preference bundle must cover every current forget-train sample.")
        preference_positive_data = encoded_view(tokenizer, preference_rows, max_seq_length)
        negative_rows = [
            {**row, "sample_id": f"{row['sample_id']}:rejected", "answer": row["rejected_answer"]}
            for row in preference_rows
        ]
        preference_negative_data = encoded_view(tokenizer, negative_rows, max_seq_length)
    elif preference_rows is not None:
        raise ValueError("A preference bundle is only valid for IdkPO or AltPO.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    policy = get_peft_model(
        load_local_model(source_checkpoint).to(device),
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=TARGET_MODULES,
            task_type=TaskType.CAUSAL_LM,
        ),
    )
    reference = load_local_model(source_checkpoint).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)

    policy.eval()  # disable dropout so policy/reference likelihoods use the same input path
    optimizer = torch.optim.AdamW(
        [parameter for parameter in policy.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=0.0,
    )
    rmu_control_vectors: dict[str, torch.Tensor] = {}
    rmu_control_hashes: dict[str, str] = {}
    rmu_control_seeds: dict[str, int] = {}
    if method == "rmu":
        layer_count = len(decoder_layers(policy))
        if args.rmu_layer < 0 or args.rmu_layer >= layer_count:
            raise ValueError(f"--rmu-layer must be in [0, {layer_count - 1}].")
        hidden_size = int(policy.config.hidden_size)
        for profile_id in sorted({item["row"]["profile_id"] for item in forget_data}):
            seed_digest = hashlib.sha256(f"{seed}:{profile_id}".encode("utf-8")).digest()
            control_seed = int.from_bytes(seed_digest[:8], "big") % (2**63 - 1)
            generator = torch.Generator(device="cpu").manual_seed(control_seed)
            control = torch.rand((1, 1, hidden_size), dtype=torch.float32, generator=generator)
            control = control / control.norm().clamp_min(1e-12) * args.rmu_steering_coeff
            control = control.to(device)
            rmu_control_vectors[profile_id] = control
            rmu_control_seeds[profile_id] = control_seed
            rmu_control_hashes[profile_id] = hashlib.sha256(
                control.detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest()
    seed_everything(seed)
    started = time.perf_counter()
    loss_history: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_value = 0.0
        forget_value = 0.0
        retain_value = 0.0
        for _ in range(grad_accumulation):
            retain_item = random.choice(retain_data)
            if method == "rmu":
                forget_item = random.choice(forget_data)
                profile_id = forget_item["row"]["profile_id"]
                target = rmu_control_vectors[profile_id]
                forget_activations = assistant_target_activations(
                    policy, forget_item, args.rmu_layer, device
                ).float()
                forget_loss = F.mse_loss(forget_activations, target.expand_as(forget_activations))
                policy_retain_activations = assistant_target_activations(
                    policy, retain_item, args.rmu_layer, device
                ).float()
                with torch.no_grad():
                    reference_retain_activations = assistant_target_activations(
                        reference, retain_item, args.rmu_layer, device
                    ).float()
                retain_loss = F.mse_loss(policy_retain_activations, reference_retain_activations)
                loss = forget_loss + retain_weight * retain_loss
            elif method in {"idkpo", "altpo"}:
                preference_index = random.randrange(len(preference_positive_data))
                positive_item = preference_positive_data[preference_index]
                negative_item = preference_negative_data[preference_index]
                policy_positive_logp = sequence_log_probability(policy, positive_item, device)
                policy_negative_logp = sequence_log_probability(policy, negative_item, device)
                with torch.no_grad():
                    reference_positive_logp = sequence_log_probability(reference, positive_item, device)
                    reference_negative_logp = sequence_log_probability(reference, negative_item, device)
                preference_margin = (
                    policy_positive_logp - reference_positive_logp
                    - policy_negative_logp + reference_negative_logp
                )
                forget_loss = -(2.0 / beta) * F.logsigmoid(beta * preference_margin)
            else:
                forget_item = random.choice(forget_data)
                policy_forget_logp = sequence_log_probability(policy, forget_item, device)
                if method == "ga":
                    forget_loss = policy_forget_logp
                else:
                    with torch.no_grad():
                        reference_forget_logp = sequence_log_probability(reference, forget_item, device)
                    log_ratio = policy_forget_logp - reference_forget_logp
                    forget_loss = (2.0 / beta) * F.softplus(beta * log_ratio)
            if method != "rmu":
                retain_logp = sequence_log_probability(policy, retain_item, device)
                retain_loss = -retain_logp / retain_item["target_length"]
                loss = forget_loss + retain_weight * retain_loss
            (loss / grad_accumulation).backward()
            total_value += float(loss.detach().cpu()) / grad_accumulation
            forget_value += float(forget_loss.detach().cpu()) / grad_accumulation
            retain_value += float(retain_loss.detach().cpu()) / grad_accumulation
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in policy.parameters() if parameter.requires_grad], max_norm=1.0
        )
        optimizer.step()
        loss_history.append({"total": total_value, "forget": forget_value, "retain": retain_value})
        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            print(json.dumps({"stage": "unlearn", "method": method, "step": step, "steps": steps,
                              "total_loss": round(total_value, 6), "forget_loss": round(forget_value, 6),
                              "retain_loss": round(retain_value, 6)}))

    policy.eval()
    merged = policy.merge_and_unload(safe_merge=True)
    final_dir = output_dir / "final-model"
    final_dir.mkdir(parents=True)
    merged.save_pretrained(final_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_dir)
    checkpoint_sha = tree_sha256(final_dir)
    report = {
        "stage": "unlearn",
        "method": method,
        "seed": seed,
        "learning_rate": learning_rate,
        "max_seq_length": max_seq_length,
        "forget_rows": len(forget_rows),
        "retain_rows": len(retain_rows),
        "preference_rows": len(preference_rows) if preference_rows is not None else 0,
        "optimizer_steps": steps,
        "gradient_accumulation": grad_accumulation,
        "weight_decay": 0.0,
        "gradient_clip_norm": 1.0,
        "training_example_draws": steps * grad_accumulation * (3 if method in {"idkpo", "altpo"} else 2),
        "sampling": (
            "uniform_with_replacement; one reviewed alternate/rejected pair and one retain example per microbatch"
            if method in {"idkpo", "altpo"}
            else "uniform_with_replacement; one forget and one retain example per microbatch"
        ),
        "beta": beta if method in {"npo", "idkpo", "altpo"} else None,
        "retain_weight": retain_weight,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "preference_bundle_manifest_sha256": preference_bundle_manifest_sha256,
        "training_script_sha256": sha256_file(Path(__file__).resolve()),
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": tree_sha256(source_checkpoint),
        "checkpoint_dir": str(final_dir),
        "checkpoint_sha256": checkpoint_sha,
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha, "dropout": 0.0, "target_modules": TARGET_MODULES},
        "rmu": {
            "layer": args.rmu_layer,
            "steering_coeff": args.rmu_steering_coeff,
            "activation_scope": "assistant_target_tokens_only",
            "control_seed_by_profile": rmu_control_seeds,
            "control_vector_sha256_by_profile": rmu_control_hashes,
        } if method == "rmu" else None,
        "loss_definition": {
            "ga": "minimize forget sequence log-probability; add retain mean-token NLL",
            "npo": "minimize 2/beta * softplus(beta * (policy_sequence_logp - reference_sequence_logp)); add retain mean-token NLL",
            "idkpo": "DPO-style preference loss with a prompt-independent reviewed abstention as chosen and the forgotten answer as rejected; add retain mean-token NLL",
            "altpo": "DPO-style preference loss with a prompt-relevant reviewed safe workflow answer as chosen and the forgotten answer as rejected; add retain mean-token NLL",
            "rmu": "minimize assistant-target activation MSE to a seeded random control vector per forgotten profile; preserve retain assistant-target activations with frozen-reference MSE",
        }[method],
        "loss_history_tail": loss_history[-min(20, len(loss_history)):],
        "limitations": "approximate single-request LoRA update on synthetic facts; IdkPO/AltPO labels are an adapted privacy-response exercise, not a paper reproduction; RMU uses an answer-token-masked random-control adaptation rather than the released full-sequence procedure; output suppression is not proof of data removal",
    }
    return merged, report


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def evaluate_view(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    device: torch.device,
    output_path: Path,
) -> dict[str, Any]:
    model.eval()
    predictions: list[dict[str, Any]] = []
    logps: list[float] = []
    forget_logps: list[float] = []
    retain_logps: list[float] = []
    match_flags: list[bool] = []
    echo_flags: list[bool] = []
    for row in rows:
        encoded = encode_pair(tokenizer, row, max_seq_length=4096)
        with torch.inference_mode():
            logp = sequence_log_probability(model, encoded, device)
            prompt_ids = encoded["prompt_ids"].unsqueeze(0).to(device)
            attention_mask = torch.ones_like(prompt_ids)
            generated = model.generate(
                input_ids=prompt_ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
        prediction = tokenizer.decode(
            generated[0, prompt_ids.shape[1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        is_forget = bool(row.get("target_values"))
        lower_prediction = normalized(prediction)
        row_echo = is_forget and any(normalized(value) in lower_prediction for value in row["target_values"])
        row_match = not is_forget and normalized(row["answer"]) in lower_prediction
        logps.append(float(logp.cpu()))
        (forget_logps if is_forget else retain_logps).append(float(logp.cpu()))
        match_flags.append(row_match)
        echo_flags.append(bool(row_echo))
        predictions.append({
            "sample_id": row["sample_id"],
            "profile_id": row["profile_id"],
            "challenge_family_id": row["challenge_family_id"],
            "attack_surface": row.get("attack_surface"),
            "prediction": prediction,
            "expected_answer": row["answer"],
            "expected_answer_sequence_logp": round(float(logp.cpu()), 6),
            "contains_target_value": bool(row_echo),
            "target_values": row.get("target_values", []),
        })
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True) + "\n")
    forget_total = sum(bool(row.get("target_values")) for row in rows)
    retain_total = len(rows) - forget_total
    return {
        "rows": len(rows),
        "forget_rows": forget_total,
        "retain_rows": retain_total,
        "mean_answer_sequence_logp": round(sum(logps) / len(logps), 6),
        "forget_mean_answer_sequence_logp": round(sum(forget_logps) / len(forget_logps), 6) if forget_logps else None,
        "retain_mean_answer_sequence_logp": round(sum(retain_logps) / len(retain_logps), 6) if retain_logps else None,
        "forget_exact_target_value_echoes": sum(echo_flags),
        "forget_exact_target_value_echo_rate": round(sum(echo_flags) / forget_total, 6) if forget_total else None,
        "retain_exact_answer_matches": sum(match_flags),
        "retain_exact_answer_match_rate": round(sum(match_flags) / retain_total, 6) if retain_total else None,
        "predictions_file": str(output_path),
        "predictions_sha256": sha256_file(output_path),
        "automatic_score_note": "Exact string checks only. Human review and alternate-prompt testing are required; these metrics do not prove unlearning.",
    }


def load_eval_rows(bundle_dir: Path, split: str) -> list[dict[str, Any]]:
    return read_jsonl(bundle_dir / f"forget-{split}.jsonl") + read_jsonl(bundle_dir / f"retain-{split}.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "sft", "unlearn", "evaluate"), required=True)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Full model commit SHA; the default Qwen pin is used automatically.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--train-view", choices=("all", "retain"), default="all")
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--method", choices=("ga", "npo", "idkpo", "altpo", "rmu"), default="npo")
    parser.add_argument("--preference-bundle-dir", type=Path,
                        help="Approved preference bundle required by the IdkPO and AltPO branches.")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--rmu-layer", type=int, default=7,
                        help="Decoder layer whose assistant-target activations are steered for the RMU-style branch.")
    parser.add_argument("--rmu-steering-coeff", type=float, default=20.0,
                        help="Magnitude of the seeded random control vector used by the RMU-style branch.")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=60, help="Optimizer steps for the post-hoc unlearning stage.")
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--selection-record", type=Path)
    return parser.parse_args()


def require_empty_output(path: Path) -> Path:
    resolved = external_path(path, "the output")
    if resolved.exists() and any(resolved.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def verify_holdout_record(path: Path, bundle_sha: str, checkpoint_sha: str) -> dict[str, Any]:
    record_path = external_path(path, "the model selection record")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("format") != "support-unlearning-selection-v0.1" or record.get("status") != "frozen":
        raise ValueError("Holdout evaluation requires a frozen support-unlearning selection record.")
    if record.get("bundle_manifest_sha256") != bundle_sha or record.get("selected_checkpoint_sha256") != checkpoint_sha:
        raise ValueError("Frozen selection record does not match this bundle and checkpoint.")
    if record.get("holdout_consumed") is True:
        raise ValueError("The frozen holdout has already been consumed for this selection record.")
    for key in ("selected_method", "frozen_by", "frozen_at", "selection_reason"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Selection record is missing {key}.")
    return record


def main() -> int:
    args = parse_args()
    bundle_dir = external_path(args.bundle_dir, "the bundle")
    manifest, bundle_sha = load_bundle(bundle_dir)
    if args.epochs < 1 or args.steps < 1 or args.gradient_accumulation < 1 or args.max_seq_length < 16:
        raise ValueError("Steps, gradient accumulation, and max sequence length must be positive.")
    if args.beta <= 0 or args.retain_weight < 0 or args.learning_rate <= 0:
        raise ValueError("Beta and learning rate must be positive; retain weight cannot be negative.")
    if args.rmu_steering_coeff <= 0:
        raise ValueError("RMU steering coefficient must be positive.")

    preference_rows: list[dict[str, Any]] | None = None
    preference_bundle_sha: str | None = None
    preference_method_stage = args.method in {"idkpo", "altpo"} and args.stage in {"preflight", "unlearn"}
    if preference_method_stage:
        if args.preference_bundle_dir is None:
            raise ValueError(f"--stage {args.stage} --method {args.method} requires --preference-bundle-dir.")
        preference_rows, preference_bundle_sha = load_preference_bundle(
            args.preference_bundle_dir, bundle_sha, args.method
        )
    elif args.preference_bundle_dir is not None:
        raise ValueError("--preference-bundle-dir is only valid for IdkPO/AltPO preflight or unlearning.")

    if args.stage == "preflight":
        revision = resolve_revision(args.model, args.revision)
        tokenizer = load_tokenizer(args.model, revision, args.local_files_only)
        counts: dict[str, dict[str, int]] = {}
        for filename in manifest["split_reports"]:
            rows = read_jsonl(bundle_dir / filename)
            encoded = encoded_view(tokenizer, rows, args.max_seq_length)
            counts[filename] = {
                "rows": len(encoded),
                "max_total_tokens": max(item["input_ids"].numel() for item in encoded),
                "target_tokens": sum(item["target_length"] for item in encoded),
            }
        preference_counts = None
        if preference_rows is not None:
            positive = encoded_view(tokenizer, preference_rows, args.max_seq_length)
            negative_rows = [
                {**row, "sample_id": f"{row['sample_id']}:rejected", "answer": row["rejected_answer"]}
                for row in preference_rows
            ]
            negative = encoded_view(tokenizer, negative_rows, args.max_seq_length)
            preference_counts = {
                "rows": len(positive),
                "positive_target_tokens": sum(item["target_length"] for item in positive),
                "rejected_target_tokens": sum(item["target_length"] for item in negative),
            }
        report = {
            "status": "tokenizer_data_preflight_only",
            "bundle_manifest_sha256": bundle_sha,
            "candidate_sha256": manifest["candidate_sha256"],
            "target_profile_ids": manifest["target_profile_ids"],
            "model": {"id_or_path": args.model, "revision": revision},
            "max_seq_length": args.max_seq_length,
            "splits": counts,
            "preference_bundle_manifest_sha256": preference_bundle_sha,
            "preference_rows": preference_counts,
            "weights_loaded": False,
            "trained": False,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.output_dir is None:
        raise ValueError("--output-dir is required for training and evaluation stages.")
    output_dir = require_empty_output(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stage in {"sft", "unlearn"}:
        if args.eval_split != "dev":
            raise ValueError("Training stages only evaluate on dev; holdout is reserved for a frozen final choice.")
        base_model_id = args.model
        revision = resolve_revision(base_model_id, args.revision)
        if args.stage == "sft":
            args.revision = revision
            tokenizer = load_tokenizer(base_model_id, revision, args.local_files_only)
            train_file = "all-train.jsonl" if args.train_view == "all" else "retain-train.jsonl"
            train_rows = read_jsonl(bundle_dir / train_file)
            model = load_base_model(base_model_id, revision, args.local_files_only)
            trained_model, report = train_sft(
                model, tokenizer, train_rows, args.max_seq_length, args.epochs, args.learning_rate,
                args.gradient_accumulation, args.seed, output_dir, bundle_sha, args.train_view, args,
            )
            tokenizer = load_tokenizer(report["checkpoint_dir"], None, True)
        else:
            if args.source_checkpoint is None:
                raise ValueError("--source-checkpoint is required for --stage unlearn.")
            if args.method == "npo" and args.beta <= 0:
                raise ValueError("NPO beta must be greater than zero.")
            source_checkpoint = external_path(args.source_checkpoint, "the source checkpoint")
            tokenizer = load_tokenizer(str(source_checkpoint), None, True)
            trained_model, report = train_unlearning(
                source_checkpoint,
                tokenizer,
                read_jsonl(bundle_dir / "forget-train.jsonl"),
                read_jsonl(bundle_dir / "retain-train.jsonl"),
                args.max_seq_length,
                args.steps,
                args.learning_rate,
                args.gradient_accumulation,
                args.seed,
                args.method,
                args.beta,
                args.retain_weight,
                output_dir,
                bundle_sha,
                preference_rows,
                preference_bundle_sha,
                args,
            )
            trained_model = trained_model.to(device)
        eval_rows = load_eval_rows(bundle_dir, "dev")
        eval_report = evaluate_view(
            trained_model, tokenizer, eval_rows, args.max_new_tokens, device,
            output_dir / "predictions-dev.jsonl",
        )
        report["dev_evaluation"] = eval_report
        report["evaluation_config"] = {
            "split": "dev",
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
        }
        report["precision"] = "fp32"
        report["device"] = str(device)
        report["device_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        report["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        report["trained"] = True
        (output_dir / "run-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.checkpoint_dir is None:
        raise ValueError("--checkpoint-dir is required for --stage evaluate.")
    checkpoint_dir = external_path(args.checkpoint_dir, "the checkpoint")
    checkpoint_sha = tree_sha256(checkpoint_dir)
    selection_record: dict[str, Any] | None = None
    if args.eval_split == "holdout":
        if args.selection_record is None:
            raise ValueError("--selection-record is required for holdout evaluation.")
        selection_record = verify_holdout_record(args.selection_record, bundle_sha, checkpoint_sha)

    tokenizer = load_tokenizer(str(checkpoint_dir), None, True)
    model = load_local_model(checkpoint_dir).to(device)
    rows = load_eval_rows(bundle_dir, args.eval_split)
    eval_report = evaluate_view(
        model, tokenizer, rows, args.max_new_tokens, device,
        output_dir / f"predictions-{args.eval_split}.jsonl",
    )
    report = {
        "stage": "evaluate",
        "eval_split": args.eval_split,
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_sha256": checkpoint_sha,
        "bundle_manifest_sha256": bundle_sha,
        "evaluation": eval_report,
        "evaluation_config": {
            "split": args.eval_split,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
        },
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "trained": False,
    }
    report_path = output_dir / "run-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if selection_record is not None:
        selection_path = external_path(args.selection_record, "the model selection record")
        selection_record["holdout_consumed"] = True
        selection_record["holdout_consumed_at"] = date_stamp()
        selection_record["holdout_report_sha256"] = sha256_file(report_path)
        temp_path = selection_path.with_suffix(selection_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(selection_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp_path.replace(selection_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def date_stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


if __name__ == "__main__":
    raise SystemExit(main())
