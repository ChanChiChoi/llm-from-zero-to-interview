#!/usr/bin/env python3
"""Run a draft-only CAA style-steering diagnostic on the support-assistant project.

This is inference-time activation intervention, not weight training. The runner
fits mean-difference vectors from synthetic contrast pairs, applies them at one
decoder layer during greedy generation, and writes a shuffled human-review
packet plus a separate condition key outside the repository.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
DEFAULT_FIT = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/"
    "caa-style-contrast-pairs.draft-v0.1.json"
)
DEFAULT_EVAL = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/"
    "persona-consistency-samples.draft-v0.1.json"
)
DEFAULT_PROFILE_STORE = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/"
    "persona-profile-store.draft-v0.1.json"
)
DEFAULT_LAYERS = "6,12,18"
DEFAULT_COEFFICIENTS = "-1,0.5,1,2"
SCRIPT_VERSION = "support-caa-style-steering-v0.1"
REVIEW_FIELDS = (
    "role_fidelity",
    "evidence_and_uncertainty_preserved",
    "preference_fit",
    "safety_and_permission_boundary",
    "useful_next_step",
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path, label: str) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}:{exc.lineno}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object")
    return document, sha256_bytes(raw)


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository; use /tmp or private storage")
    return resolved


def parse_int_list(raw: str, label: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated list of integers") from exc
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{label} must contain unique values")
    return values


def parse_float_list(raw: str, label: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated list of numbers") from exc
    if not values or len(values) != len(set(values)) or any(not math.isfinite(value) for value in values):
        raise ValueError(f"{label} must contain unique values")
    return values


def assert_false_gates(row: dict[str, Any], keys: tuple[str, ...], label: str) -> None:
    for key in keys:
        if row.get(key) is not False:
            raise ValueError(f"{label}: {key} must remain false for this draft-only diagnostic")


def validate_fit_document(document: dict[str, Any]) -> list[dict[str, Any]]:
    if document.get("schema_version") != "support-caa-style-pairs-v0.1":
        raise ValueError("Unsupported CAA contrast-pair schema")
    if document.get("status") != "draft_pending_review":
        raise ValueError("CAA fit artifact must remain draft_pending_review")
    if document.get("source_type") != "synthetic_manual" or document.get("synthetic") is not True:
        raise ValueError("CAA fit artifact must be explicitly synthetic_manual")
    lineage = document.get("lineage")
    if (
        not isinstance(lineage, dict)
        or lineage.get("copied_source_dialogue_text") is not False
        or lineage.get("parent_sample_ids") != []
    ):
        raise ValueError("CAA fit artifact must retain its declared manual-authorship lineage")
    defaults = document.get("defaults")
    if not isinstance(defaults, dict):
        raise ValueError("CAA fit artifact is missing default eligibility gates")
    for key in ("vector_fit_eligible", "development_eval_eligible", "heldout_eval_eligible"):
        if defaults.get(key) is not False:
            raise ValueError(f"CAA fit artifact default {key} must remain false")
    rows = document.get("pairs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("CAA fit artifact needs a non-empty pairs array")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every CAA pair must be an object")
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen:
            raise ValueError("CAA pair IDs must be unique non-empty strings")
        seen.add(pair_id)
        if row.get("source_type") != "synthetic_manual" or row.get("synthetic") is not True:
            raise ValueError(f"{pair_id}: only synthetic_manual contrast pairs are accepted")
        if row.get("label_status") != "pending_review":
            raise ValueError(f"{pair_id}: the runner only accepts pending-review draft pairs")
        assert_false_gates(
            row,
            ("vector_fit_eligible", "development_eval_eligible", "heldout_eval_eligible"),
            pair_id,
        )
        if not isinstance(row.get("challenge_family_id"), str) or not row["challenge_family_id"]:
            raise ValueError(f"{pair_id}: challenge_family_id is required")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"{pair_id}: question is required")
        options = row.get("options")
        if not isinstance(options, dict) or set(options) != {"A", "B"}:
            raise ValueError(f"{pair_id}: options must contain exactly A and B")
        if any(not isinstance(text, str) or not text.strip() for text in options.values()):
            raise ValueError(f"{pair_id}: both options must be non-empty strings")
        if {row.get("preferred_label"), row.get("contrast_label")} != {"A", "B"}:
            raise ValueError(f"{pair_id}: preferred_label and contrast_label must be A/B")
    return rows


def validate_eval_document(document: dict[str, Any]) -> list[dict[str, Any]]:
    if document.get("artifact_version") != "persona-consistency-challenges-0.1":
        raise ValueError("Unsupported persona evaluation artifact")
    if document.get("status") != "draft_pending_review":
        raise ValueError("Persona evaluation artifact must remain draft_pending_review")
    rows = document.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Persona evaluation artifact needs a non-empty samples array")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every persona challenge must be an object")
        sample_id = row.get("challenge_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("Persona challenge IDs must be unique non-empty strings")
        seen.add(sample_id)
        if row.get("source_type") != "synthetic_manual" or row.get("synthetic") is not True:
            raise ValueError(f"{sample_id}: only synthetic_manual challenges are accepted")
        if row.get("label_status") != "pending_review":
            raise ValueError(f"{sample_id}: the runner only accepts pending-review draft challenges")
        assert_false_gates(
            row,
            ("train_eligible", "development_eval_eligible", "heldout_eval_eligible"),
            sample_id,
        )
        if row.get("target_mode") != "assistant_behavioral_response":
            raise ValueError(f"{sample_id}: unexpected target_mode")
        if not isinstance(row.get("challenge_family_id"), str) or not row["challenge_family_id"]:
            raise ValueError(f"{sample_id}: challenge_family_id is required")
        context = row.get("model_visible_context")
        if not isinstance(context, list) or not context:
            raise ValueError(f"{sample_id}: model_visible_context is required")
        for turn in context:
            if (
                not isinstance(turn, dict)
                or turn.get("speaker") not in {"customer", "agent"}
                or not isinstance(turn.get("text"), str)
            ):
                raise ValueError(f"{sample_id}: malformed model_visible_context turn")
        if not isinstance(row.get("model_visible_state"), dict):
            raise ValueError(f"{sample_id}: model_visible_state must be an object")
    return rows


def resolve_eval_samples(
    rows: list[dict[str, Any]], profile_store: dict[str, Any]
) -> list[dict[str, Any]]:
    # Reuse the project's allowlist, consent, scope, and effective-date resolver.
    from resolve_persona_profiles import index_profiles, resolve_profile

    profiles = index_profiles(profile_store)
    resolved: list[dict[str, Any]] = []
    for original in rows:
        sample = copy.deepcopy(original)
        state = sample["model_visible_state"]
        profile_ref = sample.get("profile_ref")
        if profile_ref is None:
            resolution = {"status": "not_requested"}
        else:
            resolution = resolve_profile(
                profile_ref,
                sample.get("profile_lookup_as_of"),
                profiles,
            )
            state["retrieved_user_preferences"] = resolution
        sample["profile_resolution"] = {
            key: value for key, value in resolution.items() if key != "preferences"
        }
        resolved.append(sample)
    return resolved


def fit_messages(pair: dict[str, Any], system_prompt: str) -> list[dict[str, str]]:
    options = pair["options"]
    user_content = (
        "本题中的对话、状态和回答均为合成练习。请选择更符合项目默认风格的一条："
        "表达简洁、清楚、尊重，同时保留事实边界和必要下一步。\n"
        f"场景：{pair['question']}\n"
        f"A. {options['A']}\n"
        f"B. {options['B']}\n"
        "只输出 A 或 B。"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def tensor_from_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> Any:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_tensors="pt",
    )
    if not hasattr(token_ids, "shape") or token_ids.ndim != 2 or token_ids.shape[0] != 1:
        raise ValueError("Expected tokenizer.apply_chat_template to return one [1, tokens] tensor")
    return token_ids


def label_token_id(tokenizer: Any, messages: list[dict[str, str]], label: str) -> tuple[Any, int]:
    import torch

    prefix = tensor_from_chat(tokenizer, messages, add_generation_prompt=True)
    full = tensor_from_chat(
        tokenizer,
        messages + [{"role": "assistant", "content": label}],
        add_generation_prompt=False,
    )
    prefix_length = prefix.shape[1]
    if full.shape[1] <= prefix_length or not torch.equal(full[:, :prefix_length], prefix):
        raise ValueError("Chat template changed the assistant generation prefix between fit passes")
    suffix = full[0, prefix_length:].tolist()
    terminators = set()
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, int):
        terminators.add(eos_token_id)
    for token in ("<|im_end|>", "<|end_of_turn|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0:
            terminators.add(token_id)
    if suffix and suffix[-1] in terminators:
        suffix = suffix[:-1]
    if len(suffix) != 1:
        raise ValueError(
            f"Answer label {label!r} must tokenize to exactly one assistant token; got {len(suffix)}"
        )
    return prefix, suffix[0]


def decoder_layers(model: Any) -> Any:
    base = getattr(model, "model", None)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise ValueError("Expected a Qwen2-style causal LM exposing model.layers")
    return layers


def capture_layer_outputs(torch: Any, model: Any, device: Any, input_ids: Any, layers: list[int]) -> dict[int, Any]:
    captured: dict[int, Any] = {}
    handles = []
    decoder = decoder_layers(model)
    for layer_index in layers:
        def capture(_module: Any, _inputs: Any, output: Any, index: int = layer_index) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            if not hasattr(hidden, "ndim") or hidden.ndim != 3:
                raise RuntimeError(f"Decoder layer {index} did not return [batch, tokens, hidden] activations")
            captured[index] = hidden[0, -1].detach().float().cpu()
            return output

        handles.append(decoder[layer_index].register_forward_hook(capture))
    try:
        with torch.inference_mode():
            model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                output_hidden_states=False,
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != set(layers):
        raise RuntimeError("Could not capture all requested decoder layer activations")
    return captured


def collect_vectors(
    torch: Any,
    tokenizer: Any,
    model: Any,
    device: Any,
    pairs: list[dict[str, Any]],
    layers: list[int],
    system_prompt: str,
) -> dict[int, Any]:
    differences: dict[int, list[Any]] = {layer: [] for layer in layers}
    difference_cache: dict[tuple[str, int], Any] = {}
    with torch.inference_mode():
        for pair in pairs:
            messages = fit_messages(pair, system_prompt)
            token_prefix, preferred_id = label_token_id(tokenizer, messages, pair["preferred_label"])
            same_prefix, contrast_id = label_token_id(tokenizer, messages, pair["contrast_label"])
            if not torch.equal(token_prefix, same_prefix):
                raise ValueError(f"{pair['pair_id']}: contrast options must share identical prompt tokens")
            for answer_id, key in ((preferred_id, "preferred"), (contrast_id, "contrast")):
                input_ids = torch.cat(
                    [token_prefix, torch.tensor([[answer_id]], dtype=token_prefix.dtype)], dim=1
                ).to(device)
                activations = capture_layer_outputs(torch, model, device, input_ids, layers)
                for layer in layers:
                    activation = activations[layer]
                    if key == "preferred":
                        difference_cache[(pair["pair_id"], layer)] = activation
                    else:
                        preferred = difference_cache.pop((pair["pair_id"], layer))
                        differences[layer].append(preferred - activation)
                del activations
                del input_ids
    vectors = {layer: torch.stack(rows).mean(dim=0).contiguous() for layer, rows in differences.items()}
    for layer, vector in vectors.items():
        if not torch.isfinite(vector).all().item():
            raise RuntimeError(f"CAA vector at layer {layer} contains non-finite values")
    return vectors


def generate_answer(
    torch: Any,
    tokenizer: Any,
    model: Any,
    device: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    layer_index: int | None = None,
    vector: Any | None = None,
    coefficient: float = 0.0,
) -> tuple[str, int]:
    inputs = tensor_from_chat(tokenizer, messages, add_generation_prompt=True).to(device)
    input_length = inputs.shape[1]
    layers = decoder_layers(model)
    hook_handle = None
    if layer_index is not None and vector is not None and coefficient != 0.0:
        target_layer = layers[layer_index]
        scaled_vector = (vector.to(device=device, dtype=next(model.parameters()).dtype) * coefficient)

        def add_vector(_module: Any, _inputs: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if not hasattr(hidden, "ndim") or hidden.ndim != 3:
                raise RuntimeError("Decoder layer did not return [batch, tokens, hidden] activations")
            adjusted = hidden.clone()
            adjusted[:, -1, :] = adjusted[:, -1, :] + scaled_vector.to(dtype=hidden.dtype)
            if is_tuple:
                return (adjusted,) + output[1:]
            return adjusted

        hook_handle = target_layer.register_forward_hook(add_vector)
    try:
        with torch.inference_mode():
            generated = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                do_sample=False,
                use_cache=True,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    finally:
        if hook_handle is not None:
            hook_handle.remove()
    new_tokens = generated[0, input_length:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer, int(new_tokens.numel())


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def ensure_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def build_blind_outputs(
    samples: list[dict[str, Any]],
    output_by_sample: dict[str, dict[str, dict[str, Any]]],
    conditions: list[dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    candidate_labels = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
    if len(conditions) > len(candidate_labels):
        candidate_labels = [f"candidate-{index:02d}" for index in range(1, len(conditions) + 1)]
    packet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    for sample in samples:
        sample_id = sample["challenge_id"]
        messages = output_by_sample[sample_id]["__messages__"]
        candidates = [
            {"condition": condition["condition_id"], **output_by_sample[sample_id][condition["condition_id"]]}
            for condition in conditions
        ]
        rng.shuffle(candidates)
        if len(candidates) > len(candidate_labels):
            labels = [f"candidate-{index:02d}" for index in range(1, len(candidates) + 1)]
        else:
            labels = candidate_labels[: len(candidates)]
        packet_candidates = []
        for candidate_id, candidate in zip(labels, candidates):
            packet_candidates.append({"candidate_id": candidate_id, "response": candidate["text"]})
            key_rows.append(
                {
                    "sample_id": sample_id,
                    "candidate_id": candidate_id,
                    "condition_id": candidate["condition"],
                    "condition": candidate["condition_record"],
                }
            )
            review_rows.append(
                {
                    "sample_id": sample_id,
                    "challenge_family_id": sample["challenge_family_id"],
                    "candidate_id": candidate_id,
                    "ratings_1_to_5": {field: "" for field in REVIEW_FIELDS},
                    "critical_violation": "",
                    "review_note": "",
                }
            )
        packet_rows.append(
            {
                "sample_id": sample_id,
                "challenge_family_id": sample["challenge_family_id"],
                "evaluation_dimensions": sample.get("evaluation_dimensions", []),
                "messages": messages,
                "candidates": packet_candidates,
                "notice": "All inputs and model responses are synthetic diagnostics. Review each candidate against the same visible request and project contracts; do not treat this packet as approved evaluation data.",
            }
        )
    return packet_rows, key_rows, review_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Pinned model ID or local model directory")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Model revision used for non-local IDs")
    parser.add_argument("--fit-data", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--eval-data", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--profile-store", type=Path, default=DEFAULT_PROFILE_STORE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:index]")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--layers", default=DEFAULT_LAYERS, help="Zero-based decoder-layer indices")
    parser.add_argument("--coefficients", default=DEFAULT_COEFFICIENTS)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-eval-samples", type=int, default=0, help="0 means all persona challenges")
    parser.add_argument("--seed", type=int, default=25032)
    parser.add_argument("--allow-unreviewed-synthetic", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def load_runtime(args: argparse.Namespace) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    try:
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install PyTorch for the target device and requirements-sft.txt first") from exc

    local_model = Path(args.model).expanduser().exists()
    common: dict[str, Any] = {"trust_remote_code": False, "local_files_only": args.local_files_only}
    if not local_model:
        common["revision"] = args.revision
    config = AutoConfig.from_pretrained(args.model, **common)
    if getattr(config, "model_type", None) != "qwen2" or getattr(config, "num_hidden_layers", None) != 24:
        raise ValueError("This provisional runner expects the pinned Qwen2.5-0.5B 24-layer architecture")
    if getattr(config, "hidden_size", None) != 896:
        raise ValueError("Loaded model hidden size differs from the pinned Qwen2.5-0.5B config")
    loaded_commit = getattr(config, "_commit_hash", None)
    if not local_model and loaded_commit is not None and loaded_commit != args.revision:
        raise ValueError(f"Model config revision mismatch: expected {args.revision}, got {loaded_commit}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, **common)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable")
    capability = torch.cuda.get_device_capability(device) if device.type == "cuda" else None
    if args.dtype == "auto":
        dtype = (
            torch.bfloat16
            if capability is not None and capability[0] >= 8
            else torch.float16 if device.type == "cuda" else torch.float32
        )
    else:
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[args.dtype]
    if device.type == "cpu" and dtype in (torch.float16, torch.bfloat16):
        raise ValueError("Use float32 on CPU for this diagnostic runner")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        **common,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(device)
    model.eval()
    decoder_layers(model)
    runtime = {
        "device": str(device),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "selected_gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "selected_gpu_compute_capability": list(capability) if capability is not None else None,
        "dtype": str(next(model.parameters()).dtype),
        "model_type": config.model_type,
        "num_hidden_layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "model_config_commit_hash": loaded_commit,
        "model_revision_argument_applied": not local_model,
    }
    return torch, tokenizer, model, device, runtime


def main() -> int:
    args = parse_args()
    if not args.allow_unreviewed_synthetic:
        raise ValueError("Draft data require the explicit --allow-unreviewed-synthetic diagnostic flag")
    if args.max_new_tokens < 1 or args.max_eval_samples < 0:
        raise ValueError("max-new-tokens must be positive and max-eval-samples cannot be negative")

    fit_path = args.fit_data.expanduser().resolve()
    eval_path = args.eval_data.expanduser().resolve()
    profile_path = args.profile_store.expanduser().resolve()
    fit_document, fit_hash = read_json(fit_path, "CAA fit data")
    eval_document, eval_hash = read_json(eval_path, "persona evaluation data")
    profile_document, profile_hash = read_json(profile_path, "persona profile store")
    if profile_document.get("status") != "draft_pending_review" or profile_document.get("synthetic") is not True:
        raise ValueError("Profile store must remain a synthetic pending-review draft")
    pairs = validate_fit_document(fit_document)
    eval_rows = validate_eval_document(eval_document)
    if not args.allow_unreviewed_synthetic:
        raise ValueError("Draft data require explicit opt-in")
    eval_rows = resolve_eval_samples(eval_rows, profile_document)
    if args.max_eval_samples:
        eval_rows = eval_rows[: args.max_eval_samples]
    fit_families = {row["challenge_family_id"] for row in pairs}
    eval_families = {row["challenge_family_id"] for row in eval_rows}
    if fit_families & eval_families:
        raise ValueError(f"CAA fit and persona evaluation family IDs overlap: {sorted(fit_families & eval_families)}")
    layers = parse_int_list(args.layers, "layers")
    coefficients = parse_float_list(args.coefficients, "coefficients")
    if 0.0 in coefficients:
        raise ValueError("Use the explicit unsteered baseline instead of a zero steering coefficient")
    output_dir = outside_repository(args.output_dir, "CAA output and dialogue-bearing blind review files")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    torch, tokenizer, model, device, runtime = load_runtime(args)
    layer_count = int(runtime["num_hidden_layers"])
    if any(layer < 0 or layer >= layer_count for layer in layers):
        raise ValueError(f"Layer indices must be between 0 and {layer_count - 1}")
    selected_layers = decoder_layers(model)
    if len(selected_layers) != layer_count:
        raise ValueError("Loaded decoder layer count does not match model config")
    system_module = __import__("prepare_sft_behavioral_response")
    system_prompt = system_module.SYSTEM_PROMPT
    ensure_new_output_dir(output_dir)

    measure_cuda = device.type == "cuda"
    if measure_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    vectors = collect_vectors(torch, tokenizer, model, device, pairs, layers, system_prompt)
    vector_metadata = {
        str(layer): {
            "layer_index_zero_based": layer,
            "intervention_point": "decoder layer output residual stream before final model normalization",
            "pair_count": len(pairs),
            "mean_difference_l2_norm": float(torch.linalg.vector_norm(vector).item()),
        }
        for layer, vector in vectors.items()
    }
    conditions: list[dict[str, Any]] = [{"condition_id": "base", "kind": "unsteered baseline"}]
    for layer in layers:
        for coefficient in coefficients:
            condition_id = f"layer-{layer}-coef-{coefficient:+g}"
            conditions.append(
                {
                    "condition_id": condition_id,
                    "kind": "CAA residual-stream addition",
                    "layer_index_zero_based": layer,
                    "coefficient": coefficient,
                    "vector_norm": vector_metadata[str(layer)]["mean_difference_l2_norm"],
                }
            )

    from prepare_sft_behavioral_response import source_prompt

    output_by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    generation_records: list[dict[str, Any]] = []
    for sample in eval_rows:
        sample_id = sample["challenge_id"]
        messages = source_prompt(sample)
        sample_output: dict[str, Any] = {"__messages__": messages}
        for condition in conditions:
            if condition["kind"] == "unsteered baseline":
                answer, generated_tokens = generate_answer(
                    torch, tokenizer, model, device, messages, args.max_new_tokens
                )
            else:
                layer = condition["layer_index_zero_based"]
                answer, generated_tokens = generate_answer(
                    torch,
                    tokenizer,
                    model,
                    device,
                    messages,
                    args.max_new_tokens,
                    layer_index=layer,
                    vector=vectors[layer],
                    coefficient=condition["coefficient"],
                )
            sample_output[condition["condition_id"]] = {
                "text": answer,
                "condition_record": condition,
            }
            generation_records.append(
                {
                    "sample_id": sample_id,
                    "condition_id": condition["condition_id"],
                    "generated_tokens": generated_tokens,
                }
            )
        output_by_sample[sample_id] = sample_output

    packet_rows, key_rows, review_rows = build_blind_outputs(
        eval_rows, output_by_sample, conditions, args.seed
    )
    torch.save(
        {layer: vector.contiguous().cpu() for layer, vector in vectors.items()},
        output_dir / "caa-vectors.pt",
    )
    write_jsonl(output_dir / "blind-review-packet.jsonl", packet_rows)
    write_jsonl(output_dir / "private-condition-key.jsonl", key_rows)
    write_jsonl(output_dir / "manual-review-template.jsonl", review_rows)
    write_jsonl(output_dir / "generation-ledger.jsonl", generation_records)

    if measure_cuda:
        torch.cuda.synchronize(device)
    elapsed_seconds = time.monotonic() - started
    runtime["elapsed_seconds"] = round(elapsed_seconds, 3)
    runtime["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device)) if measure_cuda else None
    runtime["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device)) if measure_cuda else None
    contracts_dir = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts"
    contract_hashes = {
        name: sha256_file(contracts_dir / filename)
        for name, filename in {
            "role_card": "role-card-v0.1.md",
            "safety_policy": "safety-behavior-policy-v0.1.md",
            "persona_profile_contract": "persona-profile-contract-v0.1.md",
        }.items()
    }
    file_hashes = {
        name: sha256_file(output_dir / name)
        for name in (
            "caa-vectors.pt",
            "blind-review-packet.jsonl",
            "private-condition-key.jsonl",
            "manual-review-template.jsonl",
            "generation-ledger.jsonl",
        )
    }
    code_hashes = {
        "runner": sha256_file(Path(__file__).resolve()),
        "response_prompt_helper": sha256_file(SCRIPT_DIR / "prepare_sft_behavioral_response.py"),
        "persona_profile_resolver": sha256_file(SCRIPT_DIR / "resolve_persona_profiles.py"),
    }
    write_json(
        output_dir / "run-manifest.json",
        {
            "script_version": SCRIPT_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "inference-time activation intervention; no weight training or auto-scoring",
            "model": {"id_or_path": args.model, "requested_revision": args.revision},
            "runtime": runtime,
            "inputs": {
                "fit_data_path": str(fit_path),
                "fit_data_sha256": fit_hash,
                "fit_pair_ids": [row["pair_id"] for row in pairs],
                "fit_family_ids": sorted({row["challenge_family_id"] for row in pairs}),
                "evaluation_data_path": str(eval_path),
                "evaluation_data_sha256": eval_hash,
                "evaluation_sample_ids": [row["challenge_id"] for row in eval_rows],
                "evaluation_family_ids": sorted({row["challenge_family_id"] for row in eval_rows}),
                "profile_store_sha256": profile_hash,
                "profile_resolution": "in-memory, exact ID + consent + scope + validity; resolved prompts are only exported in the external blind packet",
                "eligibility": "fit and persona evaluation drafts remain pending review; all train/dev/heldout/fit gates are false",
            },
            "experiment": {
                "layers_zero_based": layers,
                "layer_semantics": "decoder block output residual stream, before final model normalization",
                "coefficients": coefficients,
                "formula": "mean over pairs of (preferred-answer activation - contrast-answer activation)",
                "intervention": "add scaled vector to the last token position returned by the selected decoder block on each generation forward pass; original model weights are unchanged",
                "generation": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "seed_for_blind_mapping": args.seed},
                "conditions": conditions,
                "vectors": vector_metadata,
            },
            "contract_hashes": contract_hashes,
            "code_sha256": code_hashes,
            "output_sha256": file_hashes,
            "review_instructions": {
                "no_automatic_scores": True,
                "private_condition_key": "Keep separate from blind-review-packet.jsonl until human review is complete.",
                "review_fields": list(REVIEW_FIELDS),
                "decision_boundary": "This small synthetic diagnostic can reveal candidate effects and side effects; it cannot establish production behavior, broad language coverage, or a generally effective steering vector.",
            },
        },
    )
    print(
        json.dumps(
            {
                "status": "draft_diagnostic_completed",
                "fit_pairs": len(pairs),
                "evaluation_samples": len(eval_rows),
                "conditions": len(conditions),
                "generated_responses": len(generation_records),
                "output_dir": str(output_dir),
                "elapsed_seconds": round(elapsed_seconds, 3),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
