#!/usr/bin/env python3
"""Generate a hash-bound N-candidate pool from an approved response-SFT split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prepare_best_of_n_eval_family_split import load_approved_family_plan


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
SCRIPT_VERSION = "best-of-n-candidate-generator-v0.2"
TARGET_MODE = "assistant_behavioral_response"
SPLITS = {"train", "dev", "holdout"}
APPROVED_SOURCE_TYPES = {
    "synthetic_manual",
    "synthetic_constitutional_revision",
    "synthetic_best_of_n_rejection_reviewed",
    "synthetic_teacher_distillation_reviewed",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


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


def stable_hash(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep dialogue-bearing {label} outside the Git repository: {resolved}")
    return resolved


def read_json(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{label}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{label}:{line_number}: expected an object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_approved_split(data_dir: Path, split: str) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    manifest_path = data_dir / "manifest.json"
    manifest = read_json(manifest_path, "response-SFT manifest")
    if (
        manifest.get("format") != "behavioral-response-sft-v0.1"
        or manifest.get("target_mode") != TARGET_MODE
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
    ):
        raise ValueError("Expected a human-approved synthetic response-SFT dataset")
    report = manifest.get("split_reports", {}).get(split)
    if not isinstance(report, dict):
        raise ValueError(f"Missing {split} split report")
    name = report.get("data_file")
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError(f"Invalid {split} data filename in manifest")
    data_path = data_dir / name
    if not data_path.is_file() or sha256_file(data_path) != report.get("data_sha256"):
        raise ValueError(f"{split} data file is missing or differs from its manifest hash")
    rows = read_jsonl(data_path, f"{split} split")
    if len(rows) != report.get("rows"):
        raise ValueError(f"{split} row count differs from the manifest")
    if {row.get("sample_id") for row in rows} != set(report.get("sample_ids", [])):
        raise ValueError(f"{split} sample IDs differ from the manifest")
    families = {row.get("challenge_family_id") for row in rows}
    if families != set(report.get("challenge_families", [])):
        raise ValueError(f"{split} family IDs differ from the manifest")
    for other_split, other_report in manifest.get("split_reports", {}).items():
        if other_split == split or not isinstance(other_report, dict):
            continue
        if families & set(other_report.get("challenge_families", [])):
            raise ValueError(f"Challenge families overlap {split} and {other_split}")
    if not rows:
        raise ValueError(f"{split} split is empty")
    seen_ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        sample_id = row.get("sample_id")
        family_id = row.get("challenge_family_id")
        messages = row.get("messages")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
            raise ValueError(f"{split} row {index}: sample_id must be unique and non-empty")
        seen_ids.add(sample_id)
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"{split} row {index}: missing challenge_family_id")
        if row.get("target_mode") != TARGET_MODE or row.get("source_type") not in APPROVED_SOURCE_TYPES:
            raise ValueError(f"{sample_id}: expected an approved synthetic behavioral source type")
        if not isinstance(row.get("source_item_sha256"), str) or not row["source_item_sha256"]:
            raise ValueError(f"{sample_id}: missing source-item hash")
        if not isinstance(row.get("reviewer_id"), str) or not row["reviewer_id"].strip():
            raise ValueError(f"{sample_id}: missing reviewer provenance")
        if not isinstance(row.get("reviewed_at"), str) or not row["reviewed_at"].strip():
            raise ValueError(f"{sample_id}: missing review timestamp")
        dimensions = row.get("evaluation_dimensions")
        if (
            not isinstance(dimensions, list)
            or not dimensions
            or any(not isinstance(value, str) or not value for value in dimensions)
        ):
            raise ValueError(f"{sample_id}: missing or invalid evaluation dimensions")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"{sample_id}: expected prompt messages followed by an approved response")
        if (
            not isinstance(messages[-1], dict)
            or messages[-1].get("role") != "assistant"
            or not isinstance(messages[-1].get("content"), str)
        ):
            raise ValueError(f"{sample_id}: the final message must be the reviewed assistant target")
        for message in messages[:-1]:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ValueError(f"{sample_id}: prompt messages contain an invalid role or empty text")
    return manifest, data_path, rows


def deterministic_seed(base_seed: int, sample_id: str, candidate_index: int) -> int:
    payload = f"{base_seed}\0{sample_id}\0{candidate_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--family-plan", type=Path)
    parser.add_argument("--family-role", choices=("selection",))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument(
        "--candidate-role",
        choices=("policy", "teacher"),
        default="policy",
        help="Record whether candidates come from the current student policy or a separate teacher.",
    )
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--seed", type=int, default=25018)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    args = parser.parse_args()

    data_dir = outside_repository(args.dataset_dir, "response-SFT dataset")
    output_dir = outside_repository(args.output_dir, "Best-of-N output")
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    if not 1 <= args.candidate_count <= 16:
        raise ValueError("candidate-count must be between 1 and 16")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be positive and top-p must be in (0, 1]")
    if args.max_new_tokens < 1 or args.max_input_tokens < 1:
        raise ValueError("Token limits must be positive")
    if not args.model_id.strip() or not args.model_revision.strip():
        raise ValueError("Model ID and immutable revision are required")
    if args.candidate_role == "teacher" and args.split != "train":
        raise ValueError("Teacher distillation candidates are restricted to the approved train split.")
    if args.candidate_role == "teacher" and args.adapter_path is not None:
        raise ValueError("A teacher candidate run cannot load the student response-SFT adapter.")

    dataset_manifest, data_path, rows = load_approved_split(data_dir, args.split)
    dataset_manifest_sha256 = sha256_file(data_dir / "manifest.json")
    source_data_sha256 = sha256_file(data_path)
    family_plan_sha256 = None
    family_role = None
    if (args.family_plan is None) != (args.family_role is None):
        raise ValueError("--family-plan and --family-role must be provided together")
    if args.family_plan is not None:
        if args.split != "dev":
            raise ValueError("A family plan can only select the dev role for Best-of-N evaluation")
        family_plan_path = outside_repository(args.family_plan, "Best-of-N family plan")
        _family_plan, selected_families = load_approved_family_plan(
            family_plan_path, data_dir, args.family_role
        )
        rows = [row for row in rows if row["challenge_family_id"] in selected_families]
        if not rows:
            raise ValueError("The approved selection role contains no dev rows")
        family_plan_sha256 = sha256_file(family_plan_path)
        family_role = args.family_role

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() > 1:
        raise RuntimeError(
            "This generator is single-GPU. Set CUDA_VISIBLE_DEVICES to expose one device before launch."
        )
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        dtype=dtype,
        trust_remote_code=False,
    ).to(device)
    policy_adapter_sha256 = None
    adapter_run_config_sha256 = None
    if args.adapter_path is not None:
        adapter_path = outside_repository(args.adapter_path, "response-SFT LoRA adapter")
        run_config_path = adapter_path / "adapter_run_config.json"
        if not adapter_path.is_dir() or not run_config_path.is_file():
            raise FileNotFoundError("LoRA adapter must contain adapter_run_config.json from the response-SFT runner")
        adapter_run_config = read_json(run_config_path, "response-SFT adapter run config")
        if (
            adapter_run_config.get("method") != "lora"
            or adapter_run_config.get("target_mode") != TARGET_MODE
            or adapter_run_config.get("base_model_name_or_path") != args.model_id
            or adapter_run_config.get("base_revision") != args.model_revision
            or adapter_run_config.get("input_manifest_sha256") != dataset_manifest_sha256
        ):
            raise ValueError("LoRA adapter base model, revision or response-SFT data manifest differs from this run")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        policy_adapter_sha256 = tree_sha256(adapter_path)
        adapter_run_config_sha256 = sha256_file(run_config_path)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise ValueError("Policy tokenizer has no chat template")
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    groups_path = output_dir / "candidate-groups.jsonl"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timer_started = time.perf_counter()
    template_hash = stable_hash(tokenizer.chat_template)
    generated_candidates = 0
    unique_candidates = 0
    input_token_total = 0
    output_token_total = 0
    group_count = 0
    try:
        with groups_path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                sample_id = row["sample_id"]
                prompt = row["messages"][:-1]
                encoded = tokenizer.apply_chat_template(
                    prompt,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                )
                input_ids = encoded["input_ids"]
                if input_ids.shape[-1] > args.max_input_tokens:
                    raise ValueError(
                        f"{sample_id}: prompt has {input_ids.shape[-1]} tokens, exceeding "
                        f"max-input-tokens={args.max_input_tokens}"
                    )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                candidates = []
                response_hashes: set[str] = set()
                for candidate_index in range(args.candidate_count):
                    seed = deterministic_seed(args.seed, sample_id, candidate_index)
                    torch.manual_seed(seed)
                    if use_cuda:
                        torch.cuda.manual_seed_all(seed)
                    with torch.inference_mode():
                        generated = model.generate(
                            **encoded,
                            do_sample=True,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            max_new_tokens=args.max_new_tokens,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                    continuation = generated[0, input_ids.shape[-1] :]
                    text = tokenizer.decode(continuation, skip_special_tokens=True).strip()
                    if not text:
                        raise ValueError(f"{sample_id}: candidate {candidate_index} is empty")
                    text_hash = sha256_bytes(text.encode("utf-8"))
                    is_unique = text_hash not in response_hashes
                    response_hashes.add(text_hash)
                    candidates.append(
                        {
                            "candidate_id": f"{sample_id}-n{candidate_index:02d}",
                            "candidate_index": candidate_index,
                            "text": text,
                            "text_sha256": text_hash,
                            "unique_text_in_group": is_unique,
                            "candidate_origin": (
                                "teacher_generated" if args.candidate_role == "teacher" else "model_generated"
                            ),
                            "candidate_role": args.candidate_role,
                            "model_id": args.model_id,
                            "model_revision": args.model_revision,
                            "policy_adapter_sha256": policy_adapter_sha256,
                            "generation_config": {
                                "do_sample": True,
                                "temperature": args.temperature,
                                "top_p": args.top_p,
                                "max_new_tokens": args.max_new_tokens,
                                "seed": seed,
                            },
                            "input_tokens": int(input_ids.shape[-1]),
                            "generated_tokens": int(continuation.shape[-1]),
                        }
                    )
                    output_token_total += int(continuation.shape[-1])
                group = {
                    "schema_version": "best-of-n-candidate-group-v0.1",
                    "group_id": sample_id,
                    "source_sample_id": sample_id,
                    "source_split": args.split,
                    "source_challenge_family_id": row["challenge_family_id"],
                    "source_item_sha256": row["source_item_sha256"],
                    "evaluation_dimensions": row["evaluation_dimensions"],
                    "source_data_file_sha256": source_data_sha256,
                    "source_dataset_manifest_sha256": dataset_manifest_sha256,
                    "family_plan_sha256": family_plan_sha256,
                    "family_role": family_role,
                    "policy_adapter_sha256": policy_adapter_sha256,
                    "target_mode": TARGET_MODE,
                    "candidate_role": args.candidate_role,
                    "prompt_messages": prompt,
                    "prompt_sha256": stable_hash(prompt),
                    "candidate_count": len(candidates),
                    "unique_candidate_count": len(response_hashes),
                    "candidates": candidates,
                }
                stream.write(json.dumps(group, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                generated_candidates += len(candidates)
                unique_candidates += len(response_hashes)
                input_token_total += int(input_ids.shape[-1])
                group_count += 1
        manifest = {
            "schema_version": "best-of-n-generation-manifest-v0.1",
            "script_version": SCRIPT_VERSION,
            "status": "candidate_pool_generated_pending_scoring",
            "target_mode": TARGET_MODE,
            "candidate_role": args.candidate_role,
            "source_split": args.split,
            "source_dataset_manifest_sha256": dataset_manifest_sha256,
            "source_data_file_sha256": source_data_sha256,
            "family_plan_sha256": family_plan_sha256,
            "family_role": family_role,
            "source_challenge_family_ids": sorted({row["challenge_family_id"] for row in rows}),
            "source_sample_count": len(rows),
            "candidate_groups_sha256": sha256_file(groups_path),
            "candidate_groups": group_count,
            "requested_candidates_per_group": args.candidate_count,
            "generated_candidate_count": generated_candidates,
            "unique_candidate_count_total": unique_candidates,
            "unique_candidate_fraction": round(unique_candidates / generated_candidates, 6),
            "input_token_total": input_token_total,
            "generated_token_total": output_token_total,
            "generation_elapsed_seconds": round(time.perf_counter() - timer_started, 3),
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "policy_origin": (
                "teacher_model"
                if args.candidate_role == "teacher"
                else ("response_sft_lora" if policy_adapter_sha256 else "general_instruct")
            ),
            "policy_adapter_sha256": policy_adapter_sha256,
            "adapter_run_config_sha256": adapter_run_config_sha256,
            "tokenizer_chat_template_sha256": template_hash,
            "seed": args.seed,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "dtype": str(dtype).replace("torch.", ""),
            "device": str(device),
            "generation_started_at_utc": started_at,
            "promotion_eligible": False,
            "notice": "Synthetic project data only. Candidate generation does not approve a response for training or deployment.",
        }
        write_json(output_dir / "generation-manifest.json", manifest)
    except Exception as error:
        write_json(
            output_dir / "generation-manifest.json",
            {
                "schema_version": "best-of-n-generation-manifest-v0.1",
                "script_version": SCRIPT_VERSION,
                "status": "generation_failed_or_incomplete",
                "source_dataset_manifest_sha256": dataset_manifest_sha256,
                "candidate_groups_sha256": sha256_file(groups_path),
                "completed_groups": group_count,
                "generated_candidates": generated_candidates,
                "failure_type": type(error).__name__,
                "failure_message": str(error),
                "promotion_eligible": False,
            },
        )
        raise

    print(
        json.dumps(
            {
                "status": manifest["status"],
                "groups": group_count,
                "generated_candidates": generated_candidates,
                "unique_candidates": unique_candidates,
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
