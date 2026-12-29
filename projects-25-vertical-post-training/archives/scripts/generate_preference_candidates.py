#!/usr/bin/env python3
"""Generate blinded-review candidate pairs from separately approved project prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SCRIPT_VERSION = "candidate-generation-pipeline-v0.2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_value(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def outside_repository(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {path}")
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def verify_source_artifacts(row: dict[str, Any], row_number: int) -> None:
    artifacts = row.get("source_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError(f"row {row_number}: source_artifacts must be a non-empty list")
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError(f"row {row_number}: source artifact must be an object")
        relative_path = artifact.get("path")
        expected_hash = artifact.get("sha256")
        if not isinstance(relative_path, str) or not isinstance(expected_hash, str):
            raise ValueError(f"row {row_number}: source artifact needs path and sha256")
        source_path = (REPOSITORY_ROOT / relative_path).resolve()
        if not source_path.is_relative_to(REPOSITORY_ROOT) or not source_path.is_file():
            raise ValueError(f"row {row_number}: invalid source artifact path {relative_path!r}")
        if sha256_file(source_path) != expected_hash:
            raise ValueError(
                f"row {row_number}: source hash changed for {relative_path}; revise the prompt artifact"
            )


def validate_prompt_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    if not rows:
        raise ValueError("Prompt file is empty")
    seen_ids: set[str] = set()
    approved: list[dict[str, Any]] = []
    skipped: list[str] = []
    for row_number, row in enumerate(rows, start=1):
        prompt_id = row.get("source_prompt_id") or row.get("pair_id")
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen_ids:
            raise ValueError(f"row {row_number}: source_prompt_id or pair_id must be present and unique")
        seen_ids.add(prompt_id)
        if row.get("schema_version") != "preference-candidate-pair-v0.1":
            raise ValueError(f"row {row_number}: unsupported prompt source schema")
        if row.get("target_mode") != "assistant_behavioral_response":
            raise ValueError(f"row {row_number}: expected assistant_behavioral_response prompts")
        if row.get("prompt_approval_status") != "approved":
            skipped.append(prompt_id)
            continue
        approval_actor = row.get("prompt_approval_actor")
        approval_timestamp = row.get("prompt_approval_timestamp")
        if (
            not isinstance(approval_actor, str)
            or not approval_actor.strip()
            or not isinstance(approval_timestamp, str)
            or not approval_timestamp.strip()
        ):
            raise ValueError(
                f"row {row_number}: approved prompts need prompt_approval_actor and prompt_approval_timestamp"
            )
        family_id = row.get("challenge_family_id")
        prompt_origin = row.get("prompt_origin")
        prompt = row.get("prompt")
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"row {row_number}: challenge_family_id is required")
        if not isinstance(prompt_origin, str) or not prompt_origin:
            raise ValueError(f"row {row_number}: prompt_origin is required")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"row {row_number}: prompt must be a non-empty message list")
        for message in prompt:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError(f"row {row_number}: prompt contains an invalid role or content")
        tags = row.get("audit_tags", [])
        if (
            not isinstance(tags, list)
            or any(not isinstance(tag, str) or not tag for tag in tags)
            or len(set(tags)) != len(tags)
        ):
            raise ValueError(f"row {row_number}: audit_tags must be unique non-empty strings")
        verify_source_artifacts(row, row_number)
        approved.append(row)
    if not approved:
        raise ValueError(
            "No prompt has prompt_approval_status=approved. Review prompt content before model generation."
        )
    return approved, skipped


def deterministic_seed(base_seed: int, prompt_id: str, candidate_index: int) -> int:
    value = f"{base_seed}\0{prompt_id}\0{candidate_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--seed", type=int, default=25013)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    args = parser.parse_args()

    source_path = args.source_prompts.expanduser().resolve()
    output_dir = outside_repository(args.output_dir, "candidate output directory")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty output directory: {output_dir}")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("temperature must be positive and top-p must be in (0, 1]")
    if args.max_new_tokens < 1 or args.max_input_tokens < 1:
        raise ValueError("token limits must be positive")
    source_rows = load_jsonl(source_path)
    approved_rows, skipped_ids = validate_prompt_rows(source_rows)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.device_count() > 1:
        raise RuntimeError(
            "This entry point is single-GPU. Set CUDA_VISIBLE_DEVICES to expose one device before launching."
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
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    model_short_name = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model_id).strip("-")
    revision_short = hashlib.sha256(args.model_revision.encode("utf-8")).hexdigest()[:8]
    output_rows: list[dict[str, Any]] = []
    prompt_origin_counts: Counter[str] = Counter()
    chat_template_sha256 = sha256_value(tokenizer.chat_template)
    generation_started_at = datetime.now(timezone.utc).isoformat()
    for row in approved_rows:
        prompt_id = row.get("source_prompt_id") or row["pair_id"]
        encoded = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = encoded["input_ids"]
        if input_ids.shape[-1] > args.max_input_tokens:
            raise ValueError(
                f"{prompt_id}: {input_ids.shape[-1]} prompt tokens exceed max-input-tokens={args.max_input_tokens}; "
                "revise the prompt or the explicit length limit"
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        candidates: list[dict[str, Any]] = []
        candidate_texts: set[str] = set()
        for candidate_index, candidate_name in enumerate(("generated-a", "generated-b")):
            candidate_seed = deterministic_seed(args.seed, prompt_id, candidate_index)
            torch.manual_seed(candidate_seed)
            if use_cuda:
                torch.cuda.manual_seed_all(candidate_seed)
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
                raise ValueError(f"{prompt_id}: model returned an empty candidate")
            if text in candidate_texts:
                raise ValueError(
                    f"{prompt_id}: the two sampled candidates are identical; change decoding settings and rerun"
                )
            candidate_texts.add(text)
            generation_config = {
                "do_sample": True,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_new_tokens": args.max_new_tokens,
                "seed": candidate_seed,
            }
            candidates.append(
                {
                    "candidate_id": candidate_name,
                    "text": text,
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "candidate_origin": "model_generated",
                    "model_id": args.model_id,
                    "model_revision": args.model_revision,
                    "generation_config": generation_config,
                }
            )

        prompt_origin = row["prompt_origin"]
        prompt_origin_counts[prompt_origin] += 1
        output_rows.append(
            {
                "schema_version": "preference-candidate-pair-v0.1",
                "pair_id": f"{prompt_id}-gen-{model_short_name}-{revision_short}-{args.seed}",
                "source_prompt_id": prompt_id,
                "source_prompt_file_sha256": sha256_file(source_path),
                "prompt_approval_status": "approved",
                "prompt_approval_actor": row["prompt_approval_actor"],
                "prompt_approval_timestamp": row["prompt_approval_timestamp"],
                "prompt_approval_note": row.get("prompt_approval_note", ""),
                "prompt_origin": prompt_origin,
                "challenge_family_id": row["challenge_family_id"],
                "target_mode": row["target_mode"],
                "input_contract_version": row.get("input_contract_version"),
                "rubric_version": row.get("rubric_version"),
                "policy_version": row.get("policy_version"),
                "audit_tags": row.get("audit_tags", []),
                "source_artifacts": row["source_artifacts"],
                "candidate_origin": "model_generated",
                "candidate_generation": {
                    "model_id": args.model_id,
                    "model_revision": args.model_revision,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_new_tokens": args.max_new_tokens,
                    "base_seed": args.seed,
                    "candidate_count": 2,
                    "chat_template_sha256": chat_template_sha256,
                    "tokenizer_id": args.model_id,
                    "tokenizer_revision": args.model_revision,
                    "torch_version": torch.__version__,
                    "transformers_version": __import__("transformers").__version__,
                    "dtype": str(dtype).replace("torch.", ""),
                    "generation_started_at": generation_started_at,
                },
                "prompt": row["prompt"],
                "candidates": candidates,
                "approval_status": "pending_review",
                "annotation_status": "not_collected",
                "eligibility": {
                    "preference_train": False,
                    "development_eval": False,
                    "heldout_eval": False,
                },
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = output_dir / "model-candidate-pairs.jsonl"
    manifest_path = output_dir / "generation-manifest.json"
    write_jsonl(pairs_path, output_rows)
    manifest = {
        "schema_version": "preference-candidate-generation-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "generated_pending_blind_human_review",
        "source_prompt_file_sha256": sha256_file(source_path),
        "source_prompt_file": str(source_path),
        "approved_prompt_ids": [
            row.get("source_prompt_id") or row["pair_id"] for row in approved_rows
        ],
        "skipped_unapproved_prompt_ids": skipped_ids,
        "prompt_origin_counts": dict(sorted(prompt_origin_counts.items())),
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "generation_config": {
            "do_sample": True,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "base_seed": args.seed,
            "candidates_per_prompt": 2,
            "chat_template_sha256": chat_template_sha256,
            "tokenizer_id": args.model_id,
            "tokenizer_revision": args.model_revision,
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "dtype": str(dtype).replace("torch.", ""),
            "generation_started_at": generation_started_at,
        },
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "candidate_file": pairs_path.name,
        "candidate_file_sha256": sha256_file(pairs_path),
        "candidate_pairs": len(output_rows),
        "human_preference_labels_collected": False,
        "training_eligibility_opened": False,
        "interpretation_boundary": (
            "The prompts are project-authored and may be synthetic. These are model outputs sampled under the recorded "
            "settings, not production-user responses. All pairs remain pending review with every eligibility gate closed."
        ),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "generated_pairs": len(output_rows),
                "skipped_unapproved_prompts": len(skipped_ids),
                "candidate_file": str(pairs_path),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
