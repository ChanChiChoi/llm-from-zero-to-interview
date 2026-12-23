#!/usr/bin/env python3
"""Run a single-GPU, critic-free REINFORCE++ policy-gradient branch."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import random
import time
import traceback
from pathlib import Path
from typing import Any

from reward_audit_contract import validate_reward_audit_evaluation_source


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
TARGET_MODE = "assistant_behavioral_response"
SCRIPT_VERSION = "reinforce-pp-trainer-v0.1"
EXPECTED_VERSIONS = {"transformers": "5.27.0", "accelerate": "1.16.0", "peft": "0.22.0"}
METHODS = {"reinforce_pp", "reinforce_pp_baseline"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {path}")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def artifact_inventory(root: Path) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": str(path.relative_to(root)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    ]


def verify_artifact_inventory(model_dir: Path, artifacts: Any) -> None:
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Reward run manifest has no final_model_artifacts inventory")
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("Reward artifact inventory contains an invalid entry")
        relative = artifact.get("relative_path")
        expected = artifact.get("sha256")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError("Reward artifact inventory needs relative_path and sha256")
        path = (model_dir / relative).resolve()
        if not path.is_relative_to(model_dir) or not path.is_file():
            raise ValueError(f"Reward artifact is missing or escapes its directory: {relative}")
        if sha256_file(path) != expected:
            raise ValueError(f"Reward artifact hash mismatch: {relative}")


def validate_prompts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("Prompt pool is empty")
    for index, row in enumerate(rows, start=1):
        if set(row) != {"prompt"}:
            raise ValueError(f"prompt row {index}: only the prompt field is accepted")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"prompt row {index}: prompt must be a non-empty message list")
        for message in prompt:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
                or not message["content"].strip()
            ):
                raise ValueError(f"prompt row {index}: only system/developer/user text is accepted")
    return rows


def validate_admission(
    path: Path,
    method: str,
    reward_manifest_hash: str,
    audit_hash: str,
    prompt_manifest_hash: str,
    reward_feedback_source: str,
    reward_evaluation_feedback_source: str,
) -> dict[str, Any]:
    admission = json.loads(path.read_text(encoding="utf-8"))
    expected_decision = f"approved_for_{method}_experiment"
    expected_fields = {
        "reward_model_run_manifest_sha256": reward_manifest_hash,
        "reward_model_audit_sha256": audit_hash,
        "prompt_manifest_sha256": prompt_manifest_hash,
        "reward_feedback_source": reward_feedback_source,
        "reward_evaluation_feedback_source": reward_evaluation_feedback_source,
    }
    if admission.get("schema_version") != "reinforce-pp-rm-admission-v0.2":
        raise ValueError("Unsupported REINFORCE++ RM admission schema")
    if admission.get("method") != method or admission.get("decision") != expected_decision:
        raise ValueError(f"RM admission does not approve method={method}")
    if not isinstance(admission.get("reviewer_alias"), str) or not admission["reviewer_alias"].strip():
        raise ValueError("RM admission needs reviewer_alias")
    if not isinstance(admission.get("reviewed_at"), str) or not admission["reviewed_at"].strip():
        raise ValueError("RM admission needs reviewed_at")
    for field, expected in expected_fields.items():
        if admission.get(field) != expected:
            raise ValueError(f"RM admission does not bind the current {field}")
    return admission


def normalize_token_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Expected one token sequence from the chat template")
        value = value[0]
    if not isinstance(value, list) or not value:
        raise ValueError("Chat template returned an empty or invalid token sequence")
    if any(not isinstance(token, int) or isinstance(token, bool) for token in value):
        raise ValueError("Chat template returned non-integer token IDs")
    return value


def encode_prompt_batch(
    tokenizer: Any,
    prompts: list[list[dict[str, str]]],
    device: Any,
    max_prompt_tokens: int,
) -> Any:
    encoded = []
    for prompt in prompts:
        ids = tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
        )
        encoded.append({"input_ids": normalize_token_ids(ids)})
    batch = tokenizer.pad(encoded, padding=True, return_tensors="pt")
    if batch["input_ids"].shape[1] > max_prompt_tokens:
        raise ValueError(
            f"Tokenized prompt batch exceeds --max-prompt-tokens={max_prompt_tokens}; "
            "revise the prompt pool rather than silently truncating it."
        )
    if batch["input_ids"].shape[1] > tokenizer.model_max_length:
        raise ValueError("Tokenized prompt exceeds tokenizer.model_max_length; no silent truncation is allowed")
    return {key: value.to(device) for key, value in batch.items()}


def completion_mask(completion_ids: Any, eos_token_id: int | None) -> Any:
    import torch

    if eos_token_id is None:
        return torch.ones_like(completion_ids, dtype=torch.bool)
    eos = completion_ids.eq(eos_token_id)
    before_first_eos = eos.to(torch.int32).cumsum(dim=1) - eos.to(torch.int32)
    return before_first_eos.eq(0)


def token_log_probabilities(
    model: Any,
    prompt_ids: Any,
    prompt_mask: Any,
    completion_ids: Any,
    completion_attn_mask: Any,
    *,
    with_grad: bool,
) -> Any:
    import torch
    import torch.nn.functional as functional

    context = torch.enable_grad() if with_grad else torch.no_grad()
    rows = []
    with context:
        for row in range(prompt_ids.shape[0]):
            unpadded_prompt = prompt_ids[row][prompt_mask[row].bool()].unsqueeze(0)
            action_length = int(completion_attn_mask[row].sum().item())
            action_ids = completion_ids[row, :action_length].unsqueeze(0)
            full_ids = torch.cat((unpadded_prompt, action_ids), dim=1)
            full_mask = torch.ones_like(full_ids)
            outputs = model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
            prompt_length = unpadded_prompt.shape[1]
            response_logits = outputs.logits[
                :, prompt_length - 1 : prompt_length + action_length - 1, :
            ].float()
            target_logit = response_logits.gather(
                dim=-1, index=action_ids.unsqueeze(-1)
            ).squeeze(-1)
            log_normalizer = torch.logsumexp(response_logits, dim=-1)
            row_log_probs = target_logit - log_normalizer
            if action_length < completion_ids.shape[1]:
                row_log_probs = functional.pad(
                    row_log_probs,
                    (0, completion_ids.shape[1] - action_length),
                    value=0.0,
                )
            rows.append(row_log_probs)
        result = torch.cat(rows, dim=0)
    return result if with_grad else result.detach()


def score_completions(
    tokenizer: Any,
    reward_model: Any,
    prompts: list[list[dict[str, str]]],
    completion_texts: list[str],
    device: Any,
    max_reward_tokens: int,
) -> Any:
    import torch

    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    encoded = []
    for prompt, completion in zip(prompts, completion_texts, strict=True):
        messages = [*prompt, {"role": "assistant", "content": completion}]
        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
        )
        token_ids = normalize_token_ids(ids)
        if len(token_ids) > max_reward_tokens:
            raise ValueError(
                f"RM input has {len(token_ids)} tokens above --max-reward-tokens={max_reward_tokens}; "
                "shorten the prompt or completion budget instead of truncating silently."
            )
        encoded.append({"input_ids": token_ids})
    batch = tokenizer.pad(encoded, padding=True, return_tensors="pt")
    tokenizer.padding_side = old_padding_side
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        scores = reward_model(**batch).logits[:, 0].float()
    return scores.detach()


def masked_mean(values: Any, mask: Any) -> Any:
    return (values * mask).sum() / mask.sum().clamp(min=1)


def normalize_advantages(advantages: Any, mask: Any) -> tuple[Any, float, float]:
    import torch

    valid = advantages[mask]
    if valid.numel() < 2:
        raise ValueError("Global advantage normalization needs at least two generated action tokens")
    mean = valid.mean()
    std = valid.std(unbiased=False)
    if not torch.isfinite(std) or std.item() < 1e-6:
        raise ValueError(
            "Global advantage standard deviation is effectively zero; this batch has no usable reward signal."
        )
    normalized = ((advantages - mean) / std).masked_fill(~mask, 0.0)
    return normalized.detach(), float(mean.item()), float(std.item())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--reward-model-dir", type=Path, required=True)
    parser.add_argument("--reward-run-manifest", type=Path, required=True)
    parser.add_argument("--reward-audit", type=Path, required=True)
    parser.add_argument("--rm-admission", type=Path)
    parser.add_argument(
        "--feedback-source",
        choices=("human_preference", "ai_preference"),
        default="human_preference",
        help="Select the isolated feedback branch used to train this Reward Model.",
    )
    parser.add_argument(
        "--policy-origin", choices=("external_general_instruct", "project_sft"), required=True
    )
    parser.add_argument("--policy-model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--policy-model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--policy-report", type=Path)
    parser.add_argument("--policy-adapter-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--rollout-batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--optimization-epochs", type=int, default=2)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--max-reward-tokens", type=int, default=1536)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=25014)
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()

    prompts_path = outside_repository(args.prompts, "Prompt JSONL")
    prompt_manifest_path = outside_repository(args.prompt_manifest, "Prompt manifest")
    reward_dir = outside_repository(args.reward_model_dir, "Reward Model directory")
    reward_manifest_path = outside_repository(args.reward_run_manifest, "Reward run manifest")
    reward_audit_path = outside_repository(args.reward_audit, "Reward audit report")
    output_dir = outside_repository(args.output_dir, "REINFORCE++ output directory")
    required_files = (prompts_path, prompt_manifest_path, reward_manifest_path, reward_audit_path)
    if not all(path.is_file() for path in required_files) or not reward_dir.is_dir():
        raise FileNotFoundError("Prompt pool, Reward Model, run manifest, and audit report must exist")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output directory: {output_dir}")
    if args.max_steps < 1 or args.rollout_batch_size < 2 or args.optimization_epochs < 1:
        raise ValueError("Steps, rollout batch, and optimization epochs are too small")
    if args.group_size < 1 or args.rollout_batch_size % args.group_size:
        raise ValueError("rollout-batch-size must be divisible by group-size")
    if args.method == "reinforce_pp" and args.group_size != 1:
        raise ValueError("The REINFORCE++ branch in this chapter uses one response per prompt")
    if args.method == "reinforce_pp_baseline" and args.group_size < 2:
        raise ValueError("REINFORCE++-baseline requires at least two responses per prompt")
    if args.max_prompt_tokens < 1 or args.max_completion_length < 1 or args.max_reward_tokens < 1:
        raise ValueError("Token limits must be positive")
    if args.learning_rate <= 0 or args.beta < 0 or not 0 < args.clip_epsilon < 1:
        raise ValueError("Invalid learning rate, KL coefficient, or PPO clip epsilon")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError("Sampling temperature and top-p must be positive and at most one")
    if args.lora_r < 1 or args.lora_alpha < 1 or args.max_grad_norm <= 0:
        raise ValueError("LoRA dimensions and gradient norm must be positive")

    prompt_manifest = json.loads(prompt_manifest_path.read_text(encoding="utf-8"))
    reward_manifest = json.loads(reward_manifest_path.read_text(encoding="utf-8"))
    reward_audit = json.loads(reward_audit_path.read_text(encoding="utf-8"))
    if prompt_manifest.get("schema_version") != "rloo-prompt-pool-v0.1":
        raise ValueError("Use the hash-bound conversational prompt pool prepared by prepare_rloo_prompt_pool.py")
    if prompt_manifest.get("status") != "prepared_prompt_only_rollout_pool":
        raise ValueError("Prompt pool is not in a prepared state")
    if prompt_manifest.get("target_mode") != TARGET_MODE or prompt_manifest.get("source_split") != "train":
        raise ValueError("Online policy updates accept only assistant-response prompts from the RM train split")
    if prompt_manifest.get("feedback_source") != args.feedback_source:
        raise ValueError("Prompt-pool feedback source differs from --feedback-source")
    if prompt_manifest.get("prompt_jsonl_sha256") != sha256_file(prompts_path):
        raise ValueError("Prompt JSONL hash does not match its manifest")
    if prompt_manifest.get("policy_tokenizer_model_id") != args.policy_model_id:
        raise ValueError("Prompt tokenizer model ID differs from the policy model")
    if prompt_manifest.get("policy_tokenizer_revision") != args.policy_model_revision:
        raise ValueError("Prompt tokenizer revision differs from the policy model")
    prompt_rows = validate_prompts(read_jsonl(prompts_path))
    if prompt_manifest.get("unique_prompts") != len(prompt_rows):
        raise ValueError("Prompt JSONL row count differs from the prompt-pool manifest")
    if prompt_manifest.get("challenge_family_count", 0) < 2:
        raise ValueError("Prompt pool must cover at least two independent challenge families")
    prompts_per_update = args.rollout_batch_size // args.group_size
    if len(prompt_rows) < prompts_per_update:
        raise ValueError("Prompt pool has fewer unique prompts than one rollout batch requires")
    prompt_pilot = prompt_manifest.get("pilot_only") is True

    if reward_manifest.get("schema_version") != "reward-model-run-v0.2":
        raise ValueError("Unsupported Reward Model run manifest")
    if reward_manifest.get("status") != "training_completed":
        raise ValueError("Reward Model has no completed training run")
    if reward_manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("Reward Model target mode is incompatible with assistant-response policy training")
    if reward_manifest.get("feedback_source") != args.feedback_source:
        raise ValueError("Reward Model feedback source differs from --feedback-source")
    if reward_manifest.get("initial_model_id") != args.policy_model_id:
        raise ValueError("Reward Model and policy must use the same base model ID")
    if reward_manifest.get("initial_model_revision") != args.policy_model_revision:
        raise ValueError("Reward Model and policy must use the same base model revision")
    if prompt_manifest.get("source_train_data_sha256") != reward_manifest.get("training_data_sha256"):
        raise ValueError("Prompt pool was not built from the Reward Model's exact train split")
    if prompt_manifest.get("source_reward_dataset_manifest_sha256") != reward_manifest.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("Prompt pool and Reward Model use different dataset manifests")
    verify_artifact_inventory(reward_dir, reward_manifest.get("final_model_artifacts"))
    if reward_audit.get("schema_version") != "reward-model-audit-v0.3":
        raise ValueError("Unsupported Reward Model audit report")
    reward_manifest_hash = sha256_file(reward_manifest_path)
    audit_hash = sha256_file(reward_audit_path)
    audit_split = reward_audit.get("evaluation_split")
    expected_independence_status = (
        "validation_data_hash_match"
        if audit_split == "validation"
        else "challenge_families_disjoint"
        if audit_split in {"frozen-holdout", "external"}
        else None
    )
    independence_check = reward_audit.get("independence_check")
    if (
        expected_independence_status is None
        or not isinstance(independence_check, dict)
        or independence_check.get("status") != expected_independence_status
    ):
        raise ValueError("Reward audit lacks the split-independence evidence required for REINFORCE++ admission")
    rm_pilot = reward_manifest.get("promotion_eligible") is not True
    audit_feedback_source = validate_reward_audit_evaluation_source(reward_audit, audit_split)
    if args.feedback_source == "ai_preference" and audit_feedback_source != "human_preference":
        if not (rm_pilot and audit_split == "validation"):
            raise ValueError("AI-feedback Reward Models require human preference evaluation before promotion")
    if audit_split not in {"frozen-holdout", "external"} and not (
        (prompt_pilot or rm_pilot) and audit_split == "validation"
    ):
        raise ValueError("A promotable run requires a frozen-holdout or external Reward Model audit")
    if reward_audit.get("training_run_manifest_sha256") != reward_manifest_hash:
        raise ValueError("Reward audit was produced from a different training run manifest")
    if reward_audit.get("base_model_id") != args.policy_model_id:
        raise ValueError("Reward audit base model ID does not match the policy")
    if reward_audit.get("base_model_revision") != args.policy_model_revision:
        raise ValueError("Reward audit base revision does not match the policy")
    rm_config_path = reward_dir / "config.json"
    if not rm_config_path.is_file():
        rm_config_path = reward_dir / "adapter_config.json"
    if not rm_config_path.is_file() or reward_audit.get("reward_model_config_sha256") != sha256_file(
        rm_config_path
    ):
        raise ValueError("Reward audit does not describe the current Reward Model configuration")
    if reward_audit.get("tokenizer_chat_template_sha256") != prompt_manifest.get(
        "tokenizer_chat_template_sha256"
    ):
        raise ValueError("Reward audit and prompt pool use different chat templates")

    pilot_only = prompt_pilot or rm_pilot
    admission: dict[str, Any] | None = None
    admission_hash = None
    if pilot_only:
        if not args.allow_pilot:
            raise ValueError("Pilot-only inputs require --allow-pilot and can never be promoted")
        if args.rm_admission is not None:
            raise ValueError("Pilot-only runs cannot use a promotion admission sidecar")
    else:
        if args.rm_admission is None:
            raise ValueError("A method-specific human RM admission sidecar is required before training")
        admission_path = outside_repository(args.rm_admission, "REINFORCE++ RM admission sidecar")
        if not admission_path.is_file():
            raise FileNotFoundError(admission_path)
        admission = validate_admission(
            admission_path,
            args.method,
            reward_manifest_hash,
            audit_hash,
            sha256_file(prompt_manifest_path),
            args.feedback_source,
            audit_feedback_source,
        )
        admission_hash = sha256_file(admission_path)

    policy_report_hash = None
    policy_adapter_hash = None
    policy_adapter_path: Path | None = None
    if args.policy_origin == "project_sft":
        if args.policy_report is None or args.policy_adapter_dir is None:
            raise ValueError("project_sft requires --policy-report and --policy-adapter-dir")
        policy_report_path = outside_repository(args.policy_report, "Project SFT run report")
        policy_adapter_path = outside_repository(args.policy_adapter_dir, "Project SFT adapter")
        if not policy_report_path.is_file() or not policy_adapter_path.is_dir():
            raise FileNotFoundError("Project SFT report and adapter directory must exist")
        policy_report = json.loads(policy_report_path.read_text(encoding="utf-8"))
        if policy_report.get("status") != "trained_and_scored":
            raise ValueError("Project SFT report must describe a completed supervised run")
        if policy_report.get("target_mode") != TARGET_MODE:
            raise ValueError("Only assistant_behavioral_response SFT can initialize this policy branch")
        model_info = policy_report.get("model", {})
        if model_info.get("base_model_name_or_path") != args.policy_model_id:
            raise ValueError("Project SFT and Reward Model use different base model IDs")
        if model_info.get("base_revision") != args.policy_model_revision:
            raise ValueError("Project SFT and Reward Model use different base revisions")
        adapter_config_path = policy_adapter_path / "adapter_config.json"
        lineage_path = policy_adapter_path / "adapter_run_config.json"
        if not adapter_config_path.is_file() or not lineage_path.is_file():
            raise ValueError("Project SFT branch requires a response-SFT LoRA adapter with lineage metadata")
        expected_adapter_hash = policy_report.get("artifacts", {}).get("checkpoint_or_adapter_sha256")
        if not isinstance(expected_adapter_hash, str) or tree_sha256(policy_adapter_path) != expected_adapter_hash:
            raise ValueError("Project SFT adapter files do not match the run report hash")
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if adapter_config.get("base_model_name_or_path") != args.policy_model_id:
            raise ValueError("SFT adapter base model ID differs from the configured policy")
        if (
            lineage.get("target_mode") != TARGET_MODE
            or lineage.get("base_model_name_or_path") != args.policy_model_id
            or lineage.get("base_revision") != args.policy_model_revision
        ):
            raise ValueError("SFT adapter lineage does not match the response policy and revision")
        policy_report_hash = sha256_file(policy_report_path)
        policy_adapter_hash = expected_adapter_hash
    elif args.policy_report is not None or args.policy_adapter_dir is not None:
        raise ValueError("Do not pass project SFT artifacts to the external general Instruct branch")

    mismatched = {
        name: {"expected": expected, "found": importlib.metadata.version(name)}
        for name, expected in EXPECTED_VERSIONS.items()
        if importlib.metadata.version(name) != expected
    }
    if mismatched:
        raise RuntimeError(f"Installed packages do not match requirements-reinforce-pp.txt: {mismatched}")

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This reference runner requires exactly one visible CUDA GPU")
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dtype = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        args.policy_model_id,
        revision=args.policy_model_revision,
        trust_remote_code=False,
        padding_side="left",
    )
    if not tokenizer.chat_template:
        raise ValueError("Policy tokenizer has no chat template")
    template_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    if template_hash != prompt_manifest.get("tokenizer_chat_template_sha256"):
        raise ValueError("Loaded policy chat template differs from the prepared prompt pool")
    if template_hash != reward_audit.get("tokenizer_chat_template_sha256"):
        raise ValueError("Loaded policy chat template differs from the Reward Model audit")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    policy_base = AutoModelForCausalLM.from_pretrained(
        args.policy_model_id,
        revision=args.policy_model_revision,
        dtype=dtype,
        trust_remote_code=False,
    )
    if policy_adapter_path is not None:
        policy = PeftModel.from_pretrained(policy_base, policy_adapter_path, is_trainable=True)
        reference_base = AutoModelForCausalLM.from_pretrained(
            args.policy_model_id,
            revision=args.policy_model_revision,
            dtype=dtype,
            trust_remote_code=False,
        )
        reference_policy = PeftModel.from_pretrained(
            reference_base,
            policy_adapter_path,
            is_trainable=False,
        )
        reference_description = "frozen_copy_of_initial_response_sft_lora_adapter"
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
        )
        policy = get_peft_model(policy_base, lora_config)
        reference_policy = AutoModelForCausalLM.from_pretrained(
            args.policy_model_id,
            revision=args.policy_model_revision,
            dtype=dtype,
            trust_remote_code=False,
        )
        reference_description = "frozen_base_model_without_new_policy_adapter"
    policy.to(device)
    reference_policy.to(device).eval()
    policy.config.pad_token_id = tokenizer.pad_token_id
    reference_policy.config.pad_token_id = tokenizer.pad_token_id
    policy.config.use_cache = False
    reference_policy.config.use_cache = False
    trainable_parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("Policy has no trainable LoRA parameters")
    for parameter in reference_policy.parameters():
        parameter.requires_grad_(False)

    if (reward_dir / "adapter_config.json").is_file():
        reward_base = AutoModelForSequenceClassification.from_pretrained(
            args.policy_model_id,
            revision=args.policy_model_revision,
            num_labels=1,
            dtype=dtype,
            trust_remote_code=False,
        )
        reward_model = PeftModel.from_pretrained(reward_base, reward_dir, is_trainable=False)
        reward_model = reward_model.merge_and_unload()
    else:
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            reward_dir,
            num_labels=1,
            dtype=dtype,
            trust_remote_code=False,
        )
    if getattr(reward_model.config, "num_labels", None) != 1:
        raise ValueError("Reward Model must return one scalar score per conversation")
    reward_model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(reward_model.config, "get_text_config"):
        reward_model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    for parameter in reward_model.parameters():
        parameter.requires_grad_(False)
    reward_model.to(device).eval()

    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=0.01)
    output_dir.mkdir(parents=True, exist_ok=False)
    run_manifest: dict[str, Any] = {
        "schema_version": "reinforce-pp-run-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "preflight_passed_training_not_started",
        "method": args.method,
        "target_mode": TARGET_MODE,
        "reward_feedback_source": args.feedback_source,
        "reward_evaluation_feedback_source": audit_feedback_source,
        "policy_origin": args.policy_origin,
        "policy_model_id": args.policy_model_id,
        "policy_model_revision": args.policy_model_revision,
        "policy_report_sha256": policy_report_hash,
        "policy_adapter_tree_sha256": policy_adapter_hash,
        "reward_model_run_manifest_sha256": reward_manifest_hash,
        "reward_model_audit_sha256": audit_hash,
        "prompt_manifest_sha256": sha256_file(prompt_manifest_path),
        "prompt_jsonl_sha256": sha256_file(prompts_path),
        "rm_admission_sha256": admission_hash,
        "rm_admission_decision": admission.get("decision") if admission else "pilot_only",
        "pilot_only": pilot_only,
        "promotion_eligible": not pilot_only,
        "configuration": {
            "max_steps": args.max_steps,
            "rollout_batch_size": args.rollout_batch_size,
            "group_size": args.group_size,
            "prompts_per_update": prompts_per_update,
            "optimization_epochs": args.optimization_epochs,
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_completion_length": args.max_completion_length,
            "max_reward_tokens": args.max_reward_tokens,
            "learning_rate": args.learning_rate,
            "weight_decay": 0.01,
            "beta": args.beta,
            "clip_epsilon": args.clip_epsilon,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "advantage_normalization": "global_valid_action_tokens",
            "kl_design": "k1_reward_shaping" if args.method == "reinforce_pp" else "k2_separate_loss",
            "reference_policy": reference_description,
            "policy_update": "all_linear_lora",
            "seed": args.seed,
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in (*EXPECTED_VERSIONS.keys(), "torch")
        },
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
        },
        "prompt_rows": len(prompt_rows),
        "prompt_challenge_families": prompt_manifest.get("challenge_family_ids", []),
        "output_directory": str(output_dir),
        "interpretation_boundary": (
            "A short critic-free policy-gradient run and an increase in its training Reward Model score "
            "do not establish better customer-support behavior. Promotion requires independent behavior evaluation."
        ),
    }
    write_json(output_dir / "run-manifest.json", run_manifest)

    try:
        metrics: list[dict[str, Any]] = []
        started = time.perf_counter()
        policy.eval()
        for step in range(1, args.max_steps + 1):
            selected_indices = random.sample(range(len(prompt_rows)), prompts_per_update)
            selected_prompts = [prompt_rows[index]["prompt"] for index in selected_indices]
            sampled_prompts = [prompt for prompt in selected_prompts for _ in range(args.group_size)]
            prompt_batch = encode_prompt_batch(
                tokenizer,
                sampled_prompts,
                device,
                max_prompt_tokens=args.max_prompt_tokens,
            )
            prompt_ids = prompt_batch["input_ids"]
            prompt_mask = prompt_batch["attention_mask"]
            generated_rows = []
            with torch.no_grad():
                for row in range(prompt_ids.shape[0]):
                    unpadded_prompt = prompt_ids[row][prompt_mask[row].bool()].unsqueeze(0)
                    generated = policy.generate(
                        input_ids=unpadded_prompt,
                        attention_mask=torch.ones_like(unpadded_prompt),
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_new_tokens=args.max_completion_length,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                    generated_rows.append(generated[0, unpadded_prompt.shape[1] :])
            completion_width = max(int(row.shape[0]) for row in generated_rows)
            completion_ids = torch.full(
                (len(generated_rows), completion_width),
                tokenizer.pad_token_id,
                dtype=torch.long,
                device=device,
            )
            for row, generated_ids in enumerate(generated_rows):
                completion_ids[row, : generated_ids.shape[0]] = generated_ids
            action_mask = completion_mask(completion_ids, tokenizer.eos_token_id)
            if (action_mask.sum(dim=1) == 0).any():
                raise ValueError("Generation produced an empty completion")
            action_mask = action_mask.bool()
            completion_texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
            rewards = score_completions(
                tokenizer,
                reward_model,
                sampled_prompts,
                completion_texts,
                device,
                args.max_reward_tokens,
            )

            old_log_probs = token_log_probabilities(
                policy, prompt_ids, prompt_mask, completion_ids, action_mask, with_grad=False
            )
            reference_log_probs = token_log_probabilities(
                reference_policy, prompt_ids, prompt_mask, completion_ids, action_mask, with_grad=False
            )
            if args.method == "reinforce_pp":
                token_rewards = -args.beta * (old_log_probs - reference_log_probs)
                token_rewards = token_rewards.masked_fill(~action_mask, 0.0)
                for row in range(len(rewards)):
                    last_action = int(action_mask[row].sum().item()) - 1
                    token_rewards[row, last_action] += rewards[row]
                advantages = torch.flip(
                    torch.cumsum(torch.flip(token_rewards, dims=(1,)), dim=1), dims=(1,)
                )
            else:
                grouped_rewards = rewards.reshape(prompts_per_update, args.group_size)
                centered_rewards = grouped_rewards - grouped_rewards.mean(dim=1, keepdim=True)
                sequence_advantages = centered_rewards.reshape(-1)
                advantages = sequence_advantages[:, None].expand_as(completion_ids).clone()
                advantages = advantages.masked_fill(~action_mask, 0.0)
            normalized_advantages, raw_adv_mean, raw_adv_std = normalize_advantages(advantages, action_mask)

            epoch_metrics: list[dict[str, float]] = []
            for epoch in range(1, args.optimization_epochs + 1):
                current_log_probs = token_log_probabilities(
                    policy, prompt_ids, prompt_mask, completion_ids, action_mask, with_grad=True
                )
                ratio = torch.exp(current_log_probs - old_log_probs)
                unclipped = ratio * normalized_advantages
                clipped = ratio.clamp(1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon) * normalized_advantages
                policy_objective = torch.minimum(unclipped, clipped)
                policy_loss = -masked_mean(policy_objective, action_mask)
                k2_kl_loss = torch.zeros((), device=device, dtype=torch.float32)
                if args.method == "reinforce_pp_baseline":
                    k2_kl_loss = masked_mean(
                        0.5 * (current_log_probs - reference_log_probs).pow(2), action_mask
                    )
                    loss = policy_loss + args.beta * k2_kl_loss
                else:
                    loss = policy_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, args.max_grad_norm)
                optimizer.step()
                epoch_metrics.append(
                    {
                        "policy_loss": float(policy_loss.detach().item()),
                        "k2_kl_loss": float(k2_kl_loss.detach().item()),
                        "total_loss": float(loss.detach().item()),
                        "clip_fraction": float(
                            (((ratio.detach() - 1.0).abs() > args.clip_epsilon) & action_mask)
                            .sum()
                            .item()
                            / action_mask.sum().item()
                        ),
                        "gradient_norm": float(grad_norm.detach().item()),
                    }
                )

            step_metrics = {
                "step": step,
                "unique_prompts": prompts_per_update,
                "sampled_responses": len(sampled_prompts),
                "reward_mean": float(rewards.mean().item()),
                "reward_std": float(rewards.std(unbiased=False).item()),
                "group_centered_reward_std": float(
                    (rewards.reshape(prompts_per_update, args.group_size)
                     - rewards.reshape(prompts_per_update, args.group_size).mean(dim=1, keepdim=True))
                    .std(unbiased=False)
                    .item()
                ),
                "sampled_k1_kl_mean": float(masked_mean(old_log_probs - reference_log_probs, action_mask).item()),
                "advantage_raw_mean": raw_adv_mean,
                "advantage_raw_std": raw_adv_std,
                "mean_completion_tokens": float(action_mask.sum(dim=1).float().mean().item()),
                "eos_fraction": float(
                    (completion_ids.eq(tokenizer.eos_token_id) & action_mask).any(dim=1).float().mean().item()
                ) if tokenizer.eos_token_id is not None else None,
                "truncation_fraction": float(
                    (action_mask.sum(dim=1) == args.max_completion_length).float().mean().item()
                ),
                "optimization_epochs": epoch_metrics,
            }
            metrics.append(step_metrics)
            run_manifest["training_metrics"] = metrics
            write_json(output_dir / "run-manifest.json", run_manifest)
            print(json.dumps(step_metrics, ensure_ascii=False, sort_keys=True))

        training_seconds = round(time.perf_counter() - started, 3)
        final_dir = output_dir / "final_policy"
        policy.save_pretrained(final_dir, safe_serialization=True)
        tokenizer.save_pretrained(final_dir)
        write_json(
            final_dir / "reinforce_pp_adapter_run_config.json",
            {
                "schema_version": "reinforce-pp-policy-adapter-v0.1",
                "method": args.method,
                "target_mode": TARGET_MODE,
                "base_model_name_or_path": args.policy_model_id,
                "base_revision": args.policy_model_revision,
                "parent_policy_origin": args.policy_origin,
                "parent_policy_report_sha256": policy_report_hash,
                "parent_policy_adapter_tree_sha256": policy_adapter_hash,
                "reward_model_run_manifest_sha256": reward_manifest_hash,
                "reward_model_audit_sha256": audit_hash,
                "prompt_manifest_sha256": run_manifest["prompt_manifest_sha256"],
                "rm_admission_sha256": admission_hash,
                "configuration": run_manifest["configuration"],
            },
        )
        run_manifest["status"] = "training_completed"
        run_manifest["training_seconds"] = training_seconds
        run_manifest["final_policy_dir"] = str(final_dir)
        run_manifest["final_policy_artifacts"] = artifact_inventory(final_dir)
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
        print(
            json.dumps(
                {
                    "status": run_manifest["status"],
                    "method": args.method,
                    "training_seconds": training_seconds,
                    "final_policy_dir": str(final_dir),
                    "manifest": str(output_dir / "run-manifest.json"),
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as error:
        run_manifest["status"] = "training_failed"
        run_manifest["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback_tail": traceback.format_exc().splitlines()[-30:],
        }
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
