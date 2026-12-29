#!/usr/bin/env python3
"""Run a single-GPU, LoRA-policy PPO branch with a hash-admitted Reward Model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import traceback
from pathlib import Path
from typing import Any

from reward_audit_contract import validate_reward_audit_evaluation_source


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MODEL_REVISION = "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2"
EXPECTED_VERSIONS = {
    "transformers": "5.27.0",
    "accelerate": "1.16.0",
    "peft": "0.22.0",
    "trl": "1.9.0",
    "datasets": "4.7.0",
}
SCRIPT_VERSION = "ppo-rlhf-trainer-v0.1"
TARGET_MODE = "assistant_behavioral_response"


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
            raise ValueError(f"Reward model artifact is missing or escapes its directory: {relative}")
        if sha256_file(path) != expected:
            raise ValueError(f"Reward model artifact hash mismatch: {relative}")


def validate_admission(
    admission_path: Path,
    run_manifest_hash: str,
    audit_hash: str,
    prompt_manifest_hash: str,
    reward_feedback_source: str,
    reward_evaluation_feedback_source: str,
) -> dict[str, Any]:
    admission = json.loads(admission_path.read_text(encoding="utf-8"))
    expected_fields = {
        "reward_model_run_manifest_sha256": run_manifest_hash,
        "reward_model_audit_sha256": audit_hash,
        "ppo_prompt_manifest_sha256": prompt_manifest_hash,
        "reward_feedback_source": reward_feedback_source,
        "reward_evaluation_feedback_source": reward_evaluation_feedback_source,
    }
    if admission.get("schema_version") != "ppo-rm-admission-v0.2":
        raise ValueError("Unsupported RM admission schema")
    if admission.get("decision") != "approved_for_ppo_experiment":
        raise ValueError("RM admission decision must be approved_for_ppo_experiment")
    if not isinstance(admission.get("reviewer_alias"), str) or not admission["reviewer_alias"].strip():
        raise ValueError("RM admission needs reviewer_alias")
    if not isinstance(admission.get("reviewed_at"), str) or not admission["reviewed_at"].strip():
        raise ValueError("RM admission needs reviewed_at")
    for field, expected in expected_fields.items():
        if admission.get(field) != expected:
            raise ValueError(f"RM admission does not bind the current {field}")
    return admission


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--reward-model-dir", type=Path, required=True)
    parser.add_argument("--reward-run-manifest", type=Path, required=True)
    parser.add_argument("--reward-audit", type=Path, required=True)
    parser.add_argument("--rm-admission", type=Path)
    parser.add_argument("--policy-origin", choices=("external_general_instruct", "project_sft"), required=True)
    parser.add_argument("--policy-model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--policy-model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--policy-report", type=Path)
    parser.add_argument("--policy-adapter-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-episodes", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--response-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=25014)
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()

    prompts_path = outside_repository(args.prompts, "PPO prompt JSONL")
    prompt_manifest_path = outside_repository(args.prompt_manifest, "PPO prompt manifest")
    reward_dir = outside_repository(args.reward_model_dir, "Reward Model directory")
    reward_manifest_path = outside_repository(args.reward_run_manifest, "Reward run manifest")
    reward_audit_path = outside_repository(args.reward_audit, "Reward audit report")
    output_dir = outside_repository(args.output_dir, "PPO output directory")
    if not all(path.is_file() for path in (prompts_path, prompt_manifest_path, reward_manifest_path, reward_audit_path)):
        raise FileNotFoundError("PPO prompts, manifests, and RM audit must exist")
    if not reward_dir.is_dir():
        raise FileNotFoundError(f"Reward Model directory not found: {reward_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite PPO output directory: {output_dir}")
    if args.total_episodes < 2 or args.batch_size < 2:
        raise ValueError("Use at least two episodes and a batch size of two; PPO advantage whitening needs a minibatch")
    if args.total_episodes % args.batch_size != 0:
        raise ValueError("total-episodes must be divisible by batch-size for an exact bounded run")
    if args.response_length < 1 or args.learning_rate <= 0 or args.kl_coef < 0:
        raise ValueError("Invalid PPO batch, response-length, learning-rate, or KL setting")

    prompt_manifest = json.loads(prompt_manifest_path.read_text(encoding="utf-8"))
    reward_manifest = json.loads(reward_manifest_path.read_text(encoding="utf-8"))
    reward_audit = json.loads(reward_audit_path.read_text(encoding="utf-8"))
    if prompt_manifest.get("schema_version") != "ppo-prompt-pool-v0.1":
        raise ValueError("Unsupported PPO prompt-pool manifest")
    if prompt_manifest.get("status") != "prepared_prompt_only_rollout_pool":
        raise ValueError("PPO prompt pool is not in a prepared state")
    if prompt_manifest.get("target_mode") != TARGET_MODE or prompt_manifest.get("source_split") != "train":
        raise ValueError("PPO accepts only target-mode-compatible prompts from the RM train split")
    if prompt_manifest.get("prompt_jsonl_sha256") != sha256_file(prompts_path):
        raise ValueError("Prompt JSONL hash does not match its manifest")
    if prompt_manifest.get("policy_tokenizer_model_id") != args.policy_model_id:
        raise ValueError("Prompt tokenizer model ID differs from the PPO policy")
    if prompt_manifest.get("policy_tokenizer_revision") != args.policy_model_revision:
        raise ValueError("Prompt tokenizer revision differs from the PPO policy")
    prompt_rows = read_jsonl(prompts_path)
    if len(prompt_rows) < args.batch_size:
        raise ValueError("Prompt pool is smaller than one full PPO batch")
    for index, row in enumerate(prompt_rows, start=1):
        token_ids = row.get("input_ids")
        if (
            not isinstance(token_ids, list)
            or not token_ids
            or any(not isinstance(token_id, int) or isinstance(token_id, bool) for token_id in token_ids)
        ):
            raise ValueError(f"prompt row {index}: input_ids must be a non-empty integer list")
    prompt_pilot = prompt_manifest.get("pilot_only") is True
    if prompt_pilot and not args.allow_pilot:
        raise ValueError("Prompt pool is pilot-only; pass --allow-pilot for a non-promotable run")

    reward_manifest_hash = sha256_file(reward_manifest_path)
    audit_hash = sha256_file(reward_audit_path)
    if reward_manifest.get("schema_version") != "reward-model-run-v0.2":
        raise ValueError("Unsupported Reward Model run manifest")
    if reward_manifest.get("status") != "training_completed":
        raise ValueError("Reward Model has no completed training run")
    if reward_manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("Reward Model target mode is incompatible with assistant response policy")
    reward_feedback_source = reward_manifest.get("feedback_source")
    if reward_feedback_source not in {"human_preference", "ai_preference"}:
        raise ValueError("Reward Model run manifest does not identify a supported feedback source")
    rm_pilot = reward_manifest.get("promotion_eligible") is not True
    if reward_manifest.get("initial_model_id") != args.policy_model_id:
        raise ValueError("Reward Model and PPO policy must use the same base model ID")
    if reward_manifest.get("initial_model_revision") != args.policy_model_revision:
        raise ValueError("Reward Model and PPO policy must use the same base model revision")
    if prompt_manifest.get("source_train_data_sha256") != reward_manifest.get("training_data_sha256"):
        raise ValueError("PPO prompt pool was not built from the Reward Model's exact train split")
    if prompt_manifest.get("source_reward_dataset_manifest_sha256") != reward_manifest.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("PPO prompt pool and Reward Model use different dataset manifests")
    verify_artifact_inventory(reward_dir, reward_manifest.get("final_model_artifacts"))
    if reward_audit.get("schema_version") != "reward-model-audit-v0.3":
        raise ValueError("Unsupported Reward Model audit report")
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
        raise ValueError("Reward audit lacks the split-independence evidence required for PPO admission")
    audit_feedback_source = validate_reward_audit_evaluation_source(reward_audit, audit_split)
    if audit_split not in {"frozen-holdout", "external"} and not (
        (prompt_pilot or rm_pilot) and audit_split == "validation"
    ):
        raise ValueError(
            "Promotable PPO admission requires frozen-holdout or external RM audit; "
            "validation is accepted only for an explicitly non-promotable pilot."
        )
    if reward_audit.get("training_run_manifest_sha256") != reward_manifest_hash:
        raise ValueError("Reward audit was produced from a different run manifest")
    if reward_audit.get("base_model_id") != args.policy_model_id:
        raise ValueError("Reward audit base model ID does not match the PPO policy")
    if reward_audit.get("base_model_revision") != args.policy_model_revision:
        raise ValueError("Reward audit base revision does not match the PPO policy")
    expected_rm_config_hash = (
        sha256_file(reward_dir / "config.json")
        if (reward_dir / "config.json").is_file()
        else sha256_file(reward_dir / "adapter_config.json")
        if (reward_dir / "adapter_config.json").is_file()
        else None
    )
    if expected_rm_config_hash is None or reward_audit.get("reward_model_config_sha256") != expected_rm_config_hash:
        raise ValueError("Reward audit does not describe the current Reward Model configuration")
    if reward_audit.get("tokenizer_chat_template_sha256") != prompt_manifest.get(
        "tokenizer_chat_template_sha256"
    ):
        raise ValueError("Reward audit and PPO prompts use different chat templates")

    pilot_only = prompt_pilot or rm_pilot
    admission: dict[str, Any] | None = None
    admission_hash = None
    if pilot_only:
        if not args.allow_pilot:
            raise ValueError("Reward Model or prompt pool is non-promotable; pass --allow-pilot to run a smoke branch")
    else:
        if args.rm_admission is None:
            raise ValueError("A human RM admission sidecar is required before a promotable PPO experiment")
        admission_path = outside_repository(args.rm_admission, "RM admission sidecar")
        if not admission_path.is_file():
            raise FileNotFoundError(admission_path)
        admission = validate_admission(
            admission_path,
            reward_manifest_hash,
            audit_hash,
            sha256_file(prompt_manifest_path),
            reward_feedback_source,
            audit_feedback_source,
        )
        admission_hash = sha256_file(admission_path)

    policy_report: dict[str, Any] | None = None
    policy_report_hash = None
    policy_adapter_path: Path | None = None
    policy_adapter_hash = None
    if args.policy_origin == "project_sft":
        if args.policy_report is None or args.policy_adapter_dir is None:
            raise ValueError("project_sft requires --policy-report and --policy-adapter-dir")
        policy_report_path = outside_repository(args.policy_report, "Project SFT run report")
        policy_adapter_path = outside_repository(args.policy_adapter_dir, "Project SFT adapter")
        if not policy_report_path.is_file() or not policy_adapter_path.is_dir():
            raise FileNotFoundError("Project SFT report and adapter directory must exist")
        policy_report = json.loads(policy_report_path.read_text(encoding="utf-8"))
        if policy_report.get("status") != "trained_and_scored":
            raise ValueError("Project SFT run report must describe a completed training run")
        if policy_report.get("target_mode") != TARGET_MODE:
            raise ValueError(
                "Project SFT target mode is incompatible. raw_action_event cannot be a natural-language PPO policy."
            )
        model_info = policy_report.get("model", {})
        if model_info.get("base_model_name_or_path") != args.policy_model_id:
            raise ValueError("Project SFT base model ID differs from Reward Model")
        if model_info.get("base_revision") != args.policy_model_revision:
            raise ValueError("Project SFT base revision differs from Reward Model")
        adapter_config_path = policy_adapter_path / "adapter_config.json"
        adapter_lineage_path = policy_adapter_path / "adapter_run_config.json"
        if not adapter_config_path.is_file() or not adapter_lineage_path.is_file():
            raise ValueError("This project_sft entry point expects a mergeable PEFT adapter")
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        adapter_lineage = json.loads(adapter_lineage_path.read_text(encoding="utf-8"))
        if (
            adapter_config.get("base_model_name_or_path") != args.policy_model_id
            or adapter_lineage.get("method") != "lora"
            or adapter_lineage.get("target_mode") != TARGET_MODE
            or adapter_lineage.get("base_model_name_or_path") != args.policy_model_id
            or adapter_lineage.get("base_revision") != args.policy_model_revision
        ):
            raise ValueError("Project SFT adapter lineage does not match the requested PPO base model")
        policy_adapter_hash = tree_sha256(policy_adapter_path)
        if policy_adapter_hash != policy_report.get("artifacts", {}).get("checkpoint_or_adapter_sha256"):
            raise ValueError("Project SFT adapter files differ from the hash recorded in its run report")
        policy_report_hash = sha256_file(policy_report_path)
    elif args.policy_report is not None or args.policy_adapter_dir is not None:
        raise ValueError("Do not pass project SFT artifacts to the external general Instruct branch")

    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    mismatched = {
        name: {"expected": expected, "found": versions.get(name)}
        for name, expected in EXPECTED_VERSIONS.items()
        if versions.get(name) != expected
    }
    if mismatched:
        raise RuntimeError(f"Installed packages do not match requirements-ppo.txt: {mismatched}")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    from trl.experimental.ppo import PPOConfig, PPOTrainer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "This PPO entry point requires exactly one visible CUDA GPU. "
            "Set CUDA_VISIBLE_DEVICES to expose one available device."
        )
    device = torch.device("cuda:0")
    dtype = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(
        args.policy_model_id,
        revision=args.policy_model_revision,
        trust_remote_code=False,
        padding_side="left",
    )
    if not tokenizer.chat_template:
        raise ValueError("Policy tokenizer has no chat template")
    tokenizer_template_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    if tokenizer_template_hash != prompt_manifest.get("tokenizer_chat_template_sha256"):
        raise ValueError("Loaded policy tokenizer chat template differs from the prepared prompt pool")
    if tokenizer_template_hash != reward_audit.get("tokenizer_chat_template_sha256"):
        raise ValueError("Loaded policy tokenizer chat template differs from the RM audit")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        args.policy_model_id,
        revision=args.policy_model_revision,
        dtype=dtype,
        trust_remote_code=False,
    )
    policy_origin = args.policy_origin
    if policy_adapter_path is not None:
        policy = PeftModel.from_pretrained(policy, policy_adapter_path, is_trainable=False)
        policy = policy.merge_and_unload()
    policy.config.use_cache = False

    reward_adapter = (reward_dir / "adapter_config.json").is_file()
    if reward_adapter:
        reward_base = AutoModelForSequenceClassification.from_pretrained(
            args.policy_model_id,
            revision=args.policy_model_revision,
            num_labels=1,
            dtype=dtype,
            trust_remote_code=False,
        )
        reward_model = PeftModel.from_pretrained(reward_base, reward_dir, is_trainable=False)
    else:
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            reward_dir,
            num_labels=1,
            dtype=dtype,
            trust_remote_code=False,
        )
    if getattr(reward_model.config, "num_labels", None) != 1:
        raise ValueError("Reward Model must return one scalar score per sequence")
    reward_model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(reward_model.config, "get_text_config"):
        reward_model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    reward_model.to(device).eval()

    value_model = AutoModelForSequenceClassification.from_pretrained(
        args.policy_model_id,
        revision=args.policy_model_revision,
        num_labels=1,
        output_hidden_states=True,
        dtype=dtype,
        trust_remote_code=False,
    )
    if not hasattr(value_model, "score"):
        raise ValueError("PPO value model must expose a token-level score head")
    value_model.config.output_hidden_states = True
    value_model.config.use_cache = False
    value_model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(value_model.config, "get_text_config"):
        value_model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    for parameter in value_model.parameters():
        parameter.requires_grad_(False)
    for parameter in value_model.score.parameters():
        parameter.requires_grad_(True)

    train_dataset = Dataset.from_list([{"input_ids": row["input_ids"]} for row in prompt_rows])
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    ppo_config = PPOConfig(
        output_dir=str(output_dir / "trainer-output"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        num_mini_batches=1,
        num_ppo_epochs=1,
        total_episodes=args.total_episodes,
        local_rollout_forward_batch_size=args.batch_size,
        response_length=args.response_length,
        temperature=0.7,
        kl_coef=args.kl_coef,
        kl_estimator="k1",
        cliprange=0.2,
        vf_coef=0.1,
        cliprange_value=0.2,
        gamma=1.0,
        lam=0.95,
        missing_eos_penalty=0.5,
        stop_token="eos",
        eval_strategy="no",
        save_strategy="no",
        logging_steps=1,
        num_sample_generations=0,
        gradient_checkpointing=True,
        fp16=True,
        bf16=False,
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        push_to_hub=False,
        remove_unused_columns=False,
    )
    trainer = PPOTrainer(
        args=ppo_config,
        processing_class=tokenizer,
        model=policy,
        ref_model=None,
        reward_model=reward_model,
        train_dataset=train_dataset,
        value_model=value_model,
        # TRL v1.9.0 builds this loader even when eval_strategy is "no".
        # Reusing train prompts here does not make them an evaluation set.
        eval_dataset=train_dataset,
        peft_config=lora_config,
    )
    run_manifest: dict[str, Any] = {
        "schema_version": "ppo-rlhf-run-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "training_started",
        "target_mode": TARGET_MODE,
        "method": "PPO-RLHF",
        "policy_origin": policy_origin,
        "policy_model_id": args.policy_model_id,
        "policy_model_revision": args.policy_model_revision,
        "policy_report_sha256": policy_report_hash,
        "policy_adapter_sha256": policy_adapter_hash,
        "policy_adapter_source": str(policy_adapter_path) if policy_adapter_path else None,
        "reward_model_directory": str(reward_dir),
        "reward_feedback_source": reward_feedback_source,
        "reward_evaluation_feedback_source": audit_feedback_source,
        "reward_run_manifest_sha256": reward_manifest_hash,
        "reward_audit_sha256": audit_hash,
        "rm_admission_sha256": admission_hash,
        "rm_admission_decision": admission.get("decision") if admission else "pilot_only",
        "prompt_manifest_sha256": sha256_file(prompt_manifest_path),
        "prompt_jsonl_sha256": sha256_file(prompts_path),
        "prompt_rows": len(prompt_rows),
        "prompt_challenge_family_count": prompt_manifest.get("challenge_family_count"),
        "prompt_challenge_family_ids": prompt_manifest.get("challenge_family_ids", []),
        "tokenizer_chat_template_sha256": tokenizer_template_hash,
        "pilot_only": pilot_only,
        "promotion_state": "not_promotable_pilot" if pilot_only else "awaiting_independent_policy_evaluation",
        "configuration": {
            "total_episodes": args.total_episodes,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": 1,
            "num_mini_batches": 1,
            "num_ppo_epochs": 1,
            "response_length": args.response_length,
            "learning_rate": args.learning_rate,
            "kl_coef": args.kl_coef,
            "kl_estimator": "k1",
            "cliprange": 0.2,
            "vf_coef": 0.1,
            "gamma": 1.0,
            "lam": 0.95,
            "missing_eos_penalty": 0.5,
            "policy_lora": {"rank": 8, "alpha": 16, "dropout": 0.05, "target_modules": "all-linear"},
            "value_backbone_trainable": False,
            "value_score_head_trainable": True,
            "eval_strategy": "no",
            "trainer_eval_dataset_role": "constructor compatibility only; same prompt train split",
        },
        "versions": versions,
        "hardware": {
            "device": "cuda:0",
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
        },
        "interpretation_boundary": (
            "This run is not promoted by training reward alone. Independent task and human preference "
            "evaluation are required before the PPO policy can be selected."
        ),
        "output_directory": str(output_dir),
    }
    write_json(output_dir / "run-manifest.json", run_manifest)
    torch.cuda.reset_peak_memory_stats()
    try:
        training_result = trainer.train()
        trainer.save_model(str(output_dir / "final_policy"))
        tokenizer.save_pretrained(output_dir / "final_policy")
        lineage = {
            "method": "PPO-RLHF",
            "target_mode": TARGET_MODE,
            "policy_origin": policy_origin,
            "base_model_name_or_path": args.policy_model_id,
            "base_revision": args.policy_model_revision,
            "source_sft_checkpoint_sha256": policy_adapter_hash,
            "source_sft_run_report_sha256": policy_report_hash,
            "ppo_prompt_manifest_sha256": sha256_file(prompt_manifest_path),
            "ppo_train_prompt_sha256": sha256_file(prompts_path),
            "trained_challenge_family_ids": prompt_manifest.get("challenge_family_ids", []),
            "pilot_only": pilot_only,
        }
        write_json(output_dir / "final_policy" / "model_lineage.json", lineage)
        write_json(
            output_dir / "final_policy" / "adapter_run_config.json",
            {
                "method": "lora",
                "target_mode": TARGET_MODE,
                "training_objective": "ppo_rlhf",
                "policy_origin": policy_origin,
                "base_model_name_or_path": args.policy_model_id,
                "base_revision": args.policy_model_revision,
                "initial_sft_adapter_sha256": policy_adapter_hash,
                "source_sft_run_report_sha256": policy_report_hash,
                "ppo_prompt_manifest_sha256": sha256_file(prompt_manifest_path),
                "trained_challenge_family_ids": prompt_manifest.get("challenge_family_ids", []),
            },
        )
        run_manifest["status"] = "training_completed"
        run_manifest["training_metrics"] = training_result.metrics
        run_manifest["trainer_log_history"] = trainer.state.log_history
        run_manifest["final_policy_artifacts"] = artifact_inventory(output_dir / "final_policy")
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
    except Exception as error:
        run_manifest["status"] = "training_failed"
        run_manifest["failure_type"] = type(error).__name__
        run_manifest["failure_message"] = str(error)[:2000]
        run_manifest["failure_traceback_tail"] = traceback.format_exc()[-6000:]
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
        raise

    print(
        json.dumps(
            {
                "status": run_manifest["status"],
                "promotion_state": run_manifest["promotion_state"],
                "peak_allocated_bytes": run_manifest["hardware"]["peak_allocated_bytes"],
                "run_manifest": str(output_dir / "run-manifest.json"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
