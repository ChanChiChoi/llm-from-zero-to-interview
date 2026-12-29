#!/usr/bin/env python3
"""Run a single-GPU RLOO branch from a hash-admitted Reward Model and prompt pool."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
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
    "trl": "1.19.0",
    "datasets": "4.7.0",
}
SCRIPT_VERSION = "rloo-trainer-v0.1"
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
        "rloo_prompt_manifest_sha256": prompt_manifest_hash,
        "reward_feedback_source": reward_feedback_source,
        "reward_evaluation_feedback_source": reward_evaluation_feedback_source,
    }
    if admission.get("schema_version") != "rloo-rm-admission-v0.2":
        raise ValueError("Unsupported RLOO RM admission schema")
    if admission.get("decision") != "approved_for_rloo_experiment":
        raise ValueError("RM admission decision must be approved_for_rloo_experiment")
    if not isinstance(admission.get("reviewer_alias"), str) or not admission["reviewer_alias"].strip():
        raise ValueError("RLOO RM admission needs reviewer_alias")
    if not isinstance(admission.get("reviewed_at"), str) or not admission["reviewed_at"].strip():
        raise ValueError("RLOO RM admission needs reviewed_at")
    for field, expected in expected_fields.items():
        if admission.get(field) != expected:
            raise ValueError(f"RLOO RM admission does not bind the current {field}")
    return admission


def validate_prompts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("RLOO prompt pool is empty")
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
                raise ValueError(f"prompt row {index}: only system/developer/user text messages are accepted")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--reward-model-dir", type=Path, required=True)
    parser.add_argument("--reward-run-manifest", type=Path, required=True)
    parser.add_argument("--reward-audit", type=Path, required=True)
    parser.add_argument("--rm-admission", type=Path)
    parser.add_argument(
        "--policy-origin", choices=("external_general_instruct", "project_sft"), required=True
    )
    parser.add_argument("--policy-model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--policy-model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--policy-report", type=Path)
    parser.add_argument("--policy-adapter-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=25014)
    parser.add_argument("--allow-pilot", action="store_true")
    args = parser.parse_args()

    prompts_path = outside_repository(args.prompts, "RLOO prompt JSONL")
    prompt_manifest_path = outside_repository(args.prompt_manifest, "RLOO prompt manifest")
    reward_dir = outside_repository(args.reward_model_dir, "Reward Model directory")
    reward_manifest_path = outside_repository(args.reward_run_manifest, "Reward run manifest")
    reward_audit_path = outside_repository(args.reward_audit, "Reward audit report")
    output_dir = outside_repository(args.output_dir, "RLOO output directory")
    if not all(
        path.is_file()
        for path in (prompts_path, prompt_manifest_path, reward_manifest_path, reward_audit_path)
    ):
        raise FileNotFoundError("RLOO prompts, manifests, and RM audit must exist")
    if not reward_dir.is_dir():
        raise FileNotFoundError(f"Reward Model directory not found: {reward_dir}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite RLOO output directory: {output_dir}")
    if args.max_steps < 1 or args.num_generations < 2:
        raise ValueError("RLOO requires positive max-steps and at least two generations per prompt")
    if args.per_device_train_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and gradient accumulation must be positive")
    if args.max_completion_length < 1 or args.learning_rate <= 0 or args.beta < 0:
        raise ValueError("Invalid completion length, learning rate, or KL coefficient")

    prompt_manifest = json.loads(prompt_manifest_path.read_text(encoding="utf-8"))
    reward_manifest = json.loads(reward_manifest_path.read_text(encoding="utf-8"))
    reward_audit = json.loads(reward_audit_path.read_text(encoding="utf-8"))
    if prompt_manifest.get("schema_version") != "rloo-prompt-pool-v0.1":
        raise ValueError("Unsupported RLOO prompt-pool manifest")
    if prompt_manifest.get("status") != "prepared_prompt_only_rollout_pool":
        raise ValueError("RLOO prompt pool is not in a prepared state")
    if prompt_manifest.get("target_mode") != TARGET_MODE or prompt_manifest.get("source_split") != "train":
        raise ValueError("RLOO accepts only assistant-response prompts from the RM train split")
    reward_feedback_source = reward_manifest.get("feedback_source")
    if reward_feedback_source not in {"human_preference", "ai_preference"}:
        raise ValueError("Reward Model run manifest has an unsupported feedback source")
    if prompt_manifest.get("feedback_source") != reward_feedback_source:
        raise ValueError("RLOO prompt pool and Reward Model must preserve the same feedback source")
    if prompt_manifest.get("prompt_jsonl_sha256") != sha256_file(prompts_path):
        raise ValueError("Prompt JSONL hash does not match its manifest")
    if prompt_manifest.get("policy_tokenizer_model_id") != args.policy_model_id:
        raise ValueError("Prompt tokenizer model ID differs from the RLOO policy")
    if prompt_manifest.get("policy_tokenizer_revision") != args.policy_model_revision:
        raise ValueError("Prompt tokenizer revision differs from the RLOO policy")
    prompt_rows = validate_prompts(read_jsonl(prompts_path))
    prompts_per_update = (
        args.per_device_train_batch_size * args.gradient_accumulation_steps // args.num_generations
    )
    effective_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps
    if effective_batch % args.num_generations:
        raise ValueError("Effective batch size must be divisible by num-generations")
    required_prompts = prompts_per_update * args.max_steps
    if len(prompt_rows) < required_prompts:
        raise ValueError(
            f"Prompt pool has {len(prompt_rows)} rows; {required_prompts} are needed for "
            "the requested updates without reusing prompts in the first pass."
        )
    prompt_pilot = prompt_manifest.get("pilot_only") is True

    if reward_manifest.get("schema_version") != "reward-model-run-v0.2":
        raise ValueError("Unsupported Reward Model run manifest")
    if reward_manifest.get("status") != "training_completed":
        raise ValueError("Reward Model has no completed training run")
    if reward_manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("Reward Model target mode is incompatible with assistant response policy")
    if reward_manifest.get("initial_model_id") != args.policy_model_id:
        raise ValueError("Reward Model and RLOO policy must use the same base model ID")
    if reward_manifest.get("initial_model_revision") != args.policy_model_revision:
        raise ValueError("Reward Model and RLOO policy must use the same base model revision")
    if prompt_manifest.get("source_train_data_sha256") != reward_manifest.get("training_data_sha256"):
        raise ValueError("RLOO prompt pool was not built from the Reward Model's exact train split")
    if prompt_manifest.get("source_reward_dataset_manifest_sha256") != reward_manifest.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("RLOO prompt pool and Reward Model use different dataset manifests")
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
        raise ValueError("Reward audit lacks the split-independence evidence required for RLOO admission")
    rm_pilot = reward_manifest.get("promotion_eligible") is not True
    audit_feedback_source = validate_reward_audit_evaluation_source(reward_audit, audit_split)
    if reward_feedback_source == "ai_preference" and audit_feedback_source != "human_preference":
        if not (rm_pilot and audit_split == "validation"):
            raise ValueError("AI-feedback Reward Models require human preference evaluation before promotion")
    if audit_split not in {"frozen-holdout", "external"} and not (
        (prompt_pilot or rm_pilot) and audit_split == "validation"
    ):
        raise ValueError("A promotable RLOO run requires a frozen-holdout or external RM audit")
    reward_manifest_hash = sha256_file(reward_manifest_path)
    audit_hash = sha256_file(reward_audit_path)
    if reward_audit.get("training_run_manifest_sha256") != reward_manifest_hash:
        raise ValueError("Reward audit was produced from a different training run manifest")
    if reward_audit.get("base_model_id") != args.policy_model_id:
        raise ValueError("Reward audit base model ID does not match the RLOO policy")
    if reward_audit.get("base_model_revision") != args.policy_model_revision:
        raise ValueError("Reward audit base revision does not match the RLOO policy")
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
        raise ValueError("Reward audit and RLOO prompt pool use different chat templates")

    pilot_only = prompt_pilot or rm_pilot
    admission: dict[str, Any] | None = None
    admission_hash = None
    if pilot_only:
        if not args.allow_pilot:
            raise ValueError("Reward Model or prompt pool is pilot-only; pass --allow-pilot for a non-promotable run")
        if args.rm_admission is not None:
            raise ValueError("Pilot-only RLOO runs cannot use a promotion admission sidecar")
    else:
        if args.rm_admission is None:
            raise ValueError("A human RM admission sidecar is required before RLOO training")
        admission_path = outside_repository(args.rm_admission, "RLOO RM admission sidecar")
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
            raise ValueError("Project SFT run report must describe a completed supervised run")
        if policy_report.get("target_mode") != TARGET_MODE:
            raise ValueError("Project SFT target mode is incompatible; raw_action_event cannot be an RLOO policy")
        model_info = policy_report.get("model", {})
        if model_info.get("base_model_name_or_path") != args.policy_model_id:
            raise ValueError("Project SFT base model ID differs from the Reward Model")
        if model_info.get("base_revision") != args.policy_model_revision:
            raise ValueError("Project SFT base revision differs from the Reward Model")
        adapter_config_path = policy_adapter_path / "adapter_config.json"
        adapter_run_config_path = policy_adapter_path / "adapter_run_config.json"
        if not adapter_config_path.is_file() or not adapter_run_config_path.is_file():
            raise ValueError("RLOO project_sft branch requires a response-SFT LoRA adapter and its lineage file")
        expected_adapter_hash = policy_report.get("artifacts", {}).get("checkpoint_or_adapter_sha256")
        if not isinstance(expected_adapter_hash, str) or tree_sha256(policy_adapter_path) != expected_adapter_hash:
            raise ValueError("Project SFT adapter files do not match the run report artifact hash")
        policy_adapter_hash = expected_adapter_hash
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        if adapter_config.get("base_model_name_or_path") != args.policy_model_id:
            raise ValueError("PEFT adapter config base model ID differs from the RLOO policy")
        adapter_lineage = json.loads(adapter_run_config_path.read_text(encoding="utf-8"))
        if (
            adapter_lineage.get("target_mode") != TARGET_MODE
            or adapter_lineage.get("base_model_name_or_path") != args.policy_model_id
            or adapter_lineage.get("base_revision") != args.policy_model_revision
        ):
            raise ValueError("SFT adapter lineage does not match the approved response model and revision")
        policy_report_hash = sha256_file(policy_report_path)
    elif args.policy_report is not None or args.policy_adapter_dir is not None:
        raise ValueError("Do not pass project SFT artifacts to the external general Instruct branch")

    mismatched = {
        name: {"expected": expected, "found": importlib.metadata.version(name)}
        for name, expected in EXPECTED_VERSIONS.items()
        if importlib.metadata.version(name) != expected
    }
    if mismatched:
        raise RuntimeError(f"Installed packages do not match requirements-rloo.txt: {mismatched}")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
    from trl import RLOOConfig, RLOOTrainer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("RLOO entry point requires exactly one visible CUDA GPU")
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
    template_hash = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
    if template_hash != prompt_manifest.get("tokenizer_chat_template_sha256"):
        raise ValueError("Loaded policy tokenizer chat template differs from the prepared RLOO prompt pool")
    if template_hash != reward_audit.get("tokenizer_chat_template_sha256"):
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
    peft_config = None
    if policy_adapter_path is not None:
        policy = PeftModel.from_pretrained(policy, policy_adapter_path, is_trainable=True)
    else:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
        )
    policy.config.use_cache = False
    policy.config.pad_token_id = tokenizer.pad_token_id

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
        raise ValueError("Reward Model must return one scalar score per sequence")
    reward_model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(reward_model.config, "get_text_config"):
        reward_model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    for parameter in reward_model.parameters():
        parameter.requires_grad_(False)
    reward_model.to(device).eval()

    output_dir.mkdir(parents=True, exist_ok=False)
    run_manifest: dict[str, Any] = {
        "schema_version": "rloo-run-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "preflight_passed_training_not_started",
        "target_mode": TARGET_MODE,
        "reward_feedback_source": reward_feedback_source,
        "reward_evaluation_feedback_source": audit_feedback_source,
        "policy_origin": args.policy_origin,
        "policy_model_id": args.policy_model_id,
        "policy_model_revision": args.policy_model_revision,
        "policy_report_sha256": policy_report_hash,
        "policy_adapter_tree_sha256": policy_adapter_hash,
        "policy_adapter_dir": str(policy_adapter_path) if policy_adapter_path else None,
        "reward_model_dir": str(reward_dir),
        "reward_model_run_manifest_sha256": reward_manifest_hash,
        "reward_model_audit_sha256": audit_hash,
        "rloo_prompt_manifest_sha256": sha256_file(prompt_manifest_path),
        "rloo_prompt_jsonl_sha256": sha256_file(prompts_path),
        "rm_admission_sha256": admission_hash,
        "rm_admission_decision": admission.get("decision") if admission else "pilot_only",
        "pilot_only": pilot_only,
        "promotion_eligible": not pilot_only,
        "configuration": {
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_completion_batch_size": effective_batch,
            "num_generations": args.num_generations,
            "prompts_per_generation_batch": prompts_per_update,
            "max_completion_length": args.max_completion_length,
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "num_iterations": 1,
            "normalize_advantages": False,
            "use_vllm": False,
            "seed": args.seed,
            "policy_lora": "existing_response_sft_adapter" if policy_adapter_path else "new_all_linear_adapter",
            "reference_policy": (
                "frozen_clone_of_initial_response_sft_adapter"
                if policy_adapter_path
                else "base_model_with_new_adapter_disabled"
            ),
        },
        "versions": {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS},
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
        },
        "prompt_rows": len(prompt_rows),
        "prompt_challenge_families": prompt_manifest.get("challenge_family_ids", []),
        "output_directory": str(output_dir),
        "interpretation_boundary": (
            "RLOO reward and policy optimization are not evidence of improved customer-support quality. "
            "This artifact is not promotable without independent blind review and regression evaluation."
        ),
    }
    write_json(output_dir / "run-manifest.json", run_manifest)

    try:
        dataset = Dataset.from_list(prompt_rows)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        config = RLOOConfig(
            output_dir=str(output_dir / "trainer-output"),
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_length,
            beta=args.beta,
            num_iterations=1,
            normalize_advantages=False,
            max_steps=args.max_steps,
            num_train_epochs=1,
            gradient_checkpointing=True,
            fp16=True,
            bf16=False,
            optim="adamw_torch",
            logging_steps=1,
            save_strategy="steps",
            save_steps=1,
            save_total_limit=2,
            eval_strategy="no",
            remove_unused_columns=False,
            report_to="none",
            push_to_hub=False,
            use_vllm=False,
            disable_dropout=True,
            seed=args.seed,
            data_seed=args.seed,
        )
        trainer = RLOOTrainer(
            model=policy,
            reward_funcs=reward_model,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_processing_classes=tokenizer,
            peft_config=peft_config,
        )
        started = time.perf_counter()
        training_result = trainer.train()
        train_seconds = round(time.perf_counter() - started, 3)
        final_dir = output_dir / "final_policy"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(final_dir)
        write_json(
            final_dir / "rloo_adapter_run_config.json",
            {
                "schema_version": "rloo-policy-adapter-v0.1",
                "method": "rloo",
                "target_mode": TARGET_MODE,
                "base_model_name_or_path": args.policy_model_id,
                "base_revision": args.policy_model_revision,
                "parent_policy_origin": args.policy_origin,
                "parent_policy_report_sha256": policy_report_hash,
                "parent_policy_adapter_tree_sha256": policy_adapter_hash,
                "reward_model_run_manifest_sha256": reward_manifest_hash,
                "reward_model_audit_sha256": audit_hash,
                "rloo_prompt_manifest_sha256": run_manifest["rloo_prompt_manifest_sha256"],
                "rm_admission_sha256": admission_hash,
                "configuration": run_manifest["configuration"],
            },
        )
        trainer.save_state()
        run_manifest["status"] = "training_completed"
        run_manifest["training_seconds"] = train_seconds
        run_manifest["training_metrics"] = training_result.metrics
        run_manifest["trainer_log_history"] = trainer.state.log_history
        run_manifest["final_policy_dir"] = str(final_dir)
        run_manifest["final_policy_artifacts"] = artifact_inventory(final_dir)
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
        print(
            json.dumps(
                {
                    "status": run_manifest["status"],
                    "training_seconds": train_seconds,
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
