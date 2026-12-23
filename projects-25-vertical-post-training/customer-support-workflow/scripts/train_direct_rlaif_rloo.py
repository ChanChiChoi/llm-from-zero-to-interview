#!/usr/bin/env python3
"""Run a single-GPU RLOO pilot with an online LLM judge instead of a Reward Model."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
import traceback
from pathlib import Path
from typing import Any

from direct_rlaif_judge import (
    DirectRLAIFJudge,
    check_judge_server,
    outside_repository as judge_outside_repository,
    read_json as judge_read_json,
    validate_profile,
)
from train_rloo import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    EXPECTED_VERSIONS,
    TARGET_MODE,
    artifact_inventory,
    outside_repository,
    read_jsonl,
    tree_sha256,
    validate_prompts,
    write_json,
)


SCRIPT_VERSION = "direct-rlaif-rloo-v0.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_judge_approval(
    profile_hash: str,
    calibration_path: Path,
    train_prompt_manifest_hash: str,
    approval_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    calibration = judge_read_json(calibration_path, "Direct-RLAIF calibration report")
    approval = judge_read_json(approval_path, "Direct-RLAIF judge approval")
    if calibration.get("schema_version") != "direct-rlaif-calibration-report-v0.1":
        raise ValueError("Unsupported direct-RLAIF calibration report")
    if calibration.get("status") != "calibrated_pending_manual_decision" or calibration.get("promotion_eligible") is not False:
        raise ValueError("Calibration report must remain pending explicit human approval")
    if calibration.get("judge_profile_sha256") != profile_hash:
        raise ValueError("Calibration report was produced with a different judge profile")
    if calibration.get("training_prompt_manifest_sha256") != train_prompt_manifest_hash:
        raise ValueError("Calibration report is not bound to this training prompt manifest")
    if calibration.get("calibration_family_overlap") != []:
        raise ValueError("Calibration report indicates train/calibration family leakage")
    if approval.get("schema_version") != "direct-rlaif-judge-approval-v0.1":
        raise ValueError("Unsupported direct-RLAIF judge approval schema")
    if approval.get("decision") != "approved_for_direct_rlaif_experiment":
        raise ValueError("Direct-RLAIF requires explicit approval of this calibrated judge profile")
    if approval.get("judge_profile_sha256") != profile_hash:
        raise ValueError("Approval is not bound to the current judge profile")
    if approval.get("calibration_report_sha256") != sha256_file(calibration_path):
        raise ValueError("Approval is not bound to the current calibration report")
    if approval.get("training_prompt_manifest_sha256") != train_prompt_manifest_hash:
        raise ValueError("Approval is not bound to the current training prompt manifest")
    for field in ("reviewer_alias", "reviewed_at", "approval_note"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"Direct-RLAIF approval requires {field}")
    return calibration, approval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--judge-profile", type=Path, required=True)
    parser.add_argument("--judge-calibration-report", type=Path, required=True)
    parser.add_argument("--judge-approval", type=Path, required=True)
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
    parser.add_argument("--seed", type=int, default=25017)
    parser.add_argument("--max-judge-http-requests", type=int, default=64)
    parser.add_argument("--allow-pilot", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompts_path = outside_repository(args.prompts, "RLOO prompt JSONL")
    prompt_manifest_path = outside_repository(args.prompt_manifest, "RLOO prompt manifest")
    profile_path = judge_outside_repository(args.judge_profile, "direct-RLAIF judge profile")
    calibration_path = judge_outside_repository(args.judge_calibration_report, "direct-RLAIF calibration report")
    approval_path = judge_outside_repository(args.judge_approval, "direct-RLAIF judge approval")
    output_dir = outside_repository(args.output_dir, "direct-RLAIF RLOO output")
    required = (prompts_path, prompt_manifest_path, profile_path, calibration_path, approval_path)
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Prompts, profile, calibration, and approval artifacts must all exist")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite direct-RLAIF output directory: {output_dir}")
    if args.max_steps < 1 or args.num_generations < 2:
        raise ValueError("RLOO requires positive max-steps and at least two generations per prompt")
    if args.per_device_train_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("Batch size and gradient accumulation must be positive")
    if args.max_completion_length < 1 or args.learning_rate <= 0 or args.beta < 0:
        raise ValueError("Invalid completion length, learning rate, or KL coefficient")
    if args.max_judge_http_requests < 1:
        raise ValueError("max-judge-http-requests must be positive")

    prompt_manifest = judge_read_json(prompt_manifest_path, "RLOO prompt manifest")
    profile = judge_read_json(profile_path, "Direct-RLAIF judge profile")
    validate_profile(profile)
    prompt_manifest_hash = sha256_file(prompt_manifest_path)
    profile_hash = sha256_file(profile_path)
    calibration, approval = validate_judge_approval(
        profile_hash, calibration_path, prompt_manifest_hash, approval_path
    )
    if prompt_manifest.get("schema_version") != "rloo-prompt-pool-v0.1":
        raise ValueError("Unsupported RLOO prompt-pool manifest")
    if prompt_manifest.get("status") != "prepared_prompt_only_rollout_pool":
        raise ValueError("RLOO prompt pool is not in a prepared state")
    if prompt_manifest.get("target_mode") != TARGET_MODE or prompt_manifest.get("source_split") != "train":
        raise ValueError("Direct-RLAIF accepts only assistant-response prompts from the train split")
    if prompt_manifest.get("policy_tokenizer_model_id") != args.policy_model_id:
        raise ValueError("Prompt tokenizer model ID differs from the policy")
    if prompt_manifest.get("policy_tokenizer_revision") != args.policy_model_revision:
        raise ValueError("Prompt tokenizer revision differs from the policy")
    if prompt_manifest.get("prompt_jsonl_sha256") != sha256_file(prompts_path):
        raise ValueError("Prompt JSONL hash does not match the prompt manifest")
    prompt_rows = validate_prompts(read_jsonl(prompts_path))
    prompt_families = prompt_manifest.get("challenge_family_ids")
    calibration_families = calibration.get("calibration_families")
    if (
        not isinstance(prompt_families, list)
        or any(not isinstance(value, str) or not value for value in prompt_families)
        or len(set(prompt_families)) != len(prompt_families)
        or not isinstance(calibration_families, list)
        or any(not isinstance(value, str) or not value for value in calibration_families)
        or len(set(calibration_families)) != len(calibration_families)
    ):
        raise ValueError("Prompt and calibration artifacts must contain family inventories")
    if set(prompt_families) & set(calibration_families):
        raise ValueError("Direct-RLAIF train prompts overlap the judge calibration families")

    effective_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps
    if effective_batch % args.num_generations:
        raise ValueError("Effective batch size must be divisible by num-generations")
    prompts_per_update = effective_batch // args.num_generations
    required_prompts = prompts_per_update * args.max_steps
    if len(prompt_rows) < required_prompts:
        raise ValueError(f"Prompt pool has {len(prompt_rows)} rows; {required_prompts} are needed for this run")
    expected_judge_calls = effective_batch * args.max_steps
    worst_case_http_calls = expected_judge_calls * (profile["transport"]["max_retries"] + 1)
    if worst_case_http_calls > args.max_judge_http_requests:
        raise ValueError(
            f"Retry-inclusive judge-call ceiling is {worst_case_http_calls}, above "
            f"--max-judge-http-requests={args.max_judge_http_requests}"
        )
    prompt_pilot = prompt_manifest.get("pilot_only") is True
    if prompt_pilot and not args.allow_pilot:
        raise ValueError("Prompt pool is pilot-only; pass --allow-pilot to run a non-promotable experiment")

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
        policy_report = judge_read_json(policy_report_path, "Project SFT run report")
        if policy_report.get("status") != "trained_and_scored" or policy_report.get("target_mode") != TARGET_MODE:
            raise ValueError("Direct-RLAIF requires a completed assistant-response SFT run")
        model_info = policy_report.get("model", {})
        if model_info.get("base_model_name_or_path") != args.policy_model_id or model_info.get("base_revision") != args.policy_model_revision:
            raise ValueError("Project SFT run uses a different base model or revision")
        adapter_config_path = policy_adapter_path / "adapter_config.json"
        adapter_lineage_path = policy_adapter_path / "adapter_run_config.json"
        if not adapter_config_path.is_file() or not adapter_lineage_path.is_file():
            raise ValueError("Project SFT origin requires a response-SFT LoRA adapter and lineage file")
        expected_adapter_hash = policy_report.get("artifacts", {}).get("checkpoint_or_adapter_sha256")
        if not isinstance(expected_adapter_hash, str) or tree_sha256(policy_adapter_path) != expected_adapter_hash:
            raise ValueError("Project SFT adapter files do not match the run report hash")
        adapter_config = judge_read_json(adapter_config_path, "PEFT adapter config")
        adapter_lineage = judge_read_json(adapter_lineage_path, "PEFT adapter lineage")
        if adapter_config.get("base_model_name_or_path") != args.policy_model_id:
            raise ValueError("SFT adapter config uses a different base model")
        if (
            adapter_lineage.get("target_mode") != TARGET_MODE
            or adapter_lineage.get("base_model_name_or_path") != args.policy_model_id
            or adapter_lineage.get("base_revision") != args.policy_model_revision
        ):
            raise ValueError("SFT adapter lineage differs from the requested policy model")
        policy_report_hash = sha256_file(policy_report_path)
        policy_adapter_hash = expected_adapter_hash
    elif args.policy_report is not None or args.policy_adapter_dir is not None:
        raise ValueError("Do not pass project SFT artifacts to the general Instruct policy branch")

    mismatched = {
        name: {"expected": expected, "found": importlib.metadata.version(name)}
        for name, expected in EXPECTED_VERSIONS.items()
        if importlib.metadata.version(name) != expected
    }
    if mismatched:
        raise RuntimeError(f"Installed packages do not match requirements-rloo.txt: {mismatched}")
    judge_health = check_judge_server(profile)

    preflight = {
        "status": "preflight_passed_training_not_started",
        "reward_source": "direct_rlaif",
        "prompt_feedback_source": prompt_manifest.get("feedback_source"),
        "prompt_manifest_sha256": prompt_manifest_hash,
        "judge_profile_sha256": profile_hash,
        "judge_calibration_report_sha256": sha256_file(calibration_path),
        "judge_approval_sha256": sha256_file(approval_path),
        "judge_endpoint_health": judge_health,
        "policy_model_id": args.policy_model_id,
        "policy_model_revision": args.policy_model_revision,
        "policy_origin": args.policy_origin,
        "policy_report_sha256": policy_report_hash,
        "policy_adapter_sha256": policy_adapter_hash,
        "prompt_rows": len(prompt_rows),
        "prompt_family_count": len(prompt_families),
        "expected_reward_requests": expected_judge_calls,
        "worst_case_http_requests_including_retries": worst_case_http_calls,
        "pilot_only": prompt_pilot,
        "promotion_eligible": False,
    }
    if args.preflight_only:
        print(json.dumps(preflight, ensure_ascii=False, sort_keys=True))
        return 0

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import RLOOConfig, RLOOTrainer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Direct-RLAIF RLOO requires exactly one visible CUDA GPU")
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
        raise ValueError("Loaded policy tokenizer chat template differs from the prompt pool")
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

    output_dir.mkdir(parents=True, exist_ok=False)
    run_manifest = {
        "schema_version": "direct-rlaif-rloo-run-v0.1",
        "script_version": SCRIPT_VERSION,
        "status": "preflight_passed_training_not_started",
        "reward_source": "direct_rlaif",
        "prompt_feedback_source": prompt_manifest.get("feedback_source"),
        "policy_origin": args.policy_origin,
        "policy_model_id": args.policy_model_id,
        "policy_model_revision": args.policy_model_revision,
        "policy_report_sha256": policy_report_hash,
        "policy_adapter_tree_sha256": policy_adapter_hash,
        "judge_model_id": profile["judge_model_id"],
        "judge_model_revision": profile["judge_model_revision"],
        "judge_profile_sha256": profile_hash,
        "judge_calibration_report_sha256": sha256_file(calibration_path),
        "judge_calibration_family_ids": calibration_families,
        "judge_profile_approval_sha256": sha256_file(approval_path),
        "judge_profile_approval_actor": approval["reviewer_alias"],
        "judge_profile_approval_timestamp": approval["reviewed_at"],
        "judge_endpoint_health": judge_health,
        "prompt_manifest_sha256": prompt_manifest_hash,
        "prompt_jsonl_sha256": sha256_file(prompts_path),
        "pilot_only": prompt_pilot,
        "promotion_eligible": False,
        "configuration": {
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_completion_batch_size": effective_batch,
            "num_generations": args.num_generations,
            "prompts_per_generation_batch": prompts_per_update,
            "expected_reward_requests": expected_judge_calls,
            "worst_case_http_requests_including_retries": worst_case_http_calls,
            "max_judge_http_requests": args.max_judge_http_requests,
            "max_completion_length": args.max_completion_length,
            "learning_rate": args.learning_rate,
            "beta": args.beta,
            "seed": args.seed,
            "policy_lora": "existing_response_sft_adapter" if policy_adapter_path else "new_all_linear_adapter",
            "reference_policy": "frozen_clone_of_initial_response_sft_adapter" if policy_adapter_path else "base_model_with_new_adapter_disabled",
        },
        "versions": {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS},
        "hardware": {"device": str(device), "gpu_name": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda},
        "prompt_rows": len(prompt_rows),
        "prompt_challenge_families": prompt_families,
        "output_directory": str(output_dir),
        "interpretation_boundary": "The online judge is itself an imperfect reward source. Training reward, judge score and independent human behavior evaluation must be reported separately.",
    }
    write_json(output_dir / "run-manifest.json", run_manifest)
    judge = DirectRLAIFJudge(profile, output_dir / "judge-calls.jsonl")
    try:
        dataset = Dataset.from_list(prompt_rows)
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
            reward_funcs=judge,
            args=config,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        started = time.perf_counter()
        result = trainer.train()
        train_seconds = round(time.perf_counter() - started, 3)
        final_dir = output_dir / "final_policy"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(final_dir)
        write_json(
            final_dir / "direct-rlaif-adapter-run-config.json",
            {
                "schema_version": "direct-rlaif-policy-adapter-v0.1",
                "method": "direct_rlaif_rloo",
                "target_mode": TARGET_MODE,
                "base_model_name_or_path": args.policy_model_id,
                "base_revision": args.policy_model_revision,
                "parent_policy_origin": args.policy_origin,
                "parent_policy_report_sha256": policy_report_hash,
                "parent_policy_adapter_tree_sha256": policy_adapter_hash,
                "judge_profile_sha256": profile_hash,
                "judge_calibration_report_sha256": sha256_file(calibration_path),
                "prompt_manifest_sha256": prompt_manifest_hash,
                "configuration": run_manifest["configuration"],
            },
        )
        trainer.save_state()
        run_manifest["status"] = "training_completed_pending_independent_blind_evaluation"
        run_manifest["training_seconds"] = train_seconds
        run_manifest["training_metrics"] = result.metrics
        run_manifest["trainer_log_history"] = trainer.state.log_history
        run_manifest["judge_runtime_summary"] = judge.summary()
        run_manifest["final_policy_dir"] = str(final_dir)
        run_manifest["final_policy_artifacts"] = artifact_inventory(final_dir)
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
        print(json.dumps({"status": run_manifest["status"], "training_seconds": train_seconds, "judge_runtime": judge.summary(), "final_policy_dir": str(final_dir)}, ensure_ascii=False))
        return 0
    except Exception as error:
        run_manifest["status"] = "training_failed"
        run_manifest["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback_tail": traceback.format_exc().splitlines()[-30:],
        }
        run_manifest["judge_runtime_summary"] = judge.summary()
        run_manifest["hardware"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        run_manifest["hardware"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write_json(output_dir / "run-manifest.json", run_manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
