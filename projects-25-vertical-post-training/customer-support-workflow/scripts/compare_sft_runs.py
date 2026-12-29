#!/usr/bin/env python3
"""Compare complete raw-action SFT evaluations with matching contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PEFT_METHODS = {
    "lora",
    "dora",
    "qlora",
    "ia3",
    "prompt_tuning",
    "prefix_tuning",
}
OPTIMIZER_TREATMENT_FIELDS = {
    "optimizer",
    "optim_args",
    "optimizer_package_version",
    "optimizer_target_modules",
    "optimizer_target_module_names",
    "optimizer_target_module_count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat once per run; labels become table rows.",
    )
    parser.add_argument(
        "--allow-loss-scope-difference",
        action="store_true",
        help=(
            "Compare full_sequence and assistant_only generation metrics when all other "
            "evaluation conditions and the training protocol match; loss values are excluded."
        ),
    )
    parser.add_argument(
        "--allow-training-protocol-difference",
        action="store_true",
        help=(
            "Allow otherwise valid trained branches with different optimization/runtime "
            "protocols; the output is quality/cost reference only, not a controlled method comparison."
        ),
    )
    parser.add_argument(
        "--allow-optimizer-difference",
        action="store_true",
        help=(
            "Run a controlled AdamW-vs-GaLore comparison when optimizer treatment is the only "
            "training-protocol difference. Cannot be combined with other allow-difference flags."
        ),
    )
    return parser.parse_args()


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


def load_report(item: str) -> tuple[str, dict[str, Any]]:
    if "=" not in item:
        raise ValueError(f"Expected LABEL=PATH, got {item!r}.")
    label, path_text = item.split("=", 1)
    if not label or not path_text:
        raise ValueError(f"Expected LABEL=PATH, got {item!r}.")
    path = Path(path_text).expanduser().resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{path}: run report must be a JSON object.")
    report["_report_path"] = str(path)
    return label, report


def require_value(label: str, name: str, value: Any) -> None:
    if value is None or value == "":
        raise ValueError(f"{label}: run report is missing required field {name}.")


def training_identity_contract(report: dict[str, Any]) -> dict[str, Any]:
    """Identity fields shared by a training report and its later full-dev evaluation."""
    model = report["model"]
    data = report["data"]
    training = report["training"]
    return {
        "method": report.get("method"),
        "target_mode": report.get("target_mode"),
        "task_boundary": report.get("task_boundary"),
        "base_model": model.get("base_model_name_or_path") or model.get("id_or_path"),
        "base_revision": model.get("base_revision") or model.get("revision"),
        "input_manifest_sha256": data.get("input_manifest_sha256"),
        "train_jsonl_sha256": data.get("train_jsonl_sha256"),
        "train_lineage_sha256": data.get("train_lineage_sha256"),
        "train_sample_ids_sha256": data.get("train_sample_ids_sha256"),
        "train_rows": data.get("train_rows"),
        "loss_scope": data.get("loss_scope"),
        "max_seq_length": data.get("max_seq_length"),
        "tokenizer": report.get("tokenizer"),
        "dtype": model.get("dtype"),
        "training_protocol": {
            field: training.get(field)
            for field in (
                "actual_train_steps",
                "max_steps",
                "max_train_samples",
                "per_device_batch_size",
                "gradient_accumulation_steps",
                "effective_batch_size_single_gpu",
                "learning_rate",
                "optimizer",
                "lr_scheduler_type",
                "lr_scheduler_kwargs",
                "warmup_steps",
                "weight_decay",
                "adam_beta1",
                "adam_beta2",
                "adam_epsilon",
                "max_grad_norm",
                "optim_args",
                "optimizer_package_version",
                "optimizer_target_modules",
                "optimizer_target_module_names",
                "optimizer_target_module_count",
                "seed",
                "data_seed",
                "gradient_checkpointing",
                "precision_requested",
                "peft_version",
                "runtime",
                "resumed_from_checkpoint",
            )
        },
        "training_max_seq_length": data.get("max_seq_length"),
        "training_dtype": model.get("dtype"),
        "code_provenance": report.get("code_provenance"),
    }


def validate_parameter_dtype(label: str, report: dict[str, Any]) -> None:
    if report['code_provenance'].get('runner_file') != 'train_sft_raw_event.py':
        return
    model = report['model']
    expected = {'fp16': 'torch.float16', 'fp32': 'torch.float32'}.get(model.get('dtype'))
    if expected is None or model.get('verified_parameter_dtypes') != [expected]:
        raise ValueError(f'{label}: missing or inconsistent measured parameter dtype')


def validate_report(label: str, report: dict[str, Any]) -> None:
    if report.get("status") not in {"scored", "trained_and_scored"}:
        raise ValueError(f"{label}: report is not a scored run.")
    if report.get("target_mode") != "raw_action_event":
        raise ValueError(f"{label}: expected target_mode=raw_action_event.")

    model = report.get("model")
    data = report.get("data")
    training = report.get("training")
    tokenizer = report.get("tokenizer")
    implementation = report.get("code_provenance")
    artifacts = report.get("artifacts")
    if not all(isinstance(item, dict) for item in (model, data, training, tokenizer, implementation, artifacts)):
        raise ValueError(
            f"{label}: report is missing model, data, training, tokenizer, "
            "code-provenance, or artifact sections."
        )
    validate_parameter_dtype(label, report)
    metrics = training.get("task_generation_metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"{label}: report has no task generation metrics.")
    if report.get("method") in PEFT_METHODS:
        require_value(label, "training.peft_version", training.get("peft_version"))
    if training.get("optimizer") == "galore_adamw":
        require_value(label, "training.optimizer_package_version", training.get("optimizer_package_version"))
        require_value(label, "training.optim_args", training.get("optim_args"))
        if not isinstance(training.get("optimizer_target_modules"), list) or not training[
            "optimizer_target_modules"
        ]:
            raise ValueError(f"{label}: GaLore report must record optimizer_target_modules.")
        if not isinstance(training.get("optimizer_target_module_names"), list) or not training[
            "optimizer_target_module_names"
        ]:
            raise ValueError(f"{label}: GaLore report must record matched Linear module names.")
    elif training.get("optimizer") == "adamw_torch":
        if training.get("optimizer_package_version") is not None:
            raise ValueError(f"{label}: AdamW report must not claim a GaLore package version.")
        if training.get("optimizer_target_modules") not in ([], None):
            raise ValueError(f"{label}: AdamW report unexpectedly declares GaLore target modules.")

    base_model = model.get("base_model_name_or_path") or model.get("id_or_path")
    base_revision = model.get("base_revision") or model.get("revision")
    model_path = model.get("id_or_path")
    if isinstance(model_path, str) and Path(model_path).expanduser().is_dir():
        for sidecar_name in ("model_lineage.json", "merge-report.json"):
            sidecar_path = Path(model_path).expanduser() / sidecar_name
            if sidecar_path.is_file():
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                base_model = sidecar.get("base_model_name_or_path", base_model)
                base_revision = sidecar.get("base_revision", base_revision)
                break

    required_fields = {
        "task_boundary": report.get("task_boundary"),
        "base_model": base_model,
        "base_revision": base_revision,
        "data.input_manifest_sha256": data.get("input_manifest_sha256"),
        "data.eval_jsonl_sha256": data.get("eval_jsonl_sha256"),
        "data.eval_lineage_sha256": data.get("eval_lineage_sha256"),
        "data.eval_rows": data.get("eval_rows"),
        "data.loss_scope": data.get("loss_scope"),
        "data.max_seq_length": data.get("max_seq_length"),
        "data.eval_input_tokens": data.get("eval_input_tokens"),
        "data.eval_supervised_next_tokens": data.get("eval_supervised_next_tokens"),
        "data.eval_truncated_examples": data.get("eval_truncated_examples"),
        "model.assistant_end_token": model.get("assistant_end_token"),
        "model.assistant_end_token_id": model.get("assistant_end_token_id"),
        "tokenizer.vocabulary_sha256": tokenizer.get("vocabulary_sha256"),
        "tokenizer.backend_sha256": tokenizer.get("backend_sha256"),
        "tokenizer.chat_template_sha256": tokenizer.get("chat_template_sha256"),
        "tokenizer.special_tokens_sha256": tokenizer.get("special_tokens_sha256"),
        "tokenizer.tokenizer_class": tokenizer.get("tokenizer_class"),
        "tokenizer.is_fast": tokenizer.get("is_fast"),
        "tokenizer.padding_side": tokenizer.get("padding_side"),
        "tokenizer.truncation_side": tokenizer.get("truncation_side"),
        "code_provenance.runner_file": implementation.get("runner_file"),
        "code_provenance.runner_sha256": implementation.get("runner_sha256"),
        "code_provenance.requirements_file": implementation.get("requirements_file"),
        "code_provenance.requirements_sha256": implementation.get("requirements_sha256"),
        "generation.max_new_tokens": metrics.get("max_new_tokens"),
        "generation.decoding": metrics.get("decoding"),
    }
    for name, value in required_fields.items():
        require_value(label, name, value)
    if data.get("loss_scope") not in {"full_sequence", "assistant_only"}:
        raise ValueError(f"{label}: loss_scope must be full_sequence or assistant_only.")
    for field in ("eval_input_tokens", "eval_supervised_next_tokens"):
        value = data.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{label}: data.{field} must be a positive integer.")
    truncated_examples = data.get("eval_truncated_examples")
    if (
        not isinstance(truncated_examples, int)
        or isinstance(truncated_examples, bool)
        or truncated_examples < 0
    ):
        raise ValueError(f"{label}: data.eval_truncated_examples must be a non-negative integer.")

    artifact_path_text = artifacts.get("adapter_dir") or artifacts.get("checkpoint_dir")
    artifact_hash = artifacts.get("adapter_sha256") or artifacts.get("checkpoint_sha256")
    if (
        not isinstance(artifact_hash, str)
        or len(artifact_hash) != 64
        or any(character not in "0123456789abcdef" for character in artifact_hash)
    ):
        raise ValueError(f"{label}: report is missing a valid model artifact tree hash.")
    if not isinstance(artifact_path_text, str) or not artifact_path_text:
        raise ValueError(f"{label}: report is missing a local model artifact directory.")
    artifact_path = Path(artifact_path_text).expanduser().resolve()
    if not artifact_path.is_dir():
        raise FileNotFoundError(f"{label}: model artifact directory not found: {artifact_path}")
    if tree_sha256(artifact_path) != artifact_hash:
        raise ValueError(f"{label}: model artifact tree hash differs from the run report.")
    for hash_name in ("runner_sha256", "requirements_sha256"):
        hash_value = implementation.get(hash_name)
        if (
            not isinstance(hash_value, str)
            or len(hash_value) != 64
            or any(character not in "0123456789abcdef" for character in hash_value)
        ):
            raise ValueError(f"{label}: code provenance has an invalid {hash_name}.")

    if data.get("test_used") is not False:
        raise ValueError(f"{label}: report must confirm test_used=false.")
    if not isinstance(data.get("eval_rows"), int) or isinstance(data.get("eval_rows"), bool) or data["eval_rows"] < 1:
        raise ValueError(f"{label}: eval_rows must be a positive integer.")
    decoding = metrics.get("decoding")
    if not isinstance(decoding, dict):
        raise ValueError(f"{label}: generation decoding settings must be a JSON object.")
    for key in ("do_sample", "num_beams", "use_cache", "eos_token_id"):
        if key not in decoding or decoding[key] is None:
            raise ValueError(f"{label}: generation decoding is missing {key}.")
    if decoding["eos_token_id"] != model.get("assistant_end_token_id"):
        raise ValueError(f"{label}: generation stop token ID does not match the model report.")
    if data.get("eval_subset_policy") != "all dev rows":
        raise ValueError(f"{label}: comparison requires an all-dev evaluation report.")
    if metrics.get("selection") != "all dev rows":
        raise ValueError(f"{label}: generation metrics do not confirm all-dev evaluation.")
    if metrics.get("sample_count") != data.get("eval_rows"):
        raise ValueError(f"{label}: generation metric sample_count differs from dev row count.")
    if metrics.get("selected_rows") != data.get("eval_rows"):
        raise ValueError(f"{label}: generated prediction row count differs from dev row count.")

    for metric_name in ("exact_action_accuracy", "macro_f1", "valid_json_rate"):
        value = metrics.get(metric_name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{label}: missing or invalid generation metric {metric_name}.")

    artifacts = report.get("artifacts", {})
    prediction_name = metrics.get("predictions_file") or artifacts.get("predictions_file")
    require_value(label, "generation.predictions_file", prediction_name)
    prediction_path = Path(prediction_name).expanduser()
    if not prediction_path.is_absolute():
        prediction_path = Path(report["_report_path"]).parent / prediction_path
    prediction_path = prediction_path.resolve()
    if not prediction_path.is_file():
        raise FileNotFoundError(f"{label}: prediction file not found: {prediction_path}")
    expected_hash = metrics.get("predictions_sha256")
    require_value(label, "generation.predictions_sha256", expected_hash)
    if sha256_file(prediction_path) != expected_hash:
        raise ValueError(f"{label}: prediction file hash differs from the run report.")
    with prediction_path.open("r", encoding="utf-8") as stream:
        prediction_rows = sum(1 for line in stream if line.strip())
    if prediction_rows != data.get("eval_rows"):
        raise ValueError(f"{label}: prediction file does not contain every dev row.")

    provenance = report.get("training_provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{label}: training_provenance must be an object.")
    provenance_status = provenance.get("status")
    if provenance_status == "current_run":
        if report.get("status") != "trained_and_scored":
            raise ValueError(f"{label}: current_run provenance requires a training report.")
    elif provenance_status == "linked_source_run":
        if report.get("status") != "scored":
            raise ValueError(f"{label}: linked-source provenance requires an evaluation-only report.")
        source_report_text = provenance.get("source_run_report")
        source_report_hash = provenance.get("source_run_report_sha256")
        if not isinstance(source_report_text, str) or not source_report_text:
            raise ValueError(f"{label}: linked training report path is missing.")
        if (
            not isinstance(source_report_hash, str)
            or len(source_report_hash) != 64
            or any(character not in "0123456789abcdef" for character in source_report_hash)
        ):
            raise ValueError(f"{label}: linked training report hash is invalid.")
        source_report_path = Path(source_report_text).expanduser().resolve()
        if not source_report_path.is_file():
            raise FileNotFoundError(f"{label}: linked training report not found: {source_report_path}")
        if sha256_file(source_report_path) != source_report_hash:
            raise ValueError(f"{label}: linked training report hash differs from the evaluation report.")
        source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
        if not isinstance(source_report, dict) or source_report.get("status") != "trained_and_scored":
            raise ValueError(f"{label}: linked source is not a training run report.")
        source_artifacts = source_report.get("artifacts")
        source_provenance = source_report.get("training_provenance")
        source_sections = (
            source_report.get("model"),
            source_report.get("data"),
            source_report.get("training"),
            source_report.get("tokenizer"),
            source_report.get("code_provenance"),
        )
        if (
            not isinstance(source_artifacts, dict)
            or not isinstance(source_provenance, dict)
            or not all(isinstance(section, dict) for section in source_sections)
            or source_provenance.get("status") != "current_run"
        ):
            raise ValueError(f"{label}: linked source report is missing current training provenance.")
        source_artifact = (
            source_artifacts.get("adapter_dir")
            or source_artifacts.get("checkpoint_dir")
        )
        current_artifact = artifacts.get("adapter_dir") or artifacts.get("checkpoint_dir")
        source_hash = (
            source_artifacts.get("adapter_sha256")
            or source_artifacts.get("checkpoint_sha256")
        )
        validate_parameter_dtype(label, source_report)
        source_identity = training_identity_contract(source_report)
        current_identity = training_identity_contract(report)
        for field in (
            "target_mode",
            "task_boundary",
            "base_model",
            "base_revision",
            "input_manifest_sha256",
            "train_jsonl_sha256",
            "train_lineage_sha256",
            "train_sample_ids_sha256",
            "train_rows",
            "loss_scope",
            "max_seq_length",
        ):
            if source_identity[field] is None or source_identity[field] == "":
                raise ValueError(f"{label}: linked training report is missing {field}.")
        if report.get("method") is not None and not source_identity["method"]:
            raise ValueError(f"{label}: linked training report is missing method.")
        max_train_samples = source_identity["training_protocol"]["max_train_samples"]
        if max_train_samples is None:
            raise ValueError(f"{label}: linked training report is missing max_train_samples.")
        if (
            not isinstance(max_train_samples, int)
            or isinstance(max_train_samples, bool)
            or max_train_samples < 0
        ):
            raise ValueError(f"{label}: linked training report has invalid max_train_samples.")
        train_rows = source_identity["train_rows"]
        if not isinstance(train_rows, int) or isinstance(train_rows, bool) or train_rows < 1:
            raise ValueError(f"{label}: linked training report has invalid train_rows.")
        if max_train_samples and train_rows > max_train_samples:
            raise ValueError(f"{label}: linked training rows exceed max_train_samples.")
        if (
            source_artifact != current_artifact
            or source_hash != artifact_hash
            or source_identity != current_identity
        ):
            raise ValueError(
                f"{label}: linked training report does not match this evaluated artifact, "
                "training data, base, tokenizer, code, or protocol."
            )
    elif provenance_status == "unavailable":
        if report.get("status") != "scored":
            raise ValueError(f"{label}: unavailable provenance is valid only for evaluation-only reports.")
    else:
        raise ValueError(f"{label}: unsupported training provenance status.")


def comparison_contract(
    report: dict[str, Any], *, allow_loss_scope_difference: bool = False
) -> dict[str, Any]:
    model = report["model"]
    data = report["data"]
    metrics = report["training"]["task_generation_metrics"]
    base_model = model.get("base_model_name_or_path") or model.get("id_or_path")
    base_revision = model.get("base_revision") or model.get("revision")
    model_path = model.get("id_or_path")
    if isinstance(model_path, str) and Path(model_path).expanduser().is_dir():
        for sidecar_name in ("model_lineage.json", "merge-report.json"):
            sidecar_path = Path(model_path).expanduser() / sidecar_name
            if sidecar_path.is_file():
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                base_model = sidecar.get("base_model_name_or_path", base_model)
                base_revision = sidecar.get("base_revision", base_revision)
                break
    contract = {
        "target_mode": report.get("target_mode"),
        "task_boundary": report.get("task_boundary"),
        "base_model": base_model,
        "base_revision": base_revision,
        "input_manifest_sha256": data.get("input_manifest_sha256"),
        "eval_jsonl_sha256": data.get("eval_jsonl_sha256"),
        "eval_lineage_sha256": data.get("eval_lineage_sha256"),
        "eval_rows": data.get("eval_rows"),
        "eval_subset_policy": data.get("eval_subset_policy"),
        "max_seq_length": data.get("max_seq_length"),
        "eval_input_tokens": data.get("eval_input_tokens"),
        "eval_truncated_examples": data.get("eval_truncated_examples"),
        "assistant_end_token": model.get("assistant_end_token"),
        "tokenizer": report.get("tokenizer"),
        "max_new_tokens": metrics.get("max_new_tokens"),
        "decoding": metrics.get("decoding"),
    }
    if not allow_loss_scope_difference:
        contract["loss_scope"] = data.get("loss_scope")
        contract["eval_supervised_next_tokens"] = data.get("eval_supervised_next_tokens")
    return contract


def training_sample_selection_contract(
    label: str, report: dict[str, Any]
) -> dict[str, Any] | None:
    """Return verifiable training-data selection identity, or None if unavailable."""
    provenance = report.get("training_provenance", {})
    if provenance.get("status") not in {"current_run", "linked_source_run"}:
        return None
    data = report["data"]
    training = report["training"]
    identity = {
        "input_manifest_sha256": data.get("input_manifest_sha256"),
        "train_jsonl_sha256": data.get("train_jsonl_sha256"),
        "train_lineage_sha256": data.get("train_lineage_sha256"),
        "train_sample_ids_sha256": data.get("train_sample_ids_sha256"),
        "train_rows": data.get("train_rows"),
        "max_train_samples": training.get("max_train_samples"),
    }
    for field in (
        "input_manifest_sha256",
        "train_jsonl_sha256",
        "train_lineage_sha256",
        "train_sample_ids_sha256",
    ):
        value = identity[field]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{label}: training sample selection has an invalid {field}.")
    train_rows = identity["train_rows"]
    if not isinstance(train_rows, int) or isinstance(train_rows, bool) or train_rows < 1:
        raise ValueError(f"{label}: training sample selection has invalid train_rows.")
    max_train_samples = identity["max_train_samples"]
    if (
        not isinstance(max_train_samples, int)
        or isinstance(max_train_samples, bool)
        or max_train_samples < 0
    ):
        raise ValueError(f"{label}: training sample selection has invalid max_train_samples.")
    if max_train_samples and train_rows > max_train_samples:
        raise ValueError(f"{label}: train_rows exceeds max_train_samples.")
    return identity


def training_protocol_contract(
    label: str, report: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the common optimization/runtime protocol for a verifiable trained branch."""
    provenance = report.get("training_provenance", {})
    if provenance.get("status") not in {"current_run", "linked_source_run"}:
        return None
    training = report["training"]
    data = report["data"]
    model = report["model"]
    fields = (
        "actual_train_steps",
        "max_steps",
        "max_train_samples",
        "per_device_batch_size",
        "gradient_accumulation_steps",
        "effective_batch_size_single_gpu",
        "learning_rate",
        "optimizer",
        "lr_scheduler_type",
        "lr_scheduler_kwargs",
        "warmup_steps",
        "weight_decay",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "max_grad_norm",
        "optim_args",
        "optimizer_package_version",
        "optimizer_target_modules",
        "optimizer_target_module_names",
        "optimizer_target_module_count",
        "seed",
        "data_seed",
        "gradient_checkpointing",
        "precision_requested",
        "runtime",
        "resumed_from_checkpoint",
    )
    adamw_treatment_defaults = {
        "optimizer_package_version": None,
        "optimizer_target_modules": [],
        "optimizer_target_module_names": [],
        "optimizer_target_module_count": 0,
    }
    for field in fields:
        if field not in training and not (
            training.get("optimizer") == "adamw_torch"
            and field in adamw_treatment_defaults
        ):
            raise ValueError(f"{label}: training protocol is missing training.{field}.")

    protocol: dict[str, Any] = {
        field: training.get(field, adamw_treatment_defaults.get(field))
        for field in fields
    }
    protocol["training_max_seq_length"] = data.get("max_seq_length")
    protocol["training_dtype"] = model.get("dtype")
    protocol["resumed"] = bool(training["resumed_from_checkpoint"])
    protocol.pop("resumed_from_checkpoint")

    for field in (
        "actual_train_steps",
        "max_steps",
        "per_device_batch_size",
        "gradient_accumulation_steps",
        "effective_batch_size_single_gpu",
        "warmup_steps",
    ):
        value = protocol[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{label}: training.{field} must be a positive integer.")
    max_train_samples = protocol["max_train_samples"]
    if (
        not isinstance(max_train_samples, int)
        or isinstance(max_train_samples, bool)
        or max_train_samples < 0
    ):
        raise ValueError(f"{label}: training.max_train_samples must be a non-negative integer.")
    max_seq_length = protocol["training_max_seq_length"]
    if not isinstance(max_seq_length, int) or isinstance(max_seq_length, bool) or max_seq_length < 1:
        raise ValueError(f"{label}: data.max_seq_length must be a positive integer.")
    for field in ("learning_rate", "adam_epsilon"):
        value = protocol[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{label}: training.{field} must be positive.")
    for field in ("weight_decay", "max_grad_norm"):
        value = protocol[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{label}: training.{field} must be non-negative.")
    for field in ("adam_beta1", "adam_beta2"):
        value = protocol[field]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value < 1:
            raise ValueError(f"{label}: training.{field} must be in [0, 1).")
    for field in ("seed", "data_seed"):
        value = protocol[field]
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{label}: training.{field} must be an integer.")
    if not isinstance(protocol["gradient_checkpointing"], bool):
        raise ValueError(f"{label}: training.gradient_checkpointing must be a boolean.")
    for field in ("optimizer", "lr_scheduler_type", "precision_requested", "training_dtype"):
        require_value(label, field, protocol[field])
    if protocol["lr_scheduler_kwargs"] is not None and not isinstance(
        protocol["lr_scheduler_kwargs"], (dict, str)
    ):
        raise ValueError(f"{label}: training.lr_scheduler_kwargs must be an object, string, or null.")
    if protocol["optim_args"] is not None and not isinstance(protocol["optim_args"], (dict, str)):
        raise ValueError(f"{label}: training.optim_args must be an object, string, or null.")
    for field in ("optimizer_target_modules", "optimizer_target_module_names"):
        if not isinstance(protocol[field], list) or any(
            not isinstance(item, str) for item in protocol[field]
        ):
            raise ValueError(f"{label}: training.{field} must be a list of strings.")
    if protocol["optimizer_target_module_count"] is not None and (
        not isinstance(protocol["optimizer_target_module_count"], int)
        or isinstance(protocol["optimizer_target_module_count"], bool)
        or protocol["optimizer_target_module_count"] < 0
    ):
        raise ValueError(f"{label}: training.optimizer_target_module_count must be a non-negative integer or null.")

    runtime = protocol["runtime"]
    if not isinstance(runtime, dict):
        raise ValueError(f"{label}: training.runtime must be an object.")
    runtime_fields = (
        "python_version",
        "torch_version",
        "transformers_version",
        "accelerate_version",
        "torch_cuda_runtime_version",
        "cuda_available",
        "visible_device_count",
        "visible_devices",
    )
    for field in runtime_fields:
        if field not in runtime:
            raise ValueError(f"{label}: training runtime is missing {field}.")
    for field in (
        "python_version",
        "torch_version",
        "transformers_version",
        "accelerate_version",
    ):
        require_value(label, f"training.runtime.{field}", runtime[field])
    if not isinstance(runtime["cuda_available"], bool):
        raise ValueError(f"{label}: training.runtime.cuda_available must be a boolean.")
    device_count = runtime["visible_device_count"]
    devices = runtime["visible_devices"]
    if (
        not isinstance(device_count, int)
        or isinstance(device_count, bool)
        or device_count < 0
        or not isinstance(devices, list)
        or len(devices) != device_count
    ):
        raise ValueError(f"{label}: training runtime has an invalid visible-device inventory.")
    for device in devices:
        if not isinstance(device, dict) or not all(
            key in device for key in ("name", "compute_capability", "total_memory_gib")
        ):
            raise ValueError(f"{label}: training runtime has an incomplete device record.")
    if runtime["cuda_available"] != (device_count > 0):
        raise ValueError(f"{label}: CUDA availability does not match the visible-device inventory.")
    protocol["runtime"] = {field: runtime[field] for field in runtime_fields}
    return protocol


def validate_peft_version_match(runs: list[tuple[str, dict[str, Any]]]) -> None:
    versions = [
        (label, report["training"].get("peft_version"))
        for label, report in runs
        if report.get("method") in PEFT_METHODS
    ]
    if len(versions) > 1 and any(version != versions[0][1] for _, version in versions[1:]):
        raise ValueError(
            "PEFT method comparisons require the same recorded PEFT version:\n"
            + json.dumps(
                [{"label": label, "peft_version": version} for label, version in versions],
                ensure_ascii=False,
                indent=2,
            )
        )


def training_lineage_label(
    report: dict[str, Any], selection: dict[str, Any] | None
) -> str:
    if selection is not None:
        return "已核验"
    model = report.get("model", {})
    model_path = model.get("id_or_path")
    base_model = model.get("base_model_name_or_path") or model_path
    model_revision = model.get("revision")
    base_revision = model.get("base_revision") or model_revision
    if (
        report.get("training_provenance", {}).get("status") == "unavailable"
        and not report.get("method")
        and model_path == base_model
        and model_revision == base_revision
    ):
        return "基座"
    return "未核验"


def scope_comparison_training_protocol(report: dict[str, Any], label: str) -> dict[str, Any]:
    training = report["training"]
    model = report["model"]
    data = report["data"]
    implementation = report["code_provenance"]
    runtime = report.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError(f"{label}: runtime snapshot is required for a loss-scope comparison.")
    visible_device_count = runtime.get("visible_device_count")
    if (
        runtime.get("cuda_available") is not True
        or not isinstance(visible_device_count, int)
        or isinstance(visible_device_count, bool)
        or visible_device_count < 1
    ):
        raise ValueError(f"{label}: loss-scope comparison requires the recorded CUDA evaluation device.")
    runtime_signature = {
        field: runtime.get(field)
        for field in (
            "python_version",
            "torch_version",
            "transformers_version",
            "accelerate_version",
            "torch_cuda_runtime_version",
            "cuda_visible_devices",
            "visible_device_count",
            "visible_devices",
        )
    }
    if not isinstance(runtime_signature["visible_devices"], list) or not runtime_signature["visible_devices"]:
        raise ValueError(f"{label}: runtime snapshot has no visible CUDA device details.")
    protocol = {
        "max_steps": training.get("max_steps"),
        "max_train_samples": training.get("max_train_samples"),
        "train_rows": data.get("train_rows"),
        "per_device_batch_size": training.get("per_device_batch_size"),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps"),
        "learning_rate": training.get("learning_rate"),
        "seed": training.get("seed"),
        "gradient_checkpointing": training.get("gradient_checkpointing"),
        "dtype": model.get("dtype"),
        "runner_sha256": implementation.get("runner_sha256"),
        "requirements_sha256": implementation.get("requirements_sha256"),
        "runtime": runtime_signature,
    }
    for field in ("max_steps", "per_device_batch_size", "gradient_accumulation_steps"):
        value = protocol[field]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{label}: training.{field} must be a positive integer.")
    max_train_samples = protocol["max_train_samples"]
    if (
        not isinstance(max_train_samples, int)
        or isinstance(max_train_samples, bool)
        or max_train_samples < 0
    ):
        raise ValueError(f"{label}: training.max_train_samples must be a non-negative integer.")
    train_rows = protocol["train_rows"]
    if not isinstance(train_rows, int) or isinstance(train_rows, bool) or train_rows < 1:
        raise ValueError(f"{label}: data.train_rows must be a positive integer.")
    if max_train_samples and train_rows > max_train_samples:
        raise ValueError(f"{label}: data.train_rows exceeds training.max_train_samples.")
    learning_rate = protocol["learning_rate"]
    if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool) or learning_rate <= 0:
        raise ValueError(f"{label}: training.learning_rate must be positive.")
    seed = protocol["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"{label}: training.seed must be an integer.")
    if not isinstance(protocol["gradient_checkpointing"], bool):
        raise ValueError(f"{label}: training.gradient_checkpointing must be a boolean.")
    require_value(label, "model.dtype", protocol["dtype"])
    for field in ("runner_sha256", "requirements_sha256"):
        value = protocol[field]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{label}: code provenance has an invalid {field}.")
    return protocol


def artifact_bytes(report: dict[str, Any]) -> int | None:
    artifacts = report.get("artifacts", {})
    model = report.get("model", {})
    artifact_path = (
        artifacts.get("adapter_dir")
        or artifacts.get("checkpoint_dir")
        or model.get("id_or_path")
    )
    if not isinstance(artifact_path, str):
        return None
    path = Path(artifact_path).expanduser()
    if not path.is_dir():
        return None
    return sum(file_path.stat().st_size for file_path in path.rglob("*") if file_path.is_file())


def training_resource(report: dict[str, Any], name: str) -> Any:
    provenance = report.get("training_provenance", {})
    if provenance.get("status") not in {"current_run", "linked_source_run"}:
        return None
    return report.get("training", {}).get(name)


def remove_optimizer_treatment(protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        field: value
        for field, value in protocol.items()
        if field not in OPTIMIZER_TREATMENT_FIELDS
    }


def optimizer_treatment(report: dict[str, Any]) -> dict[str, Any]:
    training = report["training"]
    return {field: training.get(field) for field in sorted(OPTIMIZER_TREATMENT_FIELDS)}


def main() -> int:
    args = parse_args()
    if sum(
        bool(value)
        for value in (
            args.allow_loss_scope_difference,
            args.allow_training_protocol_difference,
            args.allow_optimizer_difference,
        )
    ) > 1:
        raise ValueError(
            "The loss-scope, training-protocol, and optimizer difference flags are mutually exclusive."
        )
    runs = [load_report(item) for item in args.report]
    if len(runs) < 2:
        raise ValueError("Provide at least two reports for a comparison.")
    labels = [label for label, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("Comparison labels must be unique.")
    for label, report in runs:
        validate_report(label, report)
    validate_peft_version_match(runs)

    sample_selections = [
        (label, training_sample_selection_contract(label, report))
        for label, report in runs
    ]
    verified_selections = [
        (label, contract)
        for label, contract in sample_selections
        if contract is not None
    ]
    if len(verified_selections) > 1:
        reference_selection = verified_selections[0][1]
        if any(contract != reference_selection for _, contract in verified_selections[1:]):
            details = [
                {"label": label, "training_sample_selection": contract}
                for label, contract in verified_selections
            ]
            raise ValueError(
                "Refusing to compare trained branches with different training sample selections:\n"
                + json.dumps(details, ensure_ascii=False, indent=2)
            )

    training_protocols = [
        (label, training_protocol_contract(label, report))
        for label, report in runs
    ]
    verified_protocols = [
        (label, contract)
        for label, contract in training_protocols
        if contract is not None
    ]
    training_protocols_match = len(verified_protocols) > 1 and all(
        contract == verified_protocols[0][1]
        for _, contract in verified_protocols[1:]
    )
    optimizer_comparison_controlled = False
    if args.allow_optimizer_difference:
        if len(verified_protocols) != len(runs):
            raise ValueError(
                "A controlled optimizer comparison requires a verifiable training protocol for every report."
            )
        normalized_protocols = [
            remove_optimizer_treatment(protocol) for _, protocol in verified_protocols
        ]
        details = [
            {"label": label, "training_protocol": contract}
            for label, contract in verified_protocols
        ]
        if any(protocol != normalized_protocols[0] for protocol in normalized_protocols[1:]):
            raise ValueError(
                "Refusing the optimizer comparison: training conditions differ outside the optimizer treatment.\n"
                + json.dumps(details, ensure_ascii=False, indent=2)
            )
        code_provenance_signatures = {
            json.dumps(report.get("code_provenance"), ensure_ascii=False, sort_keys=True)
            for _, report in runs
        }
        if len(code_provenance_signatures) != 1:
            raise ValueError(
                "A controlled optimizer comparison requires identical runner and dependency hashes."
            )
        optimizer_names = {report["training"].get("optimizer") for _, report in runs}
        if not {"adamw_torch", "galore_adamw"}.issubset(optimizer_names):
            raise ValueError(
                "--allow-optimizer-difference requires at least one adamw_torch branch and one galore_adamw branch."
            )
        treatment_signatures = {
            json.dumps(optimizer_treatment(report), ensure_ascii=False, sort_keys=True)
            for _, report in runs
        }
        if len(treatment_signatures) < 2:
            raise ValueError("The reports do not contain different optimizer treatments.")
        optimizer_comparison_controlled = True
    if len(verified_protocols) > 1 and not training_protocols_match:
        details = [
            {"label": label, "training_protocol": contract}
            for label, contract in verified_protocols
        ]
        if not args.allow_optimizer_difference and not args.allow_training_protocol_difference:
            raise ValueError(
                "Refusing to compare trained branches with different optimization/runtime protocols. "
                "Use --allow-training-protocol-difference only for quality/cost reference, not a "
                "controlled method comparison:\n"
                + json.dumps(details, ensure_ascii=False, indent=2)
            )

    if args.allow_loss_scope_difference:
        loss_scopes = {report["data"]["loss_scope"] for _, report in runs}
        if loss_scopes != {"full_sequence", "assistant_only"}:
            raise ValueError(
                "--allow-loss-scope-difference requires both full_sequence and assistant_only reports."
            )
        protocols = [
            scope_comparison_training_protocol(report, label)
            for label, report in runs
        ]
        if any(protocol != protocols[0] for protocol in protocols[1:]):
            raise ValueError(
                "Loss-scope comparison requires the same training sample selection, "
                "steps, batch/accumulation, learning rate, seed, gradient checkpointing, "
                "dtype, code/dependencies, and CUDA runtime."
            )

    contracts = [
        comparison_contract(
            report,
            allow_loss_scope_difference=args.allow_loss_scope_difference,
        )
        for _, report in runs
    ]
    reference = contracts[0]
    if any(contract != reference for contract in contracts[1:]):
        details = [
            {"label": label, "contract": contract}
            for (label, _), contract in zip(runs, contracts, strict=True)
        ]
        raise ValueError(
            "Refusing to compare runs with different base/data/eval/loss contracts:\n"
            + json.dumps(details, ensure_ascii=False, indent=2)
        )

    print(
        "| 分支 | optimizer | optimizer 参数 | 训练集血缘 | loss scope | 训练样本 | eval 监督 token | 实际/配置 steps | exact action accuracy | "
        "macro-F1 | valid JSON | 可训练参数 | optimizer 状态 MiB | 峰值 allocated GiB | 峰值 reserved GiB | 样本/秒 | 训练用时秒 | adapter/checkpoint MB |"
    )
    print("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (label, report), (_, selection) in zip(runs, sample_selections, strict=True):
        training = report.get("training", {})
        metrics = training["task_generation_metrics"]
        parameter_count = report.get("model", {}).get("trainable_parameter_count")
        peak = training_resource(report, "peak_allocated_gib")
        peak_reserved = training_resource(report, "peak_reserved_gib")
        samples_per_second = training_resource(report, "training_samples_per_second")
        elapsed = training_resource(report, "elapsed_seconds")
        optimizer_state_bytes = training_resource(report, "optimizer_state_tensor_bytes")
        size = artifact_bytes(report)
        print(
            "| {label} | {optimizer} | {optimizer_args} | {lineage} | {scope} | {train_rows} | {targets} | {steps} | {accuracy} | {f1} | {valid} | "
            "{params} | {optimizer_state} | {peak} | {peak_reserved} | {samples_per_second} | {seconds} | {size} |".format(
                label=label,
                optimizer=report["training"].get("optimizer") or "—",
                optimizer_args=report["training"].get("optim_args") or "—",
                lineage=training_lineage_label(report, selection),
                scope=report["data"]["loss_scope"],
                train_rows=report["data"].get("train_rows") if report["data"].get("train_rows") is not None else "—",
                targets=report["data"]["eval_supervised_next_tokens"],
                steps=(
                    f"{training.get('actual_train_steps')}/{training.get('max_steps')}"
                    if training.get("actual_train_steps") is not None
                    and training.get("max_steps") is not None
                    else "—"
                ),
                accuracy=metrics["exact_action_accuracy"],
                f1=metrics["macro_f1"],
                valid=metrics["valid_json_rate"],
                params=parameter_count if parameter_count is not None else "—",
                optimizer_state=(
                    round(optimizer_state_bytes / (1024**2), 3)
                    if optimizer_state_bytes is not None
                    else "—"
                ),
                peak=peak if peak is not None else "—",
                peak_reserved=peak_reserved if peak_reserved is not None else "—",
                samples_per_second=(
                    round(samples_per_second, 3)
                    if samples_per_second is not None
                    else "—"
                ),
                seconds=elapsed if elapsed is not None else "—",
                size=round(size / (1024**2), 3) if size is not None else "—",
            )
        )
    if len(verified_selections) > 1:
        print("训练集血缘已核验；所有有训练来源的分支使用相同 manifest、train 文件/lineage、所选 sample_id 集合、样本数和样本上限。")
    elif len(verified_selections) == 1:
        print("只有一个分支有可核验训练血缘；无法关联训练报告的微调分支仅提供 dev 质量参考，不能据此声称训练条件匹配。")
    else:
        print("没有报告提供可核验训练血缘；结果仅用于 dev 质量参考，不能声称训练条件匹配。")
    unverified_labels = [
        label
        for (label, report), (_, selection) in zip(runs, sample_selections, strict=True)
        if training_lineage_label(report, selection) == "未核验"
    ]
    if unverified_labels:
        print(
            "无训练来源的微调分支仅作质量参考："
            + ", ".join(unverified_labels)
            + "."
        )
    baseline_labels = [
        label
        for (label, report), (_, selection) in zip(runs, sample_selections, strict=True)
        if training_lineage_label(report, selection) == "基座"
    ]
    if baseline_labels:
        print("基座评估不涉及训练样本选择：" + ", ".join(baseline_labels) + ".")
    if optimizer_comparison_controlled:
        common_protocol = remove_optimizer_treatment(verified_protocols[0][1])
        print("训练协议受控：除 optimizer、GaLore 参数、目标模块和 GaLore 包版本外，其余训练设置、数据选择、运行环境与代码来源均匹配。")
        print("共同训练协议：")
        print(json.dumps(common_protocol, ensure_ascii=False, indent=2))
        print("各分支 optimizer treatment：")
        print(
            json.dumps(
                [
                    {"label": label, "optimizer_treatment": optimizer_treatment(report)}
                    for label, report in runs
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
    elif training_protocols_match:
        print("训练协议已核验；所有有训练来源的分支使用相同的训练预算、优化器/调度器、数值设置和运行环境。")
        print("训练协议合同：")
        print(json.dumps(verified_protocols[0][1], ensure_ascii=False, indent=2))
    elif len(verified_protocols) > 1:
        print(
            "训练协议不一致；本表只作质量/成本参考，不能把差异归因于微调方法。"
            if args.allow_training_protocol_difference
            else "训练协议不一致。"
        )
        print("各分支训练协议：")
        print(
            json.dumps(
                [
                    {"label": label, "training_protocol": contract}
                    for label, contract in verified_protocols
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
    elif len(verified_protocols) == 1:
        print("只有一个微调分支具有可核验的完整训练协议；其余微调结果仅作质量参考。")
    else:
        print("没有微调分支提供可核验的完整训练协议；结果仅作质量参考。")
    print("\n比较合同：")
    print(json.dumps(reference, ensure_ascii=False, indent=2))
    if args.allow_loss_scope_difference:
        print(
            "\n比较口径：该模式只比较同一完整 dev、Base、数据、tokenizer、截断和解码合同下的生成任务指标；"
            "训练配置也必须相同。loss_scope 与 eval 监督 token 数按分支展示，但不进入共同合同，"
            "dev loss 不用于 full_sequence 与 assistant_only 的横向排名。"
        )
    print(
        "\n解释：比较器只接受完整 dev 生成评估并校验预测文件 hash/行数。"
        "训练资源列只采用当前训练报告或与模型工件路径匹配的训练源报告；"
        "未能关联训练源时显示为 —。质量指标仍需结合逐条错例复核。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
