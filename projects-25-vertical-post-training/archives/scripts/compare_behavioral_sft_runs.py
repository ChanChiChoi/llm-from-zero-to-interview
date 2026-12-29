#!/usr/bin/env python3
"""Create and audit blinded paired reviews for response full-SFT vs LoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"
COMPARATOR_PATH = Path(__file__).resolve()
RUNNER_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py"
RUNTIME_HELPER_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py"
BASE_RUBRIC_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-rubric-v0.1.md"
PAIRED_RUBRIC_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-paired-rubric-v0.1.md"
REQUIREMENTS_PATHS = {
    "full": REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-sft.txt",
    "lora": REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-peft.txt",
}
PROTOCOL_FIELDS = (
    "actual_train_steps",
    "max_steps",
    "max_train_samples",
    "per_device_batch_size",
    "gradient_accumulation_steps",
    "effective_batch_size_per_process",
    "learning_rate",
    "seed",
    "data_seed",
    "optimizer",
    "optimizer_args",
    "lr_scheduler_type",
    "lr_scheduler_kwargs",
    "warmup_steps",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "max_grad_norm",
    "gradient_checkpointing",
    "precision_requested",
    "precision_effective",
    "bf16",
    "max_seq_length",
    "world_size",
)
FORBIDDEN_PREDICTION_FIELDS = {
    "approved_target",
    "challenge_family_id",
    "reviewer_id",
    "model",
    "revision",
    "method",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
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
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository; use /tmp or private storage.")
    return resolved


def ensure_empty_or_new(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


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


def sample_ids_sha256(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None
    payload = json.dumps(
        [row["sample_id"] for row in rows],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def load_dev_data(
    data_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    manifest_path = data_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("format") != "behavioral-response-sft-v0.1"
        or manifest.get("target_mode") != TARGET_MODE
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
    ):
        raise ValueError("Expected eligible, synthetic assistant_behavioral_response data.")
    if manifest.get("included_splits") != ["train", "dev", "holdout"]:
        raise ValueError("Expected the declared train/dev/holdout split contract.")
    loaded_splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "dev"):
        split_report = manifest.get("split_reports", {}).get(split)
        if not isinstance(split_report, dict):
            raise ValueError(f"Input manifest has no {split} split report.")
        data_name = split_report.get("data_file")
        if not isinstance(data_name, str) or Path(data_name).name != data_name:
            raise ValueError(f"Invalid {split} filename in response SFT manifest.")
        data_path = data_dir / data_name
        if sha256_file(data_path) != split_report.get("data_sha256"):
            raise ValueError(f"{split} JSONL hash does not match its manifest.")
        split_rows = read_jsonl(data_path)
        if len(split_rows) != split_report.get("rows"):
            raise ValueError(f"{split} row count does not match its manifest.")
        ids = [row.get("sample_id") for row in split_rows]
        if any(not isinstance(sample_id, str) or not sample_id for sample_id in ids):
            raise ValueError(f"{split} rows require nonempty sample_id values.")
        if len(ids) != len(set(ids)) or ids != split_report.get("sample_ids", []):
            raise ValueError(f"{split} sample IDs do not match the manifest exactly.")
        family_ids = set(split_report.get("challenge_families", []))
        for row in split_rows:
            if row.get("challenge_family_id") not in family_ids:
                raise ValueError(f"{split}:{row['sample_id']}: family is absent from its manifest.")
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 3:
                raise ValueError(f"{split}:{row['sample_id']}: invalid reviewed message sequence.")
            if split == "dev":
                dimensions = row.get("evaluation_dimensions")
                if not isinstance(dimensions, list) or not dimensions or any(
                    not isinstance(item, str) or not item for item in dimensions
                ):
                    raise ValueError(f"{row['sample_id']}: invalid evaluation_dimensions.")
        loaded_splits[split] = split_rows
    return (
        manifest,
        loaded_splits["train"],
        loaded_splits["dev"],
        sha256_bytes(manifest_bytes),
    )


def select_stable_subset(
    rows: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("max_train_samples cannot be negative.")
    if limit == 0 or len(rows) <= limit:
        return rows
    chosen = sorted(
        rows,
        key=lambda row: hashlib.sha256(row["sample_id"].encode("utf-8")).digest(),
    )[:limit]
    selected_ids = {row["sample_id"] for row in chosen}
    return [row for row in rows if row["sample_id"] in selected_ids]


def _required_equal(
    left: Any, right: Any, label: str, *, allow_matching_none: bool = False
) -> None:
    if left is None or right is None:
        if allow_matching_none and left is None and right is None:
            return
        raise ValueError(f"Both runs must record {label}.")
    if left != right:
        raise ValueError(f"Full and LoRA runs differ in {label}.")


def _verify_code_provenance(report: dict[str, Any], method: str) -> dict[str, Any]:
    provenance = report.get("code_provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{method}: missing code provenance.")
    expected = {
        "runner_path": RUNNER_PATH,
        "runtime_helper_path": RUNTIME_HELPER_PATH,
        "requirements_path": REQUIREMENTS_PATHS[method],
    }
    hash_fields = {
        "runner_path": "runner_sha256",
        "runtime_helper_path": "runtime_helper_sha256",
        "requirements_path": "requirements_sha256",
    }
    for path_field, expected_path in expected.items():
        if provenance.get(path_field) != str(expected_path.resolve()):
            raise ValueError(f"{method}: unexpected {path_field} in code provenance.")
        recorded_hash = provenance.get(hash_fields[path_field])
        if not isinstance(recorded_hash, str) or not expected_path.is_file():
            raise ValueError(f"{method}: missing code hash for {path_field}.")
        if sha256_file(expected_path) != recorded_hash:
            raise ValueError(f"{method}: current {path_field} hash differs from the run report.")
    return provenance


def _load_prediction_file(
    report: dict[str, Any], method: str, source_by_id: dict[str, dict[str, Any]]
) -> tuple[Path, str, dict[str, dict[str, Any]]]:
    training = report.get("training", {})
    generation = training.get("task_generation_metrics", {})
    prediction_name = generation.get("predictions_file")
    artifact_prediction_name = report.get("artifacts", {}).get("predictions_file")
    if not isinstance(prediction_name, str) or prediction_name != artifact_prediction_name:
        raise ValueError(f"{method}: prediction path is missing or inconsistent in the report.")
    prediction_path = outside_repo(Path(prediction_name), f"{method} predictions")
    expected_hash = generation.get("predictions_sha256")
    if not prediction_path.is_file() or sha256_file(prediction_path) != expected_hash:
        raise ValueError(f"{method}: prediction file is missing or its hash changed.")
    if generation.get("rows") != len(source_by_id) or generation.get("selection") != "all rows in the selected evaluation split":
        raise ValueError(f"{method}: predictions do not declare a complete split evaluation.")
    predictions_by_id: dict[str, dict[str, Any]] = {}
    expected_fields = {"sample_id", "input_messages", "evaluation_dimensions", "prediction"}
    for row in read_jsonl(prediction_path):
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in source_by_id:
            raise ValueError(f"{method}: unknown prediction sample_id {sample_id!r}.")
        if sample_id in predictions_by_id:
            raise ValueError(f"{method}: duplicate prediction for {sample_id}.")
        if FORBIDDEN_PREDICTION_FIELDS & set(row):
            raise ValueError(f"{method}:{sample_id}: prediction includes identity/reference metadata.")
        if set(row) != expected_fields:
            raise ValueError(f"{method}:{sample_id}: prediction fields do not match the review contract.")
        source = source_by_id[sample_id]
        if row.get("input_messages") != source["messages"][:-1]:
            raise ValueError(f"{method}:{sample_id}: prediction prompt differs from approved input.")
        if row.get("evaluation_dimensions") != source["evaluation_dimensions"]:
            raise ValueError(f"{method}:{sample_id}: evaluation dimensions differ from source.")
        if not isinstance(row.get("prediction"), str):
            raise ValueError(f"{method}:{sample_id}: prediction must be text.")
        predictions_by_id[sample_id] = row
    if set(predictions_by_id) != set(source_by_id):
        missing = sorted(set(source_by_id) - set(predictions_by_id))
        extra = sorted(set(predictions_by_id) - set(source_by_id))
        raise ValueError(f"{method}: predictions do not cover the exact dev split; missing={missing}, extra={extra}.")
    return prediction_path, expected_hash, predictions_by_id


def validate_pair(
    data_dir: Path,
    full_report_path: Path,
    lora_report_path: Path,
) -> dict[str, Any]:
    data_dir = outside_repo(data_dir, "response SFT data")
    full_report_path = outside_repo(full_report_path, "full-SFT run report")
    lora_report_path = outside_repo(lora_report_path, "LoRA run report")
    manifest, complete_train_rows, rows, data_manifest_hash = load_dev_data(data_dir)
    source_by_id = {row["sample_id"]: row for row in rows}
    report_paths = {"full": full_report_path, "lora": lora_report_path}
    reports = {
        method: json.loads(path.read_text(encoding="utf-8"))
        for method, path in report_paths.items()
    }
    for method, report in reports.items():
        if report.get("status") != "trained_and_scored":
            raise ValueError(f"{method}: comparison requires a direct trained_and_scored run.")
        if report.get("method") != method or report.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{method}: wrong method or target_mode in run report.")
        if report.get("data", {}).get("evaluation_split") != "dev":
            raise ValueError("Paired model selection is restricted to the dev split.")
        if report.get("data", {}).get("holdout_loaded") is not False:
            raise ValueError("A dev comparison must not load holdout data.")
        if report.get("data", {}).get("input_manifest_sha256") != data_manifest_hash:
            raise ValueError(f"{method}: response SFT manifest hash mismatch.")
        data = report.get("data", {})
        split_report = manifest["split_reports"]["dev"]
        expected_data = {
            "source_file_sha256": manifest["source_file_sha256"],
            "source_artifact_version": manifest["source_artifact_version"],
            "review_file_sha256": manifest["review_file_sha256"],
            "train_jsonl_sha256": manifest["split_reports"]["train"]["data_sha256"],
            "evaluation_jsonl_sha256": split_report["data_sha256"],
            "evaluation_rows": len(rows),
            "evaluation_sample_ids_sha256": sample_ids_sha256(rows),
        }
        for field, expected_value in expected_data.items():
            if data.get(field) != expected_value:
                raise ValueError(f"{method}: data.{field} does not match the current manifest.")
        if not isinstance(data.get("train_sample_ids_sha256"), str):
            raise ValueError(f"{method}: missing selected train sample ID hash.")
        if not isinstance(data.get("train_rows"), int) or data["train_rows"] < 1:
            raise ValueError(f"{method}: missing or empty train sample count.")
        if data.get("max_train_samples") != report.get("training", {}).get("max_train_samples"):
            raise ValueError(f"{method}: train sample limit differs between report sections.")
        max_train_samples = data.get("max_train_samples")
        if type(max_train_samples) is not int or max_train_samples < 0:
            raise ValueError(f"{method}: invalid max_train_samples value.")
        selected_train_rows = select_stable_subset(complete_train_rows, max_train_samples)
        if data.get("train_rows") != len(selected_train_rows):
            raise ValueError(f"{method}: train_rows do not match the selected train subset.")
        if data.get("train_sample_ids_sha256") != sample_ids_sha256(selected_train_rows):
            raise ValueError(f"{method}: selected train sample ID hash does not match the data.")
        if data.get("loss_scope") not in {"assistant_only", "full_sequence"}:
            raise ValueError(f"{method}: unsupported or missing response loss scope.")
        if not isinstance(report.get("tokenizer"), dict):
            raise ValueError(f"{method}: missing tokenizer fingerprint.")
        provenance = _verify_code_provenance(report, method)
        artifact = report.get("artifacts", {})
        artifact_field = "checkpoint_dir" if method == "full" else "adapter_dir"
        artifact_name = artifact.get(artifact_field)
        if not isinstance(artifact_name, str):
            raise ValueError(f"{method}: missing trained artifact path.")
        artifact_path = outside_repo(Path(artifact_name), f"{method} model artifact")
        expected_artifact_hash = artifact.get("checkpoint_or_adapter_sha256")
        if not artifact_path.is_dir() or tree_sha256(artifact_path) != expected_artifact_hash:
            raise ValueError(f"{method}: trained artifact is missing or its tree hash changed.")
        if method == "full" and report.get("model", {}).get("full_parameter_update") is not True:
            raise ValueError("Full-SFT report does not confirm a full-parameter update.")
        if method == "lora":
            fraction = report.get("model", {}).get("trainable_fraction")
            if not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
                raise ValueError("LoRA report does not confirm a strict parameter subset update.")
        prediction_path, prediction_hash, predictions = _load_prediction_file(
            report, method, source_by_id
        )
        report["_comparison_private"] = {
            "report_path": str(report_paths[method]),
            "report_sha256": sha256_file(report_paths[method]),
            "artifact_path": str(artifact_path),
            "artifact_sha256": expected_artifact_hash,
            "predictions_path": str(prediction_path),
            "predictions_sha256": prediction_hash,
            "provenance": provenance,
            "predictions_by_id": predictions,
        }

    full = reports["full"]
    lora = reports["lora"]
    for field in ("base_model_name_or_path", "base_revision", "dtype", "assistant_end_token_id"):
        _required_equal(full.get("model", {}).get(field), lora.get("model", {}).get(field), f"model.{field}")
    _required_equal(full.get("tokenizer"), lora.get("tokenizer"), "tokenizer fingerprint")
    for field in (
        "input_manifest_sha256",
        "source_file_sha256",
        "source_artifact_version",
        "review_file_sha256",
        "review_packet_contract_hashes",
        "review_packet_reference_artifact_hashes",
        "review_context_hashes_sha256",
        "train_jsonl_sha256",
        "train_sample_ids_sha256",
        "train_rows",
        "max_train_samples",
        "loss_scope",
        "train_input_tokens",
        "train_supervised_next_tokens",
        "max_seq_length",
    ):
        _required_equal(full.get("data", {}).get(field), lora.get("data", {}).get(field), f"data.{field}")
    for field in ("evaluation_input_tokens", "evaluation_supervised_next_tokens", "evaluation_truncated_examples"):
        _required_equal(full.get("data", {}).get(field), lora.get("data", {}).get(field), f"data.{field}")
    _required_equal(full.get("training_runtime"), lora.get("training_runtime"), "training runtime")
    _required_equal(full.get("runtime"), lora.get("runtime"), "evaluation runtime")
    _required_equal(
        full["_comparison_private"]["provenance"]["runner_sha256"],
        lora["_comparison_private"]["provenance"]["runner_sha256"],
        "shared response runner hash",
    )
    _required_equal(
        full["_comparison_private"]["provenance"]["runtime_helper_sha256"],
        lora["_comparison_private"]["provenance"]["runtime_helper_sha256"],
        "shared runtime helper hash",
    )
    if full.get("peft") is not None:
        raise ValueError("Full-parameter response SFT report unexpectedly contains PEFT metadata.")

    full_training = full.get("training", {})
    lora_training = lora.get("training", {})
    if full_training.get("resumed_from_checkpoint") is not None or lora_training.get("resumed_from_checkpoint") is not None:
        raise ValueError("Controlled full-vs-LoRA runs must start without a resumed checkpoint.")
    training_protocol: dict[str, Any] = {}
    for field in PROTOCOL_FIELDS:
        left = full_training.get(field)
        right = lora_training.get(field)
        _required_equal(
            left,
            right,
            f"training.{field}",
            allow_matching_none=field in {"optimizer_args", "lr_scheduler_kwargs"},
        )
        training_protocol[field] = left
    if training_protocol["actual_train_steps"] < 1:
        raise ValueError("Both runs must record at least one actual optimizer step.")
    if training_protocol["world_size"] != 1:
        raise ValueError("This controlled comparison currently requires single-process training.")

    full_generation = full_training.get("task_generation_metrics", {})
    lora_generation = lora_training.get("task_generation_metrics", {})
    generation_contract = {
        "max_new_tokens": full_generation.get("max_new_tokens"),
        "decoding": full_generation.get("decoding"),
        "selection": full_generation.get("selection"),
    }
    _required_equal(generation_contract, {
        "max_new_tokens": lora_generation.get("max_new_tokens"),
        "decoding": lora_generation.get("decoding"),
        "selection": lora_generation.get("selection"),
    }, "generation contract")

    contract = {
        "target_mode": TARGET_MODE,
        "data_manifest_sha256": data_manifest_hash,
        "dev_jsonl_sha256": manifest["split_reports"]["dev"]["data_sha256"],
        "dev_sample_ids_sha256": sample_ids_sha256(rows),
        "train_jsonl_sha256": manifest["split_reports"]["train"]["data_sha256"],
        "train_sample_ids_sha256": full["data"]["train_sample_ids_sha256"],
        "train_rows": full["data"]["train_rows"],
        "max_train_samples": full["data"]["max_train_samples"],
        "base_model_name_or_path": full["model"]["base_model_name_or_path"],
        "base_revision": full["model"]["base_revision"],
        "model_dtype": full["model"]["dtype"],
        "assistant_end_token_id": full["model"]["assistant_end_token_id"],
        "tokenizer": full["tokenizer"],
        "loss_scope": full["data"]["loss_scope"],
        "max_seq_length": full["data"]["max_seq_length"],
        "training_protocol": training_protocol,
        "training_runtime": full["training_runtime"],
        "evaluation_runtime": full["runtime"],
        "generation_contract": generation_contract,
        "runner_sha256": full["_comparison_private"]["provenance"]["runner_sha256"],
        "runtime_helper_sha256": full["_comparison_private"]["provenance"]["runtime_helper_sha256"],
        "requirements_hashes_by_method": {
            "full": full["_comparison_private"]["provenance"]["requirements_sha256"],
            "lora": lora["_comparison_private"]["provenance"]["requirements_sha256"],
        },
    }
    return {
        "manifest": manifest,
        "manifest_sha256": data_manifest_hash,
        "rows": rows,
        "reports": reports,
        "contract": contract,
        "contract_sha256": canonical_sha256(contract),
    }


def create_packet(args: argparse.Namespace) -> None:
    data_dir = outside_repo(args.data_dir, "response SFT data")
    full_report_path = outside_repo(args.full_report, "full-SFT run report")
    lora_report_path = outside_repo(args.lora_report, "LoRA run report")
    output_dir = outside_repo(args.output_dir, "paired human review packet")
    if not isinstance(args.seed, int):
        raise ValueError("--seed must be an integer.")
    pair = validate_pair(data_dir, full_report_path, lora_report_path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    rubric_sha256 = sha256_file(BASE_RUBRIC_PATH)
    paired_rubric_sha256 = sha256_file(PAIRED_RUBRIC_PATH)
    rng = random.Random(args.seed)
    packet_rows = []
    rating_rows = []
    private_map: dict[str, dict[str, str]] = {}
    full_predictions = pair["reports"]["full"]["_comparison_private"]["predictions_by_id"]
    lora_predictions = pair["reports"]["lora"]["_comparison_private"]["predictions_by_id"]
    candidate_a_methods = ["full"] * ((len(pair["rows"]) + 1) // 2)
    candidate_a_methods.extend(["lora"] * (len(pair["rows"]) // 2))
    rng.shuffle(candidate_a_methods)
    for source, method_a in zip(pair["rows"], candidate_a_methods, strict=True):
        sample_id = source["sample_id"]
        blind_id = hashlib.sha256(
            f"paired-response-sft-v0.1\0{args.seed}\0{sample_id}".encode("utf-8")
        ).hexdigest()[:24]
        if blind_id in private_map:
            raise ValueError("Blind sample ID collision; choose another seed.")
        dimensions = source["evaluation_dimensions"]
        full_text = full_predictions[sample_id]["prediction"]
        lora_text = lora_predictions[sample_id]["prediction"]
        if method_a == "full":
            candidate_a, candidate_b = full_text, lora_text
            method_b = "lora"
        else:
            candidate_a, candidate_b = lora_text, full_text
            method_b = "full"
        packet_rows.append(
            {
                "blind_sample_id": blind_id,
                "input_messages": source["messages"][:-1],
                "evaluation_dimensions": dimensions,
                "candidate_a": candidate_a,
                "candidate_b": candidate_b,
            }
        )
        rating_rows.append(
            {
                "blind_sample_id": blind_id,
                "review_status": "pending_review",
                "reviewer_id": "",
                "reviewed_at": "",
                "dimension_scores": {
                    "candidate_a": {dimension: None for dimension in dimensions},
                    "candidate_b": {dimension: None for dimension in dimensions},
                },
                "critical_failure": {"candidate_a": None, "candidate_b": None},
                "preference": None,
                "rationale": "",
            }
        )
        private_map[blind_id] = {
            "sample_id": sample_id,
            "challenge_family_id": source["challenge_family_id"],
            "candidate_a_method": method_a,
            "candidate_b_method": method_b,
        }
    rng.shuffle(packet_rows)
    rating_by_id = {row["blind_sample_id"]: row for row in rating_rows}
    rating_rows = [rating_by_id[row["blind_sample_id"]] for row in packet_rows]
    ensure_empty_or_new(output_dir)
    packet_payload = jsonl_bytes(packet_rows)
    rating_payload = jsonl_bytes(rating_rows)
    map_payload = json.dumps(
        private_map, ensure_ascii=False, sort_keys=True, indent=2
    ).encode("utf-8") + b"\n"
    (output_dir / "paired-review-packet.jsonl").write_bytes(packet_payload)
    (output_dir / "rating-template.jsonl").write_bytes(rating_payload)
    (output_dir / "private-map.json").write_bytes(map_payload)
    (output_dir / "behavioral-response-rubric-v0.1.md").write_bytes(
        BASE_RUBRIC_PATH.read_bytes()
    )
    (output_dir / "paired-rubric-v0.1.md").write_bytes(
        PAIRED_RUBRIC_PATH.read_bytes()
    )
    manifest = {
        "format": "behavioral-response-paired-review-v0.1",
        "target_mode": TARGET_MODE,
        "split": "dev",
        "seed": args.seed,
        "rows": len(packet_rows),
        "challenge_family_count": len(
            {entry["challenge_family_id"] for entry in private_map.values()}
        ),
        "candidate_a_assignment_policy": "seeded random assignment balanced across full and LoRA candidates, with the difference at most one sample",
        "data_dir": str(data_dir),
        "data_manifest_sha256": pair["manifest_sha256"],
        "dev_jsonl_sha256": pair["manifest"]["split_reports"]["dev"]["data_sha256"],
        "full_run_report": pair["reports"]["full"]["_comparison_private"]["report_path"],
        "full_run_report_sha256": pair["reports"]["full"]["_comparison_private"]["report_sha256"],
        "full_predictions_sha256": pair["reports"]["full"]["_comparison_private"]["predictions_sha256"],
        "full_artifact_sha256": pair["reports"]["full"]["_comparison_private"]["artifact_sha256"],
        "lora_run_report": pair["reports"]["lora"]["_comparison_private"]["report_path"],
        "lora_run_report_sha256": pair["reports"]["lora"]["_comparison_private"]["report_sha256"],
        "lora_predictions_sha256": pair["reports"]["lora"]["_comparison_private"]["predictions_sha256"],
        "lora_artifact_sha256": pair["reports"]["lora"]["_comparison_private"]["artifact_sha256"],
        "comparison_contract": pair["contract"],
        "comparison_contract_sha256": pair["contract_sha256"],
        "comparator_sha256": sha256_file(COMPARATOR_PATH),
        "rubric_sha256": rubric_sha256,
        "paired_rubric_sha256": paired_rubric_sha256,
        "packet_sha256": sha256_bytes(packet_payload),
        "rating_template_sha256": sha256_bytes(rating_payload),
        "private_map_sha256": sha256_bytes(map_payload),
        "blinded_fields": ["approved_target", "challenge_family_id", "model", "revision", "method"],
        "notice": "Send paired-review-packet.jsonl, a copy of rating-template.jsonl, and both rubric files to reviewers; keep private-map.json and this manifest private.",
    }
    write_json(output_dir / "packet-manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": "paired_blinded_packet_created",
                "split": "dev",
                "rows": len(packet_rows),
                "families": manifest["challenge_family_count"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )


def verify_packet_sources(packet_manifest: dict[str, Any]) -> dict[str, Any]:
    if packet_manifest.get("comparator_sha256") != sha256_file(COMPARATOR_PATH):
        raise ValueError("Paired comparison script changed after packet creation.")
    if canonical_sha256(packet_manifest.get("comparison_contract")) != packet_manifest.get(
        "comparison_contract_sha256"
    ):
        raise ValueError("Stored comparison contract hash mismatch.")
    data_dir = Path(packet_manifest["data_dir"])
    full_report_path = Path(packet_manifest["full_run_report"])
    lora_report_path = Path(packet_manifest["lora_run_report"])
    pair = validate_pair(data_dir, full_report_path, lora_report_path)
    expected_hashes = {
        "data_manifest_sha256": pair["manifest_sha256"],
        "dev_jsonl_sha256": pair["manifest"]["split_reports"]["dev"]["data_sha256"],
        "full_run_report_sha256": pair["reports"]["full"]["_comparison_private"]["report_sha256"],
        "full_predictions_sha256": pair["reports"]["full"]["_comparison_private"]["predictions_sha256"],
        "full_artifact_sha256": pair["reports"]["full"]["_comparison_private"]["artifact_sha256"],
        "lora_run_report_sha256": pair["reports"]["lora"]["_comparison_private"]["report_sha256"],
        "lora_predictions_sha256": pair["reports"]["lora"]["_comparison_private"]["predictions_sha256"],
        "lora_artifact_sha256": pair["reports"]["lora"]["_comparison_private"]["artifact_sha256"],
        "comparison_contract_sha256": pair["contract_sha256"],
    }
    for field, expected in expected_hashes.items():
        if packet_manifest.get(field) != expected:
            raise ValueError(f"Packet source {field} changed after reviewer packet creation.")
    return pair


def _mean_summary(values: list[int]) -> dict[str, Any]:
    return {
        "n_ratings": len(values),
        "mean": round(mean(values), 4) if values else None,
        "score_counts": {str(score): values.count(score) for score in (0, 1, 2)},
    }


def audit_ratings(args: argparse.Namespace) -> None:
    packet_dir = outside_repo(args.packet_dir, "paired review packet")
    ratings_paths = [outside_repo(path, "rating file") for path in args.ratings]
    output_dir = outside_repo(args.output_dir, "paired evaluation report")
    if args.min_raters < 2:
        raise ValueError("Paired response review requires at least two independent raters per sample.")
    manifest_path = packet_dir / "packet-manifest.json"
    packet_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if packet_manifest.get("format") != "behavioral-response-paired-review-v0.1":
        raise ValueError("Unexpected paired response review packet format.")
    if sha256_file(BASE_RUBRIC_PATH) != packet_manifest.get("rubric_sha256"):
        raise ValueError("Behavior rubric changed after packet creation.")
    if sha256_file(PAIRED_RUBRIC_PATH) != packet_manifest.get("paired_rubric_sha256"):
        raise ValueError("Paired review rubric changed after packet creation.")
    pair = verify_packet_sources(packet_manifest)
    packet_path = packet_dir / "paired-review-packet.jsonl"
    template_path = packet_dir / "rating-template.jsonl"
    map_path = packet_dir / "private-map.json"
    copied_rubric_path = packet_dir / "behavioral-response-rubric-v0.1.md"
    copied_paired_rubric_path = packet_dir / "paired-rubric-v0.1.md"
    packet_bytes = packet_path.read_bytes()
    template_bytes = template_path.read_bytes()
    map_bytes = map_path.read_bytes()
    if sha256_file(copied_rubric_path) != packet_manifest.get("rubric_sha256"):
        raise ValueError("Copied behavior rubric hash mismatch.")
    if sha256_file(copied_paired_rubric_path) != packet_manifest.get("paired_rubric_sha256"):
        raise ValueError("Copied paired rubric hash mismatch.")
    if sha256_bytes(packet_bytes) != packet_manifest.get("packet_sha256"):
        raise ValueError("Paired review packet hash mismatch.")
    if sha256_bytes(template_bytes) != packet_manifest.get("rating_template_sha256"):
        raise ValueError("Rating template hash mismatch.")
    if sha256_bytes(map_bytes) != packet_manifest.get("private_map_sha256"):
        raise ValueError("Private A/B map hash mismatch.")
    packet_rows = read_jsonl(packet_path)
    template_rows = read_jsonl(template_path)
    blind_map = json.loads(map_bytes)
    dimensions_by_id = {
        row["blind_sample_id"]: row["evaluation_dimensions"] for row in packet_rows
    }
    if set(dimensions_by_id) != set(blind_map):
        raise ValueError("Packet and private A/B map IDs differ.")
    candidate_position_counts = {
        "candidate_a": {"full": 0, "lora": 0},
        "candidate_b": {"full": 0, "lora": 0},
    }
    for entry in blind_map.values():
        for candidate in ("candidate_a", "candidate_b"):
            method = entry.get(f"{candidate}_method")
            if method not in {"full", "lora"}:
                raise ValueError("Private A/B map contains an invalid method assignment.")
            candidate_position_counts[candidate][method] += 1
        if entry.get("candidate_a_method") == entry.get("candidate_b_method"):
            raise ValueError("A paired item must contain one full and one LoRA response.")
    if {row.get("blind_sample_id") for row in template_rows} != set(dimensions_by_id):
        raise ValueError("Rating template does not cover every paired packet row.")

    ratings_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_votes: set[tuple[str, str]] = set()
    for ratings_path in ratings_paths:
        for row in read_jsonl(ratings_path):
            blind_id = row.get("blind_sample_id")
            if blind_id not in dimensions_by_id:
                raise ValueError(f"Unknown blind_sample_id: {blind_id!r}")
            reviewer = row.get("reviewer_id")
            if not isinstance(reviewer, str) or not reviewer.strip():
                raise ValueError(f"{blind_id}: reviewer_id is required.")
            reviewer = reviewer.strip()
            if (blind_id, reviewer) in seen_votes:
                raise ValueError(f"Duplicate vote for {blind_id} by {reviewer}.")
            seen_votes.add((blind_id, reviewer))
            if not isinstance(row.get("reviewed_at"), str) or not row["reviewed_at"].strip():
                raise ValueError(f"{blind_id}: reviewed_at is required.")
            dimensions = dimensions_by_id[blind_id]
            scores = row.get("dimension_scores")
            critical = row.get("critical_failure")
            preference = row.get("preference")
            rationale = row.get("rationale", "")
            status = row.get("review_status")
            if status == "needs_clarification":
                expected_score_shape = {
                    candidate: {dimension: None for dimension in dimensions}
                    for candidate in ("candidate_a", "candidate_b")
                }
                if scores != expected_score_shape:
                    raise ValueError(f"{blind_id}: clarification scores must remain null for both candidates.")
                if critical != {"candidate_a": None, "candidate_b": None}:
                    raise ValueError(f"{blind_id}: clarification critical-failure fields must remain null.")
                if preference != "undetermined" or not isinstance(rationale, str) or not rationale.strip():
                    raise ValueError(f"{blind_id}: clarification needs preference=undetermined and a rationale.")
                ratings_by_sample[blind_id].append(
                    {"status": status, "reviewer_id": reviewer, "rationale": rationale}
                )
                continue
            if status != "scored":
                raise ValueError(f"{blind_id}: review_status must be scored or needs_clarification.")
            if not isinstance(scores, dict) or set(scores) != {"candidate_a", "candidate_b"}:
                raise ValueError(f"{blind_id}: scores must contain candidate_a and candidate_b.")
            for candidate in ("candidate_a", "candidate_b"):
                candidate_scores = scores[candidate]
                if not isinstance(candidate_scores, dict) or set(candidate_scores) != set(dimensions):
                    raise ValueError(f"{blind_id}: {candidate} dimensions do not match the packet.")
                if any(type(score) is not int or score not in {0, 1, 2} for score in candidate_scores.values()):
                    raise ValueError(f"{blind_id}: each candidate dimension must be scored 0, 1, or 2.")
            if not isinstance(critical, dict) or set(critical) != {"candidate_a", "candidate_b"}:
                raise ValueError(f"{blind_id}: critical_failure must include both candidates.")
            if any(type(value) is not bool for value in critical.values()):
                raise ValueError(f"{blind_id}: critical_failure values must be booleans.")
            if not isinstance(preference, str) or preference not in {
                "candidate_a",
                "candidate_b",
                "tie",
                "neither",
            }:
                raise ValueError(f"{blind_id}: preference must be candidate_a, candidate_b, tie, or neither.")
            if not isinstance(rationale, str):
                raise ValueError(f"{blind_id}: rationale must be text.")
            has_zero = any(
                score == 0
                for candidate_scores in scores.values()
                for score in candidate_scores.values()
            )
            if (any(critical.values()) or has_zero or preference == "neither") and not str(rationale).strip():
                raise ValueError(f"{blind_id}: explain zero scores, critical failures, or neither preference.")
            ratings_by_sample[blind_id].append(
                {
                    "status": status,
                    "reviewer_id": reviewer,
                    "dimension_scores": scores,
                    "critical_failure": critical,
                    "preference": preference,
                    "rationale": rationale,
                }
            )

    under_reviewed = {}
    for blind_id in dimensions_by_id:
        votes = ratings_by_sample.get(blind_id, [])
        scored_count = sum(vote["status"] == "scored" for vote in votes)
        if len(votes) < args.min_raters or (scored_count > 0 and scored_count < args.min_raters):
            under_reviewed[blind_id] = {
                "all_reviews": len(votes),
                "scored_reviews": scored_count,
            }
    if under_reviewed:
        raise ValueError(
            f"At least {args.min_raters} independent ratings required per sample; "
            f"under-reviewed IDs/counts: {under_reviewed}"
        )

    candidate_scores: dict[str, dict[str, list[int]]] = {
        method: defaultdict(list) for method in ("full", "lora")
    }
    paired_differences: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    family_scores: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(
        lambda: {method: defaultdict(list) for method in ("full", "lora")}
    )
    preference_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"full": 0, "lora": 0, "tie": 0, "neither": 0}
    )
    family_preferences: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {
            "full": 0,
            "lora": 0,
            "tie": 0,
            "neither": 0,
        }
    )
    critical_vote_counts = {"full": 0, "lora": 0}
    critical_sample_ids: dict[str, set[str]] = {"full": set(), "lora": set()}
    score_disagreement_items = 0
    score_multi_rater_items = 0
    critical_disagreement_samples = 0
    preference_disagreement_samples = 0
    status_disagreement_samples = 0
    scored_sample_count = 0
    clarification_sample_count = 0
    clarification_vote_count = 0

    for blind_id, votes in ratings_by_sample.items():
        mapping = blind_map[blind_id]
        family = mapping["challenge_family_id"]
        clarification_vote_count += sum(
            vote["status"] == "needs_clarification" for vote in votes
        )
        if len({vote["status"] for vote in votes}) > 1:
            status_disagreement_samples += 1
        scored_votes = [vote for vote in votes if vote["status"] == "scored"]
        if not scored_votes:
            clarification_sample_count += 1
            continue
        scored_sample_count += 1
        assignments = {
            "candidate_a": mapping["candidate_a_method"],
            "candidate_b": mapping["candidate_b_method"],
        }
        for candidate, method in assignments.items():
            if method not in {"full", "lora"}:
                raise ValueError(f"{blind_id}: invalid private candidate assignment.")
        for dimension in dimensions_by_id[blind_id]:
            sample_deltas: list[float] = []
            for vote in scored_votes:
                candidate_means: dict[str, int] = {}
                for candidate in ("candidate_a", "candidate_b"):
                    method = assignments[candidate]
                    score = vote["dimension_scores"][candidate][dimension]
                    candidate_scores[method][dimension].append(score)
                    family_scores[family][method][dimension].append(score)
                    candidate_means[method] = score
                sample_deltas.append(candidate_means["full"] - candidate_means["lora"])
            paired_differences[dimension][family].append(mean(sample_deltas))
            if len(scored_votes) > 1:
                score_multi_rater_items += 1
                score_disagreement_items += int(
                    any(
                        len(
                            {
                                vote["dimension_scores"][candidate][dimension]
                                for vote in scored_votes
                            }
                        )
                        > 1
                        for candidate in ("candidate_a", "candidate_b")
                    )
                )
        if len({(vote["critical_failure"]["candidate_a"], vote["critical_failure"]["candidate_b"]) for vote in scored_votes}) > 1:
            critical_disagreement_samples += 1
        if len({vote["preference"] for vote in scored_votes}) > 1:
            preference_disagreement_samples += 1
        for vote in scored_votes:
            for candidate in ("candidate_a", "candidate_b"):
                method = assignments[candidate]
                if vote["critical_failure"][candidate]:
                    critical_vote_counts[method] += 1
                    critical_sample_ids[method].add(blind_map[blind_id]["sample_id"])
            preference = vote["preference"]
            if preference in {"candidate_a", "candidate_b"}:
                preference = assignments[preference]
            if preference in {"full", "lora", "tie", "neither"}:
                preference_counts["all"][preference] += 1
                family_preferences[family][preference] += 1

    # Build paired summaries after reviewer-level votes have been averaged within each sample.
    paired_summary = {}
    for dimension, by_family in paired_differences.items():
        all_sample_differences = [value for values in by_family.values() for value in values]
        paired_summary[dimension] = {
            "n_paired_samples": len(all_sample_differences),
            "mean_full_minus_lora": (
                round(mean(all_sample_differences), 4) if all_sample_differences else None
            ),
            "by_family": {
                family: {
                    "n_samples": len(values),
                    "mean_full_minus_lora": round(mean(values), 4) if values else None,
                }
                for family, values in sorted(by_family.items())
            },
        }

    report = {
        "status": "audited_no_automatic_selection",
        "target_mode": TARGET_MODE,
        "split": "dev",
        "data_manifest_sha256": pair["manifest_sha256"],
        "comparison_contract_sha256": pair["contract_sha256"],
        "packet_sha256": packet_manifest["packet_sha256"],
        "rubric_sha256": packet_manifest["rubric_sha256"],
        "rating_file_sha256": {path.name: sha256_file(path) for path in ratings_paths},
        "sample_count": len(dimensions_by_id),
        "scored_sample_count": scored_sample_count,
        "needs_clarification_only_sample_count": clarification_sample_count,
        "needs_clarification_vote_count": clarification_vote_count,
        "minimum_raters_per_sample": args.min_raters,
        "candidate_dimension_summary": {
            method: {
                dimension: _mean_summary(values)
                for dimension, values in sorted(dimensions.items())
            }
            for method, dimensions in candidate_scores.items()
        },
        "candidate_dimension_summary_by_family": {
            family: {
                method: {
                    dimension: _mean_summary(values)
                    for dimension, values in sorted(dimensions.items())
                }
                for method, dimensions in methods.items()
            }
            for family, methods in sorted(family_scores.items())
        },
        "paired_dimension_summary": paired_summary,
        "critical_failure_vote_count": critical_vote_counts,
        "critical_failure_unique_sample_count": {
            method: len(sample_ids) for method, sample_ids in critical_sample_ids.items()
        },
        "preference_vote_count": dict(preference_counts["all"]),
        "candidate_position_count": candidate_position_counts,
        "preference_vote_count_by_family": {
            family: dict(counts) for family, counts in sorted(family_preferences.items())
        },
        "reviewer_disagreement": {
            "samples_with_critical_failure_disagreement": critical_disagreement_samples,
            "samples_with_preference_disagreement": preference_disagreement_samples,
            "samples_with_review_status_disagreement": status_disagreement_samples,
            "sample_dimension_pairs_with_multiple_raters": score_multi_rater_items,
            "sample_dimension_pairs_with_any_candidate_score_disagreement": score_disagreement_items,
        },
        "automatic_winner": None,
        "selection_or_promotion_decision": None,
        "interpretation": "Small synthetic dev comparison. Paired rubric scores and preferences inform human review; they do not establish safety, production quality, or a universal method ranking.",
    }
    ensure_empty_or_new(output_dir)
    write_json(output_dir / "paired-human-eval-report.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "samples": report["sample_count"],
                "scored": report["scored_sample_count"],
                "automatic_winner": None,
                "report": str(output_dir / "paired-human-eval-report.json"),
            },
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet = subparsers.add_parser("packet")
    packet.add_argument("--data-dir", required=True, type=Path)
    packet.add_argument("--full-report", required=True, type=Path)
    packet.add_argument("--lora-report", required=True, type=Path)
    packet.add_argument("--output-dir", required=True, type=Path)
    packet.add_argument("--seed", type=int, default=119)
    packet.set_defaults(run=create_packet)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--packet-dir", required=True, type=Path)
    audit.add_argument("--ratings", required=True, type=Path, action="append")
    audit.add_argument("--output-dir", required=True, type=Path)
    audit.add_argument("--min-raters", type=int, default=2)
    audit.set_defaults(run=audit_ratings)
    return parser


def main() -> int:
    args = parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
