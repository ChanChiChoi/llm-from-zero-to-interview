#!/usr/bin/env python3
"""Compare Base and continued-pretraining reports under one data contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for the pinned Base evaluation and each DAPT branch.",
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
        file_size = path.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(file_size.to_bytes(8, "big"))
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


def require(label: str, field: str, value: Any) -> None:
    if value is None or value == "":
        raise ValueError(f"{label}: missing required field {field}.")


def require_sha256(label: str, field: str, value: Any) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label}: {field} must be a lowercase SHA-256 hash.")


def validate_report(label: str, report: dict[str, Any]) -> None:
    if report.get("status") not in {"scored", "trained_and_scored"}:
        raise ValueError(f"{label}: report is not scored.")
    model = report.get("model")
    data = report.get("data")
    training = report.get("training")
    tokenizer = report.get("tokenizer")
    implementation = report.get("code_provenance")
    artifacts = report.get("artifacts")
    if not all(
        isinstance(section, dict)
        for section in (model, data, training, tokenizer, implementation, artifacts)
    ):
        raise ValueError(f"{label}: report is missing a required object section.")

    require(label, "model.base_model_name_or_path", model.get("base_model_name_or_path"))
    base_revision = model.get("base_revision")
    require_sha256(label, "model.base_revision", base_revision)
    for field in (
        "data_manifest_sha256",
        "source_sha256",
        "train_jsonl_sha256",
        "eval_jsonl_sha256",
    ):
        require_sha256(label, f"data.{field}", data.get(field))
    preparation = data.get("preparation_provenance")
    if not isinstance(preparation, dict):
        raise ValueError(f"{label}: data.preparation_provenance must be an object.")
    require(label, "data.preparation_provenance.builder_file", preparation.get("builder_file"))
    require(label, "data.preparation_provenance.requirements_file", preparation.get("requirements_file"))
    require_sha256(
        label, "data.preparation_provenance.builder_sha256", preparation.get("builder_sha256")
    )
    require_sha256(
        label,
        "data.preparation_provenance.requirements_sha256",
        preparation.get("requirements_sha256"),
    )
    for field in (
        "eval_documents",
        "eval_content_tokens",
        "eval_eos_inserted",
        "eval_packed_tokens",
        "eval_next_token_targets",
        "eval_blocks",
        "block_size",
    ):
        value = data.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{label}: data.{field} must be a positive integer.")
    eos_targets = data.get("eval_eos_next_token_targets")
    if not isinstance(eos_targets, int) or isinstance(eos_targets, bool) or eos_targets < 0:
        raise ValueError(f"{label}: data.eval_eos_next_token_targets must be a non-negative integer.")
    if data.get("test_split_requested") is not False:
        raise ValueError(f"{label}: report must confirm test_split_requested=false.")
    if data.get("label_mask_policy") != "ignore attention_mask=0 padding; preserve EOS targets":
        raise ValueError(f"{label}: report uses an incompatible label mask policy.")

    for field in (
        "vocabulary_sha256",
        "backend_sha256",
        "special_tokens_sha256",
    ):
        require_sha256(label, f"tokenizer.{field}", tokenizer.get(field))
    for field in (
        "tokenizer_class",
        "pad_token_id",
        "eos_token_id",
        "padding_side",
    ):
        require(label, f"tokenizer.{field}", tokenizer.get(field))

    for field in ("runner_file", "requirements_file"):
        require(label, f"code_provenance.{field}", implementation.get(field))
    for field in ("runner_sha256", "requirements_sha256"):
        require_sha256(label, f"code_provenance.{field}", implementation.get(field))

    eval_loss = training.get("eval_loss")
    perplexity = training.get("eval_perplexity")
    if not isinstance(eval_loss, (int, float)) or isinstance(eval_loss, bool) or not math.isfinite(eval_loss):
        raise ValueError(f"{label}: training.eval_loss must be finite.")
    if perplexity is not None and (
        not isinstance(perplexity, (int, float))
        or isinstance(perplexity, bool)
        or not math.isfinite(perplexity)
        or perplexity <= 0
    ):
        raise ValueError(f"{label}: training.eval_perplexity must be positive or null.")

    artifact_dir_text = artifacts.get("model_dir")
    artifact_hash = artifacts.get("checkpoint_sha256")
    if artifact_dir_text is not None:
        if not isinstance(artifact_dir_text, str) or not artifact_dir_text:
            raise ValueError(f"{label}: artifacts.model_dir must be a path or null.")
        artifact_dir = Path(artifact_dir_text).expanduser().resolve()
        if not artifact_dir.is_dir():
            raise FileNotFoundError(f"{label}: model artifact directory not found: {artifact_dir}")
        require_sha256(label, "artifacts.checkpoint_sha256", artifact_hash)
        if tree_sha256(artifact_dir) != artifact_hash:
            raise ValueError(f"{label}: model artifact tree hash differs from the report.")
    elif artifact_hash is not None:
        raise ValueError(f"{label}: checkpoint hash is recorded without a local model directory.")
    elif not isinstance(model.get("revision"), str) or len(model["revision"]) != 40:
        raise ValueError(f"{label}: a remote base checkpoint must have a pinned revision.")

    training_provenance = report.get("training_provenance")
    if not isinstance(training_provenance, dict):
        raise ValueError(f"{label}: training_provenance must be an object.")
    provenance_status = training_provenance.get("status")
    if not isinstance(provenance_status, str):
        raise ValueError(f"{label}: training provenance status must be a string.")
    if provenance_status not in {"current_run", "linked_source_run", "unavailable"}:
        raise ValueError(f"{label}: unsupported training provenance status.")
    if provenance_status == "current_run":
        if report.get("status") != "trained_and_scored":
            raise ValueError(f"{label}: current_run provenance requires a training report.")
    elif provenance_status == "linked_source_run":
        if report.get("status") != "scored":
            raise ValueError(f"{label}: linked-source provenance requires an evaluation-only report.")
        source_report_text = training_provenance.get("source_run_report")
        source_report_hash = training_provenance.get("source_run_report_sha256")
        require(label, "training_provenance.source_run_report", source_report_text)
        if not isinstance(source_report_text, str):
            raise ValueError(f"{label}: linked training report path must be a string.")
        require_sha256(
            label,
            "training_provenance.source_run_report_sha256",
            source_report_hash,
        )
        source_report_path = Path(source_report_text).expanduser().resolve()
        if not source_report_path.is_file():
            raise FileNotFoundError(f"{label}: linked training report not found: {source_report_path}")
        if sha256_file(source_report_path) != source_report_hash:
            raise ValueError(f"{label}: linked training report hash differs from the report.")
        source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
        if not isinstance(source_report, dict) or source_report.get("status") != "trained_and_scored":
            raise ValueError(f"{label}: linked source is not a training run report.")
        source_artifacts = source_report.get("artifacts")
        source_provenance = source_report.get("training_provenance")
        if not isinstance(source_artifacts, dict) or not isinstance(source_provenance, dict):
            raise ValueError(f"{label}: linked source report is missing artifact provenance.")
        source_sections = (
            source_report.get("model"),
            source_report.get("data"),
            source_report.get("tokenizer"),
            source_report.get("code_provenance"),
        )
        if not all(isinstance(section, dict) for section in source_sections):
            raise ValueError(f"{label}: linked source report is missing comparison metadata.")
        if source_provenance.get("status") != "current_run":
            raise ValueError(f"{label}: linked source report has no current-run provenance.")
        if (
            source_artifacts.get("model_dir") != artifacts.get("model_dir")
            or source_artifacts.get("checkpoint_sha256") != artifact_hash
            or comparison_contract(source_report) != comparison_contract(report)
        ):
            raise ValueError(f"{label}: linked training report does not match this evaluated artifact.")
    elif report.get("status") != "scored":
        raise ValueError(f"{label}: unavailable provenance is valid only for evaluation-only reports.")


def comparison_contract(report: dict[str, Any]) -> dict[str, Any]:
    model = report["model"]
    data = report["data"]
    return {
        "base_model_name_or_path": model.get("base_model_name_or_path"),
        "base_revision": model.get("base_revision"),
        "data_manifest_sha256": data.get("data_manifest_sha256"),
        "preparation_provenance": data.get("preparation_provenance"),
        "source_sha256": data.get("source_sha256"),
        "train_jsonl_sha256": data.get("train_jsonl_sha256"),
        "eval_jsonl_sha256": data.get("eval_jsonl_sha256"),
        "eval_documents": data.get("eval_documents"),
        "eval_content_tokens": data.get("eval_content_tokens"),
        "eval_eos_inserted": data.get("eval_eos_inserted"),
        "eval_eos_next_token_targets": data.get("eval_eos_next_token_targets"),
        "eval_packed_tokens": data.get("eval_packed_tokens"),
        "eval_next_token_targets": data.get("eval_next_token_targets"),
        "eval_blocks": data.get("eval_blocks"),
        "block_size": data.get("block_size"),
        "label_mask_policy": data.get("label_mask_policy"),
        "tokenizer": report.get("tokenizer"),
        "code_provenance": report.get("code_provenance"),
    }


def artifact_bytes(report: dict[str, Any]) -> int | None:
    artifact_dir_text = report.get("artifacts", {}).get("model_dir")
    if not isinstance(artifact_dir_text, str):
        return None
    artifact_dir = Path(artifact_dir_text).expanduser()
    return sum(path.stat().st_size for path in artifact_dir.rglob("*") if path.is_file())


def training_resource(report: dict[str, Any], field: str) -> Any:
    provenance = report.get("training_provenance", {})
    if provenance.get("status") not in {"current_run", "linked_source_run"}:
        return None
    return report.get("training", {}).get(field)


def main() -> int:
    args = parse_args()
    runs = [load_report(item) for item in args.report]
    if len(runs) < 2:
        raise ValueError("Provide at least two reports for a comparison.")
    labels = [label for label, _ in runs]
    if len(set(labels)) != len(labels):
        raise ValueError("Comparison labels must be unique.")
    for label, report in runs:
        validate_report(label, report)

    contracts = [comparison_contract(report) for _, report in runs]
    reference = contracts[0]
    if any(contract != reference for contract in contracts[1:]):
        raise ValueError(
            "Refusing to compare runs with different base/data/tokenizer/objective/code contracts:\n"
            + json.dumps(
                [
                    {"label": label, "contract": contract}
                    for (label, _), contract in zip(runs, contracts, strict=True)
                ],
                ensure_ascii=False,
                indent=2,
            )
        )

    print("| 分支 | eval loss | eval perplexity | 训练秒 | 峰值训练显存 GiB | 模型工件 MB |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, report in runs:
        training = report["training"]
        elapsed = training_resource(report, "elapsed_seconds")
        peak = training_resource(report, "peak_allocated_gib")
        size = artifact_bytes(report)
        print(
            "| {label} | {loss:.6f} | {ppl} | {seconds} | {peak} | {size} |".format(
                label=label,
                loss=training["eval_loss"],
                ppl=(
                    f"{training['eval_perplexity']:.6f}"
                    if training["eval_perplexity"] is not None
                    else "—"
                ),
                seconds=elapsed if elapsed is not None else "—",
                peak=peak if peak is not None else "—",
                size=round(size / (1024**2), 3) if size is not None else "—",
            )
        )

    print("\n比较合同：")
    print(json.dumps(reference, ensure_ascii=False, indent=2))
    print(
        "\n解释：比较器要求相同 Base revision、语料 manifest、tokenizer、分块与标签 mask；"
        "本地 checkpoint 会在比较时重新计算 tree hash。Perplexity 只反映该验证文本的续写拟合，"
        "不代表任务正确性或通用能力。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
