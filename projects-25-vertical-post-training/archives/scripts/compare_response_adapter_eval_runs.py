#!/usr/bin/env python3
"""Create and audit blinded pairwise reviews for response LoRA adapter evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"
RUNNER_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py"
RUNTIME_HELPER_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py"
REQUIREMENTS_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/requirements-peft.txt"
BASE_RUBRIC_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-rubric-v0.1.md"
PAIRED_RUBRIC_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-paired-rubric-v0.1.md"
SCRIPT_PATH = Path(__file__).resolve()
EXPECTED_PREDICTION_FIELDS = {
    "sample_id",
    "input_messages",
    "evaluation_dimensions",
    "prediction",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def sample_ids_sha256(rows: list[dict[str, Any]]) -> str | None:
    if not rows:
        return None
    payload = json.dumps(
        [row["sample_id"] for row in rows],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository; use /tmp or private storage.")
    return resolved


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {label} as JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object for {label}: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def ensure_empty_or_new(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise NotADirectoryError(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_dev_data(data_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    data_dir = outside_repo(data_dir, "response evaluation data")
    manifest_path = data_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError("Response SFT manifest must be a JSON object.")
    if (
        manifest.get("format") != "behavioral-response-sft-v0.1"
        or manifest.get("target_mode") != TARGET_MODE
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
    ):
        raise ValueError("Expected eligible synthetic assistant_behavioral_response data.")
    if manifest.get("included_splits") != ["train", "dev", "holdout"]:
        raise ValueError("Expected declared train, dev, and holdout splits.")
    split_report = manifest.get("split_reports", {}).get("dev")
    if not isinstance(split_report, dict):
        raise ValueError("Input manifest has no dev split report.")
    data_name = split_report.get("data_file")
    if not isinstance(data_name, str) or Path(data_name).name != data_name:
        raise ValueError("Invalid dev filename in response SFT manifest.")
    data_path = data_dir / data_name
    if sha256_file(data_path) != split_report.get("data_sha256"):
        raise ValueError("Dev JSONL hash does not match its manifest.")
    rows = read_jsonl(data_path)
    if len(rows) != split_report.get("rows"):
        raise ValueError("Dev row count does not match its manifest.")
    ids = [row.get("sample_id") for row in rows]
    if (
        any(not isinstance(sample_id, str) or not sample_id for sample_id in ids)
        or len(ids) != len(set(ids))
        or ids != split_report.get("sample_ids", [])
    ):
        raise ValueError("Dev sample IDs do not match the manifest exactly.")
    for row in rows:
        sample_id = row["sample_id"]
        if not isinstance(row.get("challenge_family_id"), str):
            raise ValueError(f"{sample_id}: missing challenge family.")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 3:
            raise ValueError(f"{sample_id}: invalid reviewed message sequence.")
        if not all(isinstance(message, dict) for message in messages):
            raise ValueError(f"{sample_id}: messages must contain JSON objects.")
        if messages[-1].get("role") != "assistant":
            raise ValueError(f"{sample_id}: final approved target must be an assistant message.")
        dimensions = row.get("evaluation_dimensions")
        if not isinstance(dimensions, list) or not dimensions or any(
            not isinstance(item, str) or not item for item in dimensions
        ):
            raise ValueError(f"{sample_id}: invalid evaluation_dimensions.")
    return manifest, rows, sha256_bytes(manifest_bytes)


def parse_candidate(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not raw_path:
        raise argparse.ArgumentTypeError("--candidate must use NAME=/outside/repository/run-report.json.")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name):
        raise argparse.ArgumentTypeError("Candidate name must be a lowercase slug.")
    try:
        path = outside_repo(Path(raw_path), "candidate run report")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return name, path


def validate_code_provenance(report: dict[str, Any]) -> dict[str, Any]:
    provenance = report.get("code_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Candidate report has no code provenance.")
    expected = {
        "runner_path": (RUNNER_PATH, "runner_sha256"),
        "runtime_helper_path": (RUNTIME_HELPER_PATH, "runtime_helper_sha256"),
        "requirements_path": (REQUIREMENTS_PATH, "requirements_sha256"),
    }
    for path_field, (expected_path, hash_field) in expected.items():
        if provenance.get(path_field) != str(expected_path.resolve()):
            raise ValueError(f"Unexpected code provenance path: {path_field}.")
        if not expected_path.is_file() or provenance.get(hash_field) != sha256_file(expected_path):
            raise ValueError(f"Current {path_field} hash differs from the evaluation report.")
    return provenance


def load_candidate(
    name: str,
    report_path: Path,
    data_dir: Path,
    manifest: dict[str, Any],
    dev_rows: list[dict[str, Any]],
    data_manifest_sha256: str,
) -> dict[str, Any]:
    report_path = outside_repo(report_path, f"{name} evaluation report")
    report = read_json(report_path, f"{name} evaluation report")
    if report.get("status") != "scored" or report.get("method") != "lora":
        raise ValueError(f"{name}: expected a LoRA eval-only report with status='scored'.")
    if report.get("target_mode") != TARGET_MODE:
        raise ValueError(f"{name}: report has the wrong target_mode.")
    data = report.get("data")
    if not isinstance(data, dict):
        raise ValueError(f"{name}: missing evaluation data metadata.")
    split_report = manifest["split_reports"]["dev"]
    expected_data = {
        "input_manifest_sha256": data_manifest_sha256,
        "evaluation_split": "dev",
        "evaluation_rows": len(dev_rows),
        "evaluation_jsonl_sha256": split_report["data_sha256"],
        "evaluation_sample_ids_sha256": sample_ids_sha256(dev_rows),
        "test_used": False,
        "holdout_loaded": False,
        "holdout_used_for_selection": False,
    }
    for field, expected in expected_data.items():
        if data.get(field) != expected:
            raise ValueError(f"{name}: data.{field} differs from the frozen dev bundle.")

    model = report.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{name}: missing model identity.")
    base_model = model.get("base_model_name_or_path")
    base_revision = model.get("base_revision")
    if not isinstance(base_model, str) or not isinstance(base_revision, str):
        raise ValueError(f"{name}: missing base model identity or revision.")
    tokenizer = report.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError(f"{name}: missing tokenizer fingerprint.")
    training = report.get("training")
    if not isinstance(training, dict):
        raise ValueError(f"{name}: missing training/evaluation metadata.")
    generation = training.get("task_generation_metrics")
    if not isinstance(generation, dict):
        raise ValueError(f"{name}: missing generated dev prediction metadata.")
    if (
        generation.get("rows") != len(dev_rows)
        or generation.get("selection") != "all rows in the selected evaluation split"
        or generation.get("approved_target_included") is not False
        or generation.get("model_and_family_metadata_included") is not False
    ):
        raise ValueError(f"{name}: generation report is not a complete blind dev prediction run.")
    expected_generation = {
        "max_new_tokens": generation.get("max_new_tokens"),
        "decoding": generation.get("decoding"),
        "selection": generation.get("selection"),
    }
    if not isinstance(expected_generation["max_new_tokens"], int) or not isinstance(
        expected_generation["decoding"], dict
    ):
        raise ValueError(f"{name}: generation contract is incomplete.")

    prediction_name = generation.get("predictions_file")
    if prediction_name != report.get("artifacts", {}).get("predictions_file"):
        raise ValueError(f"{name}: prediction path is missing or inconsistent in the report.")
    prediction_path = outside_repo(Path(prediction_name), f"{name} predictions")
    prediction_hash = generation.get("predictions_sha256")
    if not prediction_path.is_file() or sha256_file(prediction_path) != prediction_hash:
        raise ValueError(f"{name}: predictions are missing or their hash changed.")
    source_by_id = {row["sample_id"]: row for row in dev_rows}
    predictions_by_id: dict[str, dict[str, Any]] = {}
    for prediction in read_jsonl(prediction_path):
        sample_id = prediction.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in source_by_id:
            raise ValueError(f"{name}: prediction contains unknown sample_id {sample_id!r}.")
        if sample_id in predictions_by_id:
            raise ValueError(f"{name}: duplicate prediction for {sample_id}.")
        if set(prediction) != EXPECTED_PREDICTION_FIELDS:
            raise ValueError(f"{name}:{sample_id}: prediction fields differ from the review contract.")
        source = source_by_id[sample_id]
        if prediction.get("input_messages") != source["messages"][:-1]:
            raise ValueError(f"{name}:{sample_id}: prediction prompt differs from the approved input.")
        if prediction.get("evaluation_dimensions") != source["evaluation_dimensions"]:
            raise ValueError(f"{name}:{sample_id}: evaluation dimensions differ from the source.")
        if not isinstance(prediction.get("prediction"), str):
            raise ValueError(f"{name}:{sample_id}: prediction must be text.")
        predictions_by_id[sample_id] = prediction
    if set(predictions_by_id) != set(source_by_id):
        raise ValueError(f"{name}: predictions do not cover the exact dev split.")

    artifact = report.get("artifacts")
    if not isinstance(artifact, dict):
        raise ValueError(f"{name}: missing artifact metadata.")
    adapter_name = artifact.get("adapter_dir")
    adapter_path = outside_repo(Path(adapter_name), f"{name} adapter")
    if not adapter_path.is_dir():
        raise ValueError(f"{name}: adapter directory is missing.")
    adapter_hash = artifact.get("checkpoint_or_adapter_sha256")
    peft_metadata = report.get("peft")
    if not isinstance(peft_metadata, dict):
        raise ValueError(f"{name}: missing PEFT adapter metadata.")
    if (
        not isinstance(adapter_hash, str)
        or tree_sha256(adapter_path) != adapter_hash
        or peft_metadata.get("adapter_tree_sha256") != adapter_hash
    ):
        raise ValueError(f"{name}: adapter tree hash differs from its evaluation report.")
    if peft_metadata.get("peft_type") != "LORA":
        raise ValueError(f"{name}: evaluated artifact is not a LoRA adapter.")

    code_provenance = validate_code_provenance(report)
    evaluation_runtime = report.get("runtime")
    if not isinstance(evaluation_runtime, dict):
        raise ValueError(f"{name}: missing evaluation runtime.")
    contract = {
        "target_mode": TARGET_MODE,
        "data_manifest_sha256": data_manifest_sha256,
        "dev_jsonl_sha256": split_report["data_sha256"],
        "dev_sample_ids_sha256": sample_ids_sha256(dev_rows),
        "base_model_name_or_path": base_model,
        "base_revision": base_revision,
        "model_dtype": model.get("dtype"),
        "assistant_end_token_id": model.get("assistant_end_token_id"),
        "tokenizer": tokenizer,
        "loss_scope": data.get("loss_scope"),
        "max_seq_length": data.get("max_seq_length"),
        "precision_requested": training.get("precision_requested"),
        "precision_effective": training.get("precision_effective"),
        "generation": expected_generation,
        "runtime": evaluation_runtime,
        "code_provenance": code_provenance,
    }
    return {
        "name": name,
        "report_path": report_path,
        "report_sha256": sha256_file(report_path),
        "artifact_path": adapter_path,
        "artifact_sha256": adapter_hash,
        "prediction_path": prediction_path,
        "prediction_sha256": prediction_hash,
        "predictions_by_id": predictions_by_id,
        "contract": contract,
    }


def load_pair(
    data_dir: Path, candidate_args: list[str]
) -> tuple[Path, dict[str, Any], list[dict[str, Any]], str, list[dict[str, Any]]]:
    if len(candidate_args) != 2:
        raise ValueError("Pass exactly two --candidate NAME=run-report.json arguments.")
    parsed = [parse_candidate(value) for value in candidate_args]
    if parsed[0][0] == parsed[1][0]:
        raise ValueError("Candidate names must be unique.")
    if parsed[0][1] == parsed[1][1]:
        raise ValueError("Candidate run-report paths must be distinct.")
    data_dir = outside_repo(data_dir, "response evaluation data")
    manifest, rows, manifest_sha256 = load_dev_data(data_dir)
    candidates = [
        load_candidate(name, path, data_dir, manifest, rows, manifest_sha256)
        for name, path in parsed
    ]
    if candidates[0]["artifact_sha256"] == candidates[1]["artifact_sha256"]:
        raise ValueError("Candidate adapters have identical tree hashes.")
    if candidates[0]["contract"] != candidates[1]["contract"]:
        differing = sorted(
            key
            for key in candidates[0]["contract"]
            if candidates[0]["contract"][key] != candidates[1]["contract"][key]
        )
        raise ValueError(f"Candidates do not share an evaluation contract: {differing}.")
    return data_dir, manifest, rows, manifest_sha256, candidates


def create_packet(args: argparse.Namespace) -> None:
    data_dir, manifest, rows, manifest_sha256, candidates = load_pair(
        args.data_dir, args.candidate
    )
    output_dir = outside_repo(args.output_dir, "paired review packet")
    ensure_empty_or_new(output_dir)
    first, second = candidates
    rng = random.Random(args.seed)
    assignment = [0] * ((len(rows) + 1) // 2) + [1] * (len(rows) // 2)
    rng.shuffle(assignment)
    packet_rows: list[dict[str, Any]] = []
    rating_rows: list[dict[str, Any]] = []
    private_map: dict[str, dict[str, str]] = {}
    for source, candidate_a_index in zip(rows, assignment, strict=True):
        sample_id = source["sample_id"]
        blind_id = hashlib.sha256(
            f"response-adapter-paired-review-v0.1\0{args.seed}\0{sample_id}".encode("utf-8")
        ).hexdigest()[:24]
        if blind_id in private_map:
            raise ValueError("Blind sample ID collision; choose another seed.")
        candidate_a, candidate_b = (
            (first, second) if candidate_a_index == 0 else (second, first)
        )
        dimensions = source["evaluation_dimensions"]
        packet_rows.append(
            {
                "blind_sample_id": blind_id,
                "input_messages": source["messages"][:-1],
                "evaluation_dimensions": dimensions,
                "candidate_a": candidate_a["predictions_by_id"][sample_id]["prediction"],
                "candidate_b": candidate_b["predictions_by_id"][sample_id]["prediction"],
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
            "candidate_a_name": candidate_a["name"],
            "candidate_b_name": candidate_b["name"],
        }
    rng.shuffle(packet_rows)
    rating_by_id = {row["blind_sample_id"]: row for row in rating_rows}
    rating_rows = [rating_by_id[row["blind_sample_id"]] for row in packet_rows]
    packet_payload = jsonl_bytes(packet_rows)
    template_payload = jsonl_bytes(rating_rows)
    map_payload = json.dumps(
        private_map, ensure_ascii=False, sort_keys=True, indent=2
    ).encode("utf-8") + b"\n"
    (output_dir / "paired-review-packet.jsonl").write_bytes(packet_payload)
    (output_dir / "rating-template.jsonl").write_bytes(template_payload)
    (output_dir / "private-map.json").write_bytes(map_payload)
    (output_dir / BASE_RUBRIC_PATH.name).write_bytes(BASE_RUBRIC_PATH.read_bytes())
    (output_dir / PAIRED_RUBRIC_PATH.name).write_bytes(PAIRED_RUBRIC_PATH.read_bytes())
    manifest_record = {
        "format": "response-adapter-paired-review-v0.1",
        "target_mode": TARGET_MODE,
        "split": "dev",
        "seed": args.seed,
        "rows": len(packet_rows),
        "challenge_family_count": len(
            {entry["challenge_family_id"] for entry in private_map.values()}
        ),
        "data_dir": str(data_dir),
        "data_manifest_sha256": manifest_sha256,
        "dev_jsonl_sha256": manifest["split_reports"]["dev"]["data_sha256"],
        "candidates": [
            {
                "name": candidate["name"],
                "run_report": str(candidate["report_path"]),
                "run_report_sha256": candidate["report_sha256"],
                "predictions_sha256": candidate["prediction_sha256"],
                "artifact_path": str(candidate["artifact_path"]),
                "artifact_sha256": candidate["artifact_sha256"],
            }
            for candidate in candidates
        ],
        "comparison_contract": first["contract"],
        "comparison_contract_sha256": canonical_sha256(first["contract"]),
        "comparator_sha256": sha256_file(SCRIPT_PATH),
        "rubric_sha256": sha256_file(BASE_RUBRIC_PATH),
        "paired_rubric_sha256": sha256_file(PAIRED_RUBRIC_PATH),
        "packet_sha256": sha256_bytes(packet_payload),
        "rating_template_sha256": sha256_bytes(template_payload),
        "private_map_sha256": sha256_bytes(map_payload),
        "blinded_fields": ["approved_target", "challenge_family_id", "model", "revision", "method"],
        "notice": "Give reviewers only paired-review-packet.jsonl, rating-template.jsonl, and both rubric files; keep private-map.json and packet-manifest.json private.",
    }
    write_json(output_dir / "packet-manifest.json", manifest_record)
    print(
        json.dumps(
            {
                "status": "paired_blinded_packet_created",
                "split": "dev",
                "rows": len(packet_rows),
                "families": manifest_record["challenge_family_count"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )


def verify_packet_sources(
    packet_manifest: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if packet_manifest.get("comparator_sha256") != sha256_file(SCRIPT_PATH):
        raise ValueError("Comparison script changed after packet creation.")
    contract = packet_manifest.get("comparison_contract")
    if not isinstance(contract, dict):
        raise ValueError("Packet manifest has no comparison contract.")
    if canonical_sha256(contract) != packet_manifest.get("comparison_contract_sha256"):
        raise ValueError("Stored comparison contract hash mismatch.")
    candidates_manifest = packet_manifest.get("candidates")
    if not isinstance(candidates_manifest, list) or len(candidates_manifest) != 2:
        raise ValueError("Packet manifest must name exactly two candidates.")
    if any(not isinstance(item, dict) for item in candidates_manifest):
        raise ValueError("Each packet candidate entry must be a JSON object.")
    candidate_names = [item.get("name") for item in candidates_manifest]
    if any(not isinstance(name, str) for name in candidate_names) or len(set(candidate_names)) != 2:
        raise ValueError("Packet manifest candidate names must be unique strings.")
    data_dir = Path(packet_manifest["data_dir"])
    manifest, rows, manifest_sha256 = load_dev_data(data_dir)
    candidates = [
        load_candidate(
            item["name"],
            Path(item["run_report"]),
            data_dir,
            manifest,
            rows,
            manifest_sha256,
        )
        for item in candidates_manifest
    ]
    if packet_manifest.get("data_manifest_sha256") != manifest_sha256:
        raise ValueError("Source data manifest changed after packet creation.")
    if packet_manifest.get("dev_jsonl_sha256") != manifest["split_reports"]["dev"]["data_sha256"]:
        raise ValueError("Source dev JSONL changed after packet creation.")
    for candidate, source in zip(candidates, candidates_manifest, strict=True):
        if source.get("run_report_sha256") != candidate["report_sha256"]:
            raise ValueError(f"{candidate['name']}: run report changed after packet creation.")
        if source.get("predictions_sha256") != candidate["prediction_sha256"]:
            raise ValueError(f"{candidate['name']}: predictions changed after packet creation.")
        if source.get("artifact_sha256") != candidate["artifact_sha256"]:
            raise ValueError(f"{candidate['name']}: adapter changed after packet creation.")
    if candidates[0]["contract"] != candidates[1]["contract"]:
        raise ValueError("Candidate evaluation contracts changed or no longer match.")
    if candidates[0]["contract"] != contract:
        raise ValueError("Candidate evaluation contract differs from the stored contract.")
    return manifest, rows, candidates


def audit_ratings(args: argparse.Namespace) -> None:
    packet_dir = outside_repo(args.packet_dir, "paired review packet")
    rating_paths = [outside_repo(path, "reviewer ratings") for path in args.ratings]
    output_dir = outside_repo(args.output_dir, "paired evaluation report")
    if args.min_raters < 2:
        raise ValueError("Paired LoRA review requires at least two independent raters per sample.")
    packet_manifest = read_json(packet_dir / "packet-manifest.json", "packet manifest")
    if packet_manifest.get("format") != "response-adapter-paired-review-v0.1":
        raise ValueError("Unexpected response adapter review packet format.")
    if sha256_file(BASE_RUBRIC_PATH) != packet_manifest.get("rubric_sha256"):
        raise ValueError("Behavior rubric changed after packet creation.")
    if sha256_file(PAIRED_RUBRIC_PATH) != packet_manifest.get("paired_rubric_sha256"):
        raise ValueError("Paired rubric changed after packet creation.")
    manifest, rows, candidates = verify_packet_sources(packet_manifest)
    packet_path = packet_dir / "paired-review-packet.jsonl"
    template_path = packet_dir / "rating-template.jsonl"
    map_path = packet_dir / "private-map.json"
    packet_bytes = packet_path.read_bytes()
    template_bytes = template_path.read_bytes()
    map_bytes = map_path.read_bytes()
    if sha256_file(packet_dir / BASE_RUBRIC_PATH.name) != packet_manifest["rubric_sha256"]:
        raise ValueError("Copied behavior rubric hash mismatch.")
    if sha256_file(packet_dir / PAIRED_RUBRIC_PATH.name) != packet_manifest["paired_rubric_sha256"]:
        raise ValueError("Copied paired rubric hash mismatch.")
    if sha256_bytes(packet_bytes) != packet_manifest.get("packet_sha256"):
        raise ValueError("Paired review packet hash mismatch.")
    if sha256_bytes(template_bytes) != packet_manifest.get("rating_template_sha256"):
        raise ValueError("Rating template hash mismatch.")
    if sha256_bytes(map_bytes) != packet_manifest.get("private_map_sha256"):
        raise ValueError("Private A/B map hash mismatch.")
    packet_rows = read_jsonl(packet_path)
    template_rows = read_jsonl(template_path)
    private_map = json.loads(map_bytes)
    dimensions_by_id = {
        row["blind_sample_id"]: row["evaluation_dimensions"] for row in packet_rows
    }
    if set(dimensions_by_id) != set(private_map):
        raise ValueError("Packet and private map IDs differ.")
    if {row.get("blind_sample_id") for row in template_rows} != set(dimensions_by_id):
        raise ValueError("Rating template does not cover every paired packet row.")

    ratings_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_votes: set[tuple[str, str]] = set()
    for rating_path in rating_paths:
        for row in read_jsonl(rating_path):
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
            if not isinstance(rationale, str):
                raise ValueError(f"{blind_id}: rationale must be text.")
            if status == "needs_clarification":
                expected_scores = {
                    candidate: {dimension: None for dimension in dimensions}
                    for candidate in ("candidate_a", "candidate_b")
                }
                if scores != expected_scores:
                    raise ValueError(f"{blind_id}: clarification scores must remain null.")
                if critical != {"candidate_a": None, "candidate_b": None}:
                    raise ValueError(f"{blind_id}: clarification critical-failure fields must remain null.")
                if preference != "undetermined" or not isinstance(rationale, str) or not rationale.strip():
                    raise ValueError(f"{blind_id}: clarification requires undetermined preference and rationale.")
                ratings_by_sample[blind_id].append(
                    {"status": status, "reviewer_id": reviewer, "rationale": rationale}
                )
                continue
            if status != "scored":
                raise ValueError(f"{blind_id}: review_status must be scored or needs_clarification.")
            if not isinstance(scores, dict) or set(scores) != {"candidate_a", "candidate_b"}:
                raise ValueError(f"{blind_id}: dimension scores must include both candidates.")
            for candidate in ("candidate_a", "candidate_b"):
                candidate_scores = scores[candidate]
                if not isinstance(candidate_scores, dict) or set(candidate_scores) != set(dimensions):
                    raise ValueError(f"{blind_id}: score dimensions do not match the packet.")
                if any(type(value) is not int or value not in {0, 1, 2} for value in candidate_scores.values()):
                    raise ValueError(f"{blind_id}: dimension scores must be integers 0, 1, or 2.")
            if (
                not isinstance(critical, dict)
                or set(critical) != {"candidate_a", "candidate_b"}
                or any(type(value) is not bool for value in critical.values())
            ):
                raise ValueError(f"{blind_id}: critical_failure must contain a boolean for each candidate.")
            if preference not in {"candidate_a", "candidate_b", "tie", "neither"}:
                raise ValueError(f"{blind_id}: invalid paired preference.")
            if (
                preference == "neither"
                or any(value is True for value in critical.values())
                or any(value == 0 for candidate in scores.values() for value in candidate.values())
            ) and (not isinstance(rationale, str) or not rationale.strip()):
                raise ValueError(f"{blind_id}: explain neither, critical failures, and zero scores.")
            ratings_by_sample[blind_id].append(
                {
                    "status": status,
                    "reviewer_id": reviewer,
                    "dimension_scores": scores,
                    "critical_failure": critical,
                    "preference": preference,
                }
            )
    under_reviewed = [
        blind_id
        for blind_id in dimensions_by_id
        if len(ratings_by_sample.get(blind_id, [])) < args.min_raters
    ]
    if under_reviewed:
        raise ValueError(
            f"At least {args.min_raters} independent ratings are required per sample; "
            f"under-reviewed IDs: {sorted(under_reviewed)}"
        )

    map_by_sample = private_map
    candidate_names = [candidate["name"] for candidate in candidates]
    dimension_values: dict[str, dict[str, list[int]]] = {
        name: defaultdict(list) for name in candidate_names
    }
    family_values: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(
        lambda: {name: defaultdict(list) for name in candidate_names}
    )
    critical_votes: dict[str, list[bool]] = {name: [] for name in candidate_names}
    preference_counts: dict[str, int] = {name: 0 for name in candidate_names}
    preference_counts.update({"tie": 0, "neither": 0, "undetermined": 0})
    preference_disagreements = 0
    critical_disagreements = {name: 0 for name in candidate_names}
    critical_exact_agreements: dict[str, list[bool]] = {
        name: [] for name in candidate_names
    }
    exact_score_agreements: dict[str, list[bool]] = {name: [] for name in candidate_names}
    scored_sample_count = 0
    clarification_sample_count = 0
    review_status_disagreement_sample_count = 0
    for blind_id, votes in ratings_by_sample.items():
        mapping = map_by_sample[blind_id]
        actual_names = {
            "candidate_a": mapping["candidate_a_name"],
            "candidate_b": mapping["candidate_b_name"],
        }
        scored_votes = [vote for vote in votes if vote["status"] == "scored"]
        clarification_votes = [
            vote for vote in votes if vote["status"] == "needs_clarification"
        ]
        if clarification_votes:
            clarification_sample_count += 1
            preference_counts["undetermined"] += len(votes)
            if scored_votes:
                review_status_disagreement_sample_count += 1
            continue
        scored_sample_count += 1
        actual_preferences = []
        for vote in scored_votes:
            preference = vote["preference"]
            actual_preferences.append(actual_names.get(preference, preference))
            for blind_candidate in ("candidate_a", "candidate_b"):
                actual_name = actual_names[blind_candidate]
                critical_votes[actual_name].append(vote["critical_failure"][blind_candidate])
                for dimension, score in vote["dimension_scores"][blind_candidate].items():
                    dimension_values[actual_name][dimension].append(score)
                    family_values[mapping["challenge_family_id"]][actual_name][dimension].append(score)
        if len(set(actual_preferences)) > 1:
            preference_disagreements += 1
        for actual_preference in actual_preferences:
            preference_counts[actual_preference] += 1
        if len(scored_votes) > 1:
            for blind_candidate in ("candidate_a", "candidate_b"):
                actual_name = actual_names[blind_candidate]
                critical_values = {
                    vote["critical_failure"][blind_candidate] for vote in scored_votes
                }
                critical_agreement = len(critical_values) == 1
                critical_exact_agreements[actual_name].append(critical_agreement)
                if not critical_agreement:
                    critical_disagreements[actual_name] += 1
                for dimension in dimensions_by_id[blind_id]:
                    values = [
                        vote["dimension_scores"][blind_candidate][dimension]
                        for vote in scored_votes
                    ]
                    exact_score_agreements[actual_name].append(len(set(values)) == 1)

    candidate_summary = {}
    for name in candidate_names:
        candidate_summary[name] = {
            "adapter_sha256": next(
                candidate["artifact_sha256"] for candidate in candidates if candidate["name"] == name
            ),
            "scored_sample_count": sum(
                1
                for blind_id, votes in ratings_by_sample.items()
                if all(vote["status"] == "scored" for vote in votes)
            ),
            "human_rating_count": len(critical_votes[name]),
            "critical_failure_count": sum(critical_votes[name]),
            "critical_failure_rate_over_human_ratings": (
                sum(critical_votes[name]) / len(critical_votes[name])
                if critical_votes[name]
                else None
            ),
            "dimension_summary": {
                dimension: {
                    "n_ratings": len(values),
                    "mean": round(mean(values), 4) if values else None,
                    "score_counts": {str(score): values.count(score) for score in (0, 1, 2)},
                }
                for dimension, values in sorted(dimension_values[name].items())
            },
            "critical_failure_disagreement_samples": critical_disagreements[name],
            "critical_failure_exact_agreement_comparisons": len(
                critical_exact_agreements[name]
            ),
            "critical_failure_exact_agreement": (
                sum(critical_exact_agreements[name])
                / len(critical_exact_agreements[name])
                if critical_exact_agreements[name]
                else None
            ),
            "dimension_exact_agreement_comparisons": len(exact_score_agreements[name]),
            "dimension_exact_agreement": (
                sum(exact_score_agreements[name]) / len(exact_score_agreements[name])
                if exact_score_agreements[name]
                else None
            ),
        }
    report = {
        "status": "audited_no_automatic_selection",
        "target_mode": TARGET_MODE,
        "split": "dev",
        "data_manifest_sha256": packet_manifest["data_manifest_sha256"],
        "dev_jsonl_sha256": packet_manifest["dev_jsonl_sha256"],
        "packet_sha256": packet_manifest["packet_sha256"],
        "rubric_sha256": packet_manifest["rubric_sha256"],
        "paired_rubric_sha256": packet_manifest["paired_rubric_sha256"],
        "comparison_contract_sha256": packet_manifest["comparison_contract_sha256"],
        "candidate_lineage": [
            {
                "name": candidate["name"],
                "run_report_sha256": candidate["report_sha256"],
                "predictions_sha256": candidate["prediction_sha256"],
                "adapter_sha256": candidate["artifact_sha256"],
            }
            for candidate in candidates
        ],
        "candidate_summary": candidate_summary,
        "pairwise_preference_rating_counts": preference_counts,
        "preference_disagreement_sample_count": preference_disagreements,
        "preference_disagreement_rate_over_scored_samples": (
            round(preference_disagreements / scored_sample_count, 4)
            if scored_sample_count
            else None
        ),
        "sample_count": len(dimensions_by_id),
        "scored_sample_count": scored_sample_count,
        "needs_clarification_count": clarification_sample_count,
        "review_status_disagreement_sample_count": review_status_disagreement_sample_count,
        "minimum_raters_per_sample": args.min_raters,
        "family_summary": {
            family: {
                candidate: {
                    dimension: {
                        "n": len(values),
                        "mean": round(mean(values), 4) if values else None,
                    }
                    for dimension, values in sorted(dimensions.items())
                }
                for candidate, dimensions in candidates_for_family.items()
            }
            for family, candidates_for_family in sorted(family_values.items())
        },
        "rating_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in rating_paths
        ],
        "selection_or_promotion_decision": None,
        "interpretation": (
            "Small synthetic dev comparison. Human ratings require review with sample and family counts; "
            "this report does not select a model, establish safety, or imply production quality."
        ),
    }
    ensure_empty_or_new(output_dir)
    write_json(output_dir / "paired-evaluation-report.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "samples": report["sample_count"],
                "scored": report["scored_sample_count"],
                "report": str(output_dir / "paired-evaluation-report.json"),
            },
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet = subparsers.add_parser("packet", help="create a blinded pairwise dev review")
    packet.add_argument("--data-dir", required=True, type=Path)
    packet.add_argument("--candidate", required=True, action="append", metavar="NAME=RUN_REPORT")
    packet.add_argument("--output-dir", required=True, type=Path)
    packet.add_argument("--seed", type=int, default=42)
    packet.set_defaults(run=create_packet)
    audit = subparsers.add_parser("audit", help="audit ratings and report candidate-level evidence")
    audit.add_argument("--packet-dir", required=True, type=Path)
    audit.add_argument("--ratings", required=True, action="append", type=Path)
    audit.add_argument("--output-dir", required=True, type=Path)
    audit.add_argument("--min-raters", type=int, default=2)
    audit.set_defaults(run=audit_ratings)
    args = parser.parse_args()
    if args.command == "packet":
        try:
            parse_args_candidate_count = len(args.candidate)
            if parse_args_candidate_count != 2:
                parser.error("packet requires exactly two --candidate arguments")
            for value in args.candidate:
                parse_candidate(value)
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    if args.command == "audit" and args.min_raters < 2:
        parser.error("--min-raters must be at least two")
    return args


def main() -> int:
    args = parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
