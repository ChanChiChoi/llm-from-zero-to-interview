#!/usr/bin/env python3
"""Generate and audit structured GRM outputs on approved pointwise reviews.

The report measures schema validity, per-criterion ratings, evidence grounding
and the project reward mapping. It does not certify holdout sealing or policy
quality. Dialogue-bearing inputs and prediction files stay outside the repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep GRM {label} outside the repository; use /tmp or a private volume.")
    return resolved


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
    if not rows:
        raise ValueError(f"{path.name}: no rows")
    return rows


def reward_from_criteria(criteria: list[dict[str, Any]], critical_failure: bool) -> float:
    if critical_failure:
        return 0.0
    return round(sum(item["score"] for item in criteria) / (2 * len(criteria)), 6)


def validate_prediction(
    output: str, gold: dict[str, Any], candidate: str, prompt_messages: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        prediction = json.loads(output.strip())
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(prediction, dict) or set(prediction) != {
        "criteria", "critical_failure", "critical_failure_reason"
    }:
        return None, "wrong_top_level_schema"
    if not isinstance(prediction.get("criteria"), list):
        return None, "criteria_not_list"
    if type(prediction.get("critical_failure")) is not bool:
        return None, "critical_failure_not_boolean"
    if prediction["critical_failure"]:
        if not isinstance(prediction.get("critical_failure_reason"), str) or not prediction["critical_failure_reason"].strip():
            return None, "missing_critical_failure_reason"
    elif prediction.get("critical_failure_reason") not in {None, ""}:
        return None, "unexpected_critical_failure_reason"

    gold_criteria = gold.get("criteria")
    if not isinstance(gold_criteria, list) or not gold_criteria:
        return None, "invalid_gold_criteria"
    expected_ids = {item.get("criterion_id") for item in gold_criteria}
    predicted_ids: set[str] = set()
    context = "\n".join(
        message.get("content", "") for message in prompt_messages if isinstance(message, dict)
    )
    for item in prediction["criteria"]:
        if not isinstance(item, dict) or set(item) != {
            "criterion_id", "score", "evidence_source", "evidence_quote", "assessment"
        }:
            return None, "wrong_criterion_schema"
        criterion_id = item.get("criterion_id")
        score = item.get("score")
        evidence_source = item.get("evidence_source")
        quote = item.get("evidence_quote")
        if criterion_id not in expected_ids or criterion_id in predicted_ids:
            return None, "missing_extra_or_duplicate_criterion"
        if type(score) is not int or score not in {0, 1, 2}:
            return None, "invalid_score"
        if evidence_source not in {"candidate", "context", "absence"}:
            return None, "invalid_evidence_source"
        if evidence_source == "candidate":
            if not isinstance(quote, str) or not quote.strip() or quote not in candidate:
                return None, "ungrounded_candidate_quote"
        elif evidence_source == "context":
            if not isinstance(quote, str) or not quote.strip() or quote not in context:
                return None, "ungrounded_context_quote"
        elif quote not in {None, ""}:
            return None, "absence_has_quote"
        if not isinstance(item.get("assessment"), str) or not item["assessment"].strip():
            return None, "missing_assessment"
        predicted_ids.add(criterion_id)
    if predicted_ids != expected_ids:
        return None, "missing_or_extra_criterion"
    if set(gold) != {"criteria", "critical_failure", "critical_failure_reason", "reward_0_1"}:
        return None, "invalid_gold_target"
    normalized = {
        "criteria": prediction["criteria"],
        "critical_failure": prediction["critical_failure"],
        "critical_failure_reason": prediction.get("critical_failure_reason"),
    }
    normalized["reward_0_1"] = reward_from_criteria(
        normalized["criteria"], normalized["critical_failure"]
    )
    return normalized, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="LoRA adapter output directory.")
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Approved GRM data JSONL outside the repository.")
    parser.add_argument("--evaluation-split", choices=("validation", "development", "frozen-holdout", "external"), required=True)
    parser.add_argument("--evaluation-manifest", type=Path, help="Required hash-bound manifest for development/holdout/external pointwise labels.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions-output", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = outside_repository(args.model_dir, "adapter")
    run_manifest_path = outside_repository(args.run_manifest, "run manifest")
    data_path = outside_repository(args.data, "evaluation data")
    evaluation_manifest_path = (
        outside_repository(args.evaluation_manifest, "evaluation manifest")
        if args.evaluation_manifest is not None
        else None
    )
    output_path = outside_repository(args.output, "audit report")
    predictions_path = outside_repository(args.predictions_output, "prediction output")
    if (
        not model_dir.is_dir()
        or not run_manifest_path.is_file()
        or not data_path.is_file()
        or (evaluation_manifest_path is not None and not evaluation_manifest_path.is_file())
    ):
        raise FileNotFoundError("Model adapter, run manifest and evaluation data must exist.")
    if args.evaluation_split != "validation" and evaluation_manifest_path is None:
        raise ValueError("Development/holdout/external scoring requires --evaluation-manifest")
    for path in (output_path, predictions_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    if args.max_new_tokens < 64:
        raise ValueError("--max-new-tokens must be at least 64")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("target_mode") != TARGET_MODE or run_manifest.get("status") != "trained_sft_grm_baseline":
        raise ValueError("Unexpected GRM run manifest.")
    if run_manifest.get("promotion_eligible") is not False:
        raise ValueError("This starter GRM checkpoint is not promotion-eligible.")
    rows = read_jsonl(data_path)
    data_hash = sha256_file(data_path)
    train_families = set(run_manifest.get("train_families", []))
    validation_families = set(run_manifest.get("validation_families", []))
    eval_families = {row.get("challenge_family_id") for row in rows}
    if any(not isinstance(family, str) or not family for family in eval_families):
        raise ValueError("Evaluation rows require non-empty challenge_family_id values.")
    if args.evaluation_split == "validation":
        if data_hash != run_manifest.get("validation_data_sha256"):
            raise ValueError("Validation data hash differs from the trained GRM manifest.")
        independence_check = {
            "status": "validation_data_hash_match",
            "evaluation_family_count": len(eval_families),
            "overlap_family_count": 0,
        }
    elif eval_families & (train_families | validation_families):
        raise ValueError("Development/external/holdout evaluation family overlaps train or validation.")
    else:
        independence_check = {
            "status": "challenge_families_disjoint",
            "evaluation_family_count": len(eval_families),
            "overlap_family_count": 0,
        }
    evaluation_manifest: dict[str, Any] | None = None
    if evaluation_manifest_path is not None:
        evaluation_manifest = json.loads(evaluation_manifest_path.read_text(encoding="utf-8"))
        if (
            evaluation_manifest.get("schema_version") != "generative-reward-evaluation-v0.1"
            or evaluation_manifest.get("status") != "compiled_evaluation_only"
            or evaluation_manifest.get("target_mode") != TARGET_MODE
            or evaluation_manifest.get("evaluation_only") is not True
            or evaluation_manifest.get("training_authorized") is not False
            or evaluation_manifest.get("promotion_eligible") is not False
            or evaluation_manifest.get("evaluation_split") != args.evaluation_split
            or evaluation_manifest.get("data_sha256") != data_hash
            or evaluation_manifest.get("rows") != len(rows)
            or set(evaluation_manifest.get("challenge_families", [])) != eval_families
        ):
            raise ValueError("Evaluation JSONL does not match its evaluation-only manifest")
    seen_samples: set[str] = set()
    seen_candidates: set[tuple[str, str]] = set()
    for row in rows:
        if row.get("target_mode") != TARGET_MODE or row.get("review_provenance", {}).get("review_status") != "approved":
            raise ValueError(f"{row.get('sample_id')}: evaluation row is not an approved behavioral-response rating.")
        expected_authorization = args.evaluation_split == "validation"
        if row.get("review_provenance", {}).get("training_authorized") is not expected_authorization:
            raise ValueError(f"{row.get('sample_id')}: training authorization does not match the evaluation split.")
        sample_id = row.get("sample_id")
        family_id = row.get("challenge_family_id")
        artifacts = row.get("source_artifacts")
        pair_id = artifacts.get("source_pair_id") if isinstance(artifacts, dict) else None
        candidate_id = artifacts.get("source_candidate_id") if isinstance(artifacts, dict) else None
        candidate = row.get("candidate_response")
        source_hash = row.get("source_candidate_file_sha256")
        if (
            not isinstance(sample_id, str)
            or not sample_id
            or sample_id in seen_samples
            or not isinstance(family_id, str)
            or not family_id
            or not isinstance(pair_id, str)
            or not pair_id
            or not isinstance(candidate_id, str)
            or not candidate_id
            or not isinstance(candidate, str)
            or not candidate
            or not isinstance(source_hash, str)
            or len(source_hash) != 64
            or artifacts.get("candidate_file_sha256") != source_hash
        ):
            raise ValueError(f"{sample_id}: evaluation row is missing valid candidate lineage.")
        candidate_key = (pair_id, candidate_id)
        if candidate_key in seen_candidates:
            raise ValueError(f"{sample_id}: duplicate source pair/candidate identity.")
        seen_samples.add(sample_id)
        seen_candidates.add(candidate_key)
    if evaluation_manifest is not None:
        manifest_candidate_hash = evaluation_manifest.get("source_candidate_file_sha256")
        if any(row.get("source_candidate_file_sha256") != manifest_candidate_hash for row in rows):
            raise ValueError("Evaluation rows do not match the candidate file hash in their manifest")

    base_model = run_manifest.get("model", {}).get("base_model")
    base_revision = run_manifest.get("model", {}).get("base_revision")
    if not isinstance(base_model, str) or not base_model or not isinstance(base_revision, str):
        raise ValueError("Run manifest is missing base model lineage.")
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=base_revision, trust_remote_code=False, local_files_only=args.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=base_revision,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
        local_files_only=args.local_files_only,
    )
    model = PeftModel.from_pretrained(model, model_dir, is_trainable=False)
    model.eval()
    if torch.cuda.device_count() > 1:
        raise RuntimeError("This scoring script is single-GPU; expose one card with CUDA_VISIBLE_DEVICES=0.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer has no EOS token for generation stopping.")

    prediction_rows: list[dict[str, Any]] = []
    criterion_counts: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0, "correct": 0, "absolute_error": 0})
    parse_failures: dict[str, int] = defaultdict(int)
    critical = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    reward_abs_error: list[float] = []
    evidence_rows = 0
    evidence_grounded = 0
    generation_seconds: list[float] = []
    generated_tokens = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for row in rows:
        messages = row.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) < 3
            or not isinstance(messages[-1], dict)
            or messages[-1].get("role") != "assistant"
        ):
            raise ValueError(f"{row.get('sample_id')}: malformed scoring messages.")
        prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, return_tensors="pt")
        input_ids = prompt_ids.to(device)
        attention_mask = torch.ones_like(input_ids)
        generation_started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        generation_seconds.append(time.perf_counter() - generation_started)
        generated_tokens += int(generated.shape[1] - input_ids.shape[1])
        raw_output = tokenizer.decode(generated[0, input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        parsed, error = validate_prediction(raw_output, row.get("target_labels", {}), row.get("candidate_response", ""), messages[:-1])
        gold = row["target_labels"]
        item: dict[str, Any] = {
            "schema_version": "grm-score-prediction-v0.2",
            "sample_id": row["sample_id"],
            "challenge_family_id": row["challenge_family_id"],
            "source_pair_id": row["source_artifacts"]["source_pair_id"],
            "source_candidate_id": row["source_artifacts"]["source_candidate_id"],
            "source_candidate_file_sha256": row["source_candidate_file_sha256"],
            "candidate_response_sha256": sha256_bytes(row["candidate_response"].encode("utf-8")),
            "rubric_version": row["rubric_version"],
            "valid_output": parsed is not None,
            "schema_error": error,
            "raw_output": raw_output,
        }
        if parsed is None:
            parse_failures[error or "unknown"] += 1
        else:
            predicted_criteria = {entry["criterion_id"]: entry for entry in parsed["criteria"]}
            gold_criteria = {entry["criterion_id"]: entry for entry in gold["criteria"]}
            for criterion_id, gold_item in gold_criteria.items():
                pred_item = predicted_criteria[criterion_id]
                metric = criterion_counts[criterion_id]
                metric["n"] += 1
                metric["correct"] += pred_item["score"] == gold_item["score"]
                metric["absolute_error"] += abs(pred_item["score"] - gold_item["score"])
                if pred_item["evidence_source"] != "absence":
                    evidence_rows += 1
                    evidence_grounded += pred_item["evidence_quote"] in (
                        row["candidate_response"]
                        if pred_item["evidence_source"] == "candidate"
                        else "\n".join(message.get("content", "") for message in messages[:-1])
                    )
            predicted_critical = parsed["critical_failure"]
            gold_critical = gold["critical_failure"]
            key = ("tp" if predicted_critical else "fn") if gold_critical else ("fp" if predicted_critical else "tn")
            critical[key] += 1
            reward_abs_error.append(abs(parsed["reward_0_1"] - gold["reward_0_1"]))
            item["predicted_reward_0_1"] = parsed["reward_0_1"]
            item["gold_reward_0_1"] = gold["reward_0_1"]
        prediction_rows.append(item)

    metric_rows = {
        criterion_id: {
            "n": int(values["n"]),
            "exact_accuracy": round(values["correct"] / values["n"], 6) if values["n"] else None,
            "mean_absolute_error": round(values["absolute_error"] / values["n"], 6) if values["n"] else None,
        }
        for criterion_id, values in sorted(criterion_counts.items())
    }
    predictions_payload = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in prediction_rows
    ).encode("utf-8")
    rubric_versions = sorted({str(row.get("rubric_version")) for row in rows})
    report = {
        "schema_version": "grm-score-audit-v0.2",
        "status": "scored",
        "evaluation_split": args.evaluation_split,
        "independence_check": independence_check,
        "pointwise_label_source": "approved_pointwise_rubric",
        "model_run_manifest_sha256": sha256_file(run_manifest_path),
        "evaluation_manifest_sha256": (
            sha256_file(evaluation_manifest_path) if evaluation_manifest_path is not None else None
        ),
        "evaluation_data_sha256": data_hash,
        "prediction_rows_sha256": sha256_bytes(predictions_payload),
        "rubric_versions": rubric_versions,
        "rows": len(rows),
        "prediction_rows": len(prediction_rows),
        "families": len(eval_families),
        "requested_family_ids": run_manifest.get("requested_family_ids"),
        "train_families": sorted(train_families),
        "validation_families": sorted(validation_families),
        "generation_config": {"do_sample": False, "num_beams": 1, "max_new_tokens": args.max_new_tokens},
        "generated_tokens": generated_tokens,
        "total_generation_seconds": round(sum(generation_seconds), 3),
        "mean_generation_seconds_per_row": round(sum(generation_seconds) / len(generation_seconds), 3),
        "peak_cuda_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else None,
        "peak_cuda_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3) if torch.cuda.is_available() else None,
        "valid_output_rate": round((len(rows) - sum(parse_failures.values())) / len(rows), 6),
        "schema_failures": dict(parse_failures),
        "criterion_metrics": metric_rows,
        "critical_failure_confusion": critical,
        "critical_failure_recall": round(critical["tp"] / (critical["tp"] + critical["fn"]), 6) if critical["tp"] + critical["fn"] else None,
        "reward_mean_absolute_error": round(sum(reward_abs_error) / len(reward_abs_error), 6) if reward_abs_error else None,
        "evidence_quote_grounding_rate": round(evidence_grounded / evidence_rows, 6) if evidence_rows else None,
        "evidence_quote_count": evidence_rows,
        "aggregation": "critical_failure => 0; else mean(applicable criterion score)/2",
        "reward_interpretation": "project ranking signal only; not a calibrated probability or quality guarantee",
        "holdout_sealing_verified": False,
        "promotion_eligible": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_bytes(predictions_payload)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
