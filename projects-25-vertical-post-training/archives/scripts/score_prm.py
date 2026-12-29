#!/usr/bin/env python3
"""Score a frozen PRM/ORM on a declared synthetic split and rank candidate traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PINNED_DATA_SCHEMA = "prm-training-data-v0.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(value for value in path.rglob("*") if value.is_file()):
        relative = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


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
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository: {resolved}")
    return resolved


def binary_metrics(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    if not records:
        return {"examples": 0}
    tp = tn = fp = fn = 0
    brier_total = 0.0
    bins = [{"n": 0, "probability": 0.0, "label": 0.0} for _ in range(10)]
    for row in records:
        gold = int(row["label"])
        probability = float(row["p_correct"])
        predicted = int(probability >= threshold)
        tp += int(gold == 1 and predicted == 1)
        tn += int(gold == 0 and predicted == 0)
        fp += int(gold == 0 and predicted == 1)
        fn += int(gold == 1 and predicted == 0)
        brier_total += (probability - gold) ** 2
        bin_index = min(9, int(probability * 10))
        bins[bin_index]["n"] += 1
        bins[bin_index]["probability"] += probability
        bins[bin_index]["label"] += gold
    precision = tp / max(1, tp + fp)
    recall_positive = tp / max(1, tp + fn)
    recall_negative = tn / max(1, tn + fp)
    f1 = 2 * precision * recall_positive / max(1e-12, precision + recall_positive)
    ece = sum(
        item["n"] / len(records)
        * abs(item["probability"] / item["n"] - item["label"] / item["n"])
        for item in bins
        if item["n"]
    )
    return {
        "examples": len(records),
        "accuracy": (tp + tn) / len(records),
        "precision_correct": precision,
        "recall_correct": recall_positive,
        "recall_incorrect": recall_negative,
        "f1_correct": f1,
        "balanced_accuracy": (recall_positive + recall_negative) / 2,
        "brier_score": brier_total / len(records),
        "ece_10_bins_descriptive": ece,
        "confusion": {"tp_correct": tp, "tn_incorrect": tn, "fp": fp, "fn": fn},
    }


def selection_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[str(row["candidate_group_id"])].append(row)
    if not groups:
        return {"candidate_groups": 0}
    selected_correct = 0
    group_results = []
    for group_id, members in sorted(groups.items()):
        ordered = sorted(members, key=lambda row: (-float(row["selection_score"]), row["trajectory_id"]))
        winner = ordered[0]
        outcome_correct = int(winner["outcome_label"] == 1)
        selected_correct += outcome_correct
        group_results.append(
            {
                "candidate_group_id": group_id,
                "winner_trajectory_id": winner["trajectory_id"],
                "winner_variant": winner.get("trace_variant"),
                "winner_outcome_label": int(winner["outcome_label"]),
                "winner_score": float(winner["selection_score"]),
                "candidates": len(members),
            }
        )
    return {
        "candidate_groups": len(groups),
        "top1_outcome_correct": selected_correct / len(groups),
        "group_results": group_results,
    }


def score_texts(model: Any, tokenizer: Any, texts: list[str], max_length: int, batch_size: int, torch: Any) -> tuple[list[float], dict[str, Any]]:
    encoded: list[list[int]] = []
    truncated = 0
    lengths = []
    for text in texts:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=False
        )
        ids = tokenizer(rendered, add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) > max_length:
            truncated += 1
            ids = ids[:max_length]
        encoded.append(ids)
        lengths.append(len(ids))
    probabilities: list[float] = []
    model.eval()
    device = next(model.parameters()).device
    for start in range(0, len(encoded), batch_size):
        rows = encoded[start : start + batch_size]
        batch = tokenizer.pad(rows and [{"input_ids": item} for item in rows], padding=True, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits.float()
            probs = torch.softmax(logits, dim=-1)[:, 1]
        probabilities.extend(float(value) for value in probs.cpu().tolist())
    return probabilities, {
        "examples": len(texts),
        "mean_tokens": sum(lengths) / max(1, len(lengths)),
        "max_tokens": max(lengths, default=0),
        "truncated_examples": truncated,
    }


def load_model(run_dir: Path, run_report: dict[str, Any], torch: Any) -> tuple[Any, Any]:
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_info = run_report["model"]
    model_id = model_info["id_or_path"]
    revision = model_info.get("revision")
    model_dir = run_dir / run_report["artifacts"]["model_dir"]
    if not model_dir.is_dir() or tree_sha256(model_dir) != run_report["artifacts"]["model_tree_sha256"]:
        raise ValueError("Frozen model artifact is missing or its hash differs from run-report.json")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    if run_report.get("training_mode") == "lora":
        base = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            revision=revision,
            num_labels=2,
            id2label={0: "incorrect", 1: "correct"},
            label2id={"incorrect": 0, "correct": 1},
            problem_type="single_label_classification",
            pad_token_id=tokenizer.pad_token_id,
            ignore_mismatched_sizes=True,
            torch_dtype=dtype,
        )
        base.config.pad_token_id = tokenizer.pad_token_id
        model = PeftModel.from_pretrained(base, model_dir, is_trainable=False)
    elif run_report.get("training_mode") == "full":
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=dtype)
        model.config.pad_token_id = tokenizer.pad_token_id
    else:
        raise ValueError("Unknown training_mode in run-report.json")
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model, tokenizer


def run(args: argparse.Namespace) -> int:
    run_dir = outside_repository(args.run_dir, "PRM run directory")
    data_dir = outside_repository(args.data_dir, "approved PRM data")
    predictions_path = outside_repository(args.predictions, "PRM predictions")
    report_path = outside_repository(args.report, "PRM score report")
    if args.split == "holdout" and not args.confirm_holdout_frozen:
        raise ValueError("Pass --confirm-holdout-frozen only after model and threshold choices are frozen")
    if predictions_path.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite PRM predictions or score report")
    run_report = read_json(run_dir / "run-report.json")
    if run_report.get("schema_version") != "prm-training-run-v0.1":
        raise ValueError("Unexpected PRM training run report")
    supervision = run_report.get("supervision")
    if supervision not in {"process", "outcome"}:
        raise ValueError("Run report does not name process or outcome supervision")
    dataset_manifest = read_json(data_dir / "dataset-manifest.json")
    if dataset_manifest.get("schema_version") != PINNED_DATA_SCHEMA:
        raise ValueError("Unexpected PRM dataset manifest schema")
    if run_report["dataset"]["manifest_sha256"] != sha256_file(data_dir / "dataset-manifest.json"):
        raise ValueError("Run and evaluation data do not share the same approved dataset manifest")
    key = f"process_eval_{args.split}" if supervision == "process" else f"outcome_{args.split}"
    split_report = dataset_manifest["split_reports"].get(key)
    if not isinstance(split_report, dict):
        raise ValueError(f"Dataset has no {key} report")
    data_path = data_dir / split_report["data_file"]
    if sha256_file(data_path) != split_report.get("sha256"):
        raise ValueError(f"{key} file hash differs from dataset manifest")
    rows = read_jsonl(data_path)
    if len(rows) != split_report.get("rows") or not rows:
        raise ValueError(f"{key} row count is wrong or empty")
    max_length = int(run_report["tokenization"]["max_length"])
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("Scoring requires PyTorch from the target CUDA/CPU environment") from error
    model, tokenizer = load_model(run_dir, run_report, torch)
    probabilities, token_report = score_texts(
        model, tokenizer, [row["input_text"] for row in rows], max_length, args.batch_size, torch
    )
    if token_report["truncated_examples"] and not args.allow_truncation:
        raise ValueError("Evaluation input was truncated; pass --allow-truncation only after reviewing the affected rows")

    scored_rows = []
    if supervision == "process":
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for source, probability in zip(rows, probabilities):
            item = {
                "trajectory_id": source["trajectory_id"],
                "candidate_group_id": source["candidate_group_id"],
                "challenge_family_id": source["challenge_family_id"],
                "step_id": source["step_id"],
                "step_index": int(source["step_index"]),
                "rating": int(source["rating"]),
                "label": int(source["label"]) if source.get("label") is not None else None,
                "p_correct": probability,
                "outcome_label": int(source["outcome_label"]),
                "trace_variant": source["trace_variant"],
            }
            grouped[item["trajectory_id"]].append(item)
        step_records = []
        for trajectory, steps in sorted(grouped.items()):
            steps.sort(key=lambda row: row["step_index"])
            if [row["step_index"] for row in steps] != list(range(5)):
                raise ValueError(f"{trajectory}: process-eval trajectory must contain all five ordered steps")
            p_values = [row["p_correct"] for row in steps]
            product_score = math.exp(sum(math.log(max(1e-12, value)) for value in p_values))
            first_gold_error = next((row["step_index"] for row in steps if row["label"] == 0), -1)
            first_predicted_error = next((row["step_index"] for row in steps if row["p_correct"] < args.threshold), -1)
            has_neutral = any(row["label"] is None for row in steps)
            step_records.extend(row for row in steps if row["label"] is not None)
            scored_rows.append(
                {
                    "trajectory_id": trajectory,
                    "candidate_group_id": steps[0]["candidate_group_id"],
                    "challenge_family_id": steps[0]["challenge_family_id"],
                    "trace_variant": steps[0]["trace_variant"],
                    "outcome_label": steps[0]["outcome_label"],
                    "step_count": len(steps),
                    "neutral_step_count": sum(row["label"] is None for row in steps),
                    "prm_product_score": product_score,
                    "prm_min_step_probability": min(p_values),
                    "first_gold_error_index": first_gold_error,
                    "first_predicted_error_index": first_predicted_error,
                    "earliest_error_exact": None if has_neutral else first_gold_error == first_predicted_error,
                    "steps": steps,
                }
            )
        step_summary = binary_metrics(step_records, args.threshold)
        earliest_records = [row for row in scored_rows if row["earliest_error_exact"] is not None]
        earliest_accuracy = sum(row["earliest_error_exact"] for row in earliest_records) / max(1, len(earliest_records))
        selection_input = [
            {**row, "selection_score": row["prm_product_score"]}
            for row in scored_rows
        ]
        summary = {
            "step_classification": step_summary,
            "earliest_error_exact_accuracy": earliest_accuracy,
            "earliest_error_scored_trajectories": len(earliest_records),
            "trajectory_selection_by_product_of_step_probabilities": selection_metrics(selection_input),
            "trajectory_selection_by_minimum_step_probability": selection_metrics(
                [{**row, "selection_score": row["prm_min_step_probability"]} for row in scored_rows]
            ),
        }
    else:
        classification_records = []
        for source, probability in zip(rows, probabilities):
            classification_records.append(
                {
                    "trajectory_id": source["trajectory_id"],
                    "candidate_group_id": source["candidate_group_id"],
                    "challenge_family_id": source["challenge_family_id"],
                    "trace_variant": source["trace_variant"],
                    "label": int(source["label"]),
                    "outcome_label": int(source["label"]),
                    "p_correct": probability,
                    "selection_score": probability,
                }
            )
        scored_rows = classification_records
        summary = {
            "outcome_classification": binary_metrics(classification_records, args.threshold),
            "trajectory_selection_by_outcome_probability": selection_metrics(classification_records),
        }

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(predictions_path, scored_rows)
    report = {
        "schema_version": "prm-score-report-v0.1",
        "status": "scored_non_promotable_synthetic_pilot",
        "supervision": supervision,
        "split": args.split,
        "threshold": args.threshold,
        "run_report_sha256": sha256_file(run_dir / "run-report.json"),
        "model_tree_sha256": tree_sha256(run_dir / run_report["artifacts"]["model_dir"]),
        "dataset_manifest_sha256": sha256_file(data_dir / "dataset-manifest.json"),
        "split_data_sha256": sha256_file(data_path),
        "tokenization": token_report,
        "summary": summary,
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "promotion_eligible": False,
        "scope_note": "Author-created fictional trace templates only; this score does not establish operational or enterprise validity.",
    }
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "holdout"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--allow-truncation", action="store_true")
    parser.add_argument("--confirm-holdout-frozen", action="store_true")
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.batch_size < 1:
        parser.error("threshold must be in (0,1) and batch size must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
