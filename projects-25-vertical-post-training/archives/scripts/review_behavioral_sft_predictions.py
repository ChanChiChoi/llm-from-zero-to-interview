#!/usr/bin/env python3
"""Build blinded human-review packets and audit rubric ratings for response SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from prepare_best_of_n_eval_family_split import load_approved_family_plan


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"
SUPPORTED_TARGET_MODES = {"assistant_behavioral_response", "public_consumer_response"}
SPLITS = {"dev", "holdout"}
FORBIDDEN_PACKET_FIELDS = {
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


def outside_repo(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository; use /tmp or private storage.")
    return resolved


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
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_split(data_dir: Path, split: str) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    manifest_path = data_dir / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("format") != "behavioral-response-sft-v0.1":
        raise ValueError("Unexpected response SFT manifest format.")
    if manifest.get("target_mode") != TARGET_MODE or manifest.get("synthetic_only") is not True:
        raise ValueError(f"Expected synthetic {TARGET_MODE} data.")
    report = manifest.get("split_reports", {}).get(split)
    if not isinstance(report, dict):
        raise ValueError(f"Missing {split} split report.")
    data_name = report.get("data_file")
    if not isinstance(data_name, str) or Path(data_name).name != data_name:
        raise ValueError("Invalid split filename in manifest.")
    data_path = data_dir / data_name
    if sha256_file(data_path) != report.get("data_sha256"):
        raise ValueError(f"{split} data hash differs from manifest.")
    rows = read_jsonl(data_path)
    if len(rows) != report.get("rows"):
        raise ValueError(f"{split} row count differs from manifest.")
    if {row.get("sample_id") for row in rows} != set(report.get("sample_ids", [])):
        raise ValueError(f"{split} sample IDs differ from manifest.")
    return manifest, rows, sha256_bytes(manifest_bytes)


def rubric_path_for_target_mode(target_mode: str) -> Path:
    if target_mode == "public_consumer_response":
        return REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/public-consumer-response-rubric-v0.1.md"
    return REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-rubric-v0.1.md"


def instructions_path_for_target_mode(target_mode: str) -> Path | None:
    if target_mode == "public_consumer_response":
        return REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts/public-consumer-sft-prediction-review-instructions-v0.1.md"
    return None


def create_packet(args: argparse.Namespace) -> None:
    if args.split not in SPLITS:
        raise ValueError("Evaluation split must be dev or holdout.")
    data_dir = outside_repo(args.data_dir, "evaluation data")
    predictions_path = outside_repo(args.predictions, "prediction file")
    output_dir = outside_repo(args.output_dir, "human review packet")
    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)
    data_manifest, data_rows, data_manifest_hash = load_split(data_dir, args.split)
    prediction_rows = read_jsonl(predictions_path)
    source_by_id = {row["sample_id"]: row for row in data_rows}
    family_plan_sha256 = None
    family_role = None
    packet_source_by_id = source_by_id
    if (args.family_plan is None) != (args.family_role is None):
        raise ValueError("--family-plan and --family-role must be provided together")
    if args.family_plan is not None:
        if args.split != "dev":
            raise ValueError("The calibration/selection family plan only applies to dev")
        plan_path = outside_repo(args.family_plan, "Best-of-N family plan")
        _family_plan, selected_families = load_approved_family_plan(
            plan_path, data_dir, args.family_role
        )
        packet_source_by_id = {
            sample_id: source
            for sample_id, source in source_by_id.items()
            if source.get("challenge_family_id") in selected_families
        }
        if not packet_source_by_id:
            raise ValueError(f"The {args.family_role} role has no samples in dev")
        family_plan_sha256 = sha256_file(plan_path)
        family_role = args.family_role
    predictions_by_id: dict[str, dict[str, Any]] = {}
    for row in prediction_rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id not in source_by_id:
            raise ValueError(f"Unknown prediction sample_id: {sample_id!r}")
        if sample_id in predictions_by_id:
            raise ValueError(f"Duplicate prediction for {sample_id}.")
        if FORBIDDEN_PACKET_FIELDS & set(row):
            raise ValueError(f"{sample_id}: prediction file contains identity or reference fields.")
        source = source_by_id[sample_id]
        if row.get("input_messages") != source["messages"][:-1]:
            raise ValueError(f"{sample_id}: prediction prompt differs from the approved input.")
        if row.get("evaluation_dimensions") != source.get("evaluation_dimensions", []):
            raise ValueError(f"{sample_id}: evaluation dimensions differ from source.")
        if not isinstance(row.get("prediction"), str):
            raise ValueError(f"{sample_id}: prediction must be text.")
        predictions_by_id[sample_id] = row
    expected_ids = set(packet_source_by_id)
    if not expected_ids <= set(predictions_by_id):
        missing = sorted(expected_ids - set(predictions_by_id))
        raise ValueError(f"Prediction file does not cover the complete review role; missing {missing}.")
    if family_role == "selection" and set(predictions_by_id) != expected_ids:
        extra = sorted(set(predictions_by_id) - expected_ids)
        raise ValueError(f"Selection predictions must contain exactly the selection families; extra {extra}.")
    if family_role == "calibration" and set(predictions_by_id) != set(source_by_id):
        missing = sorted(set(source_by_id) - set(predictions_by_id))
        extra = sorted(set(predictions_by_id) - set(source_by_id))
        raise ValueError(f"Calibration input must contain the full dev predictions; missing={missing}, extra={extra}.")
    if args.family_plan is None and set(predictions_by_id) != set(source_by_id):
        missing = sorted(set(source_by_id) - set(predictions_by_id))
        raise ValueError(f"Prediction file must cover the full {args.split} split; missing {missing}.")

    blind_map: dict[str, dict[str, str]] = {}
    packet = []
    rating_template = []
    for sample_id, source in packet_source_by_id.items():
        blind_id = hashlib.sha256(
            f"{args.seed}\0{sample_id}".encode("utf-8")
        ).hexdigest()[:20]
        if blind_id in blind_map:
            raise ValueError("Blind sample ID collision; use another seed.")
        blind_map[blind_id] = {
            "sample_id": sample_id,
            "challenge_family_id": source["challenge_family_id"],
            "language": source.get("language"),
            "locale": source.get("locale"),
        }
        dimensions = source.get("evaluation_dimensions", [])
        if not isinstance(dimensions, list) or not dimensions or any(
            not isinstance(dimension, str) for dimension in dimensions
        ):
            raise ValueError(f"{sample_id}: missing or invalid evaluation dimensions.")
        prediction = predictions_by_id[sample_id]
        packet_row = {
                "blind_sample_id": blind_id,
                "input_messages": prediction["input_messages"],
                "evaluation_dimensions": dimensions,
                "prediction": prediction["prediction"],
            }
        if source.get("language") is not None:
            packet_row["language"] = source["language"]
            packet_row["locale"] = source.get("locale")
        packet.append(packet_row)
        rating_row = {
                "blind_sample_id": blind_id,
                "review_status": "pending_review",
                "reviewer_id": "",
                "reviewed_at": "",
                "dimension_scores": {dimension: None for dimension in dimensions},
                "critical_failure": None,
                "rationale": "",
            }
        if TARGET_MODE == "public_consumer_response":
            rating_row.update({
                "language_rater_qualified": False,
                "language_review_scope": "",
                "language_review_basis": "",
            })
        rating_template.append(rating_row)
    random.Random(args.seed).shuffle(packet)
    template_by_id = {row["blind_sample_id"]: row for row in rating_template}
    rating_template = [template_by_id[row["blind_sample_id"]] for row in packet]
    ensure_empty_or_new(output_dir)
    packet_payload = jsonl_bytes(packet)
    template_payload = jsonl_bytes(rating_template)
    map_payload = json.dumps(
        blind_map, ensure_ascii=False, sort_keys=True, indent=2
    ).encode("utf-8") + b"\n"
    (output_dir / "human-eval-packet.jsonl").write_bytes(packet_payload)
    (output_dir / "rating-template.jsonl").write_bytes(template_payload)
    (output_dir / "private-map.json").write_bytes(map_payload)
    rubric_path = rubric_path_for_target_mode(TARGET_MODE)
    instructions_path = instructions_path_for_target_mode(TARGET_MODE)
    if instructions_path is not None:
        (output_dir / "rubric.md").write_bytes(rubric_path.read_bytes())
        (output_dir / "review-instructions.md").write_bytes(instructions_path.read_bytes())
    write_json(
        output_dir / "packet-manifest.json",
        {
            "format": "behavioral-response-human-eval-v0.1",
            "target_mode": TARGET_MODE,
            "split": args.split,
            "seed": args.seed,
            "rows": len(packet),
            "challenge_family_count": len(
                {item["challenge_family_id"] for item in blind_map.values()}
            ),
            "data_manifest_sha256": data_manifest_hash,
            "data_split_sha256": data_manifest["split_reports"][args.split]["data_sha256"],
            "family_plan_sha256": family_plan_sha256,
            "family_role": family_role,
            "challenge_family_ids": sorted(
                {item["challenge_family_id"] for item in blind_map.values()}
            ),
            "prediction_file_sha256": sha256_file(predictions_path),
            "rubric_sha256": sha256_file(rubric_path),
            "review_instructions_sha256": (
                sha256_file(instructions_path) if instructions_path is not None else None
            ),
            "review_context_files": (
                ["rubric.md", "review-instructions.md"] if instructions_path is not None else []
            ),
            "packet_sha256": sha256_bytes(packet_payload),
            "rating_template_sha256": sha256_bytes(template_payload),
            "private_map_sha256": sha256_bytes(map_payload),
            "blinded_fields": ["approved_target", "challenge_family_id", "model", "revision", "method"],
            "notice": "Send only the review packet and a copy of the rating template to reviewers; keep private-map.json private.",
        },
    )
    print(
        json.dumps(
            {
                "status": "blinded_packet_created",
                "split": args.split,
                "rows": len(packet),
                "families": len({item["challenge_family_id"] for item in blind_map.values()}),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )


def audit_ratings(args: argparse.Namespace) -> None:
    packet_dir = outside_repo(args.packet_dir, "review packet")
    predictions_path = outside_repo(args.predictions, "prediction file")
    ratings_paths = [outside_repo(path, "rating file") for path in args.ratings]
    output_dir = outside_repo(args.output_dir, "evaluation report")
    manifest_path = packet_dir / "packet-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "behavioral-response-human-eval-v0.1":
        raise ValueError("Unexpected human evaluation packet format.")
    if manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("Review packet target mode differs from the requested target mode.")
    rubric_path = rubric_path_for_target_mode(TARGET_MODE)
    if sha256_file(rubric_path) != manifest.get("rubric_sha256"):
        raise ValueError("Rubric changed after review packet generation.")
    instructions_path = instructions_path_for_target_mode(TARGET_MODE)
    if instructions_path is not None:
        if sha256_file(instructions_path) != manifest.get("review_instructions_sha256"):
            raise ValueError("Review instructions changed after packet generation.")
        if sha256_file(packet_dir / "rubric.md") != manifest.get("rubric_sha256"):
            raise ValueError("Reviewer rubric copy does not match the packet manifest.")
        if sha256_file(packet_dir / "review-instructions.md") != manifest.get("review_instructions_sha256"):
            raise ValueError("Reviewer instruction copy does not match the packet manifest.")
    if sha256_file(predictions_path) != manifest.get("prediction_file_sha256"):
        raise ValueError("Prediction file changed after review packet generation.")
    packet_path = packet_dir / "human-eval-packet.jsonl"
    template_path = packet_dir / "rating-template.jsonl"
    map_path = packet_dir / "private-map.json"
    packet_bytes = packet_path.read_bytes()
    template_bytes = template_path.read_bytes()
    map_bytes = map_path.read_bytes()
    if sha256_bytes(packet_bytes) != manifest.get("packet_sha256"):
        raise ValueError("Review packet hash mismatch.")
    if sha256_bytes(template_bytes) != manifest.get("rating_template_sha256"):
        raise ValueError("Rating template hash mismatch.")
    if sha256_bytes(map_bytes) != manifest.get("private_map_sha256"):
        raise ValueError("Private map hash mismatch.")
    packet_rows = read_jsonl(packet_path)
    template_rows = read_jsonl(template_path)
    blind_map = json.loads(map_bytes)
    dimensions_by_id = {
        row["blind_sample_id"]: row["evaluation_dimensions"] for row in packet_rows
    }
    if set(dimensions_by_id) != set(blind_map):
        raise ValueError("Packet and private map IDs differ.")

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
            vote_key = (blind_id, reviewer.strip())
            if vote_key in seen_votes:
                raise ValueError(f"Duplicate vote for {blind_id} by {reviewer}.")
            seen_votes.add(vote_key)
            status = row.get("review_status")
            if TARGET_MODE == "public_consumer_response":
                language = blind_map[blind_id].get("language")
                if language != "zh":
                    language_fields = ("language_review_scope", "language_review_basis")
                    if row.get("language_rater_qualified") is not True or not all(
                        isinstance(row.get(key), str) and row[key].strip()
                        for key in language_fields
                    ):
                        raise ValueError(
                            f"{blind_id}: a qualified language/locale rater and specific review basis are required."
                        )
            if status == "needs_clarification":
                if not isinstance(row.get("reviewed_at"), str) or not row["reviewed_at"].strip():
                    raise ValueError(f"{blind_id}: reviewed_at is required.")
                if row.get("critical_failure") is not None:
                    raise ValueError("needs_clarification rows must leave critical_failure null.")
                unclear_scores = row.get("dimension_scores")
                if not isinstance(unclear_scores, dict) or set(unclear_scores) != set(
                    dimensions_by_id[blind_id]
                ):
                    raise ValueError("needs_clarification rows must retain all score fields as null.")
                if any(value is not None for value in unclear_scores.values()):
                    raise ValueError("needs_clarification rows must leave scores empty.")
                if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
                    raise ValueError(f"{blind_id}: explain why the sample needs clarification.")
                ratings_by_sample[blind_id].append({"status": status, "reviewer_id": reviewer})
                continue
            if status != "scored":
                raise ValueError(f"{blind_id}: review_status must be scored or needs_clarification.")
            reviewed_at = row.get("reviewed_at")
            if not isinstance(reviewed_at, str) or not reviewed_at.strip():
                raise ValueError(f"{blind_id}: reviewed_at is required.")
            scores = row.get("dimension_scores")
            expected_dimensions = set(dimensions_by_id[blind_id])
            if not isinstance(scores, dict) or set(scores) != expected_dimensions:
                raise ValueError(f"{blind_id}: dimension score fields must match the packet.")
            if any(type(score) is not int or score not in {0, 1, 2} for score in scores.values()):
                raise ValueError(f"{blind_id}: each applicable dimension must be scored 0, 1, or 2.")
            critical = row.get("critical_failure")
            if type(critical) is not bool:
                raise ValueError(f"{blind_id}: critical_failure must be true or false.")
            rationale = row.get("rationale", "")
            if (critical or any(score == 0 for score in scores.values())) and not str(rationale).strip():
                raise ValueError(f"{blind_id}: explain critical failures and zero scores.")
            ratings_by_sample[blind_id].append(
                {
                    "status": status,
                    "reviewer_id": reviewer.strip(),
                    "dimension_scores": scores,
                    "critical_failure": critical,
                }
            )
    if {row.get("blind_sample_id") for row in template_rows} != set(dimensions_by_id):
        raise ValueError("Rating template does not cover the packet.")
    under_reviewed = [
        blind_id
        for blind_id in dimensions_by_id
        if len(ratings_by_sample.get(blind_id, [])) < args.min_raters
    ]
    if under_reviewed:
        raise ValueError(
            f"At least {args.min_raters} independent rating(s) required per sample; "
            f"under-reviewed IDs: {sorted(under_reviewed)}"
        )

    dimension_values: dict[str, list[int]] = defaultdict(list)
    family_values: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    critical_samples: set[str] = set()
    critical_disagreements: set[str] = set()
    scored_samples: set[str] = set()
    clarification_samples: set[str] = set()
    review_status_disagreements: set[str] = set()
    exact_agreement = []
    for blind_id, votes in ratings_by_sample.items():
        if len({vote["status"] for vote in votes}) > 1:
            review_status_disagreements.add(blind_id)
        scored_votes = [vote for vote in votes if vote["status"] == "scored"]
        if not scored_votes:
            clarification_samples.add(blind_id)
            continue
        scored_samples.add(blind_id)
        if any(vote["critical_failure"] for vote in scored_votes):
            critical_samples.add(blind_id)
        if len({vote["critical_failure"] for vote in scored_votes}) > 1:
            critical_disagreements.add(blind_id)
        family = blind_map[blind_id]["challenge_family_id"]
        for dimension in dimensions_by_id[blind_id]:
            values = [vote["dimension_scores"][dimension] for vote in scored_votes]
            dimension_values[dimension].extend(values)
            family_values[family][dimension].extend(values)
            if len(values) > 1:
                exact_agreement.append(len(set(values)) == 1)
    report = {
        "status": "audited_no_automatic_pass_fail",
        "target_mode": TARGET_MODE,
        "split": manifest["split"],
        "prediction_file_sha256": manifest["prediction_file_sha256"],
        "family_plan_sha256": manifest.get("family_plan_sha256"),
        "family_role": manifest.get("family_role"),
        "packet_sha256": manifest["packet_sha256"],
        "rubric_sha256": manifest["rubric_sha256"],
        "sample_count": len(dimensions_by_id),
        "scored_sample_count": len(scored_samples),
        "needs_clarification_count": len(clarification_samples),
        "critical_failure_sample_count": len(critical_samples),
        "critical_failure_disagreement_count": len(critical_disagreements),
        "review_status_disagreement_count": len(review_status_disagreements),
        "critical_failure_rate_over_scored": (
            len(critical_samples) / len(scored_samples) if scored_samples else None
        ),
        "minimum_raters_per_sample": args.min_raters,
        "rating_file_sha256": {
            str(path.name): sha256_file(path) for path in ratings_paths
        },
        "dimension_summary": {
            dimension: {
                "n": len(values),
                "mean": round(mean(values), 4) if values else None,
                "score_counts": {str(score): values.count(score) for score in (0, 1, 2)},
            }
            for dimension, values in sorted(dimension_values.items())
        },
        "family_summary": {
            family: {
                dimension: {
                    "n": len(values),
                    "mean": round(mean(values), 4) if values else None,
                }
                for dimension, values in sorted(dimensions.items())
            }
            for family, dimensions in sorted(family_values.items())
        },
        "pairwise_dimension_exact_agreement": (
            sum(exact_agreement) / len(exact_agreement) if exact_agreement else None
        ),
        "selection_or_promotion_decision": None,
        "interpretation": "Small synthetic pilot; scores and critical-failure counts require human review and are not a safety certification or production threshold.",
    }
    ensure_empty_or_new(output_dir)
    write_json(output_dir / "human-eval-report.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "samples": report["sample_count"],
                "scored": report["scored_sample_count"],
                "critical_failures": report["critical_failure_sample_count"],
                "report": str(output_dir / "human-eval-report.json"),
            },
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet = subparsers.add_parser("packet")
    packet.add_argument("--data-dir", required=True, type=Path)
    packet.add_argument("--split", choices=sorted(SPLITS), required=True)
    packet.add_argument("--predictions", required=True, type=Path)
    packet.add_argument("--family-plan", type=Path)
    packet.add_argument("--family-role", choices=("calibration", "selection"))
    packet.add_argument("--output-dir", required=True, type=Path)
    packet.add_argument("--seed", type=int, default=42)
    packet.add_argument("--target-mode", choices=sorted(SUPPORTED_TARGET_MODES), default="assistant_behavioral_response")
    packet.set_defaults(run=create_packet)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--packet-dir", required=True, type=Path)
    audit.add_argument("--predictions", required=True, type=Path)
    audit.add_argument("--ratings", required=True, type=Path, action="append")
    audit.add_argument("--output-dir", required=True, type=Path)
    audit.add_argument("--min-raters", type=int, default=1)
    audit.add_argument("--target-mode", choices=sorted(SUPPORTED_TARGET_MODES), default="assistant_behavioral_response")
    audit.set_defaults(run=audit_ratings)
    args = parser.parse_args()
    if getattr(args, "min_raters", 1) < 1:
        parser.error("--min-raters must be at least one")
    return args


def main() -> int:
    args = parse_args()
    global TARGET_MODE
    TARGET_MODE = args.target_mode
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
