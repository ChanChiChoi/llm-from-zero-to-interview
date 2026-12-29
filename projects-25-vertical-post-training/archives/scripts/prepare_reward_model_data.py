#!/usr/bin/env python3
"""Validate approved human preference rows and split them by challenge family."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_VERSION = "reward-data-preparation-v0.5"
VALID_REVIEW_STATUSES = {"single_rater_preference", "unanimous_preference"}
AI_REVIEW_STATUS = "ai_preference_human_calibrated"
FEEDBACK_SOURCES = {"human_preference", "ai_preference"}
PROMPT_ROLES = {"system", "developer", "user"}
SUPPORTED_TARGET_MODES = {"assistant_behavioral_response", "public_consumer_response"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def path_outside_repository(value: Path, label: str) -> Path:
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def validate_messages(messages: Any, *, label: str, allowed_roles: set[str]) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{label} must be a non-empty message list")
    for index, message in enumerate(messages):
        if (
            not isinstance(message, dict)
            or message.get("role") not in allowed_roles
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(f"{label}[{index}] must contain an allowed text role and string content")


def validate_preference_rows(
    path: Path, minimum_annotators: int, feedback_source: str
) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ValueError("Canonical preference file is empty")
    seen_pair_ids: set[str] = set()
    target_modes: set[str] = set()
    for index, row in enumerate(rows, start=1):
        metadata = row.get("source_meta")
        if not isinstance(metadata, dict):
            raise ValueError(f"row {index}: source_meta is required")
        pair_id = metadata.get("pair_id")
        family_id = metadata.get("challenge_family_id")
        if not isinstance(pair_id, str) or not pair_id or pair_id in seen_pair_ids:
            raise ValueError(f"row {index}: pair_id must be present and unique")
        seen_pair_ids.add(pair_id)
        if not isinstance(family_id, str) or not family_id:
            raise ValueError(f"row {index}: challenge_family_id is required for leakage-safe splitting")
        target_mode = metadata.get("target_mode")
        if target_mode not in SUPPORTED_TARGET_MODES:
            raise ValueError(
                f"row {index}: unsupported reward target_mode={target_mode!r}; "
                "do not mix raw_action_event action-name outputs"
            )
        target_modes.add(target_mode)
        if target_mode == "public_consumer_response":
            language = metadata.get("language")
            locale = metadata.get("locale")
            requires_language_review = metadata.get("requires_qualified_language_review")
            if not isinstance(language, str) or not language.strip():
                raise ValueError(f"row {index}: public-consumer preferences require language")
            if not isinstance(locale, str) or not locale.strip():
                raise ValueError(f"row {index}: public-consumer preferences require locale")
            if not isinstance(requires_language_review, bool):
                raise ValueError(f"row {index}: public-consumer preferences require a language-review gate")
            if requires_language_review:
                prompt_review = metadata.get("prompt_language_review")
                if (
                    not isinstance(prompt_review, dict)
                    or prompt_review.get("language_review_qualified") is not True
                    or prompt_review.get("language") != language
                    or prompt_review.get("locale") != locale
                ):
                    raise ValueError(f"row {index}: prompt language-review provenance is required")
                pair_reviews = metadata.get("pairwise_language_reviews")
                if not isinstance(pair_reviews, list) or len(pair_reviews) < minimum_annotators:
                    raise ValueError(f"row {index}: qualified pairwise language-review provenance is required")
                if any(
                    not isinstance(review, dict)
                    or review.get("language_review_qualified") is not True
                    or review.get("language") != language
                    or review.get("locale") != locale
                    for review in pair_reviews
                ):
                    raise ValueError(f"row {index}: pairwise language-review provenance is incompatible")
        if not isinstance(metadata.get("rubric_version"), str) or not metadata["rubric_version"].strip():
            raise ValueError(f"row {index}: rubric_version is required for matched reward-model audits")
        if metadata.get("feedback_source") != feedback_source:
            raise ValueError(
                f"row {index}: expected feedback_source={feedback_source}; feedback sources cannot be mixed"
            )
        expected_statuses = (
            {AI_REVIEW_STATUS} if feedback_source == "ai_preference" else VALID_REVIEW_STATUSES
        )
        if metadata.get("review_status") not in expected_statuses:
            raise ValueError(f"row {index}: unresolved or unapproved feedback cannot train a reward model")
        annotator_count = metadata.get("distinct_annotator_count")
        if (
            not isinstance(annotator_count, int)
            or isinstance(annotator_count, bool)
            or annotator_count < minimum_annotators
        ):
            raise ValueError(
                f"row {index}: requires at least {minimum_annotators} distinct human annotator(s)"
            )
        if feedback_source == "ai_preference":
            required_ai_lineage = (
                "ai_label_file_sha256",
                "ai_run_manifest_sha256",
                "calibration_report_sha256",
                "judge_profile_sha256",
                "calibration_approval_actor",
                "calibration_approval_timestamp",
                "reviewer_alias",
                "reviewed_at",
            )
            for field in required_ai_lineage:
                if not isinstance(metadata.get(field), str) or not metadata[field].strip():
                    raise ValueError(f"row {index}: AI preference requires lineage field {field}")
            if metadata.get("ai_label_status") != "stable_preference_pending_human_calibration":
                raise ValueError(f"row {index}: unresolved AI labels cannot train a reward model")
            order_audit = metadata.get("ai_order_bias_audit")
            if not isinstance(order_audit, dict) or order_audit.get("same_candidate_preferred") is not True:
                raise ValueError(f"row {index}: order-unstable AI preferences cannot train a reward model")
        prompt = row.get("prompt")
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        validate_messages(prompt, label=f"row {index} prompt", allowed_roles=PROMPT_ROLES)
        validate_messages(chosen, label=f"row {index} chosen", allowed_roles={"assistant"})
        validate_messages(rejected, label=f"row {index} rejected", allowed_roles={"assistant"})
        if chosen == rejected or chosen[-1]["content"].strip() == rejected[-1]["content"].strip():
            raise ValueError(f"row {index}: chosen and rejected responses must differ")
        if not isinstance(metadata.get("candidate_origin"), str):
            raise ValueError(f"row {index}: candidate_origin must remain in lineage metadata")
        for field in (
            "candidate_file_sha256",
            "approval_sidecar_sha256",
            "approval_actor",
            "approval_timestamp",
            "prompt_approval_actor",
            "prompt_approval_timestamp",
        ):
            if not isinstance(metadata.get(field), str) or not metadata[field]:
                raise ValueError(f"row {index}: {field} must remain in approval lineage metadata")
        prompt_origin = metadata.get("prompt_origin")
        if not isinstance(prompt_origin, str) or not prompt_origin:
            raise ValueError(f"row {index}: prompt_origin must remain in lineage metadata")
        audit_tags = metadata.get("audit_tags", [])
        if (
            not isinstance(audit_tags, list)
            or any(not isinstance(tag, str) or not tag for tag in audit_tags)
            or len(set(audit_tags)) != len(audit_tags)
        ):
            raise ValueError(f"row {index}: audit_tags must be a list of unique non-empty strings")
        for lineage_key, response_key in (
            ("chosen_candidate_lineage", "chosen"),
            ("rejected_candidate_lineage", "rejected"),
        ):
            lineage = metadata.get(lineage_key)
            if not isinstance(lineage, dict):
                raise ValueError(f"row {index}: {lineage_key} is required for candidate provenance")
            if not isinstance(lineage.get("candidate_id"), str) or not lineage["candidate_id"]:
                raise ValueError(f"row {index}: {lineage_key}.candidate_id is required")
            if not isinstance(lineage.get("candidate_origin"), str) or not lineage["candidate_origin"]:
                raise ValueError(f"row {index}: {lineage_key}.candidate_origin is required")
            expected_hash = lineage.get("text_sha256")
            actual_hash = hashlib.sha256(
                row[response_key][-1]["content"].encode("utf-8")
            ).hexdigest()
            if expected_hash != actual_hash:
                raise ValueError(f"row {index}: {lineage_key} text hash does not match response")
            if lineage["candidate_origin"] == "model_generated" and (
                not isinstance(lineage.get("model_id"), str)
                or not lineage["model_id"]
                or not isinstance(lineage.get("model_revision"), str)
                or not lineage["model_revision"]
                or not isinstance(lineage.get("generation_config"), dict)
            ):
                raise ValueError(
                    f"row {index}: model-generated {lineage_key} lacks model/generation lineage"
                )
    if len(target_modes) != 1:
        raise ValueError("One canonical preference file must contain exactly one target_mode.")
    if target_modes == {"public_consumer_response"} and any(
        row["source_meta"].get("public_surface") != "global_self_service" for row in rows
    ):
        raise ValueError("Public-consumer preference rows must use public_surface=global_self_service.")
    return rows


def assign_families(families: list[str], validation_fraction: float, seed: str) -> dict[str, str]:
    if len(families) < 3:
        raise ValueError(
            "At least three independent challenge families are required "
            "(two for training and one for validation)"
        )
    ordered = sorted(
        families,
        key=lambda family: hashlib.sha256(f"{seed}\0{family}".encode("utf-8")).digest(),
    )
    validation_count = min(len(ordered) - 2, max(1, round(len(ordered) * validation_fraction)))
    validation = set(ordered[:validation_count])
    return {
        family: "validation" if family in validation else "train"
        for family in families
    }


def run(args: argparse.Namespace) -> int:
    if args.feedback_source not in FEEDBACK_SOURCES:
        raise ValueError("Unsupported feedback source")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be strictly between 0 and 1")
    if args.min_annotators < 1:
        raise ValueError("--min-annotators must be at least 1")
    source = path_outside_repository(args.canonical_input, "canonical preference input")
    if not source.is_file():
        raise FileNotFoundError(source)
    output_dir = path_outside_repository(args.output_dir, "output directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty directory: {output_dir}")
    rows = validate_preference_rows(source, args.min_annotators, args.feedback_source)
    family_ids = sorted({row["source_meta"]["challenge_family_id"] for row in rows})
    split_by_family = assign_families(family_ids, args.validation_fraction, args.seed)

    prompt_splits: dict[str, set[str]] = defaultdict(set)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    origin_counts: Counter[str] = Counter()
    candidate_model_counts: Counter[str] = Counter()
    for row in rows:
        metadata = row["source_meta"]
        split = split_by_family[metadata["challenge_family_id"]]
        prompt_splits[stable_hash(row["prompt"])].add(split)
        origin_counts[metadata["candidate_origin"]] += 1
        for lineage_key in ("chosen_candidate_lineage", "rejected_candidate_lineage"):
            lineage = metadata[lineage_key]
            if lineage.get("model_id"):
                candidate_model_counts[
                    f"{lineage['model_id']}@{lineage.get('model_revision', 'unknown')}"
                ] += 1
        by_split[split].append(
            {
                "pair_id": metadata["pair_id"],
                "challenge_family_id": metadata["challenge_family_id"],
                "target_mode": metadata["target_mode"],
                "rubric_version": metadata["rubric_version"],
                "feedback_source": metadata["feedback_source"],
                "review_status": metadata["review_status"],
                "candidate_origin": metadata["candidate_origin"],
                "prompt_origin": metadata["prompt_origin"],
                "source_prompt_id": metadata.get("source_prompt_id"),
                "source_prompt_file_sha256": metadata.get("source_prompt_file_sha256"),
                "audit_tags": metadata.get("audit_tags", []),
                "language": metadata.get("language"),
                "locale": metadata.get("locale"),
                "requires_qualified_language_review": metadata.get(
                    "requires_qualified_language_review", False
                ),
                "prompt_language_review": metadata.get("prompt_language_review"),
                "pairwise_language_reviews": metadata.get("pairwise_language_reviews", []),
                "candidate_file_sha256": metadata.get("candidate_file_sha256"),
                "candidate_generation": metadata.get("candidate_generation"),
                "chosen_candidate_lineage": metadata["chosen_candidate_lineage"],
                "rejected_candidate_lineage": metadata["rejected_candidate_lineage"],
                "distinct_annotator_count": metadata["distinct_annotator_count"],
                "prompt": row["prompt"],
                "chosen": row["chosen"],
                "rejected": row["rejected"],
            }
        )
    leaked_prompts = [digest for digest, splits in prompt_splits.items() if len(splits) > 1]
    if leaked_prompts:
        raise ValueError(
            "Exact prompt duplicates cross train/validation. Merge their challenge families or fix the split plan."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    split_reports: dict[str, dict[str, Any]] = {}
    for split, split_rows in by_split.items():
        split_path = output_dir / f"{split}.jsonl"
        write_jsonl(split_path, split_rows)
        split_reports[split] = {
            "rows": len(split_rows),
            "families": sorted({row["challenge_family_id"] for row in split_rows}),
            "sha256": sha256_file(split_path),
        }

    manifest = {
        "schema_version": "reward-preference-dataset-v0.3",
        "script_version": SCRIPT_VERSION,
        "status": "prepared_from_approved_canonical_preferences",
        "source_file_sha256": sha256_file(source),
        "target_mode": rows[0]["source_meta"]["target_mode"],
        "public_surface": (
            rows[0]["source_meta"].get("public_surface")
            if rows[0]["source_meta"]["target_mode"] == "public_consumer_response"
            else None
        ),
        "feedback_source": args.feedback_source,
        "minimum_annotators": args.min_annotators,
        "candidate_origin_counts": dict(sorted(origin_counts.items())),
        "candidate_side_model_counts": dict(sorted(candidate_model_counts.items())),
        "approval_sidecar_sha256_counts": dict(
            sorted(Counter(row["source_meta"]["approval_sidecar_sha256"] for row in rows).items())
        ),
        "prompt_origin_counts": dict(
            sorted(Counter(row["source_meta"]["prompt_origin"] for row in rows).items())
        ),
        "split_policy": {
            "unit": "challenge_family_id",
            "algorithm": "sha256(seed, family_id) deterministic order",
            "validation_fraction_requested": args.validation_fraction,
            "seed": args.seed,
            "family_assignment": split_by_family,
            "exact_prompt_hashes_checked_across_splits": True,
        },
        "split_reports": split_reports,
        "interpretation_boundary": (
            "This split measures pairwise preference fit on the supplied project families. "
            "Small family counts make estimates unstable. Validation data used for selection are not an independent holdout. "
            "Hand-authored candidate pairs do not represent the model generation distribution."
        ),
    }
    manifest_path = output_dir / "reward-dataset-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "train_rows": split_reports["train"]["rows"],
                "validation_rows": split_reports["validation"]["rows"],
                "train_families": len(split_reports["train"]["families"]),
                "validation_families": len(split_reports["validation"]["families"]),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", default="ch13-reward-family-split-v01")
    parser.add_argument("--min-annotators", type=int, default=1)
    parser.add_argument(
        "--feedback-source",
        choices=sorted(FEEDBACK_SOURCES),
        default="human_preference",
        help="Select one isolated source contract; human and AI feedback cannot be mixed in one split.",
    )
    return parser


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
