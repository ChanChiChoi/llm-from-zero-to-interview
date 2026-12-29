#!/usr/bin/env python3
"""Create and validate family-disjoint judge-calibration and Best-of-N selection roles."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_VERSION = "best-of-n-eval-family-split-v0.1"
PLAN_SCHEMA = "best-of-n-eval-family-plan-v0.1"
SFT_FORMAT = "behavioral-response-sft-v0.1"
TARGET_MODE = "assistant_behavioral_response"
SPLITS = ("train", "dev", "holdout")
ROLES = {"calibration", "selection"}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository: {resolved}")
    return resolved


def read_json(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{label}:{line_number}: invalid JSON") from error
            if not isinstance(value, dict):
                raise ValueError(f"{label}:{line_number}: expected an object")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_dev_context(dataset_dir: Path) -> dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or (
        manifest.get("format") != SFT_FORMAT
        or manifest.get("target_mode") != TARGET_MODE
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
        or manifest.get("included_splits") != list(SPLITS)
    ):
        raise ValueError("Expected an eligible synthetic response-SFT dataset with train/dev/holdout")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict) or any(not isinstance(reports.get(split), dict) for split in SPLITS):
        raise ValueError("Response-SFT manifest must declare train, dev and holdout reports")

    report = reports["dev"]
    filename = report.get("data_file")
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError("Invalid dev filename in response-SFT manifest")
    data_path = dataset_dir / filename
    if not data_path.is_file() or sha256_file(data_path) != report.get("data_sha256"):
        raise ValueError("Dev split is missing or differs from its manifest hash")
    rows = read_jsonl(data_path, "response-SFT dev split")
    if len(rows) != report.get("rows") or not rows:
        raise ValueError("Dev row count differs from the manifest or the split is empty")

    sample_ids = [row.get("sample_id") for row in rows]
    if (
        any(not isinstance(value, str) or not value for value in sample_ids)
        or len(set(sample_ids)) != len(sample_ids)
        or set(sample_ids) != set(report.get("sample_ids", []))
    ):
        raise ValueError("Dev sample IDs are missing, duplicated, or differ from the manifest")
    family_ids = [row.get("challenge_family_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in family_ids):
        raise ValueError("Every dev row must contain a non-empty challenge_family_id")
    families = sorted(set(family_ids))
    if set(families) != set(report.get("challenge_families", [])):
        raise ValueError("Dev challenge families differ from the manifest")
    for split in ("train", "holdout"):
        overlap = set(families) & set(reports[split].get("challenge_families", []))
        if overlap:
            raise ValueError(f"Dev families overlap {split}: {sorted(overlap)}")

    sample_counts = Counter(family_ids)
    dimension_counts: dict[str, dict[str, int]] = {}
    for row in rows:
        family = row["challenge_family_id"]
        dimensions = row.get("evaluation_dimensions", [])
        if not isinstance(dimensions, list) or any(not isinstance(value, str) for value in dimensions):
            raise ValueError(f"{row['sample_id']}: evaluation_dimensions must be a list of strings")
        counts = dimension_counts.setdefault(family, {})
        for dimension in dimensions:
            counts[dimension] = counts.get(dimension, 0) + 1

    return {
        "manifest": manifest,
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "data_path": data_path,
        "data_sha256": sha256_file(data_path),
        "rows": rows,
        "family_ids": families,
        "family_sample_counts": {family: sample_counts[family] for family in families},
        "family_dimension_counts": {
            family: dict(sorted(dimension_counts.get(family, {}).items()))
            for family in families
        },
    }


def validate_assignment(plan: dict[str, Any], context: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, Any]]:
    if plan.get("schema_version") != PLAN_SCHEMA or plan.get("source_split") != "dev":
        raise ValueError("Unsupported family-plan schema or source split")
    if (
        plan.get("source_dataset_manifest_sha256") != context["manifest_sha256"]
        or plan.get("source_dev_data_sha256") != context["data_sha256"]
        or plan.get("source_dev_family_ids") != context["family_ids"]
    ):
        raise ValueError("Family plan is stale or belongs to a different response-SFT dev split")
    assignments = plan.get("family_assignments")
    if not isinstance(assignments, dict) or set(assignments) != set(context["family_ids"]):
        raise ValueError("Every dev family must appear exactly once in family_assignments")
    if any(not isinstance(role, str) or role not in ROLES for role in assignments.values()):
        raise ValueError("Every dev family must be assigned to calibration or selection")
    role_families = {
        role: sorted(family for family, assigned_role in assignments.items() if assigned_role == role)
        for role in sorted(ROLES)
    }
    minimum = plan.get("minimum_families_per_role")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("minimum_families_per_role must be a positive integer")
    insufficient = {role: len(families) for role, families in role_families.items() if len(families) < minimum}
    if insufficient:
        raise ValueError(
            f"Not enough dev challenge families for the requested role minimum: {insufficient}; "
            "add and approve more synthetic challenge families, then export response-SFT data again"
        )
    if set(role_families["calibration"]) & set(role_families["selection"]):
        raise ValueError("Calibration and selection challenge families must be disjoint")
    return role_families, {
        role: {
            "family_count": len(families),
            "sample_count": sum(context["family_sample_counts"][family] for family in families),
            "families": families,
            "evaluation_dimension_counts": {
                dimension: sum(
                    context["family_dimension_counts"][family].get(dimension, 0)
                    for family in families
                )
                for dimension in sorted(
                    {
                        dimension
                        for family in families
                        for dimension in context["family_dimension_counts"][family]
                    }
                )
            },
        }
        for role, families in role_families.items()
    }


def load_approved_family_plan(
    plan_path: Path, dataset_dir: Path, role: str
) -> tuple[dict[str, Any], set[str]]:
    if role not in ROLES:
        raise ValueError(f"role must be one of {sorted(ROLES)}")
    plan_path = outside_repository(plan_path, "Best-of-N family plan")
    dataset_dir = outside_repository(dataset_dir, "response-SFT dataset")
    plan = read_json(plan_path, "Best-of-N family plan")
    if plan.get("status") != "approved_family_plan":
        raise ValueError("Family plan has not passed its human review and validation step")
    review = plan.get("review")
    if (
        not isinstance(review, dict)
        or review.get("decision") != "approved"
        or any(not isinstance(review.get(field), str) or not review[field].strip()
               for field in ("reviewer_alias", "reviewed_at", "approval_note"))
    ):
        raise ValueError("Approved family plan is missing its reviewer, time or rationale")
    context = load_dev_context(dataset_dir)
    role_families, summaries = validate_assignment(plan, context)
    if plan.get("role_summaries") != summaries:
        raise ValueError("Family plan role summaries do not match the current dev split")
    return plan, set(role_families[role])


def create_template(args: argparse.Namespace) -> None:
    dataset_dir = outside_repository(args.dataset_dir, "response-SFT dataset")
    output_path = outside_repository(args.output, "family-plan template")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(dataset_dir)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite family-plan template: {output_path}")
    if args.minimum_families_per_role < 1:
        raise ValueError("minimum-families-per-role must be positive")
    context = load_dev_context(dataset_dir)
    family_count = len(context["family_ids"])
    if family_count < 2 * args.minimum_families_per_role:
        raise ValueError(
            f"Dev has {family_count} challenge families, below the requested total of "
            f"{2 * args.minimum_families_per_role}; add and approve more synthetic challenge families"
        )
    if not args.calibration_family_count or not (
        args.minimum_families_per_role
        <= args.calibration_family_count
        <= family_count - args.minimum_families_per_role
    ):
        raise ValueError("calibration-family-count leaves too few families for one of the roles")

    ranked = sorted(
        context["family_ids"],
        key=lambda family: hashlib.sha256(
            f"{args.seed}\0{family}".encode("utf-8")
        ).digest(),
    )
    calibration_families = set(ranked[: args.calibration_family_count])
    assignments = {
        family: "calibration" if family in calibration_families else "selection"
        for family in context["family_ids"]
    }
    template = {
        "schema_version": PLAN_SCHEMA,
        "status": "pending_family_assignment_review",
        "source_split": "dev",
        "source_dataset_manifest_sha256": context["manifest_sha256"],
        "source_dev_data_sha256": context["data_sha256"],
        "source_dev_family_ids": context["family_ids"],
        "family_sample_counts": context["family_sample_counts"],
        "family_evaluation_dimension_counts": context["family_dimension_counts"],
        "family_assignments": assignments,
        "minimum_families_per_role": args.minimum_families_per_role,
        "seed": args.seed,
        "review": {
            "decision": "pending",
            "reviewer_alias": "",
            "reviewed_at": "",
            "approval_note": "",
        },
        "instructions": (
            "Inspect family_sample_counts and family_evaluation_dimension_counts. Assign every dev family "
            "to exactly one role, calibration or selection; adjust family_assignments if needed. Keep holdout "
            "outside this plan. After reviewing the counts and intended use, set review.decision=approved and "
            "fill reviewer_alias, reviewed_at and approval_note. Then run the validate command. The minimum "
            "family count is an exploratory project guard, not a statistical adequacy guarantee."
        ),
    }
    write_json(output_path, template)
    print(json.dumps({
        "status": template["status"],
        "dev_families": family_count,
        "calibration_families": args.calibration_family_count,
        "selection_families": family_count - args.calibration_family_count,
        "template": str(output_path),
    }, ensure_ascii=False, sort_keys=True))


def approve_template(args: argparse.Namespace) -> None:
    dataset_dir = outside_repository(args.dataset_dir, "response-SFT dataset")
    plan_path = outside_repository(args.family_plan, "family-plan review file")
    output_path = outside_repository(args.output, "approved family plan")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite approved family plan: {output_path}")
    context = load_dev_context(dataset_dir)
    plan = read_json(plan_path, "family-plan review file")
    if plan.get("status") != "pending_family_assignment_review":
        raise ValueError("Expected the unchanged family-plan template status")
    if not isinstance(plan.get("review"), dict) or plan["review"].get("decision") != "approved":
        raise ValueError("Human family-plan approval must be explicit")
    role_families, summaries = validate_assignment(plan, context)
    review = plan["review"]
    for field in ("reviewer_alias", "reviewed_at", "approval_note"):
        if not isinstance(review.get(field), str) or not review[field].strip():
            raise ValueError(f"Family-plan review is missing {field}")
    approved = dict(plan)
    approved["status"] = "approved_family_plan"
    approved["role_summaries"] = summaries
    approved["review"] = {
        **review,
        "reviewer_alias": review["reviewer_alias"].strip(),
        "reviewed_at": review["reviewed_at"].strip(),
        "approval_note": review["approval_note"].strip(),
    }
    approved["validation"] = {
        "script_version": SCRIPT_VERSION,
        "validated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "family_assignment_validated": True,
        "holdout_included": False,
    }
    write_json(output_path, approved)
    print(json.dumps({
        "status": approved["status"],
        "calibration": summaries["calibration"],
        "selection": summaries["selection"],
        "approved_family_plan": str(output_path),
    }, ensure_ascii=False, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    template = subparsers.add_parser("template")
    template.add_argument("--dataset-dir", required=True, type=Path)
    template.add_argument("--calibration-family-count", required=True, type=int)
    template.add_argument("--minimum-families-per-role", default=2, type=int)
    template.add_argument("--seed", default=25018, type=int)
    template.add_argument("--output", required=True, type=Path)
    template.set_defaults(handler=create_template)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--dataset-dir", required=True, type=Path)
    validate.add_argument("--family-plan", required=True, type=Path)
    validate.add_argument("--output", required=True, type=Path)
    validate.set_defaults(handler=approve_template)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
