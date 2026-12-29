#!/usr/bin/env python3
"""Derive approved response-SFT expert slices from complete training families.

This tool never assigns semantic labels to examples. A reviewer must bind an
explicit family selection to an approved task contract before a derived
training package can be written. The parent's complete dev and holdout splits
are copied unchanged into every derived package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"
SPLITS = ("train", "dev", "holdout")
DATA_FORMAT = "behavioral-response-sft-v0.1"
SELECTION_FORMAT = "response-sft-train-family-selection-v0.1"
ALLOWED_SOURCE_TYPES = {
    "synthetic_manual",
    "synthetic_constitutional_revision",
    "synthetic_best_of_n_rejection_reviewed",
    "synthetic_teacher_distillation_reviewed",
    "synthetic_dagger_seed",
    "synthetic_dagger_expert_corrected",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            f"Keep dialogue-bearing {label} artifacts outside the Git repository; "
            "use /tmp or a private local data volume."
        )
    return resolved


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {label}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {label}: {path}")
    return value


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
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    return text.encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def validate_rows(
    rows: list[dict[str, Any]], split: str, manifest: dict[str, Any]
) -> tuple[set[str], set[str]]:
    report = manifest["split_reports"][split]
    if len(rows) != report["rows"]:
        raise ValueError(
            f"{split}: manifest declares {report['rows']} rows, found {len(rows)}."
        )
    ids: set[str] = set()
    families: set[str] = set()
    source_hash = manifest.get("source_file_sha256")
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id")
        family = row.get("challenge_family_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
            raise ValueError(f"{split}:{index}: missing or duplicate sample_id.")
        if not isinstance(family, str) or not family:
            raise ValueError(f"{split}:{sample_id}: missing challenge_family_id.")
        ids.add(sample_id)
        families.add(family)
        if row.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{split}:{sample_id}: unexpected target mode.")
        if row.get("source_type") not in ALLOWED_SOURCE_TYPES:
            raise ValueError(f"{split}:{sample_id}: unsupported synthetic source type.")
        if row.get("source_file_sha256") != source_hash:
            raise ValueError(f"{split}:{sample_id}: source file hash mismatch.")
        if not isinstance(row.get("reviewer_id"), str) or not row["reviewer_id"].strip():
            raise ValueError(f"{split}:{sample_id}: missing reviewer_id.")
        if not isinstance(row.get("reviewed_at"), str) or not row["reviewed_at"].strip():
            raise ValueError(f"{split}:{sample_id}: missing reviewed_at.")
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 3:
            raise ValueError(f"{split}:{sample_id}: expected prompt and assistant target.")
        roles = [message.get("role") for message in messages if isinstance(message, dict)]
        if (
            len(roles) != len(messages)
            or roles[-1:] != ["assistant"]
            or any(role not in {"system", "developer", "user"} for role in roles[:-1])
            or "user" not in roles[:-1]
        ):
            raise ValueError(f"{split}:{sample_id}: malformed conversation roles.")
        if any(
            not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in messages
        ):
            raise ValueError(f"{split}:{sample_id}: empty or invalid message content.")
    if ids != set(report.get("sample_ids", [])):
        raise ValueError(f"{split}: sample IDs do not match the manifest.")
    if families != set(report.get("challenge_families", [])):
        raise ValueError(f"{split}: challenge family set does not match the manifest.")
    return ids, families


def load_dataset(
    input_dir: Path,
) -> tuple[
    Path,
    dict[str, Any],
    dict[str, list[dict[str, Any]]],
    dict[str, Path],
    str,
]:
    input_dir = path_outside_repository(input_dir, "response-SFT data")
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    raw_manifest = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw_manifest)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid manifest JSON: {manifest_path}") from error
    if not isinstance(manifest, dict):
        raise ValueError("The response-SFT manifest must be a JSON object.")
    if manifest.get("format") != DATA_FORMAT:
        raise ValueError(f"Expected data format {DATA_FORMAT!r}.")
    if manifest.get("target_mode") != TARGET_MODE or manifest.get("eligible") is not True:
        raise ValueError("Input is not eligible assistant_behavioral_response data.")
    if manifest.get("synthetic_only") is not True:
        raise ValueError("This selector accepts synthetic-only pilot data.")
    source_hash = manifest.get("source_file_sha256")
    if (
        not isinstance(source_hash, str)
        or len(source_hash) != 64
        or any(ch not in "0123456789abcdef" for ch in source_hash)
    ):
        raise ValueError("Manifest has no valid source_file_sha256.")
    if manifest.get("included_splits") != list(SPLITS):
        raise ValueError("Expected train, dev, and holdout split declarations.")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("Manifest has no split_reports object.")

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    paths_by_split: dict[str, Path] = {}
    ids_by_split: dict[str, set[str]] = {}
    families_by_split: dict[str, set[str]] = {}
    seen_data_names: set[str] = set()
    for split in SPLITS:
        report = reports.get(split)
        if not isinstance(report, dict) or type(report.get("rows")) is not int:
            raise ValueError(f"Missing {split} split report.")
        if report["rows"] < 1:
            raise ValueError(f"{split}: an eligible source split must not be empty.")
        data_name = report.get("data_file")
        if not isinstance(data_name, str) or Path(data_name).name != data_name:
            raise ValueError(f"Invalid {split} data filename.")
        if data_name in seen_data_names:
            raise ValueError("Each split must have a distinct JSONL filename.")
        seen_data_names.add(data_name)
        data_path = input_dir / data_name
        if not data_path.is_file():
            raise FileNotFoundError(data_path)
        if sha256_file(data_path) != report.get("data_sha256"):
            raise ValueError(f"{split} JSONL hash does not match the manifest.")
        report_ids = report.get("sample_ids")
        report_families = report.get("challenge_families")
        if (
            not isinstance(report_ids, list)
            or any(not isinstance(sample_id, str) or not sample_id for sample_id in report_ids)
            or len(report_ids) != len(set(report_ids))
            or len(report_ids) != report["rows"]
        ):
            raise ValueError(f"{split}: invalid sample_ids in the manifest.")
        if (
            not isinstance(report_families, list)
            or any(not isinstance(family, str) or not family for family in report_families)
            or len(report_families) != len(set(report_families))
            or not report_families
        ):
            raise ValueError(f"{split}: invalid challenge_families in the manifest.")
        ids = set(report_ids)
        families = set(report_families)
        if split == "holdout":
            # Verify only the holdout artifact hash and manifest inventory. Do
            # not parse its rows or targets before candidate selection is frozen.
            rows = []
        else:
            rows = read_jsonl(data_path)
            validated_ids, validated_families = validate_rows(rows, split, manifest)
            if validated_ids != ids or validated_families != families:
                raise ValueError(f"{split}: row content differs from manifest inventory.")
        rows_by_split[split] = rows
        paths_by_split[split] = data_path
        ids_by_split[split] = ids
        families_by_split[split] = families

    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            if ids_by_split[left] & ids_by_split[right]:
                raise ValueError(f"Sample ID leakage between {left} and {right}.")
            overlap = families_by_split[left] & families_by_split[right]
            if overlap:
                raise ValueError(
                    f"Challenge family leakage between {left} and {right}: "
                    f"{sorted(overlap)}"
                )
    return (
        manifest_path,
        manifest,
        rows_by_split,
        paths_by_split,
        sha256_bytes(raw_manifest),
    )


def family_catalog(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[row["challenge_family_id"]].append(row)
    catalog = []
    for family in sorted(by_family):
        family_rows = by_family[family]
        dimensions = Counter(
            dimension
            for row in family_rows
            for dimension in (
                row.get("evaluation_dimensions")
                if isinstance(row.get("evaluation_dimensions"), list)
                else []
            )
            if isinstance(dimension, str) and dimension
        )
        catalog.append(
            {
                "challenge_family_id": family,
                "rows": len(family_rows),
                "sample_ids": sorted(row["sample_id"] for row in family_rows),
                "evaluation_dimension_counts": dict(sorted(dimensions.items())),
            }
        )
    return catalog


def inventory(args: argparse.Namespace) -> None:
    manifest_path, manifest, rows_by_split, _, manifest_hash = load_dataset(
        args.input_dir
    )
    output = path_outside_repository(args.output_template, "selection template")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite selection template: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    template = {
        "format": SELECTION_FORMAT,
        "status": "pending_review",
        "approved_for_personal_training": False,
        "parent_manifest_path": str(manifest_path),
        "parent_manifest_sha256": manifest_hash,
        "target_mode": manifest["target_mode"],
        "branch_id": "",
        "task_contract_id": "",
        "task_contract_path": "",
        "task_contract_sha256": "",
        "task_contract_reviewed": False,
        "purpose": "",
        "selection_rationale": "",
        "reviewer_id": "",
        "reviewed_at": "",
        "train_family_ids": [],
        "notice": (
            "No task category is inferred from family IDs, sample wording, or these counts. "
            "Review the approved examples and task contract, then select complete train "
            "families. Never select dev or holdout families for training."
        ),
        "train_family_catalog": family_catalog(rows_by_split["train"]),
        "evaluation_split_inventory": {
            split: {
                "rows": manifest["split_reports"][split]["rows"],
                "family_count": len(
                    manifest["split_reports"][split]["challenge_families"]
                ),
            }
            for split in ("dev", "holdout")
        },
    }
    write_json(output, template)
    print(
        json.dumps(
            {
                "status": "selection_template_created",
                "parent_manifest_sha256": manifest_hash,
                "train_rows": len(rows_by_split["train"]),
                "train_families": len(template["train_family_catalog"]),
                "dev_rows": manifest["split_reports"]["dev"]["rows"],
                "holdout_rows": manifest["split_reports"]["holdout"]["rows"],
                "output_template": str(output),
            },
            ensure_ascii=False,
        )
    )


def nonempty_string(selection: dict[str, Any], field: str) -> str:
    value = selection.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Selection contract requires a non-empty {field}.")
    return value.strip()


def resolve_task_contract_path(selection: dict[str, Any]) -> Path:
    value = nonempty_string(selection, "task_contract_path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Task contract file does not exist: {resolved}")
    return resolved


def validate_selection(
    selection: dict[str, Any],
    parent_manifest_hash: str,
    manifest: dict[str, Any],
    rows_by_split: dict[str, list[dict[str, Any]]],
) -> list[str]:
    if selection.get("format") != SELECTION_FORMAT:
        raise ValueError(f"Expected selection format {SELECTION_FORMAT!r}.")
    if selection.get("status") != "approved":
        raise ValueError("Selection contract must have status='approved'.")
    if selection.get("approved_for_personal_training") is not True:
        raise ValueError("Personal-learning approval gate is not open.")
    if selection.get("parent_manifest_sha256") != parent_manifest_hash:
        raise ValueError("Selection contract is bound to a different parent manifest.")
    if selection.get("target_mode") != TARGET_MODE:
        raise ValueError("Selection contract has a different target mode.")
    if selection.get("task_contract_reviewed") is not True:
        raise ValueError("Task contract review gate is not open.")
    for field in (
        "branch_id",
        "task_contract_id",
        "task_contract_path",
        "task_contract_sha256",
        "purpose",
        "selection_rationale",
        "reviewer_id",
        "reviewed_at",
    ):
        nonempty_string(selection, field)
    contract_hash = selection["task_contract_sha256"].strip()
    if len(contract_hash) != 64 or any(ch not in "0123456789abcdef" for ch in contract_hash):
        raise ValueError("task_contract_sha256 must be a lowercase SHA-256 hex digest.")
    family_ids = selection.get("train_family_ids")
    if not isinstance(family_ids, list) or not family_ids:
        raise ValueError("Select at least one complete train family.")
    if any(not isinstance(family, str) or not family.strip() for family in family_ids):
        raise ValueError("train_family_ids must contain non-empty strings.")
    if len(family_ids) != len(set(family_ids)):
        raise ValueError("train_family_ids contains duplicate families.")
    train_families = {
        row["challenge_family_id"] for row in rows_by_split["train"]
    }
    evaluation_families = set().union(
        *(
            set(manifest["split_reports"][split]["challenge_families"])
            for split in ("dev", "holdout")
        )
    )
    selected = set(family_ids)
    unknown = selected - train_families
    if unknown:
        raise ValueError(f"Selected families are not in parent train: {sorted(unknown)}")
    overlap = selected & evaluation_families
    if overlap:
        raise ValueError(
            f"Dev/holdout families cannot enter a train slice: {sorted(overlap)}"
        )
    return sorted(selected)


def load_and_validate_selection(
    selection_path: Path,
    parent_hash: str,
    manifest: dict[str, Any],
    rows_by_split: dict[str, list[dict[str, Any]]],
) -> tuple[Path, dict[str, Any], list[str], Path]:
    selection_path = path_outside_repository(selection_path, "selection contract")
    if not selection_path.is_file():
        raise FileNotFoundError(selection_path)
    selection = read_json_object(selection_path, "selection contract")
    selected_families = validate_selection(
        selection, parent_hash, manifest, rows_by_split
    )
    contract_path = resolve_task_contract_path(selection)
    actual_contract_hash = sha256_file(contract_path)
    declared_contract_hash = selection["task_contract_sha256"].strip()
    if actual_contract_hash != declared_contract_hash:
        raise ValueError(
            "Task contract file hash does not match task_contract_sha256."
        )
    return selection_path, selection, selected_families, contract_path


def check_pair(args: argparse.Namespace) -> None:
    _, manifest, rows_by_split, _, parent_hash = load_dataset(args.input_dir)
    first_path, first, first_families, first_contract_path = load_and_validate_selection(
        args.selection_a, parent_hash, manifest, rows_by_split
    )
    second_path, second, second_families, second_contract_path = load_and_validate_selection(
        args.selection_b, parent_hash, manifest, rows_by_split
    )
    if first["branch_id"].strip() == second["branch_id"].strip():
        raise ValueError("Paired slices must have different branch_id values.")
    if first["task_contract_id"].strip() == second["task_contract_id"].strip():
        raise ValueError("Paired specialist slices need distinct approved task contracts.")
    if first["task_contract_sha256"].strip() == second["task_contract_sha256"].strip():
        raise ValueError("Paired specialist slices need distinct task contract hashes.")
    overlap = set(first_families) & set(second_families)
    if overlap:
        raise ValueError(
            f"Specialist train slices overlap by family: {sorted(overlap)}"
        )
    print(
        json.dumps(
            {
                "status": "distinct_training_slices_ready",
                "parent_manifest_sha256": parent_hash,
                "branches": [
                    {
                        "selection_path": str(first_path),
                        "branch_id": first["branch_id"],
                        "task_contract_id": first["task_contract_id"],
                        "task_contract_path": str(first_contract_path),
                        "task_contract_sha256": first["task_contract_sha256"],
                        "train_family_ids": first_families,
                    },
                    {
                        "selection_path": str(second_path),
                        "branch_id": second["branch_id"],
                        "task_contract_id": second["task_contract_id"],
                        "task_contract_path": str(second_contract_path),
                        "task_contract_sha256": second["task_contract_sha256"],
                        "train_family_ids": second_families,
                    },
                ],
                "dev_families_shared_unchanged": len(
                    manifest["split_reports"]["dev"]["challenge_families"]
                ),
                "holdout_families_shared_unchanged": len(
                    manifest["split_reports"]["holdout"]["challenge_families"]
                ),
            },
            ensure_ascii=False,
        )
    )


def make_split_report(
    split: str, rows: list[dict[str, Any]], payload: bytes
) -> dict[str, Any]:
    return {
        "data_file": f"{split}.jsonl",
        "data_sha256": sha256_bytes(payload),
        "rows": len(rows),
        "challenge_families": sorted(
            {row["challenge_family_id"] for row in rows}
        ),
        "sample_ids": [row["sample_id"] for row in rows],
    }


def slice_dataset(args: argparse.Namespace) -> None:
    input_dir = path_outside_repository(args.input_dir, "response-SFT data")
    manifest_path, manifest, rows_by_split, paths_by_split, parent_hash = load_dataset(
        input_dir
    )
    selection_path, selection, selected_families, contract_path = load_and_validate_selection(
        args.selection, parent_hash, manifest, rows_by_split
    )
    output_dir = path_outside_repository(args.output_dir, "derived training data")
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("Output directory must not be the parent dataset or a child of it.")
    if output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    selected_set = set(selected_families)
    train_rows = [
        row
        for row in rows_by_split["train"]
        if row["challenge_family_id"] in selected_set
    ]
    if not train_rows:
        raise ValueError("The selected family set produced no training rows.")
    train_payload = jsonl_bytes(train_rows)

    derived_manifest = dict(manifest)
    derived_manifest.pop("_manifest_sha256", None)
    derived_manifest["split_policy"] = (
        "challenge_family_id is disjoint across train/dev/holdout; derived train "
        "contains complete selected families from parent train; parent dev and "
        "holdout are copied byte-for-byte"
    )
    derived_manifest["derived_from"] = {
        "parent_manifest_path": str(manifest_path),
        "parent_manifest_sha256": parent_hash,
        "selection_contract_path": str(selection_path),
        "selection_contract_sha256": sha256_file(selection_path),
        "selector_script_path": str(Path(__file__).resolve()),
        "selector_script_sha256": sha256_file(Path(__file__).resolve()),
        "branch_id": selection["branch_id"].strip(),
        "task_contract_id": selection["task_contract_id"].strip(),
        "task_contract_path": str(contract_path),
        "task_contract_sha256": selection["task_contract_sha256"].strip(),
        "task_contract_reviewed": selection["task_contract_reviewed"],
        "purpose": selection["purpose"].strip(),
        "selection_rationale": selection["selection_rationale"].strip(),
        "reviewer_id": selection["reviewer_id"].strip(),
        "reviewed_at": selection["reviewed_at"].strip(),
        "selected_train_family_ids": selected_families,
        "excluded_parent_train_family_ids": sorted(
            {
                row["challenge_family_id"] for row in rows_by_split["train"]
            }
            - selected_set
        ),
        "selection_semantics": (
            "complete challenge_family_id groups selected by a human; no labels or "
            "sample content were inferred or rewritten"
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.jsonl").write_bytes(train_payload)
    for split in ("dev", "holdout"):
        data_name = manifest["split_reports"][split]["data_file"]
        shutil.copyfile(paths_by_split[split], output_dir / data_name)
    derived_manifest["split_reports"] = {
        "train": make_split_report("train", train_rows, train_payload),
        "dev": manifest["split_reports"]["dev"],
        "holdout": manifest["split_reports"]["holdout"],
    }
    write_json(output_dir / "manifest.json", derived_manifest)
    print(
        json.dumps(
            {
                "status": "approved_family_slice_exported",
                "branch_id": selection["branch_id"],
                "parent_manifest_sha256": parent_hash,
                "selection_contract_sha256": sha256_file(selection_path),
                "train_rows": len(train_rows),
                "train_family_ids": selected_families,
                "dev_rows_copied_unchanged": manifest["split_reports"]["dev"]["rows"],
                "holdout_rows_copied_unchanged": manifest["split_reports"]["holdout"]["rows"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory_parser = subparsers.add_parser(
        "inventory", help="validate a parent dataset and create an external selection template"
    )
    inventory_parser.add_argument("--input-dir", required=True, type=Path)
    inventory_parser.add_argument("--output-template", required=True, type=Path)
    inventory_parser.set_defaults(func=inventory)

    pair_parser = subparsers.add_parser(
        "check-pair", help="check two approved specialist selections before slicing"
    )
    pair_parser.add_argument("--input-dir", required=True, type=Path)
    pair_parser.add_argument("--selection-a", required=True, type=Path)
    pair_parser.add_argument("--selection-b", required=True, type=Path)
    pair_parser.set_defaults(func=check_pair)

    slice_parser = subparsers.add_parser(
        "slice", help="export a selected set of complete parent train families"
    )
    slice_parser.add_argument("--input-dir", required=True, type=Path)
    slice_parser.add_argument("--selection", required=True, type=Path)
    slice_parser.add_argument("--output-dir", required=True, type=Path)
    slice_parser.set_defaults(func=slice_dataset)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
