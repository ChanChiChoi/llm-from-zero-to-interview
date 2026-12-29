#!/usr/bin/env python3
"""Audit raw-action source alignment and prompt/target collisions.

The report contains hashes, aggregate counts, action labels, and stable sample
IDs only. Source conversations and rendered prompts stay in local data files.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


AUDIT_VERSION = "raw-action-input-audit-v0.2"
SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_DATASET_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
SOURCE_ROWS = {"train": 105_175, "dev": 13_284}
ELIGIBLE_ROW_SELECTION = (
    "raw action rows with prior_customer_turn_count > 0; matches "
    "baseline_action_event.py eligibility"
)
ALL_ACTION_ROW_SELECTION = "all raw action rows; no customer-context filter"
SPLITS = ("train", "dev")
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must remain outside the Git repository: {resolved}")
    return resolved


def jsonl_rows(path: Path, compressed: bool = False) -> Iterator[dict[str, Any]]:
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            yield row


def prompt_fingerprint(prompt: Any) -> str:
    canonical = json.dumps(
        prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def target_action(row: dict[str, Any], split: str, row_index: int) -> str:
    completion = row.get("completion")
    if (
        not isinstance(completion, list)
        or len(completion) != 1
        or not isinstance(completion[0], dict)
        or completion[0].get("role") != "assistant"
        or not isinstance(completion[0].get("content"), str)
    ):
        raise ValueError(f"{split}:{row_index}: unexpected completion contract")
    try:
        target = json.loads(completion[0]["content"])
    except json.JSONDecodeError as error:
        raise ValueError(f"{split}:{row_index}: invalid target JSON") from error
    if (
        not isinstance(target, dict)
        or set(target) != {"action_name"}
        or not isinstance(target["action_name"], str)
        or not target["action_name"]
    ):
        raise ValueError(f"{split}:{row_index}: invalid action target")
    return target["action_name"]


def audit_split(dataset_dir: Path, manifest: dict[str, Any], split: str) -> dict[str, Any]:
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict) or not isinstance(reports.get(split), dict):
        raise ValueError(f"manifest is missing {split} split report")
    report = reports[split]
    data_name = report.get("data_file")
    lineage_name = report.get("lineage_file")
    if (
        not isinstance(data_name, str)
        or Path(data_name).name != data_name
        or not isinstance(lineage_name, str)
        or Path(lineage_name).name != lineage_name
    ):
        raise ValueError(f"{split}: manifest contains an invalid artifact filename")
    data_path = dataset_dir / data_name
    lineage_path = dataset_dir / lineage_name
    if not data_path.is_file() or not lineage_path.is_file():
        raise FileNotFoundError(f"{split}: missing data or lineage artifact")
    data_hash = sha256_file(data_path)
    lineage_hash = sha256_file(lineage_path)
    if data_hash != report.get("data_sha256"):
        raise ValueError(f"{split}: data hash does not match manifest")
    if lineage_hash != report.get("lineage_sha256"):
        raise ValueError(f"{split}: lineage hash does not match manifest")

    data_iter = jsonl_rows(data_path, compressed=True)
    lineage_iter = jsonl_rows(lineage_path)
    prompt_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    label_counts: Counter[str] = Counter()
    sample_ids: set[str] = set()
    conversation_ids: set[str] = set()
    row_count = 0
    eligible_customer_context_rows = 0
    no_customer_context_rows = 0
    observed_targets: list[tuple[str, str]] = []
    for row_index, (row, lineage) in enumerate(zip(data_iter, lineage_iter, strict=True)):
        row_count += 1
        if lineage.get("row_index") != row_index or lineage.get("split") != split:
            raise ValueError(f"{split}:{row_index}: lineage order/split mismatch")
        if (
            lineage.get("source_commit") != SOURCE_COMMIT
            or lineage.get("source_dataset_sha256") != SOURCE_DATASET_SHA256
        ):
            raise ValueError(f"{split}:{row_index}: unexpected source lineage")
        sample_id = lineage.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
            raise ValueError(f"{split}:{row_index}: missing or duplicate sample ID")
        sample_ids.add(sample_id)
        convo_id = lineage.get("convo_id")
        if isinstance(convo_id, bool) or not isinstance(convo_id, (str, int)):
            raise ValueError(f"{split}:{row_index}: missing conversation ID")
        conversation_ids.add(str(convo_id))
        if lineage.get("target_mode") != "raw_action_event":
            raise ValueError(f"{split}:{row_index}: unexpected target mode")
        prior_customer_turn_count = lineage.get("prior_customer_turn_count")
        if not isinstance(prior_customer_turn_count, int) or prior_customer_turn_count < 0:
            raise ValueError(f"{split}:{row_index}: invalid customer-turn count")
        if prior_customer_turn_count > 0:
            eligible_customer_context_rows += 1
        else:
            no_customer_context_rows += 1
        prompt = row.get("prompt")
        if (
            not isinstance(prompt, list)
            or not prompt
            or any(
                not isinstance(message, dict)
                or message.get("role") not in {"system", "developer", "user"}
                or not isinstance(message.get("content"), str)
                for message in prompt
            )
        ):
            raise ValueError(f"{split}:{row_index}: prompt violates the input contract")
        action = target_action(row, split, row_index)
        label_counts[action] += 1
        observed_targets.append((sample_id, action))
        prompt_groups[prompt_fingerprint(prompt)].append(
            {
                "sample_id": sample_id,
                "action_name": action,
                "prior_customer_turn_count": prior_customer_turn_count,
                "context_turn_count": lineage.get("context_turn_count"),
                "last_context_speaker": lineage.get("last_context_speaker"),
            }
        )
    if row_count != report.get("rows"):
        raise ValueError(f"{split}: row count does not match manifest")

    duplicate_groups = [
        (prompt_hash, items)
        for prompt_hash, items in prompt_groups.items()
        if len(items) > 1
    ]
    conflicting_groups = [
        (prompt_hash, items)
        for prompt_hash, items in duplicate_groups
        if len({item["action_name"] for item in items}) > 1
    ]
    no_customer_conflicts = [
        (prompt_hash, items)
        for prompt_hash, items in conflicting_groups
        if all(item["prior_customer_turn_count"] == 0 for item in items)
    ]
    duplicate_groups.sort(
        key=lambda pair: (
            -len({item["action_name"] for item in pair[1]}),
            -len(pair[1]),
            pair[0],
        )
    )
    return {
        "rows": row_count,
        "data_sha256": data_hash,
        "lineage_sha256": lineage_hash,
        "sample_id_count": len(sample_ids),
        "conversation_count": len(conversation_ids),
        "eligible_customer_context_rows": eligible_customer_context_rows,
        "no_customer_context_rows": no_customer_context_rows,
        "action_label_count": len(label_counts),
        "action_label_counts": dict(sorted(label_counts.items())),
        "exact_prompt_duplicate_group_count": len(duplicate_groups),
        "exact_prompt_conflict_group_count": len(conflicting_groups),
        "exact_prompt_conflict_groups_without_customer_context": len(no_customer_conflicts),
        "exact_prompt_duplicate_groups": [
            {"prompt_sha256": prompt_hash, "rows": items}
            for prompt_hash, items in duplicate_groups
        ],
    }, sample_ids, conversation_ids, observed_targets


def audit_source_alignment(
    source_dir: Path,
    source_manifest: dict[str, Any],
    source_manifest_bytes: bytes,
    sft_manifest: dict[str, Any],
    split: str,
    observed_targets: list[tuple[str, str]],
) -> dict[str, Any]:
    if sft_manifest.get("input_manifest_sha256") != hashlib.sha256(
        source_manifest_bytes
    ).hexdigest():
        raise ValueError("SFT manifest does not bind the supplied source manifest")
    reports = source_manifest.get("split_reports")
    source_report = reports.get(split) if isinstance(reports, dict) else None
    if not isinstance(source_report, dict):
        raise ValueError(f"source manifest is missing {split} split report")
    source_name = source_report.get("file")
    if not isinstance(source_name, str) or Path(source_name).name != source_name:
        raise ValueError(f"source manifest has an invalid {split} filename")
    source_path = source_dir / source_name
    if not source_path.is_file():
        raise FileNotFoundError(f"missing source split: {source_path.name}")
    source_hash = sha256_file(source_path)
    if source_hash != source_report.get("file_sha256"):
        raise ValueError(f"source {split} file hash does not match its manifest")
    sft_report = sft_manifest["split_reports"][split]
    if sft_report.get("input_file_sha256") != source_hash:
        raise ValueError(f"SFT {split} lineage points at a different source file")
    if source_report.get("rows") != SOURCE_ROWS[split]:
        raise ValueError(f"source {split} row count does not match the pinned export")

    row_selection = sft_manifest.get("row_selection")
    if row_selection not in {ELIGIBLE_ROW_SELECTION, ALL_ACTION_ROW_SELECTION}:
        raise ValueError("unknown raw-action row-selection policy")

    source_rows = 0
    source_action_rows = 0
    excluded_no_customer_context_rows = 0
    expected_index = 0
    seen_source_ids: set[str] = set()
    for source_index, row in enumerate(jsonl_rows(source_path, compressed=True)):
        source_rows += 1
        if row.get("split") != split:
            raise ValueError(f"source {split}:{source_index}: split mismatch")
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_source_ids:
            raise ValueError(f"source {split}:{source_index}: missing or duplicate sample ID")
        seen_source_ids.add(sample_id)
        speaker = row.get("decision_speaker")
        if speaker not in {"agent", "action"}:
            raise ValueError(f"source {split}:{source_index}: unexpected decision speaker")
        if speaker != "action":
            continue

        source_action_rows += 1
        if row.get("gold_next_step") != "take_action":
            raise ValueError(f"source {split}:{source_index}: action row is not take_action")
        action = row.get("gold_action_label")
        if not isinstance(action, str) or not action:
            raise ValueError(f"source {split}:{source_index}: missing action label")
        prior_customer_turn_count = row.get("prior_customer_turn_count")
        if (
            isinstance(prior_customer_turn_count, bool)
            or not isinstance(prior_customer_turn_count, int)
            or prior_customer_turn_count < 0
        ):
            raise ValueError(f"source {split}:{source_index}: invalid customer-turn count")
        selected = (
            row_selection == ALL_ACTION_ROW_SELECTION
            or prior_customer_turn_count > 0
        )
        if not selected:
            excluded_no_customer_context_rows += 1
            continue

        if expected_index >= len(observed_targets):
            raise ValueError(f"{split}:{source_index}: SFT is missing a selected source row")
        if observed_targets[expected_index] != (sample_id, action):
            raise ValueError(
                f"{split}:{source_index}: SFT sample ID/target differs from source order"
            )
        expected_index += 1

    if source_rows != SOURCE_ROWS[split] or source_rows != source_report.get("rows"):
        raise ValueError(f"source {split} row count differs from its manifest")
    if expected_index != len(observed_targets):
        raise ValueError(f"{split}: SFT contains rows outside its source selection")
    speaker_counts = source_report.get("decision_speaker_counts")
    if not isinstance(speaker_counts, dict) or source_action_rows != speaker_counts.get(
        "action"
    ):
        raise ValueError(f"source {split} action row count differs from its manifest")
    if sft_report.get("rows") != expected_index:
        raise ValueError(f"SFT {split} selected count differs from its manifest")
    reported_excluded = sft_report.get("excluded_no_customer_context_rows")
    if reported_excluded is not None and reported_excluded != excluded_no_customer_context_rows:
        raise ValueError(f"SFT {split} excluded-row count differs from source selection")
    return {
        "source_rows": source_rows,
        "source_action_rows": source_action_rows,
        "selected_rows": expected_index,
        "excluded_no_customer_context_rows": excluded_no_customer_context_rows,
        "source_file_sha256": source_hash,
        "sample_id_and_target_order_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--source-export-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    dataset_dir = outside_repository(args.dataset_dir, "dataset directory")
    source_dir = outside_repository(args.source_export_dir, "source export directory")
    report_path = outside_repository(args.report, "report output")
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing dataset manifest: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("target_mode") != "raw_action_event":
        raise ValueError("unexpected dataset target mode")
    if manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("unexpected source commit")
    if manifest.get("source_dataset_sha256") != SOURCE_DATASET_SHA256:
        raise ValueError("unexpected source dataset hash")
    if manifest.get("included_splits") != list(SPLITS):
        raise ValueError("dataset must contain train/dev only")

    source_manifest_path = source_dir / "manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"missing source manifest: {source_manifest_path}")
    source_manifest_bytes = source_manifest_path.read_bytes()
    source_manifest = json.loads(source_manifest_bytes)
    if source_manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("source export has an unexpected source commit")
    if source_manifest.get("source_sha256") != SOURCE_DATASET_SHA256:
        raise ValueError("source export has an unexpected source dataset hash")
    if source_manifest.get("included_splits") != list(SPLITS):
        raise ValueError("source export must contain train/dev only")

    split_results: dict[str, Any] = {}
    source_alignment: dict[str, Any] = {}
    split_ids: dict[str, set[str]] = {}
    split_conversations: dict[str, set[str]] = {}
    for split in SPLITS:
        result, sample_ids, conversation_ids, observed_targets = audit_split(
            dataset_dir, manifest, split
        )
        split_results[split] = result
        source_alignment[split] = audit_source_alignment(
            source_dir,
            source_manifest,
            source_manifest_bytes,
            manifest,
            split,
            observed_targets,
        )
        split_ids[split] = sample_ids
        split_conversations[split] = conversation_ids

    sample_overlap = sorted(split_ids["train"] & split_ids["dev"])
    conversation_overlap = sorted(
        split_conversations["train"] & split_conversations["dev"]
    )
    if sample_overlap or conversation_overlap:
        raise ValueError("sample IDs or conversations overlap across train/dev")

    report = {
        "audit_version": AUDIT_VERSION,
        "dataset_format_version": manifest.get("format_version"),
        "dataset_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "audit_script_sha256": sha256_file(Path(__file__).resolve()),
        "split_reports": split_results,
        "source_alignment": {
            "source_manifest_sha256": hashlib.sha256(
                source_manifest_bytes
            ).hexdigest(),
            "row_selection": manifest["row_selection"],
            "split_reports": source_alignment,
        },
        "cross_split": {
            "sample_id_overlap_count": len(sample_overlap),
            "conversation_overlap_count": len(conversation_overlap),
        },
        "interpretation": (
            "An exact prompt with multiple source labels is observationally ambiguous "
            "under this prompt contract; this audit does not decide which source label is wrong."
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
