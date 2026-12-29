#!/usr/bin/env python3
"""Create a prompt-only GRPO dataset from the pinned raw-action SFT export.

Gold action labels are kept as reward metadata and are never appended to prompts.
Dialogue-bearing inputs and outputs must stay outside the Git repository.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Iterator

from verify_raw_action_event import (
    ONTOLOGY_SHA256,
    SOURCE_COMMIT,
    SOURCE_DATASET_SHA256,
    SFT_FORMAT_VERSION,
    EXPECTED_ROWS,
    REPOSITORY_ROOT,
    load_allowed_actions,
    sha256_file,
    strict_json_loads,
)


OUTPUT_FORMAT_VERSION = "raw-action-event-grpo-prompt-v0.1"
SPLITS = ("train", "dev")


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must remain outside the Git repository: {resolved}")
    return resolved


def jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = strict_json_loads(line)
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSONL row") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            yield row


def read_manifest(input_dir: Path) -> tuple[dict[str, Any], dict[str, Path], bytes]:
    manifest_path = input_dir / "manifest.json"
    payload = manifest_path.read_bytes()
    manifest = strict_json_loads(payload.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("SFT manifest must be a JSON object")
    expected = {
        "format_version": SFT_FORMAT_VERSION,
        "target_mode": "raw_action_event",
        "source_commit": SOURCE_COMMIT,
        "source_dataset_sha256": SOURCE_DATASET_SHA256,
        "included_splits": list(SPLITS),
        "test_policy": "test was not exported",
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"Unexpected SFT manifest field {field!r}")
    reports = manifest.get("split_reports")
    if not isinstance(reports, dict):
        raise ValueError("SFT manifest has no split_reports object")

    paths: dict[str, Path] = {"manifest": manifest_path}
    for split in SPLITS:
        report = reports.get(split)
        if not isinstance(report, dict) or report.get("rows") != EXPECTED_ROWS[split]:
            raise ValueError(f"Unexpected {split} row count in SFT manifest")
        for kind, hash_field in (("data", "data_sha256"), ("lineage", "lineage_sha256")):
            name = report.get(f"{kind}_file")
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError(f"Invalid {split} {kind} filename")
            path = input_dir / name
            if not path.is_file() or sha256_file(path) != report.get(hash_field):
                raise ValueError(f"{split} {kind} file is missing or its hash differs")
            paths[f"{split}_{kind}"] = path
    return manifest, paths, payload


def action_name_from_completion(completion: Any, allowed_actions: set[str], row_index: int) -> str:
    if (
        not isinstance(completion, list)
        or len(completion) != 1
        or not isinstance(completion[0], dict)
        or completion[0].get("role") != "assistant"
        or not isinstance(completion[0].get("content"), str)
    ):
        raise ValueError(f"row {row_index}: expected one assistant completion")
    try:
        decoded = strict_json_loads(completion[0]["content"])
    except (json.JSONDecodeError, ValueError, TypeError) as error:
        raise ValueError(f"row {row_index}: SFT target is not strict JSON") from error
    if (
        not isinstance(decoded, dict)
        or set(decoded) != {"action_name"}
        or not isinstance(decoded["action_name"], str)
        or decoded["action_name"] not in allowed_actions
    ):
        raise ValueError(f"row {row_index}: target is outside the pinned action contract")
    return decoded["action_name"]


def validate_prompt(prompt: Any, row_index: int) -> list[dict[str, str]]:
    if not isinstance(prompt, list) or len(prompt) != 2:
        raise ValueError(f"row {row_index}: expected the project's two-message prompt")
    roles = [message.get("role") if isinstance(message, dict) else None for message in prompt]
    if roles != ["system", "user"]:
        raise ValueError(f"row {row_index}: prompt roles must be system then user")
    if any(
        not isinstance(message.get("content"), str) or not message["content"].strip()
        for message in prompt
    ):
        raise ValueError(f"row {row_index}: prompt message content must be non-empty text")
    if not prompt[1]["content"].startswith("目标之前的历史：\n"):
        raise ValueError(f"row {row_index}: prompt does not use the frozen history prefix")
    return prompt


def write_gzip_jsonl_row(stream: Any, row: dict[str, Any]) -> None:
    line = json.dumps(
        row,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"
    stream.write(line.encode("utf-8"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def prepare_split(
    split: str,
    data_path: Path,
    lineage_path: Path,
    allowed_actions: set[str],
    output_dir: Path,
) -> int:
    expected = EXPECTED_ROWS[split]
    data_out = output_dir / f"{split}.jsonl.gz"
    lineage_out = output_dir / f"{split}.lineage.jsonl.gz"
    seen_ids: set[str] = set()
    row_count = 0
    with data_out.open("wb") as data_raw, lineage_out.open("wb") as lineage_raw:
        with gzip.GzipFile(
            fileobj=data_raw, mode="wb", filename="", mtime=0
        ) as data_gzip, gzip.GzipFile(
            fileobj=lineage_raw, mode="wb", filename="", mtime=0
        ) as lineage_gzip:
            for row_index, (data_row, lineage) in enumerate(
                zip(jsonl_rows(data_path), jsonl_rows(lineage_path), strict=True)
            ):
                if set(data_row) != {"prompt", "completion"}:
                    raise ValueError(f"{split}:{row_index}: unexpected SFT data columns")
                sample_id = lineage.get("sample_id")
                if (
                    not isinstance(sample_id, str)
                    or not sample_id
                    or sample_id in seen_ids
                    or lineage.get("row_index") != row_index
                    or lineage.get("split") != split
                    or lineage.get("target_mode") != "raw_action_event"
                    or lineage.get("source_commit") != SOURCE_COMMIT
                    or lineage.get("source_dataset_sha256") != SOURCE_DATASET_SHA256
                ):
                    raise ValueError(f"{split}:{row_index}: invalid or misaligned lineage")
                seen_ids.add(sample_id)
                prompt = validate_prompt(data_row["prompt"], row_index)
                gold_action_name = action_name_from_completion(
                    data_row["completion"], allowed_actions, row_index
                )
                write_gzip_jsonl_row(
                    data_gzip,
                    {
                        "prompt": prompt,
                        "gold_action_name": gold_action_name,
                        "sample_id": sample_id,
                    },
                )
                write_gzip_jsonl_row(
                    lineage_gzip,
                    {
                        "row_index": row_index,
                        "sample_id": sample_id,
                        "split": split,
                        "target_mode": "raw_action_event",
                        "source_commit": SOURCE_COMMIT,
                        "source_dataset_sha256": SOURCE_DATASET_SHA256,
                        "input_export_sha256": lineage.get("input_export_sha256"),
                        "convo_id": lineage.get("convo_id"),
                        "source_turn_index": lineage.get("source_turn_index"),
                        "turn_count": lineage.get("turn_count"),
                    },
                )
                row_count += 1
    if row_count != expected:
        raise ValueError(f"{split}: expected {expected} aligned rows, found {row_count}")
    return row_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = outside_repository(args.input_dir, "Dialogue-bearing SFT input")
    ontology_path = outside_repository(args.ontology, "Pinned ontology")
    output_dir = outside_repository(args.output_dir, "GRPO dataset output")
    if sha256_file(ontology_path) != ONTOLOGY_SHA256:
        raise ValueError("Ontology hash does not match the pinned ABCD revision")
    manifest, paths, manifest_bytes = read_manifest(input_dir)
    allowed_actions = load_allowed_actions(ontology_path)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}.staging-", dir=output_dir.parent
    ) as staging_name:
        staging_dir = Path(staging_name)
        split_reports: dict[str, dict[str, Any]] = {}
        for split in SPLITS:
            rows = prepare_split(
                split,
                paths[f"{split}_data"],
                paths[f"{split}_lineage"],
                allowed_actions,
                staging_dir,
            )
            data_out = staging_dir / f"{split}.jsonl.gz"
            lineage_out = staging_dir / f"{split}.lineage.jsonl.gz"
            split_reports[split] = {
                "rows": rows,
                "data_file": data_out.name,
                "data_sha256": sha256_file(data_out),
                "lineage_file": lineage_out.name,
                "lineage_sha256": sha256_file(lineage_out),
                "gold_action_column_is_reward_metadata_only": True,
                "completion_target_in_prompt": False,
            }

        result = {
            "format_version": OUTPUT_FORMAT_VERSION,
            "target_mode": "raw_action_event",
            "source_commit": SOURCE_COMMIT,
            "source_dataset_sha256": SOURCE_DATASET_SHA256,
            "source_sft_format_version": SFT_FORMAT_VERSION,
            "source_sft_manifest_sha256": sha256_bytes(manifest_bytes),
            "source_sft_manifest_status": manifest.get("status"),
            "ontology_sha256": ONTOLOGY_SHA256,
            "included_splits": list(SPLITS),
            "test_policy": "test was not exported",
            "prompt_only": True,
            "gold_action_name_usage": "reward metadata only; never included in prompt",
            "split_reports": split_reports,
            "source_hashes": {
                f"{split}_{kind}": sha256_file(paths[f"{split}_{kind}"])
                for split in SPLITS
                for kind in ("data", "lineage")
            },
        }
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_dir.rename(output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
