#!/usr/bin/env python3
"""Filter pinned ABCD decision-prefix exports to raw-action SFT JSONL.

This is a benchmark-event reproduction dataset, not an approved customer-action
recommendation dataset. Dialogue-bearing files must remain outside the repo.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from typing import Iterator


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_SHA256 = "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15"
SOURCE_ROWS = {"train": 105_175, "dev": 13_284}
SOURCE_ACTION_ROWS = {"train": 29_190, "dev": 3_684}
ACTION_ROWS = {"train": 29_186, "dev": 3_684}
SPLITS = ("train", "dev")
ELIGIBLE_ROW_SELECTION = (
    "raw action rows with prior_customer_turn_count > 0; matches "
    "baseline_action_event.py eligibility"
)
ALL_ACTION_ROW_SELECTION = "all raw action rows; no customer-context filter"

SYSTEM_PROMPT = (
    "在目标类型已知为 action event 的条件下，根据目标事件之前的历史，"
    "复现固定数据下一条 action event 中记录的动作名，只输出 JSON。"
    "不要判断客服政策是否正确，也不要生成面向客户的回复。"
    "输出格式为 {\"action_name\":\"源数据中的动作名\"}。"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_lines(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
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


def target_for(row: dict, split: str, row_number: int) -> dict:
    if row.get("decision_speaker") != "action":
        raise ValueError(f"{split}:{row_number}: target is not an action row")
    if row.get("gold_next_step") != "take_action":
        raise ValueError(f"{split}:{row_number}: action row is not take_action")
    action_name = row.get("gold_action_label")
    if not isinstance(action_name, str) or not action_name:
        raise ValueError(f"{split}:{row_number}: take_action has no action label")
    return {"action_name": action_name}


def write_split(
    source_path: Path,
    split: str,
    destination: Path,
    lineage_destination: Path,
    source_dataset_sha256: str,
    input_export_sha256: str,
    include_no_customer_context: bool,
) -> dict:
    temporary_data = destination.with_name(destination.name + ".tmp")
    temporary_lineage = lineage_destination.with_name(
        lineage_destination.name + ".tmp"
    )
    seen_ids: set[str] = set()
    source_row_count = 0
    raw_action_row_count = 0
    output_row_count = 0

    try:
        with (
            temporary_data.open("wb") as raw_output,
            gzip.GzipFile(filename="", fileobj=raw_output, mode="wb", mtime=0) as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as data_out,
            temporary_lineage.open("w", encoding="utf-8", newline="\n") as lineage_out,
        ):
            for source_row_count, source_row in enumerate(
                json_lines(source_path), start=1
            ):
                sample_id = source_row.get("sample_id")
                if not isinstance(sample_id, str) or not sample_id:
                    raise ValueError(f"{split}:{source_row_count}: missing sample_id")
                if sample_id in seen_ids:
                    raise ValueError(
                        f"{split}:{source_row_count}: duplicate sample_id"
                    )
                seen_ids.add(sample_id)

                if source_row.get("split") != split:
                    raise ValueError(f"{split}:{source_row_count}: split mismatch")
                if source_row.get("decision_speaker") not in {"agent", "action"}:
                    raise ValueError(
                        f"{split}:{source_row_count}: unexpected decision speaker"
                    )
                role_tagged = source_row.get("role_tagged")
                if not isinstance(role_tagged, str):
                    raise ValueError(
                        f"{split}:{source_row_count}: role_tagged is not text"
                    )
                if source_row.get("decision_speaker") != "action":
                    continue

                raw_action_row_count += 1
                target = target_for(source_row, split, source_row_count)
                try:
                    prior_customer_turn_count = int(
                        source_row.get("prior_customer_turn_count")
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{split}:{source_row_count}: invalid prior_customer_turn_count"
                    ) from error
                if prior_customer_turn_count < 0:
                    raise ValueError(
                        f"{split}:{source_row_count}: negative prior_customer_turn_count"
                    )
                if prior_customer_turn_count == 0 and not include_no_customer_context:
                    continue

                history = role_tagged if role_tagged else "[此前没有历史轮次]"
                training_row = {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"目标之前的历史：\n{history}",
                        },
                    ],
                    "completion": [
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                target,
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(",", ":"),
                            ),
                        }
                    ],
                }
                data_out.write(
                    json.dumps(
                        training_row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

                output_row_count += 1
                lineage = {
                    "row_index": output_row_count - 1,
                    "sample_id": sample_id,
                    "source_commit": SOURCE_COMMIT,
                    "source_dataset_sha256": source_dataset_sha256,
                    "input_export_sha256": input_export_sha256,
                    "split": split,
                    "convo_id": source_row.get("convo_id"),
                    "source_turn_index": source_row.get("source_turn_index"),
                    "turn_count": source_row.get("turn_count"),
                    "context_turn_count": source_row.get("context_turn_count"),
                    "prior_customer_turn_count": source_row.get(
                        "prior_customer_turn_count"
                    ),
                    "last_context_speaker": source_row.get("last_context_speaker"),
                    "target_mode": "raw_action_event",
                }
                lineage_out.write(
                    json.dumps(
                        lineage,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

        if source_row_count != SOURCE_ROWS[split]:
            raise ValueError(
                f"{split}: expected {SOURCE_ROWS[split]} source rows, "
                f"found {source_row_count}"
            )
        if raw_action_row_count != SOURCE_ACTION_ROWS[split]:
            raise ValueError(
                f"{split}: expected {SOURCE_ACTION_ROWS[split]} source action rows, "
                f"found {raw_action_row_count}"
            )
        expected_output_rows = (
            SOURCE_ACTION_ROWS[split]
            if include_no_customer_context
            else ACTION_ROWS[split]
        )
        if output_row_count != expected_output_rows:
            raise ValueError(
                f"{split}: expected {expected_output_rows} selected action rows, "
                f"found {output_row_count}"
            )
        temporary_data.replace(destination)
        temporary_lineage.replace(lineage_destination)
    except Exception:
        temporary_data.unlink(missing_ok=True)
        temporary_lineage.unlink(missing_ok=True)
        raise

    return {
        "source_rows": source_row_count,
        "source_action_rows": raw_action_row_count,
        "rows": output_row_count,
        "excluded_no_customer_context_rows": raw_action_row_count - output_row_count,
        "input_file_sha256": input_export_sha256,
        "data_file": destination.name,
        "data_sha256": sha256_file(destination),
        "lineage_file": lineage_destination.name,
        "lineage_sha256": sha256_file(lineage_destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help="Directory containing train/dev JSONL and manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Output directory outside the repository, for example under /tmp",
    )
    parser.add_argument(
        "--include-no-customer-context",
        action="store_true",
        help=(
            "Recreate raw-action-event-sft-v0.3 for input auditing only; "
            "the training pipeline requires v0.4"
        ),
    )
    args = parser.parse_args()

    repository_root = Path(__file__).resolve().parents[3]
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    for label, path in (("input", input_dir), ("output", output_dir)):
        if path == repository_root or repository_root in path.parents:
            raise ValueError(
                f"Dialogue-bearing {label} data must stay outside the repository"
            )

    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing input manifest: {manifest_path}")
    raw_manifest = manifest_path.read_bytes()
    input_manifest = json.loads(raw_manifest)

    if input_manifest.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("input manifest has an unexpected source commit")
    if input_manifest.get("source_sha256") != SOURCE_SHA256:
        raise ValueError("input manifest has an unexpected source data hash")
    if input_manifest.get("included_splits") != list(SPLITS):
        raise ValueError("input manifest must contain only train and dev")
    split_reports = input_manifest.get("split_reports")
    if not isinstance(split_reports, dict):
        raise ValueError("input manifest has no split_reports object")

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = {
        "train.jsonl.gz",
        "dev.jsonl.gz",
        "train.lineage.jsonl",
        "dev.lineage.jsonl",
        "manifest.json",
    }
    existing_outputs = sorted(
        name for name in expected_outputs if (output_dir / name).exists()
    )
    if existing_outputs:
        raise FileExistsError(
            "refusing to overwrite existing output files: "
            + ", ".join(existing_outputs)
        )
    reports = {}
    for split in SPLITS:
        report = split_reports.get(split)
        if not isinstance(report, dict):
            raise ValueError(f"input manifest is missing {split} report")
        source_path = input_dir / report.get("file", "")
        if not source_path.is_file():
            raise FileNotFoundError(f"missing {split} data file: {source_path}")
        if report.get("rows") != SOURCE_ROWS[split]:
            raise ValueError(
                f"input manifest has an unexpected {split} row count"
            )
        expected_file_hash = report.get("file_sha256")
        input_export_sha256 = sha256_file(source_path)
        if not isinstance(expected_file_hash, str) or (
            input_export_sha256 != expected_file_hash
        ):
            raise ValueError(f"{split} source JSONL hash does not match manifest")

        reports[split] = write_split(
            source_path=source_path,
            split=split,
            destination=output_dir / f"{split}.jsonl.gz",
            lineage_destination=output_dir / f"{split}.lineage.jsonl",
            source_dataset_sha256=SOURCE_SHA256,
            input_export_sha256=input_export_sha256,
            include_no_customer_context=args.include_no_customer_context,
        )

    row_selection = (
        ALL_ACTION_ROW_SELECTION
        if args.include_no_customer_context
        else ELIGIBLE_ROW_SELECTION
    )
    output_manifest = {
        "format_version": (
            "raw-action-event-sft-v0.3"
            if args.include_no_customer_context
            else "raw-action-event-sft-v0.4"
        ),
        "target_mode": "raw_action_event",
        "task": (
            "conditional on the next row being an action event, predict its recorded "
            "action name; not an event-type classifier or approved customer action recommendation"
        ),
        "source_commit": SOURCE_COMMIT,
        "source_dataset_sha256": SOURCE_SHA256,
        "input_manifest_sha256": sha256_bytes(raw_manifest),
        "included_splits": list(SPLITS),
        "test_policy": "test was not exported",
        "input_boundary": "role_tagged history strictly before each action row",
        "row_selection": row_selection,
        "source_rows": SOURCE_ROWS,
        "source_action_rows": SOURCE_ACTION_ROWS,
        "action_rows": (
            SOURCE_ACTION_ROWS if args.include_no_customer_context else ACTION_ROWS
        ),
        "training_format": "conversational prompt-completion",
        "lineage_policy": (
            "sample IDs, source row keys, and non-text context slice metadata "
            "are in sidecar files"
        ),
        "privacy_note": "Dialogue-bearing files must remain outside Git.",
        "split_reports": reports,
    }
    rendered = json.dumps(
        output_manifest, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n"
    manifest_tmp = output_dir / "manifest.json.tmp"
    manifest_tmp.write_text(rendered, encoding="utf-8")
    manifest_tmp.replace(output_dir / "manifest.json")
    print(rendered, end="")


if __name__ == "__main__":
    main()
