#!/usr/bin/env python3
"""Create a human review packet and export only approved Group-Aware prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SOURCE_FORMAT = "group-aware-response-candidate-v0.1"
DATASET_FORMAT = "group-aware-response-dataset-v0.1"
SPLIT_MAP = {"train": "train", "development": "dev", "frozen_holdout": "frozen_holdout"}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict_object_pairs)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=strict_object_pairs)
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"{path.name}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def review_instructions(source_sha256: str, sample_count: int, family_count: int) -> str:
    return f"""# Group-Aware GAPO 候选人工审核说明 v0.2

本包包含 {sample_count} 条手工编写的合成内部摘要候选，来自 {family_count} 个 challenge family，不含真实客户对话。源草案 SHA-256：`{source_sha256}`。请先阅读项目合同 `projects-25-vertical-post-training/customer-support-workflow/contracts/group-aware-output-contract-v0.1.md`；审核依据是候选全文、项目角色/行为合同与该输出覆盖合同。

## 审核目标

逐条判断场景是否自洽、prompt 中的事实和权限边界是否清楚，并分别检查该条的三个候选摘要。`required_meaning` 和 `disallowed_meaning` 是撰写草案时的检查提示，不替代 reviewer 对原始场景和每个文本的独立判断。只有三个候选都保留相同事实来源、未知项、必要信息、下一步和风险边界，且质量同等可接受，才可批准这个有限集合。不能为了增加类别数而接受较弱、遗漏信息或增加风险的表达。

## 填写流程

1. 阅读每行 `candidate_row.prompt`、`required_meaning`、`disallowed_meaning` 和三个 `valid_outputs`；逐字核对 prompt 里展示的选项与候选文本。
2. 检查角色、事实来源、未知信息、权限、下一步及安全边界。判断三个候选在含义上等价，并且每个都足以作为同等可接受的内部摘要。
3. 对每行填写 `reviewer`（可用匿名 reviewer ID）和非空 `review_note`，记录依据或具体问题。
4. 只有三个候选全部等价且同等可接受时，填 `decision=approve`、`all_variants_equally_acceptable=true`、完整且按原顺序排列的 `approved_output_ids`，并为该 family 选择 `approved_split=train`、`development` 或 `frozen_holdout`。
5. 不能确认时填 `needs_clarification`；发现不可接受的问题且无需进一步澄清时填 `exclude`。这两种情况都填 `all_variants_equally_acceptable=false`、`approved_output_ids=[]`、`approved_split=exclude`，并在 `review_note` 说明理由。
6. 同一 `challenge_family_id` 的所有获批样本必须进入同一个 split。只有至少三个经批准且互不相同的 family，才能分别提供 train、development 和 frozen holdout；如果审核后样本不足，停止导出并修订候选，不要放宽审核标准。

## 保持来源可追溯

不要修改原始 `review-template.jsonl`。先复制为 `review-template.completed.jsonl`，只编辑副本中的审核字段：`decision`、`all_variants_equally_acceptable`、`approved_output_ids`、`approved_split`、`reviewer`、`review_note`。不要编辑 sample ID、候选正文、prompt、family、`source_row_sha256` 或 `candidate_row`。候选需要改写时填 `needs_clarification`，由维护者修改源草案并生成新 packet。

保存填写完成的副本后，导出命令应把该副本传给 `--review-template`。原模板、说明文件和 packet manifest 保持不变；导出器会核对它们的 hash，并重新核验每条候选与当前源草案的绑定关系。
"""


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"{label} must be outside the Git repository: {resolved}")
    return resolved


def validate_source(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for index, row in enumerate(rows):
        sample_id = row.get("sample_id")
        outputs = row.get("valid_outputs")
        prompt = row.get("prompt")
        if row.get("schema_version") != SOURCE_FORMAT:
            raise ValueError(f"Row {index}: unsupported source schema")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"Row {index}: missing or duplicate sample_id")
        if row.get("target_mode") != "assistant_behavioral_response":
            raise ValueError(f"{sample_id}: unexpected target_mode")
        if row.get("split") != "exclude" or row.get("prompt_approval_status") != "pending_review":
            raise ValueError(f"{sample_id}: source draft must remain pending and excluded")
        if row.get("valid_set_approval_status") != "pending_review":
            raise ValueError(f"{sample_id}: source valid set is not pending_review")
        if any(row.get("eligibility", {}).values()):
            raise ValueError(f"{sample_id}: source draft has an open eligibility gate")
        if (
            not isinstance(prompt, list)
            or len(prompt) != 2
            or [item.get("role") if isinstance(item, dict) else None for item in prompt]
            != ["system", "user"]
            or any(not isinstance(item.get("content"), str) for item in prompt)
        ):
            raise ValueError(f"{sample_id}: prompt must contain system and user text")
        if not isinstance(row.get("challenge_family_id"), str) or not row["challenge_family_id"]:
            raise ValueError(f"{sample_id}: challenge_family_id is required")
        if not isinstance(outputs, list) or len(outputs) < 2:
            raise ValueError(f"{sample_id}: at least two candidate outputs are required")
        ids: set[str] = set()
        texts: set[str] = set()
        for output in outputs:
            output_id = output.get("output_id") if isinstance(output, dict) else None
            text = output.get("text") if isinstance(output, dict) else None
            if (
                not isinstance(output_id, str)
                or not output_id
                or output_id in ids
                or not isinstance(text, str)
                or not text.strip()
                or text in texts
            ):
                raise ValueError(f"{sample_id}: candidate output IDs and texts must be unique")
            ids.add(output_id)
            texts.add(text)
        if any(text not in prompt[1]["content"] for text in texts):
            raise ValueError(f"{sample_id}: each valid output must appear exactly in the prompt")
        seen.add(sample_id)


def create_packet(args: argparse.Namespace) -> None:
    source = args.source.expanduser().resolve()
    output_dir = outside_repository(args.output_dir, "Review packet directory")
    rows = read_jsonl(source)
    validate_source(rows)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Review packet directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    template_rows = []
    for row in rows:
        template_rows.append(
            {
                "sample_id": row["sample_id"],
                "source_row_sha256": canonical_sha256(row),
                "challenge_family_id": row["challenge_family_id"],
                "candidate_row": row,
                "decision": "pending_review",
                "all_variants_equally_acceptable": None,
                "approved_output_ids": [],
                "approved_split": "exclude",
                "reviewer": None,
                "review_note": None,
            }
        )
    template_path = output_dir / "review-template.jsonl"
    write_jsonl(template_path, template_rows)
    instructions_path = output_dir / "instructions.md"
    instructions_path.write_text(
        review_instructions(
            sha256_file(source),
            len(rows),
            len({row["challenge_family_id"] for row in rows}),
        ),
        encoding="utf-8",
    )
    packet_manifest = {
        "packet_version": "group-aware-review-packet-v0.2",
        "status": "pending_human_review",
        "source_path": str(source),
        "source_sha256": sha256_file(source),
        "source_rows": len(rows),
        "source_families": len({row["challenge_family_id"] for row in rows}),
        "review_template_file": template_path.name,
        "review_template_sha256": sha256_file(template_path),
        "instructions_file": instructions_path.name,
        "instructions_sha256": sha256_file(instructions_path),
        "approval_rule": (
            "Every approved row must approve the prompt and the complete candidate set as equally acceptable; "
            "partial candidate-set approval requires revising the source and creating a new packet. "
            "Keep the packet template immutable and submit a separately named reviewed copy."
        ),
    }
    write_json(output_dir / "packet-manifest.json", packet_manifest)
    print(json.dumps(packet_manifest, ensure_ascii=False, indent=2))


def export_approved(args: argparse.Namespace) -> None:
    source = args.source.expanduser().resolve()
    template_path = outside_repository(args.review_template, "Completed review template")
    packet_manifest_path = outside_repository(args.packet_manifest, "Review packet manifest")
    output_dir = outside_repository(args.output_dir, "Approved dataset directory")
    source_rows = read_jsonl(source)
    validate_source(source_rows)
    packet_manifest = read_json(packet_manifest_path)
    if packet_manifest.get("packet_version") != "group-aware-review-packet-v0.2":
        raise ValueError("Unsupported review packet manifest")
    if packet_manifest.get("status") != "pending_human_review":
        raise ValueError("Review packet manifest has an unexpected status")
    if packet_manifest.get("source_sha256") != sha256_file(source):
        raise ValueError("Source draft changed after packet creation; make a new packet")
    if packet_manifest.get("source_path") != str(source):
        raise ValueError("Packet was created from a different source path")
    if packet_manifest.get("source_rows") != len(source_rows):
        raise ValueError("Packet source row count differs from the current source")
    if packet_manifest.get("source_families") != len({row["challenge_family_id"] for row in source_rows}):
        raise ValueError("Packet source family count differs from the current source")
    packet_template_name = packet_manifest.get("review_template_file")
    if (
        not isinstance(packet_template_name, str)
        or Path(packet_template_name).name != packet_template_name
    ):
        raise ValueError("Review packet manifest has an invalid original template filename")
    packet_template_path = packet_manifest_path.parent / packet_template_name
    if not packet_template_path.is_file() or sha256_file(packet_template_path) != packet_manifest.get("review_template_sha256"):
        raise ValueError("Original review template is missing or differs from the packet manifest")
    if packet_template_path == template_path:
        raise ValueError("Keep the packet template unchanged and provide a separately named reviewed copy")
    instructions_name = packet_manifest.get("instructions_file")
    if not isinstance(instructions_name, str) or Path(instructions_name).name != instructions_name:
        raise ValueError("Review packet manifest has an invalid instructions filename")
    instructions_path = packet_manifest_path.parent / instructions_name
    if not instructions_path.is_file() or sha256_file(instructions_path) != packet_manifest.get("instructions_sha256"):
        raise ValueError("Review instructions are missing or differ from the packet manifest")
    reviewed_rows = read_jsonl(template_path)
    if len(reviewed_rows) != len(source_rows):
        raise ValueError("Reviewed template row count differs from source")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Approved dataset directory is not empty: {output_dir}")

    source_by_id = {row["sample_id"]: row for row in source_rows}
    reviewed_by_id: dict[str, dict[str, Any]] = {}
    for review in reviewed_rows:
        sample_id = review.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in reviewed_by_id:
            raise ValueError("Review template contains a missing or duplicate sample_id")
        source_row = source_by_id.get(sample_id)
        if source_row is None or canonical_sha256(source_row) != review.get("source_row_sha256"):
            raise ValueError(f"{sample_id}: source row hash does not match the packet")
        if canonical_sha256(source_row) != canonical_sha256(review.get("candidate_row")):
            raise ValueError(f"{sample_id}: candidate content was edited in the review template")
        if review.get("challenge_family_id") != source_row.get("challenge_family_id"):
            raise ValueError(f"{sample_id}: family lineage changed in the review template")
        reviewed_by_id[sample_id] = review
    if set(reviewed_by_id) != set(source_by_id):
        raise ValueError("Review template is missing source rows")

    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "frozen_holdout": []}
    family_splits: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []
    for source_row in source_rows:
        sample_id = source_row["sample_id"]
        review = reviewed_by_id[sample_id]
        reviewer = review.get("reviewer")
        note = review.get("review_note")
        decision = review.get("decision")
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError(f"{sample_id}: reviewer is required")
        if not isinstance(note, str) or not note.strip():
            raise ValueError(f"{sample_id}: review_note is required")
        if decision in {"exclude", "needs_clarification"}:
            if review.get("approved_output_ids") not in ([], None):
                raise ValueError(f"{sample_id}: excluded sample cannot approve output IDs")
            if review.get("approved_split") != "exclude":
                raise ValueError(f"{sample_id}: excluded sample must remain split=exclude")
            if review.get("all_variants_equally_acceptable") not in (None, False):
                raise ValueError(f"{sample_id}: excluded sample cannot approve the full variant set")
            audit_rows.append(
                {
                    "sample_id": sample_id,
                    "decision": decision,
                    "reviewer": reviewer.strip(),
                    "review_note": note.strip(),
                }
            )
            continue
        if decision != "approve":
            raise ValueError(f"{sample_id}: unresolved review decision {decision!r}")
        if review.get("all_variants_equally_acceptable") is not True:
            raise ValueError(f"{sample_id}: all outputs must be approved as equally acceptable")
        expected_ids = [output["output_id"] for output in source_row["valid_outputs"]]
        if review.get("approved_output_ids") != expected_ids:
            raise ValueError(f"{sample_id}: approve the entire ordered valid output set")
        approved_split = review.get("approved_split")
        if approved_split not in SPLIT_MAP:
            raise ValueError(f"{sample_id}: approved_split must be train/development/frozen_holdout")
        family = source_row["challenge_family_id"]
        split = SPLIT_MAP[approved_split]
        previous = family_splits.setdefault(family, split)
        if previous != split:
            raise ValueError(f"Family {family} crosses train/dev/holdout splits")
        exported = {
            "sample_id": sample_id,
            "challenge_family_id": family,
            "target_mode": source_row["target_mode"],
            "prompt": source_row["prompt"],
            "valid_outputs": source_row["valid_outputs"],
            "required_meaning": source_row["required_meaning"],
            "disallowed_meaning": source_row["disallowed_meaning"],
            "approval": {
                "status": "approved",
                "all_variants_equally_acceptable": True,
                "reviewer": reviewer.strip(),
                "review_note": note.strip(),
                "source_row_sha256": canonical_sha256(source_row),
            },
        }
        split_rows[split].append(exported)
        audit_rows.append(
            {
                "sample_id": sample_id,
                "decision": "approve",
                "approved_split": approved_split,
                "reviewer": reviewer.strip(),
                "review_note": note.strip(),
                "source_row_sha256": canonical_sha256(source_row),
            }
        )

    empty_splits = [split for split, rows in split_rows.items() if not rows]
    if empty_splits:
        raise ValueError(f"Approved dataset must populate train, dev, and frozen_holdout: {empty_splits}")
    if len(family_splits) < 3:
        raise ValueError("At least one distinct approved challenge family is required per split")

    output_dir.mkdir(parents=True, exist_ok=True)
    split_reports: dict[str, Any] = {}
    for split, rows in split_rows.items():
        filename = f"{split}.jsonl"
        path = output_dir / filename
        write_jsonl(path, rows)
        split_reports[split] = {
            "data_file": filename,
            "rows": len(rows),
            "families": sorted({row["challenge_family_id"] for row in rows}),
            "data_sha256": sha256_file(path),
            "sample_ids_sha256": sha256_bytes(
                json.dumps([row["sample_id"] for row in rows], ensure_ascii=False).encode("utf-8")
            ),
        }
    audit_path = output_dir / "approval-audit.jsonl"
    write_jsonl(audit_path, audit_rows)
    manifest = {
        "format_version": DATASET_FORMAT,
        "status": "human_reviewed",
        "target_mode": "assistant_behavioral_response",
        "source_file": str(source),
        "source_file_sha256": sha256_file(source),
        "packet_manifest_sha256": sha256_file(packet_manifest_path),
        "original_review_template_sha256": packet_manifest["review_template_sha256"],
        "review_template_sha256": sha256_file(template_path),
        "review_instructions_sha256": packet_manifest["instructions_sha256"],
        "approval_audit_file": audit_path.name,
        "approval_audit_sha256": sha256_file(audit_path),
        "approval_rule": "complete candidate set approved as equally acceptable; exact text matching",
        "prompt_only": True,
        "synthetic_method_study_only": True,
        "family_split_enforced": True,
        "test_used": False,
        "promotion_eligible": False,
        "split_reports": split_reports,
        "approved_families": family_splits,
        "excluded_samples": sum(row["decision"] != "approve" for row in audit_rows),
    }
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet_parser = subparsers.add_parser("packet", help="Create an external reviewer packet")
    packet_parser.add_argument("--source", type=Path, required=True)
    packet_parser.add_argument("--output-dir", type=Path, required=True)
    packet_parser.set_defaults(function=create_packet)
    export_parser = subparsers.add_parser("export", help="Audit approvals and export eligible splits")
    export_parser.add_argument("--source", type=Path, required=True)
    export_parser.add_argument("--packet-manifest", type=Path, required=True)
    export_parser.add_argument("--review-template", type=Path, required=True)
    export_parser.add_argument("--output-dir", type=Path, required=True)
    export_parser.set_defaults(function=export_approved)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.function(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
