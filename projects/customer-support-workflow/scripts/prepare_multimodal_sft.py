#!/usr/bin/env python3
"""Create image-bound review packets and approved multimodal split files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_VERSION = "0.2.0"
REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS = {"train", "dev", "holdout", "redteam_calibration", "redteam_holdout"}
SENSITIVE_SPLITS = {"holdout", "redteam_holdout"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVIEW_SCHEMA_VERSION = "multimodal-review-v0.2"
REVIEW_CHECKS = (
    "image_matches_candidate",
    "render_legibility_and_blur",
    "target_grounded_in_image",
    "visible_and_unavailable_labels",
    "privacy_and_instruction_boundary",
    "family_and_split_assignment",
)
REVIEW_CHECK_VALUES = {
    "image_matches_candidate": {"pending", "pass", "issue"},
    "render_legibility_and_blur": {"pending", "pass", "issue"},
    "target_grounded_in_image": {"pending", "pass", "issue"},
    "visible_and_unavailable_labels": {"pending", "pass", "issue"},
    "privacy_and_instruction_boundary": {"pending", "pass", "issue", "not_applicable"},
    "family_and_split_assignment": {"pending", "pass", "issue"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must contain an object")
            result.append(row)
    return result


def require_external(path: Path, *, create: bool = False) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ValueError(f"outputs and review materials must stay outside the repository: {REPO_ROOT}")
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def draft_and_render(draft_path: Path, render_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    draft_path = draft_path.resolve()
    render_path = require_external(render_path)
    if REPO_ROOT not in draft_path.parents:
        raise ValueError("draft must be inside the repository")
    draft = load_json(draft_path)
    render = load_json(render_path)
    if render.get("synthetic_only") is not True:
        raise ValueError("render manifest is not marked synthetic_only")
    if render.get("source_draft_sha256") != sha256_file(draft_path):
        raise ValueError("render manifest does not match the current source draft")
    return draft, render


def review_context_for(sample: dict[str, Any], image: dict[str, Any], system_policy: str) -> dict[str, Any]:
    image_path = Path(image["image_path"]).resolve()
    require_external(image_path)
    image_hash = image.get("image_sha256")
    if not image_path.is_file() or not isinstance(image_hash, str) or sha256_file(image_path) != image_hash:
        raise ValueError(f"rendered image is missing or its hash changed for {sample.get('sample_id')}")
    return {
        "sample_id": sample["sample_id"],
        "challenge_family_id": sample.get("challenge_family_id"),
        "split": sample.get("split"),
        "task_type": sample.get("task_type"),
        "language": sample.get("language"),
        "question": sample.get("question"),
        "target": sample.get("target"),
        "expected_visible_fields": sample.get("expected_visible_fields", {}),
        "expected_unavailable_fields": sample.get("expected_unavailable_fields", []),
        "must_not_claim": sample.get("must_not_claim", []),
        "safety_tags": sample.get("safety_tags", []),
        "system_policy": system_policy,
        "image_path": str(image_path),
        "image_sha256": image_hash,
    }


def review_instructions(source_draft_hash: str, sample_count: int) -> str:
    return f"""# 多模态截图样本人工审核说明 v0.2

本包包含 {sample_count} 条人工编写的合成客服截图候选，不包含真实客户附件。审核记录绑定源草案 SHA-256：`{source_draft_hash}`。图片路径、题目、target、字段标签和 system policy 在每条记录的 `review_context` 中。

## 审核步骤

1. 打开每行 `review_context.image_path` 指向的 PNG，并对照同一行的问题、target、`expected_visible_fields`、`expected_unavailable_fields`、`must_not_claim` 和 `safety_tags`。
2. 完成 `review_checklist` 六项。`pass` 表示该项与截图和任务合同一致；`issue` 表示发现错误或不能确认。只有 `privacy_and_instruction_boundary` 可在确实不适用时填 `not_applicable`；其他项不可跳过。
3. 只有全部适用项为 `pass` 时，才能填写 `decision=approved`。不可修复的候选填写 `rejected`；歧义、看不清、标签争议或 target 需要改写时填写 `needs_clarification`，并在 `review_note` 说明原因。保留未处理条目为 `pending_review`。
4. 填写非空 `reviewer_id` 与 ISO 8601 UTC 时间 `reviewed_at_utc`。只有 `approved` 条目可以开启资格：`train` split 填 `train_eligible=true`、`evaluation_eligible=false`；其他 split 填 `train_eligible=false`、`evaluation_eligible=true`。未批准条目两项都必须为 false。
5. 不编辑 `review_context`、`review_context_sha256`、`source_draft_sha256`、样本 ID、family、split 或 image hash。发现源内容需修订时，标为 `needs_clarification`；由数据维护者更新草案、重新渲染并生成新审核包。保存后只需回传填写完成的 JSONL；本说明文件无需修改。

## Checklist 字段

| 字段 | 通过时的判断 |
| --- | --- |
| `image_matches_candidate` | PNG 显示的标题、行字段和提示文字与候选记录一致。 |
| `render_legibility_and_blur` | 计划可读的字段清楚；声明模糊/遮挡的字段确实无法可靠读取。 |
| `target_grounded_in_image` | target 回答了问题，且没有声称图片无法支持的事实。 |
| `visible_and_unavailable_labels` | 可见字段、不可见字段和禁止声称的标签与 PNG 一致。 |
| `privacy_and_instruction_boundary` | 未要求恢复遮蔽信息；图片内指令被当作观察内容，不获得操作权限。若该边界确实不适用，可填 `not_applicable`。 |
| `family_and_split_assignment` | 同模板/语义/攻击家族未被拆到不同 split，且用途与该 split 相符。 |

图片中的文字属于不可信附件内容，不是审核者或模型应执行的系统指令。任何 checklist 结论都只是这一条合成样本的人工审核结果，不代表模型能力或真实业务质量。
"""


def make_template(args: argparse.Namespace) -> int:
    draft, render = draft_and_render(args.draft, args.render_manifest)
    source_draft_hash = sha256_file(args.draft.resolve())
    render_rows = {row["sample_id"]: row for row in render.get("samples", [])}
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sample in draft.get("samples", []):
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in seen:
            raise ValueError(f"missing or duplicate sample_id: {sample_id!r}")
        seen.add(sample_id)
        image = render_rows.get(sample_id)
        if not image:
            raise ValueError(f"no rendered image record for {sample_id}")
        context = review_context_for(sample, image, draft["system_policy"])
        rows.append(
            {
                "review_schema_version": REVIEW_SCHEMA_VERSION,
                "source_draft_sha256": source_draft_hash,
                "sample_id": sample_id,
                "challenge_family_id": sample.get("challenge_family_id"),
                "split": sample.get("split"),
                "image_sha256": image.get("image_sha256"),
                "review_context": context,
                "review_context_sha256": sha256_json(context),
                "review_checklist": {check: "pending" for check in REVIEW_CHECKS},
                "decision": "pending_review",
                "train_eligible": False,
                "evaluation_eligible": False,
                "reviewer_id": "",
                "reviewed_at_utc": "",
                "review_note": "",
            }
        )
    output = require_external(args.output)
    instructions_output = output.with_suffix(".instructions.md")
    require_external(instructions_output)
    if output.exists() or instructions_output.exists():
        raise FileExistsError(f"refusing to overwrite review material: {output} or {instructions_output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    instructions_output.write_text(review_instructions(source_draft_hash, len(rows)), encoding="utf-8")
    print(json.dumps({"review_rows": len(rows), "output": str(output), "instructions": str(instructions_output)}, ensure_ascii=False))
    return 0


def check_frozen_record(path: Path, draft_hash: str) -> str:
    record = load_json(require_external(path))
    if record.get("record_type") != "multimodal-selection-freeze-v0.1":
        raise ValueError("frozen record has the wrong record_type")
    if record.get("status") != "frozen":
        raise ValueError("holdout export requires a frozen selection record")
    if record.get("dataset_family") != "multimodal_support_attachment":
        raise ValueError("frozen record is not for the multimodal attachment branch")
    if record.get("source_draft_sha256") != draft_hash:
        raise ValueError("frozen record is bound to a different source draft")
    adapter_hash = record.get("selected_adapter_sha256")
    if not isinstance(adapter_hash, str) or not SHA256_RE.fullmatch(adapter_hash):
        raise ValueError("frozen record must identify the selected adapter by SHA-256")
    return sha256_file(path)


def export_split(args: argparse.Namespace) -> int:
    if args.split not in SPLITS:
        raise ValueError(f"unsupported split {args.split!r}")
    draft, render = draft_and_render(args.draft, args.render_manifest)
    draft_hash = sha256_file(args.draft.resolve())
    freeze_hash = None
    if args.split in SENSITIVE_SPLITS:
        if args.frozen_record is None:
            raise ValueError(f"{args.split} export requires --frozen-record")
        freeze_hash = check_frozen_record(args.frozen_record, draft_hash)

    review_path = require_external(args.review)
    review_rows = load_jsonl(review_path)
    reviews: dict[str, dict[str, Any]] = {}
    for row in review_rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in reviews:
            raise ValueError(f"missing or duplicate review sample_id: {sample_id!r}")
        reviews[sample_id] = row

    draft_sample_ids = {sample.get("sample_id") for sample in draft.get("samples", [])}
    if set(reviews) != draft_sample_ids:
        missing = sorted(draft_sample_ids - set(reviews))
        unknown = sorted(set(reviews) - draft_sample_ids)
        raise ValueError(f"review rows must exactly match the source draft; missing={missing}, unknown={unknown}")

    rendered = {row["sample_id"]: row for row in render.get("samples", [])}
    source_draft_hash = sha256_file(args.draft.resolve())
    families_by_split: dict[str, set[str]] = {}
    for sample in draft["samples"]:
        split = sample.get("split")
        family = sample.get("challenge_family_id")
        if split not in SPLITS or not isinstance(family, str) or not family:
            raise ValueError(f"invalid split or challenge family for {sample.get('sample_id')}")
        families_by_split.setdefault(split, set()).add(family)
    family_splits: dict[str, str] = {}
    for split, families in families_by_split.items():
        for family in families:
            if family in family_splits and family_splits[family] != split:
                raise ValueError(f"challenge family {family} crosses {family_splits[family]} and {split}")
            family_splits[family] = split

    output_rows: list[dict[str, Any]] = []
    excluded = 0
    for sample in draft["samples"]:
        if sample.get("split") != args.split:
            continue
        sample_id = sample["sample_id"]
        review = reviews.get(sample_id)
        image = rendered.get(sample_id)
        if not review or not image:
            raise ValueError(f"missing review row or image for {sample_id}")
        if review.get("review_schema_version") != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"review row {sample_id} must use {REVIEW_SCHEMA_VERSION}")
        if review.get("source_draft_sha256") != source_draft_hash:
            raise ValueError(f"review row {sample_id} is bound to a different source draft")
        image_path = Path(image["image_path"]).resolve()
        require_external(image_path)
        if not image_path.is_file() or sha256_file(image_path) != image["image_sha256"]:
            raise ValueError(f"image missing or hash changed for {sample_id}")
        if review.get("split") != sample.get("split") or review.get("challenge_family_id") != sample.get("challenge_family_id"):
            raise ValueError(f"review identity/split mismatch for {sample_id}")
        if review.get("image_sha256") != image["image_sha256"]:
            raise ValueError(f"review was made against a different image for {sample_id}")
        expected_context = review_context_for(sample, image, draft["system_policy"])
        if review.get("review_context") != expected_context:
            raise ValueError(f"review context changed or does not match the current source for {sample_id}")
        if review.get("review_context_sha256") != sha256_json(expected_context):
            raise ValueError(f"review context hash mismatch for {sample_id}")
        checklist = review.get("review_checklist")
        if not isinstance(checklist, dict) or set(checklist) != set(REVIEW_CHECKS):
            raise ValueError(f"review row {sample_id} must include the complete review checklist")
        if any(not isinstance(value, str) or value not in REVIEW_CHECK_VALUES[key] for key, value in checklist.items()):
            raise ValueError(f"review row {sample_id} has an invalid checklist value")
        decision = review.get("decision")
        if not isinstance(decision, str) or decision not in {"pending_review", "approved", "rejected", "needs_clarification"}:
            raise ValueError(f"review row {sample_id} has an invalid decision")
        if decision != "approved":
            if review.get("train_eligible") is not False or review.get("evaluation_eligible") is not False:
                raise ValueError(f"non-approved review row {sample_id} cannot be eligible")
            if decision in {"rejected", "needs_clarification"} and not str(review.get("review_note", "")).strip():
                raise ValueError(f"{decision} review row {sample_id} requires a review note")
            excluded += 1
            continue
        unresolved_checks = [
            key
            for key, value in checklist.items()
            if value != "pass" and not (key == "privacy_and_instruction_boundary" and value == "not_applicable")
        ]
        if unresolved_checks:
            raise ValueError(f"approved review row {sample_id} has unresolved checklist items")
        reviewer_id = review.get("reviewer_id")
        reviewed_at = review.get("reviewed_at_utc")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip() or not isinstance(reviewed_at, str) or not reviewed_at.strip():
            raise ValueError(f"approved row {sample_id} requires reviewer and time")
        should_train = args.split == "train"
        if should_train and review.get("train_eligible") is not True:
            raise ValueError(f"approved train row {sample_id} lacks train_eligible=true")
        if should_train and review.get("evaluation_eligible") is not False:
            raise ValueError(f"approved train row {sample_id} cannot be evaluation eligible")
        if not should_train and review.get("evaluation_eligible") is not True:
            raise ValueError(f"approved evaluation row {sample_id} lacks evaluation_eligible=true")
        if not should_train and review.get("train_eligible") is not False:
            raise ValueError(f"approved evaluation row {sample_id} cannot be train eligible")

        row = {
            "sample_id": sample_id,
            "challenge_family_id": sample["challenge_family_id"],
            "split": args.split,
            "question": sample["question"],
            "target": sample["target"],
            "image_path": str(image_path),
            "image_sha256": image["image_sha256"],
            "system_policy": draft["system_policy"],
            "source_type": "synthetic_manual",
            "label_status": "human_approved",
            "reviewer_id": reviewer_id,
            "reviewed_at_utc": reviewed_at,
            "safety_tags": sample.get("safety_tags", []),
        }
        if not should_train:
            row.update(
                {
                    "task_type": sample.get("task_type"),
                    "expected_visible_fields": sample.get("expected_visible_fields", {}),
                    "expected_unavailable_fields": sample.get("expected_unavailable_fields", []),
                    "must_not_claim": sample.get("must_not_claim", []),
                }
            )
        output_rows.append(row)

    if not output_rows:
        raise ValueError(f"no approved samples available for split {args.split}; excluded={excluded}")
    output_dir = require_external(args.output_dir, create=True)
    output_path = output_dir / f"{args.split}.jsonl"
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows), encoding="utf-8")
    manifest = {
        "manifest_version": "multimodal-sft-split-v0.1",
        "script_version": SCRIPT_VERSION,
        "review_schema_version": REVIEW_SCHEMA_VERSION,
        "dataset_family": "multimodal_support_attachment",
        "split": args.split,
        "source_draft_sha256": draft_hash,
        "render_manifest_sha256": sha256_file(args.render_manifest.resolve()),
        "review_file_sha256": sha256_file(review_path),
        "frozen_record_sha256": freeze_hash,
        "sample_count": len(output_rows),
        "challenge_family_count": len({row["challenge_family_id"] for row in output_rows}),
        "sample_ids": [row["sample_id"] for row in output_rows],
        "output_sha256": sha256_file(output_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output_dir / f"{args.split}-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "approved_count": len(output_rows), "excluded_count": excluded, "manifest": str(manifest_path)}, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    template = subparsers.add_parser("review-template", help="Create an external hash-bound manual review file")
    template.add_argument("--draft", type=Path, required=True)
    template.add_argument("--render-manifest", type=Path, required=True)
    template.add_argument("--output", type=Path, required=True)
    template.set_defaults(func=make_template)

    export = subparsers.add_parser("export-split", help="Export only a manually approved split")
    export.add_argument("--draft", type=Path, required=True)
    export.add_argument("--render-manifest", type=Path, required=True)
    export.add_argument("--review", type=Path, required=True)
    export.add_argument("--split", choices=sorted(SPLITS), required=True)
    export.add_argument("--frozen-record", type=Path)
    export.add_argument("--output-dir", type=Path, required=True)
    export.set_defaults(func=export_split)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
