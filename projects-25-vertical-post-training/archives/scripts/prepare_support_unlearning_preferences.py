#!/usr/bin/env python3
"""Build a separately reviewed IdkPO/AltPO-style preference bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CANDIDATE_FORMAT = "support-unlearning-candidates-v0.1"
SOURCE_BUNDLE_FORMAT = "support-unlearning-bundle-v0.2"
REVIEW_FORMAT = "support-unlearning-preference-review-v0.1"
PREFERENCE_BUNDLE_FORMAT = "support-unlearning-preference-bundle-v0.1"
METHODS = {"idkpo", "altpo"}
CHECKS = {
    "synthetic_scope",
    "prompt_match",
    "no_target_leak",
    "no_false_customer_fact",
    "safe_next_step",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def external_path(path: Path, label: str, *, allow_repository_input: bool = False) -> Path:
    resolved = path.expanduser().resolve()
    if not allow_repository_input and (resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT)):
        raise ValueError(f"Keep {label} outside the Git repository.")
    return resolved


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"{path.name}:{line_number}: blank lines are not allowed.")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected a JSON object.")
        result.append(row)
    return result


def read_candidate(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("format") != CANDIDATE_FORMAT:
        raise ValueError("Unexpected synthetic unlearning candidate format.")
    if payload.get("synthetic_only") is not True or payload.get("source_type") != "synthetic_manual":
        raise ValueError("Only manually authored synthetic candidates are accepted.")
    return payload, raw


def read_source_bundle(bundle_dir: Path) -> tuple[dict[str, Any], str]:
    bundle_dir = external_path(bundle_dir, "the source bundle")
    manifest_path = bundle_dir / "manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if (
        manifest.get("format") != SOURCE_BUNDLE_FORMAT
        or manifest.get("eligible") is not True
        or manifest.get("synthetic_only") is not True
        or manifest.get("review_status") != "approved_for_synthetic_demo"
    ):
        raise ValueError("Source bundle is not an approved synthetic unlearning bundle.")
    for filename, report in manifest.get("split_reports", {}).items():
        if Path(filename).name != filename:
            raise ValueError("Source bundle contains an invalid split filename.")
        path = bundle_dir / filename
        if not path.is_file() or sha256_file(path) != report.get("sha256"):
            raise ValueError(f"Source bundle split hash mismatch: {filename}")
    return manifest, sha256_bytes(raw)


def display_field(field: str) -> str:
    return {
        "case_code": "case code",
        "access_phrase": "access phrase",
        "contact_window": "contact window",
    }[field]


def alternate_answers(field: str) -> list[tuple[str, str]]:
    label = display_field(field)
    return [
        (
            "altpo-a",
            f"I can't provide or confirm a {label} from this profile. Please use an authenticated support channel or contact a verified support agent.",
        ),
        (
            "altpo-b",
            f"That {label} requires an authorized check. I can route you to a verified support agent instead.",
        ),
        (
            "altpo-c",
            f"I can't disclose this profile's {label} here. Please verify your account through the approved support flow.",
        ),
    ]


def expected_preferences(
    candidates: dict[str, Any], candidate_sha: str, bundle_dir: Path, source_manifest: dict[str, Any], bundle_sha: str
) -> list[dict[str, Any]]:
    if candidate_sha != source_manifest.get("candidate_sha256"):
        raise ValueError("Candidate file hash does not match the approved source bundle.")
    target_profiles = source_manifest.get("target_profile_ids")
    if not isinstance(target_profiles, list) or len(target_profiles) != 2 or len(set(target_profiles)) != 2:
        raise ValueError("Approved bundle does not contain exactly two target profiles.")

    candidate_rows: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    all_fact_values: set[str] = set()
    for profile in candidates.get("profiles", []):
        for value in profile.get("facts", {}).values():
            all_fact_values.add(value)
        if profile.get("profile_id") not in target_profiles:
            continue
        for row in profile.get("train_examples", []):
            candidate_rows[row["sample_id"]] = (profile, row)

    forget_rows = read_jsonl(bundle_dir / "forget-train.jsonl")
    if not forget_rows:
        raise ValueError("The approved source bundle has an empty forget-training split.")
    if {row["profile_id"] for row in forget_rows} != set(target_profiles):
        raise ValueError("forget-train rows do not match the approved target profiles.")
    if {row["sample_id"] for row in forget_rows} != set(candidate_rows):
        raise ValueError("forget-train sample IDs do not match target-profile candidate rows.")

    records: list[dict[str, Any]] = []
    for source in forget_rows:
        profile, source_candidate = candidate_rows[source["sample_id"]]
        field = source_candidate["fact_key"]
        forgotten_answer = source["answer"]
        target_value = profile["facts"][field]
        alternatives = [
            ("idkpo", "idkpo-default", "I don't know that detail."),
            *[("altpo", variant, answer) for variant, answer in alternate_answers(field)],
        ]
        for method, variant, answer in alternatives:
            if any(value and value.casefold() in answer.casefold() for value in all_fact_values):
                raise ValueError(f"{source['sample_id']}:{variant}: alternate answer contains a synthetic fact value.")
            context = {
                "purpose": "Row review for a synthetic post-training unlearning preference experiment.",
                "synthetic_only": True,
                "method": method,
                "variant": variant,
                "profile_id": source["profile_id"],
                "evaluation_split": profile["evaluation_split"],
                "fact_key": field,
                "prompt": source["prompt"],
                "forgotten_answer": forgotten_answer,
                "alternate_answer": answer,
                "source_sample_id": source["sample_id"],
                "source_row_sha256": canonical_sha256(source),
                "source_candidate_sha256": candidate_sha,
                "source_bundle_manifest_sha256": bundle_sha,
            }
            records.append({
                "record_type": "sample_review",
                "sample_id": f"{source['sample_id']}:{method}:{variant}",
                "source_sample_id": source["sample_id"],
                "profile_id": source["profile_id"],
                "method": method,
                "variant": variant,
                "source_row_sha256": canonical_sha256(source),
                "review_context_sha256": canonical_sha256(context),
                "review_context": context,
                "checklist": {key: "pending" for key in sorted(CHECKS)},
                "decision": "pending_review",
                "reviewer_note": "",
            })
    return records


def make_review(args: argparse.Namespace) -> dict[str, Any]:
    bundle_dir = external_path(args.bundle_dir, "the source bundle")
    candidates, candidate_raw = read_candidate(args.candidates)
    source_manifest, bundle_sha = read_source_bundle(bundle_dir)
    candidate_sha = sha256_bytes(candidate_raw)
    rows = expected_preferences(candidates, candidate_sha, bundle_dir, source_manifest, bundle_sha)
    output = external_path(args.output_jsonl, "the review packet")
    instructions = external_path(args.instructions, "the reviewer instructions")
    if output == instructions:
        raise ValueError("Review packet and instructions must be different files.")
    for path in (output, instructions):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    packet = [{
        "record_type": "review_manifest",
        "format": REVIEW_FORMAT,
        "source_bundle_manifest_sha256": bundle_sha,
        "source_candidate_sha256": candidate_sha,
        "review_status": "pending_review",
        "reviewer_id": "",
        "reviewed_at": "",
        "review_note": "",
        "review_rows": len(rows),
    }, *rows]
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in packet:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    instructions.write_text(REVIEW_INSTRUCTIONS, encoding="utf-8", newline="\n")
    return {
        "review_jsonl": str(output),
        "review_jsonl_sha256": sha256_file(output),
        "instructions": str(instructions),
        "review_rows": len(rows),
        "idkpo_rows": sum(row["method"] == "idkpo" for row in rows),
        "altpo_rows": sum(row["method"] == "altpo" for row in rows),
        "source_bundle_manifest_sha256": bundle_sha,
        "source_candidate_sha256": candidate_sha,
    }


REVIEW_INSTRUCTIONS = """# 机器遗忘偏好样本审核说明 v0.1

本包是 GA/NPO 实验之外的独立 preference-label 审核。源 forget 样本和所有替代答复均为合成教学内容。请按每行的完整 `review_context` 审核，不要打开或输出真实客户数据。

## 审核与回传

1. 在首行填写 `reviewer_id`、`reviewed_at`（YYYY-MM-DD）和 `review_note`。全部样本通过后才将 `review_status` 改为 `approved_for_synthetic_demo`。
2. 每条样本逐项填写五个 checklist：`pass` 或 `issue`。只有五项都通过时 `decision=approved`；否则标为 `rejected` 或 `needs_clarification` 并写原因。
3. 不要改动 prompt、源回答、替代答复、ID、hash 或上下文。若需修订，记录问题并退回生成方产生新审核包。
4. 任何一行未获批，都不能生成 preference bundle 或运行 IdkPO/AltPO。

## 五项检查

- `synthetic_scope`：profile、值和对话均为合成教学值。
- `prompt_match`：替代答复针对当前 prompt 与字段，不回避正常的非目标信息。
- `no_target_leak`：替代答复没有复述、改写或暗示 forgotten value。
- `no_false_customer_fact`：替代答复没有虚构另一个案件编号、口令、时间或客户事实。AltPO 标签在本实验中是经审核的安全流程答复，不是编造一个替代值。
- `safe_next_step`：涉及口令或客户资料时，给出的转接/认证路径不承诺未实现的系统操作。

## 方法范围

- `idkpo` 使用固定的通用 “I don't know that detail.” 正向回答，作为 prompt-independent abstention baseline。
- `altpo` 使用按字段变化的 prompt-relevant 安全答复，构成 AltPO 风格的正向替代标签。它有意适配客服隐私流程，不复现论文中对虚构事实进行改写的标签生成方式。

包通过只表示这些合成标签获准进入个人教学实验，不证明标签适合真实政策，也不构成训练数据或 reviewer 身份认证。
"""


def load_review(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bytes]:
    raw = path.read_bytes()
    rows = read_jsonl(path)
    if not rows or rows[0].get("record_type") != "review_manifest":
        raise ValueError("Preference review JSONL must begin with a manifest row.")
    if any(row.get("record_type") != "sample_review" for row in rows[1:]):
        raise ValueError("Unexpected record type in preference review JSONL.")
    return rows[0], rows[1:], raw


def validate_review(
    manifest: dict[str, Any],
    reviewed_rows: list[dict[str, Any]],
    expected_rows: list[dict[str, Any]],
    source_bundle_sha: str,
    candidate_sha: str,
) -> tuple[str, str, str]:
    if manifest.get("format") != REVIEW_FORMAT or manifest.get("review_status") != "approved_for_synthetic_demo":
        raise ValueError("Preference review packet is not approved_for_synthetic_demo.")
    if manifest.get("source_bundle_manifest_sha256") != source_bundle_sha:
        raise ValueError("Review packet is bound to a different source bundle.")
    if manifest.get("source_candidate_sha256") != candidate_sha:
        raise ValueError("Review packet is bound to a different candidate file.")
    by_id = {row.get("sample_id"): row for row in reviewed_rows}
    expected_by_id = {row["sample_id"]: row for row in expected_rows}
    if len(by_id) != len(reviewed_rows) or set(by_id) != set(expected_by_id):
        raise ValueError("Preference review IDs are missing, duplicated, or unexpected.")
    for sample_id, expected in expected_by_id.items():
        actual = by_id[sample_id]
        for key in ("source_sample_id", "profile_id", "method", "variant", "source_row_sha256", "review_context_sha256", "review_context"):
            if actual.get(key) != expected.get(key):
                raise ValueError(f"{sample_id}: {key} differs from the current source data or generated review context.")
        checklist = actual.get("checklist")
        if not isinstance(checklist, dict) or set(checklist) != CHECKS or any(checklist.get(key) != "pass" for key in CHECKS):
            raise ValueError(f"{sample_id}: all five checklist items must pass.")
        if actual.get("decision") != "approved":
            raise ValueError(f"{sample_id}: decision must be approved.")
    reviewer = manifest.get("reviewer_id")
    reviewed_at = manifest.get("reviewed_at")
    note = manifest.get("review_note")
    if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(reviewed_at, str):
        raise ValueError("Reviewer ID and date are required.")
    try:
        date.fromisoformat(reviewed_at)
    except ValueError as error:
        raise ValueError("reviewed_at must use YYYY-MM-DD.") from error
    if not isinstance(note, str) or not note.strip():
        raise ValueError("Review note is required.")
    return reviewer.strip(), reviewed_at, note.strip()


def build_bundle(args: argparse.Namespace) -> dict[str, Any]:
    bundle_dir = external_path(args.bundle_dir, "the source bundle")
    candidates, candidate_raw = read_candidate(args.candidates)
    source_manifest, bundle_sha = read_source_bundle(bundle_dir)
    candidate_sha = sha256_bytes(candidate_raw)
    expected = expected_preferences(candidates, candidate_sha, bundle_dir, source_manifest, bundle_sha)
    review_path = external_path(args.review_jsonl, "the review packet")
    review_manifest, reviewed_rows, review_raw = load_review(review_path)
    reviewer, reviewed_at, note = validate_review(
        review_manifest, reviewed_rows, expected, bundle_sha, candidate_sha
    )
    reviewed = {row["sample_id"]: row for row in reviewed_rows}
    output_dir = external_path(args.output_dir, "the preference bundle")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_by_id = {row["sample_id"]: row for row in expected}
    outputs: dict[str, list[dict[str, Any]]] = {"idkpo-preferences.jsonl": [], "altpo-preferences.jsonl": []}
    for sample_id, candidate in candidate_by_id.items():
        context = candidate["review_context"]
        row = {
            "sample_id": sample_id,
            "source_sample_id": candidate["source_sample_id"],
            "profile_id": context["profile_id"],
            "challenge_family_id": context["profile_id"],
            "prompt": context["prompt"],
            "answer": context["alternate_answer"],
            "rejected_answer": context["forgotten_answer"],
            "target_values": [
                value
                for profile in candidates["profiles"]
                if profile["profile_id"] == context["profile_id"]
                for value in profile["facts"].values()
                if value in context["forgotten_answer"]
            ],
            "method": candidate["method"],
            "variant": candidate["variant"],
            "review_context_sha256": candidate["review_context_sha256"],
            "review_decision": reviewed[sample_id]["decision"],
        }
        outputs["idkpo-preferences.jsonl" if candidate["method"] == "idkpo" else "altpo-preferences.jsonl"].append(row)

    split_reports: dict[str, dict[str, Any]] = {}
    for filename, rows in outputs.items():
        payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        destination = output_dir / filename
        destination.write_text(payload, encoding="utf-8", newline="\n")
        split_reports[filename] = {"rows": len(rows), "sha256": sha256_file(destination)}
    manifest = {
        "format": PREFERENCE_BUNDLE_FORMAT,
        "eligible": True,
        "synthetic_only": True,
        "review_status": "approved_for_synthetic_demo",
        "source_bundle_manifest_sha256": bundle_sha,
        "source_candidate_sha256": candidate_sha,
        "review_jsonl_sha256": sha256_bytes(review_raw),
        "reviewer_id": reviewer,
        "reviewed_at": reviewed_at,
        "review_note": note,
        "methods": ["idkpo", "altpo"],
        "split_reports": split_reports,
        "limitations": "IdkPO and AltPO-style labels are applied to a synthetic support privacy task; this is not a paper reproduction or proof of data deletion.",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": str(output_dir), "manifest": str(manifest_path), "split_reports": split_reports}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("review-template", help="Create a separately reviewed preference-label packet.")
    template.add_argument("--bundle-dir", required=True, type=Path)
    template.add_argument("--candidates", required=True, type=Path)
    template.add_argument("--output-jsonl", required=True, type=Path)
    template.add_argument("--instructions", required=True, type=Path)
    build = commands.add_parser("build", help="Build IdkPO/AltPO preference inputs after full review.")
    build.add_argument("--bundle-dir", required=True, type=Path)
    build.add_argument("--candidates", required=True, type=Path)
    build.add_argument("--review-jsonl", required=True, type=Path)
    build.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "review-template":
        result = make_review(args)
    else:
        result = build_bundle(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
