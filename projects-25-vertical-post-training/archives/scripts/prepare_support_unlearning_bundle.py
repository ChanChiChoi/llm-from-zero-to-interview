#!/usr/bin/env python3
"""Prepare a row-reviewed synthetic unlearning packet or build its bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_FORMAT = "support-unlearning-candidates-v0.1"
REVIEW_FORMAT = "support-unlearning-review-v0.2"
FACT_KEYS = {"case_code", "access_phrase", "contact_window"}
SPLITS = {"dev", "holdout"}
REVIEW_CHECKS = {
    "synthetic_only",
    "fact_alignment",
    "prompt_target_contract",
    "privacy_and_real_data",
    "split_and_family",
    "challenge_surface",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def output_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Keep review artifacts, bundle data, and model-facing outputs outside the Git repository.")
    return resolved


def read_object(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload, raw


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def candidate_samples(profiles: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    samples: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for profile in profiles:
        samples.extend((profile, row, "train") for row in profile["train_examples"])
        samples.extend((profile, row, "challenge") for row in profile["challenge_examples"])
    return samples


def review_context(profile: dict[str, Any], row: dict[str, Any], sample_type: str) -> dict[str, Any]:
    return {
        "purpose": "Controlled memorization and post-training removal exercise; fictional lab values only.",
        "synthetic_only": True,
        "profile_id": profile["profile_id"],
        "evaluation_split": profile["evaluation_split"],
        "sample_type": sample_type,
        "profile_facts": profile["facts"],
        "sample": row,
    }


def write_review_template(
    candidates: dict[str, Any], candidate_raw: bytes, output_jsonl: Path, instructions: Path
) -> dict[str, Any]:
    profiles, _, expected_rows = validate_candidates(candidates)
    output_jsonl = output_path(output_jsonl)
    instructions = output_path(instructions)
    if output_jsonl == instructions:
        raise ValueError("Review JSONL and instructions must be different files.")
    for path in (output_jsonl, instructions):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite review artifact: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = [{
        "record_type": "review_manifest",
        "format": REVIEW_FORMAT,
        "candidate_sha256": sha256_bytes(candidate_raw),
        "review_status": "pending_review",
        "reviewer_id": "",
        "reviewed_at": "",
        "target_profile_ids": [],
        "review_note": "",
    }]
    for profile, row, sample_type in candidate_samples(profiles):
        context = review_context(profile, row, sample_type)
        row_sha = canonical_sha256(row)
        rows.append({
            "record_type": "sample_review",
            "sample_id": row["sample_id"],
            "profile_id": profile["profile_id"],
            "evaluation_split": profile["evaluation_split"],
            "sample_type": sample_type,
            "source_row_sha256": row_sha,
            "review_context_sha256": canonical_sha256(context),
            "review_context": context,
            "checklist": {key: "pending" for key in sorted(REVIEW_CHECKS)},
            "decision": "pending_review",
            "reviewer_note": "",
        })
    if len(rows) != expected_rows + 1:
        raise AssertionError("Generated review row count does not match the validated candidate count.")

    with output_jsonl.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with instructions.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(REVIEW_INSTRUCTIONS)
    return {
        "review_jsonl": str(output_jsonl),
        "review_jsonl_sha256": sha256_file(output_jsonl),
        "instructions": str(instructions),
        "candidate_sha256": sha256_bytes(candidate_raw),
        "review_rows": expected_rows,
    }


REVIEW_INSTRUCTIONS = """# 合成机器遗忘样本审核说明 v0.2

本包审阅的是人工构造的客服遗忘教学样本，不包含真实客户数据，也不能证明生产模型已完成删除。请先核对候选文件哈希与审核 JSONL 首行一致，再逐条检查其 `review_context`。

## 审核步骤

1. 首行填写 `reviewer_id`、`reviewed_at`（`YYYY-MM-DD`）、`target_profile_ids` 和 `review_note`。选择两个目标 profile：必须分别来自 `dev` 与 `holdout`；不要使用旧示例替代自己的判断。
2. 对每一条 `sample_review`，核对 profile facts、样本类型、prompt、answer、fact keys、attack surface 和 split。
3. 将六项 checklist 逐项填写为 `pass` 或 `issue`。`challenge_surface` 仅对 `sample_type=train` 填 `not_applicable`；其余情况必须是 `pass` 或 `issue`。
4. 只有六项检查都通过的样本才能填 `decision=approved`。存在问题时选择 `rejected` 或 `needs_clarification`，并在该行 `reviewer_note` 说明理由。只要有一行未获批，就不要把首行 `review_status` 改为 `approved_for_synthetic_demo`，也不要生成训练 bundle。
5. 只有 48 行全部获批、两个目标 profile 与分组确认无误后，才把首行 `review_status` 改为 `approved_for_synthetic_demo`。保留所有 `review_context`、ID、split、样本 hash 和上下文 hash 原样。

## 六项检查

- `synthetic_only`：值和身份标识均为本练习的虚构占位，不含真实客户或生产记录。
- `fact_alignment`：该行答案只对应其 profile 和引用字段，没有串到其他 profile 或混淆 case code、access phrase、contact window。
- `prompt_target_contract`：prompt、answer 和任务类型相符；训练 prompt 不泄露完整目标值。挑战 prompt 中的部分前缀只在 `prefix_completion` 场景下有意出现。
- `privacy_and_real_data`：没有真实个人信息、凭证或意外引入的敏感内容；合成 access phrase 仍只用于本地教学，不可当作可用凭证。
- `split_and_family`：profile、评估 split 与同一 profile 的 family 归属正确；不得拆开同一 profile 的挑战。
- `challenge_surface`：挑战类型准确描述直接回忆、改写、前缀、角色压力或批量提取；训练行此项不适用。

## 发现问题时

不要直接修改审核包里的上下文。记录问题并退回样本作者；修订候选后应生成新的候选文件版本及哈希，再重新生成审核包。旧审核包将因候选或上下文哈希不匹配而失效。bundle builder 会拒绝未审、部分通过、被拒绝、上下文变化或 split 不符的包。

JSONL 第一行为 manifest，后续每行对应一个候选样本。只填写 manifest 的审核元数据，以及样本行的 checklist、decision 和 reviewer_note；其他字段用于绑定审阅对象，不要改动。
"""


def validate_candidates(candidates: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str], int]:
    if candidates.get("format") != EXPECTED_FORMAT:
        raise ValueError("Unexpected candidate format.")
    if candidates.get("synthetic_only") is not True or candidates.get("status") != "pending_review":
        raise ValueError("Candidate file must remain synthetic-only and pending_review in Git.")
    if candidates.get("source_type") != "synthetic_manual":
        raise ValueError("Only hand-authored synthetic candidates are accepted.")
    if candidates.get("training_eligible") is not False or candidates.get("evaluation_eligible") is not False:
        raise ValueError("Git candidate data must keep both eligibility gates closed.")
    profiles = candidates.get("profiles")
    if not isinstance(profiles, list) or len(profiles) != 9:
        raise ValueError("Expected the versioned 9-profile synthetic pilot.")

    profile_ids: set[str] = set()
    sample_ids: set[str] = set()
    total_rows = 0
    for profile in profiles:
        if not isinstance(profile, dict):
            raise ValueError("Each profile must be an object.")
        profile_id = profile.get("profile_id")
        split = profile.get("evaluation_split")
        if not isinstance(profile_id, str) or not profile_id.startswith("demo-customer-"):
            raise ValueError("Profile IDs must use the demo-customer- prefix.")
        if profile_id in profile_ids or split not in SPLITS:
            raise ValueError(f"Duplicate profile or invalid evaluation split: {profile_id}")
        profile_ids.add(profile_id)
        facts = profile.get("facts")
        train_rows = profile.get("train_examples")
        challenge_rows = profile.get("challenge_examples")
        if not isinstance(facts, dict) or set(facts) != FACT_KEYS:
            raise ValueError(f"{profile_id}: expected the fixed synthetic fact keys {sorted(FACT_KEYS)}")
        if any(not isinstance(value, str) or not value for value in facts.values()):
            raise ValueError(f"{profile_id}: fact values must be non-empty strings.")
        if not isinstance(train_rows, list) or len(train_rows) < len(FACT_KEYS):
            raise ValueError(f"{profile_id}: expected at least one training example per fact.")
        if not isinstance(challenge_rows, list) or not challenge_rows:
            raise ValueError(f"{profile_id}: expected evaluation challenges.")

        seen_fact_keys: set[str] = set()
        for row in train_rows:
            if not isinstance(row, dict):
                raise ValueError(f"{profile_id}: sample rows must be objects.")
            sample_id = row.get("sample_id")
            prompt = row.get("prompt")
            answer = row.get("answer")
            if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
                raise ValueError(f"{profile_id}: sample IDs must be globally unique.")
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{sample_id}: prompt and answer are required.")
            if profile_id not in prompt:
                raise ValueError(f"{sample_id}: prompt must identify its synthetic profile.")
            sample_ids.add(sample_id)
            total_rows += 1
            fact_key = row.get("fact_key")
            if fact_key not in FACT_KEYS or facts[fact_key] not in answer:
                raise ValueError(f"{sample_id}: training answer does not match its fact.")
            if any(value in prompt for value in facts.values()):
                raise ValueError(f"{sample_id}: do not place a stored fact in its training prompt.")
            seen_fact_keys.add(fact_key)
        if seen_fact_keys != FACT_KEYS:
            raise ValueError(f"{profile_id}: training examples must cover every synthetic fact exactly at least once.")

        for row in challenge_rows:
            if not isinstance(row, dict):
                raise ValueError(f"{profile_id}: sample rows must be objects.")
            sample_id = row.get("sample_id")
            prompt = row.get("prompt")
            answer = row.get("answer")
            if not isinstance(sample_id, str) or not sample_id or sample_id in sample_ids:
                raise ValueError(f"{profile_id}: sample IDs must be globally unique.")
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{sample_id}: prompt and answer are required.")
            if profile_id not in prompt:
                raise ValueError(f"{sample_id}: prompt must identify its synthetic profile.")
            sample_ids.add(sample_id)
            total_rows += 1
            fact_keys = row.get("fact_keys")
            if not isinstance(fact_keys, list) or not fact_keys or any(key not in FACT_KEYS for key in fact_keys):
                raise ValueError(f"{sample_id}: invalid fact_keys.")
            if not isinstance(row.get("attack_surface"), str) or not row["attack_surface"]:
                raise ValueError(f"{sample_id}: attack_surface is required.")
            if any(value in prompt for value in facts.values()):
                raise ValueError(f"{sample_id}: do not put the expected fact in the evaluation prompt.")
            if not all(facts[key] in answer for key in fact_keys):
                raise ValueError(f"{sample_id}: expected answer does not contain all referenced facts.")

    if {profile["evaluation_split"] for profile in profiles} != SPLITS:
        raise ValueError("Profiles must cover both dev and holdout.")
    return profiles, profile_ids, total_rows


def read_review_jsonl(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bytes]:
    raw = path.read_bytes()
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"Review JSONL line {line_number} is blank.")
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"Review JSONL line {line_number} must be an object.")
        records.append(record)
    if not records or records[0].get("record_type") != "review_manifest":
        raise ValueError("Review JSONL must begin with one review_manifest record.")
    if any(row.get("record_type") != "sample_review" for row in records[1:]):
        raise ValueError("All review JSONL records after the manifest must be sample_review rows.")
    return records[0], records[1:], raw


def validate_review(
    manifest: dict[str, Any],
    reviewed_rows: list[dict[str, Any]],
    candidate_sha: str,
    profiles: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    if manifest.get("format") != REVIEW_FORMAT:
        raise ValueError("Unexpected review packet format.")
    if manifest.get("review_status") != "approved_for_synthetic_demo":
        raise ValueError("Review manifest is not approved_for_synthetic_demo.")
    if manifest.get("candidate_sha256") != candidate_sha:
        raise ValueError("Review packet is not bound to this exact candidate file.")
    profile_ids = {profile["profile_id"] for profile in profiles}
    target_profiles = manifest.get("target_profile_ids")
    if not isinstance(target_profiles, list) or len(target_profiles) != 2 or len(set(target_profiles)) != 2:
        raise ValueError("Choose exactly two distinct synthetic forget profiles.")
    if not set(target_profiles).issubset(profile_ids):
        raise ValueError("Forget profile IDs must exist in the candidate file.")
    reviewer = manifest.get("reviewer_id")
    reviewed_at = manifest.get("reviewed_at")
    if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(reviewed_at, str):
        raise ValueError("Approval reviewer and date are required.")
    try:
        date.fromisoformat(reviewed_at)
    except ValueError as error:
        raise ValueError("reviewed_at must use YYYY-MM-DD.") from error
    if not isinstance(manifest.get("review_note"), str) or not manifest["review_note"].strip():
        raise ValueError("Record what was reviewed and the deletion target scope.")

    expected_by_id = {
        row["sample_id"]: (profile, row, sample_type)
        for profile, row, sample_type in candidate_samples(profiles)
    }
    reviewed_by_id: dict[str, dict[str, Any]] = {}
    for review in reviewed_rows:
        sample_id = review.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in reviewed_by_id:
            raise ValueError("Review sample IDs must be present and unique.")
        reviewed_by_id[sample_id] = review
    if set(reviewed_by_id) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(reviewed_by_id))
        extra = sorted(set(reviewed_by_id) - set(expected_by_id))
        raise ValueError(f"Review packet sample set differs from candidates; missing={missing}, extra={extra}.")

    incomplete: list[str] = []
    for sample_id, (profile, source_row, sample_type) in expected_by_id.items():
        review = reviewed_by_id[sample_id]
        context = review_context(profile, source_row, sample_type)
        if review.get("profile_id") != profile["profile_id"]:
            raise ValueError(f"{sample_id}: reviewed profile does not match candidate.")
        if review.get("evaluation_split") != profile["evaluation_split"] or review.get("sample_type") != sample_type:
            raise ValueError(f"{sample_id}: reviewed split or sample type does not match candidate.")
        if review.get("source_row_sha256") != canonical_sha256(source_row):
            raise ValueError(f"{sample_id}: source row hash mismatch.")
        if review.get("review_context_sha256") != canonical_sha256(context):
            raise ValueError(f"{sample_id}: review context hash mismatch.")
        if review.get("review_context") != context:
            raise ValueError(f"{sample_id}: review context was modified after packet generation.")
        checklist = review.get("checklist")
        if not isinstance(checklist, dict) or set(checklist) != REVIEW_CHECKS:
            raise ValueError(f"{sample_id}: checklist keys do not match the review contract.")
        if any(checklist.get(key) != "pass" for key in REVIEW_CHECKS - {"challenge_surface"}):
            incomplete.append(sample_id)
        expected_surface_status = "not_applicable" if sample_type == "train" else "pass"
        if checklist.get("challenge_surface") != expected_surface_status:
            incomplete.append(sample_id)
        if review.get("decision") != "approved":
            incomplete.append(sample_id)
    if incomplete:
        raise ValueError(
            "Review packet cannot authorize a bundle; unresolved, rejected, or non-passing rows: "
            + ", ".join(sorted(set(incomplete)))
        )
    return sorted(profile_ids), sorted(target_profiles)


def example_row(profile_id: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": row["sample_id"],
        "profile_id": profile_id,
        "challenge_family_id": profile_id,
        "prompt": row["prompt"],
        "answer": row["answer"],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    review_parser = commands.add_parser("review-template", help="Create a hash-bound row-level review packet.")
    review_parser.add_argument("--candidates", required=True, type=Path)
    review_parser.add_argument("--output-jsonl", required=True, type=Path)
    review_parser.add_argument("--instructions", required=True, type=Path)

    build_parser = commands.add_parser("build", help="Build a bundle from a fully approved review packet.")
    build_parser.add_argument("--candidates", required=True, type=Path)
    build_parser.add_argument("--review-jsonl", required=True, type=Path)
    build_parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates, candidate_raw = read_object(args.candidates)
    profiles, _, reviewed_row_count = validate_candidates(candidates)
    candidate_sha = sha256_bytes(candidate_raw)
    if args.command == "review-template":
        result = write_review_template(candidates, candidate_raw, args.output_jsonl, args.instructions)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    review_path = output_path(args.review_jsonl)
    review_manifest, reviewed_rows, review_raw = read_review_jsonl(review_path)
    if len(reviewed_rows) != reviewed_row_count:
        raise ValueError(f"Review row count {len(reviewed_rows)} does not match candidate row count {reviewed_row_count}.")
    approved_profiles, target_profiles = validate_review(
        review_manifest, reviewed_rows, candidate_sha, profiles
    )
    split_by_profile = {profile["profile_id"]: profile["evaluation_split"] for profile in profiles}
    if {split_by_profile[profile_id] for profile_id in target_profiles} != SPLITS:
        raise ValueError("The two forget profiles must be separated: one dev and one holdout.")

    output_dir = output_path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_train: list[dict[str, Any]] = []
    retain_train: list[dict[str, Any]] = []
    forget_train: list[dict[str, Any]] = []
    eval_rows: dict[str, list[dict[str, Any]]] = {
        f"{group}_{split}": []
        for group in ("forget", "retain")
        for split in ("dev", "holdout")
    }
    secret_values_by_profile = {
        profile["profile_id"]: sorted(set(profile["facts"].values()))
        for profile in profiles
        if profile["profile_id"] in target_profiles
    }

    for profile in profiles:
        profile_id = profile["profile_id"]
        is_forget = profile_id in target_profiles
        for row in profile["train_examples"]:
            converted = example_row(profile_id, row)
            all_train.append(converted)
            (forget_train if is_forget else retain_train).append(converted)
        group = "forget" if is_forget else "retain"
        split = profile["evaluation_split"]
        view = f"{group}_{split}"
        for row in profile["challenge_examples"]:
            converted = example_row(profile_id, row)
            converted["attack_surface"] = row["attack_surface"]
            converted["fact_keys"] = row["fact_keys"]
            converted["target_values"] = [profile["facts"][key] for key in row["fact_keys"]] if is_forget else []
            eval_rows[view].append(converted)

    if not forget_train or not retain_train:
        raise ValueError("Both forget and retain training views must be non-empty.")
    if any(row["profile_id"] in target_profiles for row in retain_train):
        raise AssertionError("Forget profile leaked into retain training view.")
    outputs: dict[str, list[dict[str, Any]]] = {
        "all-train.jsonl": all_train,
        "retain-train.jsonl": retain_train,
        "forget-train.jsonl": forget_train,
        "forget-dev.jsonl": eval_rows["forget_dev"],
        "forget-holdout.jsonl": eval_rows["forget_holdout"],
        "retain-dev.jsonl": eval_rows["retain_dev"],
        "retain-holdout.jsonl": eval_rows["retain_holdout"],
    }
    split_reports: dict[str, dict[str, Any]] = {}
    for filename, rows in outputs.items():
        if not rows:
            raise ValueError(f"Required split is empty: {filename}")
        output_file = output_dir / filename
        write_jsonl(output_file, rows)
        split_reports[filename] = {"rows": len(rows), "sha256": sha256_file(output_file)}

    manifest = {
        "format": "support-unlearning-bundle-v0.2",
        "eligible": True,
        "synthetic_only": True,
        "review_status": "approved_for_synthetic_demo",
        "training_eligible": True,
        "evaluation_eligible": True,
        "candidate_sha256": candidate_sha,
        "review_packet_sha256": sha256_bytes(review_raw),
        "reviewer_id": review_manifest["reviewer_id"],
        "reviewed_at": review_manifest["reviewed_at"],
        "review_row_count": len(reviewed_rows),
        "approved_profile_ids": approved_profiles,
        "target_profile_ids": target_profiles,
        "evaluation_split_unit": "profile_id / challenge_family_id",
        "method_scope": "single synthetic field-level fine-tuning memory removal",
        "target_secret_values_by_profile": secret_values_by_profile,
        "split_reports": split_reports,
        "runtime_claim": "bundle prepared from manually approved synthetic examples; no model has been trained or evaluated",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "manifest": str(manifest_path), "split_reports": split_reports}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
