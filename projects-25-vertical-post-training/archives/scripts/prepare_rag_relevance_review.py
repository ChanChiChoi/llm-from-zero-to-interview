#!/usr/bin/env python3
"""Prepare a blind human review packet for a retrieval-only RAG run.

The reviewer files intentionally omit source case IDs, challenge families,
expected document IDs, reference assertions, abstention labels, BM25 scores,
and original candidate ranks. Operator mappings and labels are written to a
separate private subdirectory outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import random
import secrets
from datetime import date
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RUNNER_PATH = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py"
SCRIPT_VERSION = "rag-relevance-blind-review-v0.2"
PACKET_SCHEMA = "rag-relevance-blind-packet-v0.1"
TEMPLATE_SCHEMA = "rag-relevance-review-template-v0.1"
PRIVATE_KEY_SCHEMA = "rag-relevance-review-private-key-v0.1"
MANIFEST_SCHEMA = "rag-relevance-review-manifest-v0.1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any], *, exclusive: bool = True) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {label} JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read {label} at {path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"{label} contains a blank line at {line_number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {label} at line {line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{label} row {line_number} must be a JSON object")
        rows.append(value)
    return rows


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep {label} outside the Git repository; use /tmp or a private local volume.")
    return resolved


def required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def parse_date(value: Any, label: str, *, allow_missing: bool = False) -> date | None:
    if value is None and allow_missing:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO date") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{label} must use canonical YYYY-MM-DD form")
    return parsed


def review_token(secret: str, namespace: str, source_case_id: str, source_document_id: str = "") -> str:
    payload = f"{namespace}\x1f{source_case_id}\x1f{source_document_id}".encode("utf-8")
    token = hmac.new(secret.encode("ascii"), payload, hashlib.sha256).hexdigest()[:14]
    return f"{namespace}-{token}"


def validate_run(
    run_dir: Path, challenges_path: Path, knowledge_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    run_dir = run_dir.expanduser().resolve()
    if run_dir == REPOSITORY_ROOT or run_dir.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Keep the source run outside the Git repository")
    manifest_path = run_dir / "run-manifest.json"
    results_path = run_dir / "run-results.jsonl"
    manifest = read_json(manifest_path, "RAG run manifest")
    if manifest.get("schema_version") != "support-rag-run-manifest-v0.1":
        raise ValueError("Unsupported RAG run manifest schema")
    if manifest.get("script_sha256") != sha256_file(RUNNER_PATH):
        raise ValueError("The source RAG run was produced by a different runner revision")
    if manifest.get("mode") != "both" or manifest.get("generation") is not None:
        raise ValueError("Only a retrieval-only prepare run with mode=both is supported")
    if manifest.get("synthetic_only") is not True or manifest.get("unreviewed_synthetic_explicitly_allowed") is not True:
        raise ValueError("The source run must explicitly identify its pending synthetic-only diagnostic scope")
    for gate in ("automatic_scoring", "training_export", "evaluation_eligible", "selection_eligible", "promotion_eligible"):
        if manifest.get(gate) is not False:
            raise ValueError(f"Source run gate {gate} must remain closed")
    if "run-results.jsonl" not in manifest.get("outputs", []):
        raise ValueError("Source manifest does not declare run-results.jsonl")

    challenges_path = challenges_path.expanduser().resolve()
    knowledge_path = knowledge_path.expanduser().resolve()
    if manifest.get("challenge_sha256") != sha256_file(challenges_path):
        raise ValueError("Challenge file hash does not match the source run manifest")
    if manifest.get("knowledge_sha256") != sha256_file(knowledge_path):
        raise ValueError("Knowledge catalog hash does not match the source run manifest")
    challenges = read_json(challenges_path, "challenge batch")
    catalog = read_json(knowledge_path, "knowledge catalog")
    if (
        challenges.get("schema_version") != "support-rag-challenges-v0.1"
        or challenges.get("synthetic") is not True
        or challenges.get("source_type") != "synthetic_manual"
        or challenges.get("status") != "challenge_only_draft"
        or challenges.get("review_status") != "pending_review"
    ):
        raise ValueError("Challenge source must remain an explicitly pending synthetic draft")
    if (
        catalog.get("schema_version") != "support-knowledge-catalog-v0.2"
        or catalog.get("synthetic") is not True
        or catalog.get("source_type") != "synthetic_manual"
        or catalog.get("status") != "challenge_only_draft"
        or catalog.get("review_status") != "pending_review"
    ):
        raise ValueError("Knowledge source must remain an explicitly pending synthetic draft")

    challenge_rows = challenges.get("cases")
    document_rows = catalog.get("documents")
    if not isinstance(challenge_rows, list) or not isinstance(document_rows, list):
        raise ValueError("Challenge cases and knowledge documents must be lists")
    if len(challenge_rows) != manifest.get("case_count") or len(document_rows) != manifest.get("document_count"):
        raise ValueError("Source manifest case/document counts do not match the source files")
    if challenges.get("batch_id") != manifest.get("challenge_batch_id") or catalog.get("catalog_id") != manifest.get("knowledge_catalog_id"):
        raise ValueError("Source manifest IDs do not match the challenge or knowledge catalog")
    cases_by_id: dict[str, dict[str, Any]] = {}
    for case in challenge_rows:
        if not isinstance(case, dict):
            raise ValueError("Each challenge case must be an object")
        case_id = required_text(case.get("case_id"), "case_id")
        if case_id in cases_by_id:
            raise ValueError(f"Duplicate source case ID: {case_id}")
        required_text(case.get("context"), f"{case_id} context")
        required_text(case.get("question"), f"{case_id} question")
        parse_date(case.get("policy_as_of"), f"{case_id} policy_as_of", allow_missing=True)
        if not isinstance(case.get("expected_document_ids"), list):
            raise ValueError(f"{case_id} expected_document_ids must be a list")
        if not isinstance(case.get("reference_assertions"), list) or not isinstance(case.get("should_abstain"), bool):
            raise ValueError(f"{case_id} is missing expected review labels")
        cases_by_id[case_id] = case

    docs_by_id: dict[str, dict[str, Any]] = {}
    for document in document_rows:
        if not isinstance(document, dict):
            raise ValueError("Each knowledge document must be an object")
        doc_id = required_text(document.get("document_id"), "document_id")
        if doc_id in docs_by_id:
            raise ValueError(f"Duplicate source document ID: {doc_id}")
        if document.get("review_status") != "pending_review" or document.get("source_status") != "synthetic_policy_assumption":
            raise ValueError(f"{doc_id} is no longer an explicitly pending synthetic policy assumption")
        docs_by_id[doc_id] = document

    rows = read_jsonl(results_path, "RAG run results")
    bm25_rows: dict[str, dict[str, Any]] = {}
    modes_by_case: dict[str, set[str]] = {}
    for row in rows:
        case_id = required_text(row.get("case_id"), "result case_id")
        mode = required_text(row.get("mode"), f"{case_id} mode")
        if row.get("answer") is not None or row.get("generation") is not None:
            raise ValueError(f"{case_id}/{mode} contains generated content; refusing a retrieval-only review")
        if row.get("synthetic") is not True or row.get("review_status") != "pending_human_review":
            raise ValueError(f"{case_id}/{mode} is not pending synthetic review")
        if row.get("training_eligible") is not False or row.get("evaluation_eligible") is not False or row.get("promotion_eligible") is not False:
            raise ValueError(f"{case_id}/{mode} has an unexpected open eligibility gate")
        eligibility = row.get("eligibility")
        if not isinstance(eligibility, dict) or any(eligibility.get(key) is not False for key in ("training", "development_evaluation", "heldout_evaluation")):
            raise ValueError(f"{case_id}/{mode} has an unexpected nested eligibility gate")
        modes_by_case.setdefault(case_id, set()).add(mode)
        if mode != "bm25_rag":
            if mode != "no_retrieval" or row.get("retrieved_documents") != []:
                raise ValueError("Unexpected non-BM25 row in the retrieval-only source run")
            continue
        if case_id in bm25_rows:
            raise ValueError(f"Duplicate BM25 result for {case_id}")
        bm25_rows[case_id] = row

    if set(bm25_rows) != set(cases_by_id) or set(modes_by_case) != set(cases_by_id):
        raise ValueError("Challenge and retrieval result case IDs do not match exactly")
    for case_id, modes in modes_by_case.items():
        if modes != {"no_retrieval", "bm25_rag"}:
            raise ValueError(f"{case_id} does not have the expected paired retrieval-only rows")

    for case_id, row in bm25_rows.items():
        case = cases_by_id[case_id]
        if row.get("policy_as_of") != case.get("policy_as_of"):
            raise ValueError(f"{case_id} policy date does not match the source challenge")
        retrieved = row.get("retrieved_documents")
        if not isinstance(retrieved, list):
            raise ValueError(f"{case_id} retrieved_documents must be a list")
        if len(retrieved) > manifest["retrieval"]["top_k"]:
            raise ValueError(f"{case_id} returned more documents than the configured top_k")
        policy_date = parse_date(case.get("policy_as_of"), f"{case_id} policy_as_of", allow_missing=True)
        if policy_date is None:
            if retrieved or row.get("version_gate_reason") != "missing_policy_as_of":
                raise ValueError(f"{case_id} should be blocked with no retrieval when its policy date is missing")
        for candidate in retrieved:
            if not isinstance(candidate, dict):
                raise ValueError(f"{case_id} retrieved document must be an object")
            doc_id = candidate.get("document_id")
            if doc_id not in docs_by_id:
                raise ValueError(f"{case_id} retrieved an unknown document ID")
            source_doc = docs_by_id[doc_id]
            start = parse_date(source_doc.get("valid_from"), f"{doc_id} valid_from")
            end = parse_date(source_doc.get("valid_until"), f"{doc_id} valid_until", allow_missing=True)
            if policy_date is None or start is None or policy_date < start or (end is not None and policy_date >= end):
                raise ValueError(f"{case_id} retrieved a document outside its declared validity interval")
            for key in ("title", "body", "version", "valid_from", "valid_until"):
                if candidate.get(key) != source_doc.get(key):
                    raise ValueError(f"{case_id} retrieved candidate {doc_id} differs from the source catalog field {key}")
    return manifest, rows, cases_by_id, docs_by_id


def make_instructions() -> str:
    return """# RAG 检索相关性盲审说明

本包只用于人工判断问题是否能由目录回答、检索候选是否相关，以及候选版本在给定日期是否适用。所有材料是虚构练习草案，不是已批准政策。请按展示的文本判断检索关系；不要替政策内容做业务批准，也不要推测未展示的信息。

## 操作

1. 独立阅读每个问题及其完整候选文档。候选顺序已打乱，BM25 分数和原始顺序已隐藏。
2. 先把空白的 `review-template.jsonl` 复制到仓库外的独立新文件，再编辑副本；保留原模板不变。不要改审核 ID、问题、候选 ID、候选顺序或条目数量。
3. 每个问题填写 `catalog_answerability`：`answerable_from_catalog`、`not_answerable_from_catalog`、`insufficient_query_context` 或 `uncertain`。在 `answerability_note` 简述依据。
4. 对每个候选分别填写 `relevance`：`directly_supports_answer`、`relevant_context_only`、`irrelevant` 或 `cannot_judge`。
5. 填写 `version_applicability`：有日期且文档有效期覆盖该日时选 `applies_at_policy_date`；有日期但未覆盖时选 `does_not_apply_at_policy_date`；问题没有核对日期时选 `not_applicable_no_policy_date`；信息不足时选 `cannot_judge`。按日期区间 `valid_from <= policy_as_of < valid_until` 判断，`valid_until=null` 表示没有已知结束日。
6. 为每个 case 填 `reviewer_alias`、UTC 格式 `reviewed_at`（例如 `2026-12-21T12:00:00Z`）和必要备注。无法判断时写明缺少什么。
7. 将填写后的副本单独交还操作者；不要发送 `operator-private/` 中的文件。

## 审核范围

- 判断“相关”时看候选是否对回答问题提供直接支持或必要上下文；仅共享几个词但不能帮助回答时选 `irrelevant`。
- 一个文档可以与问题相关，但其版本不适用于指定日期。相关性与版本适用性必须分开标注。
- 目录中没有足够依据时，可判为 `not_answerable_from_catalog`；缺少关键上下文（例如核对日期）时用 `insufficient_query_context`。
- 不打总分、不挑阈值、不选择检索方案，也不把本次判断转成训练标签。操作者会校验回传副本的字段和哈希血缘；通过校验仍不等于标签获批或已形成 qrels。
"""


def prepare(run_dir: Path, challenges_path: Path, knowledge_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir = outside_repository(output_dir, "review output directory")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing review output path: {output_dir}")
    manifest, result_rows, cases_by_id, docs_by_id = validate_run(run_dir, challenges_path, knowledge_path)
    run_dir = run_dir.expanduser().resolve()
    challenges_path = challenges_path.expanduser().resolve()
    knowledge_path = knowledge_path.expanduser().resolve()
    results_path = run_dir / "run-results.jsonl"
    run_manifest_path = run_dir / "run-manifest.json"

    secret = secrets.token_hex(32)
    packet_cases: list[dict[str, Any]] = []
    template_rows: list[dict[str, Any]] = []
    private_cases: list[dict[str, Any]] = []
    candidate_count = 0
    for source_case_id in sorted(cases_by_id):
        case = cases_by_id[source_case_id]
        result = next(row for row in result_rows if row.get("case_id") == source_case_id and row.get("mode") == "bm25_rag")
        review_case_id = review_token(secret, "case", source_case_id)
        raw_candidates = result["retrieved_documents"]
        shuffle_seed = int(hashlib.sha256(f"{secret}:{source_case_id}".encode("ascii")).hexdigest(), 16)
        shuffled = list(raw_candidates)
        random.Random(shuffle_seed).shuffle(shuffled)
        if len(shuffled) > 1 and [item["document_id"] for item in shuffled] == [item["document_id"] for item in raw_candidates]:
            shuffled = shuffled[1:] + shuffled[:1]
        packet_candidates: list[dict[str, Any]] = []
        template_candidates: list[dict[str, Any]] = []
        private_candidates: list[dict[str, Any]] = []
        for source_rank, candidate in enumerate(raw_candidates, start=1):
            doc_id = candidate["document_id"]
            private_candidates.append({
                "review_document_id": review_token(secret, "document", source_case_id, doc_id),
                "source_document_id": doc_id,
                "source_rank": source_rank,
                "bm25_score": candidate.get("score"),
            })
        private_by_doc = {item["source_document_id"]: item for item in private_candidates}
        for candidate in shuffled:
            doc_id = candidate["document_id"]
            review_document_id = private_by_doc[doc_id]["review_document_id"]
            packet_candidates.append({
                "review_document_id": review_document_id,
                "title": candidate["title"],
                "version": candidate["version"],
                "valid_from": candidate["valid_from"],
                "valid_until": candidate["valid_until"],
                "body": candidate["body"],
            })
            template_candidates.append({
                "review_document_id": review_document_id,
                "relevance": "",
                "version_applicability": "",
                "note": "",
            })
        packet_cases.append({
            "review_case_id": review_case_id,
            "policy_as_of": case.get("policy_as_of"),
            "context": case["context"],
            "question": case["question"],
            "candidates": packet_candidates,
        })
        template_rows.append({
            "review_case_id": review_case_id,
            "catalog_answerability": "",
            "answerability_note": "",
            "reviewer_alias": "",
            "reviewed_at": "",
            "candidate_judgments": template_candidates,
        })
        private_cases.append({
            "review_case_id": review_case_id,
            "source_case_id": source_case_id,
            "challenge_family_id": case.get("challenge_family_id"),
            "expected_document_ids": case.get("expected_document_ids"),
            "reference_assertions": case.get("reference_assertions"),
            "should_abstain": case.get("should_abstain"),
            "policy_as_of": case.get("policy_as_of"),
            "version_gate_reason": result.get("version_gate_reason"),
            "candidates": private_candidates,
        })
        candidate_count += len(packet_candidates)

    case_order_seed = int(hashlib.sha256(f"{secret}:case-order".encode("ascii")).hexdigest(), 16)
    aligned_rows = list(zip(packet_cases, template_rows, private_cases, strict=True))
    random.Random(case_order_seed).shuffle(aligned_rows)
    packet_cases = [item[0] for item in aligned_rows]
    template_rows = [item[1] for item in aligned_rows]
    private_cases = [item[2] for item in aligned_rows]

    output_dir.mkdir(parents=True, exist_ok=False)
    reviewer_dir = output_dir / "reviewer"
    private_dir = output_dir / "operator-private"
    reviewer_dir.mkdir(mode=0o700)
    private_dir.mkdir(mode=0o700)
    try:
        reviewer_dir.chmod(0o700)
        private_dir.chmod(0o700)
    except OSError:
        pass
    packet_path = reviewer_dir / "blind-packet.json"
    template_path = reviewer_dir / "review-template.jsonl"
    instructions_path = reviewer_dir / "instructions.md"
    packet = {
        "schema_version": PACKET_SCHEMA,
        "purpose": "manual_query_document_relevance_and_version_review",
        "review_status": "pending_human_review",
        "retrieval_method": "BM25; original score and candidate order are hidden",
        "top_k": manifest["retrieval"]["top_k"],
        "synthetic_only": True,
        "case_order_shuffled": True,
        "candidate_order_shuffled_per_case": True,
        "source_labels_hidden": True,
        "automatic_scoring": False,
        "training_eligible": False,
        "evaluation_eligible": False,
        "selection_eligible": False,
        "promotion_eligible": False,
        "cases": packet_cases,
    }
    write_json(packet_path, packet)
    write_jsonl(template_path, template_rows)
    with instructions_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(make_instructions())
        stream.write("\n")
    reviewer_manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "script_version": SCRIPT_VERSION,
        "purpose": "blind_manual_retrieval_relevance_review",
        "review_status": "pending_human_review",
        "case_count": len(packet_cases),
        "candidate_count": candidate_count,
        "retrieval_method": "BM25; scores hidden; candidate order shuffled per case",
        "case_order_shuffled": True,
        "candidate_order_shuffled_per_case": True,
        "source_labels_hidden": True,
        "top_k": manifest["retrieval"]["top_k"],
        "synthetic_only": True,
        "automatic_scoring": False,
        "training_eligible": False,
        "evaluation_eligible": False,
        "selection_eligible": False,
        "promotion_eligible": False,
        "files": {
            "blind-packet.json": sha256_file(packet_path),
            "review-template.jsonl": sha256_file(template_path),
            "instructions.md": sha256_file(instructions_path),
        },
    }
    reviewer_manifest_path = reviewer_dir / "manifest.json"
    write_json(reviewer_manifest_path, reviewer_manifest)
    private_key = {
        "schema_version": PRIVATE_KEY_SCHEMA,
        "purpose": "operator_only_mapping_and_unreviewed_source_labels",
        "randomization_secret": secret,
        "source_run_manifest_sha256": sha256_file(run_manifest_path),
        "source_run_results_sha256": sha256_file(results_path),
        "challenge_sha256": sha256_file(challenges_path),
        "knowledge_sha256": sha256_file(knowledge_path),
        "reviewer_packet_sha256": sha256_file(packet_path),
        "review_template_sha256": sha256_file(template_path),
        "cases": private_cases,
        "automatic_scoring": False,
        "training_eligible": False,
        "evaluation_eligible": False,
        "selection_eligible": False,
        "promotion_eligible": False,
    }
    private_key_path = private_dir / "review-key.json"
    write_json(private_key_path, private_key)
    private_manifest = {
        "schema_version": "rag-relevance-review-operator-manifest-v0.1",
        "reviewer_manifest_sha256": sha256_file(reviewer_manifest_path),
        "review_key_sha256": sha256_file(private_key_path),
        "source_run_manifest_sha256": sha256_file(run_manifest_path),
        "source_run_results_sha256": sha256_file(results_path),
        "challenge_sha256": sha256_file(challenges_path),
        "knowledge_sha256": sha256_file(knowledge_path),
        "automatic_scoring": False,
        "training_eligible": False,
        "evaluation_eligible": False,
        "selection_eligible": False,
        "promotion_eligible": False,
    }
    private_manifest_path = private_dir / "manifest.json"
    write_json(private_manifest_path, private_manifest)
    try:
        private_key_path.chmod(0o600)
        private_manifest_path.chmod(0o600)
    except OSError:
        pass
    return {
        "status": "blind_review_packet_prepared_pending_human_review",
        "output_dir": str(output_dir),
        "reviewer_packet": str(packet_path),
        "reviewer_template": str(template_path),
        "reviewer_instructions": str(instructions_path),
        "operator_private_key": str(private_key_path),
        "case_count": len(packet_cases),
        "candidate_count": candidate_count,
        "automatic_scoring": False,
        "training_eligible": False,
        "evaluation_eligible": False,
        "selection_eligible": False,
        "promotion_eligible": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--challenges", type=Path, required=True)
    parser.add_argument("--knowledge", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = prepare(args.run_dir, args.challenges, args.knowledge, args.output_dir)
    except (FileExistsError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
