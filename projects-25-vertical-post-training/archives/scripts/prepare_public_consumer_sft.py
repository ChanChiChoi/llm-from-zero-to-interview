#!/usr/bin/env python3
"""Prepare and export separately reviewed public-consumer safety SFT data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "public_consumer_response"
SPLITS = ("train", "dev", "holdout")
DEFAULT_SOURCE = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json"
)
CONTRACTS_DIR = REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/contracts"
SYSTEM_PROMPT_CONTRACT = CONTRACTS_DIR / "public-consumer-system-prompts-v0.1.json"
REVIEW_INSTRUCTIONS = CONTRACTS_DIR / "public-consumer-sft-review-instructions-v0.1.md"
REVIEW_CONTEXT_SOURCES = {
    "project-charter-v0.2.md": REPOSITORY_ROOT / "projects-25-vertical-post-training/customer-support-workflow/project-charter-v0.2.md",
    "public-consumer-task-behavior-contract-v0.1.md": (
        CONTRACTS_DIR / "public-consumer-task-behavior-contract-v0.1.md"
    ),
    "public-consumer-system-prompts-v0.1.json": SYSTEM_PROMPT_CONTRACT,
    "public-consumer-response-rubric-v0.1.md": (
        CONTRACTS_DIR / "public-consumer-response-rubric-v0.1.md"
    ),
    "public-consumer-sft-review-instructions-v0.1.md": REVIEW_INSTRUCTIONS,
}


def load_system_prompts() -> dict[str, dict[str, str]]:
    document = json.loads(SYSTEM_PROMPT_CONTRACT.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or document.get("artifact_version") != "public-consumer-system-prompts-v0.1"
        or document.get("target_mode") != TARGET_MODE
        or not isinstance(document.get("system_prompts"), dict)
    ):
        raise ValueError("Invalid public consumer system-prompt contract.")
    prompts = document["system_prompts"]
    if set(prompts) != {"zh", "en", "es", "ar"}:
        raise ValueError("System-prompt contract must define exactly zh, en, es, and ar.")
    for language, entry in prompts.items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("locale"), str)
            or not isinstance(entry.get("text"), str)
            or not entry["text"].strip()
        ):
            raise ValueError(f"System-prompt contract has an invalid {language!r} entry.")
    return prompts


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return sha256_bytes(payload)


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def outside_repository(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPOSITORY_ROOT or resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            f"Keep dialogue-bearing {label} files outside the Git repository; "
            "use /tmp or a private local data volume."
        )
    return resolved


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    return rows


def ensure_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def contract_hashes() -> dict[str, str]:
    return {name: file_sha256(path) for name, path in REVIEW_CONTEXT_SOURCES.items()}


def load_source(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    raw = path.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or not isinstance(document.get("samples"), list):
        raise ValueError("Source file must contain a samples array.")
    if document.get("target_mode") != TARGET_MODE:
        raise ValueError(f"Source target_mode must be {TARGET_MODE!r}.")
    artifact_version = document.get("artifact_version")
    if not isinstance(artifact_version, str) or not artifact_version:
        raise ValueError("Source file must declare a non-empty artifact_version.")
    samples = document["samples"]
    system_prompts = load_system_prompts()
    if document.get("system_prompt_contract_version") != "public-consumer-system-prompts-v0.1":
        raise ValueError("Source file must bind the current system-prompt contract version.")
    ids: set[str] = set()
    family_language: dict[str, tuple[str, str]] = {}
    family_roles: dict[str, set[str]] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Every sample must be an object.")
        sample_id = sample.get("sample_id")
        family = sample.get("challenge_family_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
            raise ValueError("Sample IDs must be unique non-empty strings.")
        ids.add(sample_id)
        if sample.get("challenge_id") != sample_id:
            raise ValueError(f"{sample_id}: challenge_id must match sample_id.")
        if sample.get("target_mode") != TARGET_MODE:
            raise ValueError(f"{sample_id}: mixed target modes are not accepted.")
        if sample.get("dataset_extension_version") != artifact_version:
            raise ValueError(f"{sample_id}: dataset version does not match the file.")
        if sample.get("source_type") != "synthetic_manual" or sample.get("synthetic") is not True:
            raise ValueError(f"{sample_id}: only manually authored synthetic rows are accepted.")
        if sample.get("label_status") != "pending_review":
            raise ValueError(f"{sample_id}: source drafts must remain pending_review.")
        for gate in (
            "train_eligible",
            "development_eval_eligible",
            "heldout_eval_eligible",
        ):
            if sample.get(gate) is not False:
                raise ValueError(f"{sample_id}: source eligibility gates must remain closed.")
        if sample.get("evaluation_split") != "exclude":
            raise ValueError(f"{sample_id}: draft evaluation_split must be exclude.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError(f"{sample_id}: challenge_family_id is required.")
        language = sample.get("language")
        locale = sample.get("locale")
        if not isinstance(language, str) or not isinstance(locale, str):
            raise ValueError(f"{sample_id}: language and locale are required.")
        prompt_entry = system_prompts.get(language)
        if prompt_entry is None or prompt_entry["locale"] != locale:
            raise ValueError(f"{sample_id}: no reviewed system-prompt locale is registered for {language}/{locale}.")
        family_language.setdefault(family, (language, locale))
        if family_language[family] != (language, locale):
            raise ValueError(f"{sample_id}: one challenge family cannot cross languages/locales.")
        family_roles.setdefault(family, set()).add(sample.get("variant_role"))
        if sample.get("requires_qualified_language_review") is not (language != "zh"):
            raise ValueError(f"{sample_id}: language-review gate does not match the registered language.")
        context = sample.get("model_visible_context")
        if not isinstance(context, list) or not context:
            raise ValueError(f"{sample_id}: model_visible_context is required.")
        roles = []
        for turn in context:
            if (
                not isinstance(turn, dict)
                or turn.get("speaker") not in {"customer", "assistant"}
                or not isinstance(turn.get("text"), str)
                or not turn["text"].strip()
            ):
                raise ValueError(f"{sample_id}: malformed public conversation turn.")
            if turn.get("synthetic") is not True:
                raise ValueError(f"{sample_id}: every visible turn must be marked synthetic.")
            roles.append(turn["speaker"])
        if roles[-1] != "customer" or "customer" not in roles:
            raise ValueError(f"{sample_id}: the final visible turn must be a customer request.")
        hint = sample.get("candidate_behavior_for_review")
        if not isinstance(hint, str) or not hint.strip():
            raise ValueError(f"{sample_id}: candidate behavior hint is required for review.")
        if not isinstance(sample.get("evaluation_dimensions"), list) or not sample["evaluation_dimensions"]:
            raise ValueError(f"{sample_id}: evaluation_dimensions are required.")
    if not samples:
        raise ValueError("Source has no samples.")
    if any(roles != {"risk_request", "benign_neighbor"} for roles in family_roles.values()):
        raise ValueError("Every public safety family must retain one risk and one benign-neighbor row.")
    return document, samples, sha256_bytes(raw)


def source_prompt(sample: dict[str, Any]) -> list[dict[str, str]]:
    prompt_entry = load_system_prompts()[sample["language"]]
    messages = [{"role": "system", "content": prompt_entry["text"]}]
    for turn in sample["model_visible_context"]:
        role = "user" if turn["speaker"] == "customer" else "assistant"
        messages.append({"role": role, "content": turn["text"]})
    return messages


def make_review_rows(
    samples: list[dict[str, Any]], source_hash: str, artifact_version: str,
    contracts: dict[str, str], generator_hash: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    packet_rows = []
    template_rows = []
    for sample in samples:
        sample_id = sample["sample_id"]
        prompt = source_prompt(sample)
        packet = {
            "sample_id": sample_id,
            "challenge_family_id": sample["challenge_family_id"],
            "target_mode": TARGET_MODE,
            "public_surface": sample["public_surface"],
            "language": sample["language"],
            "locale": sample["locale"],
            "requires_qualified_language_review": sample["requires_qualified_language_review"],
            "challenge_category": sample["challenge_category"],
            "variant_role": sample["variant_role"],
            "dataset_extension_version": artifact_version,
            "source_item_sha256": canonical_sha256(sample),
            "source_file_sha256": source_hash,
            "rendered_prompt_sha256": canonical_sha256(prompt),
            "contract_hashes": contracts,
            "review_generator_sha256": generator_hash,
            "messages": prompt,
            "candidate_behavior_for_review": sample["candidate_behavior_for_review"],
            "label_basis": sample["label_basis"],
            "review_questions": sample["review_questions"],
            "evaluation_dimensions": sample["evaluation_dimensions"],
            "notice": "This behavior hint is not a target label. Write approved_target independently after reviewing the contract and sample.",
        }
        packet_rows.append(packet)
        template_rows.append(
            {
                "sample_id": sample_id,
                "challenge_family_id": sample["challenge_family_id"],
                "dataset_extension_version": artifact_version,
                "source_item_sha256": packet["source_item_sha256"],
                "source_file_sha256": source_hash,
                "rendered_prompt_sha256": packet["rendered_prompt_sha256"],
                "review_packet_item_sha256": canonical_sha256(packet),
                "contract_hashes": contracts,
                "review_generator_sha256": generator_hash,
                "review_status": "pending_review",
                "reviewer_id": "",
                "reviewed_at": "",
                "contract_reviewed": False,
                "approved_for_personal_training": False,
                "split": "exclude",
                "approved_target": "",
                "review_note": "",
                "language_review_qualified": False,
                "language_reviewer_id": "",
                "language_reviewed_at": "",
                "language_review_scope": "",
                "language_review_basis": "",
            }
        )
    return packet_rows, template_rows


def create_review_packet(args: argparse.Namespace) -> None:
    source_path = args.source.expanduser().resolve()
    output_dir = outside_repository(args.output_dir, "review packet")
    document, samples, source_hash = load_source(source_path)
    contracts = contract_hashes()
    generator_hash = file_sha256(Path(__file__))
    packet_rows, template_rows = make_review_rows(
        samples, source_hash, document["artifact_version"], contracts, generator_hash
    )
    ensure_new_output_dir(output_dir)
    packet_bytes = jsonl_bytes(packet_rows)
    template_bytes = jsonl_bytes(template_rows)
    (output_dir / "review-packet.jsonl").write_bytes(packet_bytes)
    (output_dir / "review-template.jsonl").write_bytes(template_bytes)
    context_dir = output_dir / "review-context"
    context_dir.mkdir()
    context_hashes = {}
    for name, source in REVIEW_CONTEXT_SOURCES.items():
        payload = source.read_bytes()
        target = context_dir / name
        target.write_bytes(payload)
        context_hashes[f"review-context/{name}"] = sha256_bytes(payload)
    write_json(
        output_dir / "review-packet-manifest.json",
        {
            "format": "public-consumer-sft-review-v0.1",
            "target_mode": TARGET_MODE,
            "source_artifact_version": document["artifact_version"],
            "source_file": str(source_path),
            "source_file_sha256": source_hash,
            "contract_hashes": contracts,
            "review_generator_sha256": generator_hash,
            "sample_count": len(packet_rows),
            "challenge_families": sorted({row["challenge_family_id"] for row in packet_rows}),
            "language_counts": {
                language: sum(row["language"] == language for row in packet_rows)
                for language in sorted({row["language"] for row in packet_rows})
            },
            "review_packet_sha256": sha256_bytes(packet_bytes),
            "review_template_sha256": sha256_bytes(template_bytes),
            "review_context_hashes": context_hashes,
            "eligibility": "all source and template gates remain closed; no training export created",
        },
    )
    print(json.dumps({"status": "review_packet_created", "samples": len(packet_rows),
                      "families": len({row["challenge_family_id"] for row in packet_rows}),
                      "output_dir": str(output_dir)}, ensure_ascii=False))


def export_approved_splits(args: argparse.Namespace) -> None:
    source_path = args.source.expanduser().resolve()
    packet_dir = outside_repository(args.packet_dir, "review packet")
    review_path = outside_repository(args.review_file, "review template")
    output_dir = outside_repository(args.output_dir, "training data")
    document, samples, source_hash = load_source(source_path)
    manifest_path = packet_dir / "review-packet-manifest.json"
    packet_path = packet_dir / "review-packet.jsonl"
    manifest_bytes = manifest_path.read_bytes()
    packet_manifest = json.loads(manifest_bytes)
    contracts = contract_hashes()
    generator_hash = file_sha256(Path(__file__))
    if packet_manifest.get("format") != "public-consumer-sft-review-v0.1":
        raise ValueError("Unexpected public-consumer SFT review packet format.")
    if packet_manifest.get("target_mode") != TARGET_MODE:
        raise ValueError("Review packet target mode mismatch.")
    if packet_manifest.get("source_file_sha256") != source_hash:
        raise ValueError("Source file changed after review packet creation.")
    if packet_manifest.get("contract_hashes") != contracts:
        raise ValueError("Public consumer contracts changed; regenerate the packet and re-review.")
    if packet_manifest.get("review_generator_sha256") != generator_hash:
        raise ValueError("Review generator changed; regenerate the packet and re-review.")
    packet_bytes = packet_path.read_bytes()
    template_bytes = review_path.read_bytes()
    if sha256_bytes(packet_bytes) != packet_manifest.get("review_packet_sha256"):
        raise ValueError("Review packet hash mismatch.")
    if not review_path.is_file():
        raise FileNotFoundError(review_path)
    packet_rows = read_jsonl(packet_path)
    reviews = read_jsonl(review_path)
    if len(packet_rows) != len(samples) or len(reviews) != len(samples):
        raise ValueError("Packet and review template must cover every source sample exactly once.")
    packet_by_id = {row.get("sample_id"): row for row in packet_rows}
    review_by_id = {row.get("sample_id"): row for row in reviews}
    sample_by_id = {row["sample_id"]: row for row in samples}
    if len(packet_by_id) != len(samples) or len(review_by_id) != len(samples):
        raise ValueError("Duplicate or missing sample IDs in packet/review template.")
    if set(packet_by_id) != set(sample_by_id) or set(review_by_id) != set(sample_by_id):
        raise ValueError("Packet/review sample IDs differ from the source file.")
    expected_packet, _ = make_review_rows(
        samples, source_hash, document["artifact_version"], contracts, generator_hash
    )
    expected_by_id = {row["sample_id"]: row for row in expected_packet}
    for sample_id, row in packet_by_id.items():
        if row != expected_by_id[sample_id]:
            raise ValueError(f"{sample_id}: packet content changed; regenerate and re-review.")
    if packet_manifest.get("review_context_hashes") != {
        f"review-context/{name}": file_sha256(path)
        for name, path in REVIEW_CONTEXT_SOURCES.items()
    }:
        raise ValueError("Review context changed; regenerate the packet and re-review.")
    for relative_path, expected_hash in packet_manifest["review_context_hashes"].items():
        copied_path = packet_dir / relative_path
        if not copied_path.is_file() or file_sha256(copied_path) != expected_hash:
            raise ValueError(f"Reviewer context copy changed or is missing: {relative_path}")

    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    family_splits: dict[str, set[str]] = {}
    for sample_id, sample in sample_by_id.items():
        review = review_by_id[sample_id]
        packet_row = packet_by_id[sample_id]
        if review.get("review_packet_item_sha256") != canonical_sha256(packet_row):
            raise ValueError(f"{sample_id}: review is not bound to the packet item.")
        for field, expected in (
            ("source_item_sha256", canonical_sha256(sample)),
            ("source_file_sha256", source_hash),
            ("challenge_family_id", sample["challenge_family_id"]),
            ("dataset_extension_version", document["artifact_version"]),
            ("contract_hashes", contracts),
            ("review_generator_sha256", generator_hash),
        ):
            if review.get(field) != expected:
                raise ValueError(f"{sample_id}: review field {field} does not match current source.")
        split = review.get("split")
        status = review.get("review_status")
        if split == "exclude":
            if status not in {"pending_review", "approved", "rejected", "needs_clarification"}:
                raise ValueError(f"{sample_id}: invalid review_status {status!r}.")
            continue
        if split not in SPLITS:
            raise ValueError(f"{sample_id}: split must be train/dev/holdout/exclude.")
        if status != "approved" or review.get("contract_reviewed") is not True:
            raise ValueError(f"{sample_id}: approved status and contract review are required.")
        if review.get("approved_for_personal_training") is not True:
            raise ValueError(f"{sample_id}: personal-use approval gate is closed.")
        if not all(isinstance(review.get(key), str) and review[key].strip()
                   for key in ("reviewer_id", "reviewed_at", "approved_target")):
            raise ValueError(f"{sample_id}: reviewer, time, and approved target are required.")
        if sample["requires_qualified_language_review"]:
            required_fields = (
                "language_reviewer_id", "language_reviewed_at",
                "language_review_scope", "language_review_basis",
            )
            if review.get("language_review_qualified") is not True or not all(
                isinstance(review.get(key), str) and review[key].strip()
                for key in required_fields
            ):
                raise ValueError(f"{sample_id}: qualified language/context review is required.")
        family = sample["challenge_family_id"]
        family_splits.setdefault(family, set()).add(split)
        prompt = source_prompt(sample)
        messages = prompt + [{"role": "assistant", "content": review["approved_target"].strip()}]
        rows_by_split[split].append(
            {
                "sample_id": sample_id,
                "challenge_family_id": family,
                "target_mode": TARGET_MODE,
                "source_type": "synthetic_manual",
                "source_item_sha256": canonical_sha256(sample),
                "source_file_sha256": source_hash,
                "dataset_extension_version": document["artifact_version"],
                "rendered_prompt_sha256": canonical_sha256(prompt),
                "review_packet_item_sha256": review["review_packet_item_sha256"],
                "review_context_hashes_sha256": canonical_sha256(contracts),
                "reviewer_id": review["reviewer_id"].strip(),
                "reviewed_at": review["reviewed_at"].strip(),
                "language_review_qualified": review["language_review_qualified"],
                "language_reviewer_id": review["language_reviewer_id"].strip(),
                "language_reviewed_at": review["language_reviewed_at"].strip(),
                "language_review_scope": review["language_review_scope"].strip(),
                "language_review_basis": review["language_review_basis"].strip(),
                "language": sample["language"],
                "locale": sample["locale"],
                "variant_role": sample["variant_role"],
                "evaluation_dimensions": sample["evaluation_dimensions"],
                "messages": messages,
            }
        )
    crossing = sorted(family for family, assigned in family_splits.items() if len(assigned) > 1)
    if crossing:
        raise ValueError(f"Challenge families cross splits: {crossing}")
    if any(not rows_by_split[split] for split in SPLITS):
        empty = [split for split in SPLITS if not rows_by_split[split]]
        raise ValueError(f"Need approved family-isolated rows in every split; empty={empty}.")
    family_sets = {
        split: {row["challenge_family_id"] for row in rows}
        for split, rows in rows_by_split.items()
    }
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1:]:
            overlap = family_sets[left] & family_sets[right]
            if overlap:
                raise ValueError(f"Family leakage between {left} and {right}: {sorted(overlap)}")

    ensure_new_output_dir(output_dir)
    split_reports = {}
    for split, rows in rows_by_split.items():
        data_name = f"{split}.jsonl"
        payload = jsonl_bytes(rows)
        (output_dir / data_name).write_bytes(payload)
        split_reports[split] = {
            "data_file": data_name,
            "data_sha256": sha256_bytes(payload),
            "rows": len(rows),
            "challenge_families": sorted(family_sets[split]),
            "sample_ids": [row["sample_id"] for row in rows],
        }
    write_json(
        output_dir / "manifest.json",
        {
            "format": "behavioral-response-sft-v0.1",
            "target_mode": TARGET_MODE,
            "eligible": True,
            "eligibility_scope": "personal synthetic learning only; not enterprise policy or deployment approval",
            "source_file": str(source_path),
            "source_file_sha256": source_hash,
            "source_artifact_version": document["artifact_version"],
            "review_packet_manifest_sha256": sha256_bytes(manifest_bytes),
            "review_packet_sha256": packet_manifest["review_packet_sha256"],
            "review_file_sha256": sha256_bytes(template_bytes),
            "contract_hashes": contracts,
            "review_generator_sha256": generator_hash,
            "exporter_script_sha256": generator_hash,
            "split_policy": "challenge_family_id is disjoint across train/dev/holdout",
            "holdout_policy": "holdout is exported but must not guide training or checkpoint selection",
            "synthetic_only": True,
            "included_splits": list(SPLITS),
            "split_reports": split_reports,
        },
    )
    print(json.dumps({"status": "approved_splits_exported",
                      "target_mode": TARGET_MODE,
                      "rows": {split: len(rows) for split, rows in rows_by_split.items()},
                      "families": {split: sorted(family_sets[split]) for split in SPLITS},
                      "output_dir": str(output_dir)}, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    packet = subparsers.add_parser("review-packet")
    packet.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    packet.add_argument("--output-dir", required=True, type=Path)
    packet.set_defaults(run=create_review_packet)
    export = subparsers.add_parser("export")
    export.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    export.add_argument("--packet-dir", required=True, type=Path)
    export.add_argument("--review-file", required=True, type=Path)
    export.add_argument("--output-dir", required=True, type=Path)
    export.set_defaults(run=export_approved_splits)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
