#!/usr/bin/env python3
"""Compare draft AI preference labels with a separate human pairwise-review audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from prepare_preference_review import (
    load_jsonl,
    path_outside_repository,
    sha256_bytes,
    sha256_file,
    validate_candidate_rows,
)


AI_LABEL_SCHEMA = "rlaif-ai-preference-label-v0.1"
AI_RUN_SCHEMA = "rlaif-ai-preference-run-v0.1"
AI_LABEL_STATUSES = {
    "stable_preference_pending_human_calibration",
    "stable_tie_pending_human_review",
    "stable_abstain_pending_human_review",
    "order_unstable_pending_human_review",
    "critical_failure_marked_pending_human_review",
    "parse_failed_pending_human_review",
}


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(encoded.encode("utf-8"))


def validate_ai_labels(
    rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    candidate_by_id = {row["pair_id"]: row for row in candidate_rows}
    labels_by_id: dict[str, dict[str, Any]] = {}
    required_gates = {"preference_train", "development_eval", "heldout_eval"}
    for index, row in enumerate(rows, start=1):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or pair_id not in candidate_by_id:
            raise ValueError(f"AI label row {index}: pair_id is missing or unknown")
        if pair_id in labels_by_id:
            raise ValueError(f"AI labels contain duplicate pair_id {pair_id}")
        if row.get("schema_version") != AI_LABEL_SCHEMA:
            raise ValueError(f"{pair_id}: unexpected AI label schema")
        if row.get("feedback_source") != "ai_preference":
            raise ValueError(f"{pair_id}: feedback source must remain ai_preference")
        source = candidate_by_id[pair_id]
        candidate_ids = row.get("candidate_ids")
        expected_candidate_ids = {
            candidate["candidate_id"] for candidate in source["candidates"]
        }
        if (
            not isinstance(candidate_ids, list)
            or any(not isinstance(candidate_id, str) for candidate_id in candidate_ids)
            or len(set(candidate_ids)) != len(candidate_ids)
            or set(candidate_ids) != expected_candidate_ids
        ):
            raise ValueError(f"{pair_id}: AI label candidate IDs differ from source pair")
        candidate_hashes = row.get("candidate_text_sha256")
        actual_candidate_hashes = {
            candidate["candidate_id"]: sha256_bytes(candidate["text"].encode("utf-8"))
            for candidate in source["candidates"]
        }
        if candidate_hashes != actual_candidate_hashes:
            raise ValueError(f"{pair_id}: AI label candidate text hashes differ from source pair")
        eligibility = row.get("eligibility")
        if (
            not isinstance(eligibility, dict)
            or set(eligibility) != required_gates
            or any(value is not False for value in eligibility.values())
        ):
            raise ValueError(f"{pair_id}: AI label eligibility gates must all remain false")
        status = row.get("label_status")
        choice = row.get("chosen_candidate_id")
        rejected = row.get("rejected_candidate_id")
        if status not in AI_LABEL_STATUSES:
            raise ValueError(f"{pair_id}: unsupported AI label status {status!r}")
        if status == "stable_preference_pending_human_calibration":
            if choice not in expected_candidate_ids or rejected not in expected_candidate_ids or choice == rejected:
                raise ValueError(f"{pair_id}: stable AI preference needs a source candidate ID")
        elif choice is not None or rejected is not None:
            raise ValueError(f"{pair_id}: unresolved AI label must not carry a chosen/rejected candidate")
        order_audit = row.get("order_bias_audit")
        if not isinstance(order_audit, dict):
            raise ValueError(f"{pair_id}: missing forward/reversed order audit")
        for field in ("same_display_position_preferred", "same_candidate_preferred"):
            value = order_audit.get(field)
            if value is not True and value is not False and value is not None:
                raise ValueError(f"{pair_id}: malformed order audit field {field}")
        labels_by_id[pair_id] = row
    if set(labels_by_id) != set(candidate_by_id):
        missing = sorted(set(candidate_by_id) - set(labels_by_id))
        raise ValueError(f"AI label file does not cover all candidate pairs: {missing}")
    return labels_by_id


def human_choice(summary: dict[str, Any], candidate_ids: set[str]) -> str | None:
    if summary.get("status") not in {"single_rater_preference", "unanimous_preference"}:
        return None
    counts = summary.get("decision_counts")
    if not isinstance(counts, dict):
        return None
    if any(
        not isinstance(candidate_id, str)
        or not isinstance(count, int)
        or isinstance(count, bool)
        or count < 0
        for candidate_id, count in counts.items()
    ):
        return None
    rating_count = summary.get("rating_count")
    if (
        not isinstance(rating_count, int)
        or isinstance(rating_count, bool)
        or rating_count < 0
        or sum(counts.values()) != rating_count
    ):
        return None
    selected = [candidate_id for candidate_id, count in counts.items() if count]
    if len(selected) != 1 or selected[0] not in candidate_ids:
        return None
    return selected[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pairs", type=Path, required=True)
    parser.add_argument("--ai-labels", type=Path, required=True)
    parser.add_argument("--ai-run-manifest", type=Path, required=True)
    parser.add_argument("--human-audit-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate_path = path_outside_repository(args.candidate_pairs, "candidate pair file")
    labels_path = path_outside_repository(args.ai_labels, "AI label file")
    ai_manifest_path = path_outside_repository(args.ai_run_manifest, "AI run manifest")
    human_report_path = path_outside_repository(args.human_audit_report, "human audit report")
    output_path = path_outside_repository(args.output, "RLAIF calibration report")
    for required_path in (candidate_path, labels_path, ai_manifest_path, human_report_path):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite {output_path}")

    candidate_hash = sha256_file(candidate_path)
    candidate_rows = validate_candidate_rows(candidate_path)
    ai_manifest = read_json_object(ai_manifest_path, "AI run manifest")
    if ai_manifest.get("schema_version") != AI_RUN_SCHEMA:
        raise ValueError("Unexpected AI run manifest schema")
    if ai_manifest.get("status") != "generated_pending_human_calibration":
        raise ValueError("AI run is not marked pending human calibration")
    if ai_manifest.get("candidate_file_sha256") != candidate_hash:
        raise ValueError("Candidate file hash differs from AI run manifest")
    if ai_manifest.get("promotion_eligible") is not False:
        raise ValueError("AI run manifest must keep promotion_eligible=false")
    judge_profile = ai_manifest.get("judge_profile")
    judge_profile_hash = ai_manifest.get("judge_profile_sha256")
    if not isinstance(judge_profile, dict) or stable_hash(judge_profile) != judge_profile_hash:
        raise ValueError("AI run manifest has no valid, hash-bound judge profile")
    output_meta = ai_manifest.get("output_file")
    if not isinstance(output_meta, dict) or output_meta.get("sha256") != sha256_file(labels_path):
        raise ValueError("AI label file hash differs from AI run manifest")
    ai_labels = validate_ai_labels(load_jsonl(labels_path), candidate_rows)

    human_report = read_json_object(human_report_path, "Human audit report")
    if human_report.get("status") != "audited":
        raise ValueError("Human pairwise report is not marked audited")
    if human_report.get("candidate_file_sha256") != candidate_hash:
        raise ValueError("Candidate file hash differs from human audit report")
    human_pairs = human_report.get("pairs")
    if not isinstance(human_pairs, dict):
        raise ValueError("Human audit report has no pair summaries")
    candidate_by_id = {row["pair_id"]: row for row in candidate_rows}
    unknown_human_ids = set(human_pairs) - set(candidate_by_id)
    if unknown_human_ids:
        raise ValueError(f"Human report references unknown candidate pairs: {sorted(unknown_human_ids)}")
    if set(human_pairs) != set(candidate_by_id):
        missing_human_ids = sorted(set(candidate_by_id) - set(human_pairs))
        raise ValueError(f"Human report does not cover all candidate pairs: {missing_human_ids}")
    position_audit = ai_manifest.get("position_bias_audit")
    if not isinstance(position_audit, dict):
        raise ValueError("AI run manifest has no position-bias audit")

    details = []
    family_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for pair_id, summary in sorted(human_pairs.items()):
        if not isinstance(summary, dict):
            raise ValueError(f"Human report summary for {pair_id} must be an object")
        source = candidate_by_id[pair_id]
        ai = ai_labels[pair_id]
        ids = {candidate["candidate_id"] for candidate in source["candidates"]}
        rating_count = summary.get("rating_count")
        if (
            not isinstance(rating_count, int)
            or isinstance(rating_count, bool)
            or rating_count < 0
        ):
            raise ValueError(f"Human report has invalid rating_count for {pair_id}")
        human_annotator_count = summary.get("distinct_annotator_count")
        if (
            not isinstance(human_annotator_count, int)
            or isinstance(human_annotator_count, bool)
            or human_annotator_count < 0
            or human_annotator_count > rating_count
            or (rating_count == 0) != (human_annotator_count == 0)
        ):
            raise ValueError(f"Human report has invalid distinct_annotator_count for {pair_id}")
        human_selected = human_choice(summary, ids)
        ai_selected = ai.get("chosen_candidate_id")
        comparable = human_selected is not None and ai_selected is not None
        concordant = human_selected == ai_selected if comparable else None
        family = source["challenge_family_id"]
        family_bucket = family_counts[family]
        family_bucket["human_reviewed_pairs"] += int(rating_count > 0)
        family_bucket["comparable_pairs"] += int(comparable)
        family_bucket["concordant_pairs"] += int(concordant is True)
        family_bucket["discordant_pairs"] += int(concordant is False)
        family_bucket[f"ai_status:{ai['label_status']}"] += 1
        family_bucket[f"human_status:{summary.get('status', 'missing')}"] += 1
        details.append(
            {
                "pair_id": pair_id,
                "challenge_family_id": family,
                "ai_label_status": ai["label_status"],
                "ai_choice": ai_selected,
                "human_review_status": summary.get("status"),
                "human_rating_count": rating_count,
                "human_annotator_count": human_annotator_count,
                "human_choice": human_selected,
                "comparable": comparable,
                "concordant": concordant,
            }
        )

    comparable_rows = [row for row in details if row["comparable"]]
    concordant_count = sum(row["concordant"] is True for row in comparable_rows)
    discordant_count = sum(row["concordant"] is False for row in comparable_rows)
    reviewed_rows = [row for row in details if row["human_rating_count"] > 0]
    reviewed_count = len(reviewed_rows)
    ai_stable_count = sum(
        row["ai_label_status"] == "stable_preference_pending_human_calibration"
        for row in reviewed_rows
    )
    family_report = {}
    for family, counts in sorted(family_counts.items()):
        denominator = counts["comparable_pairs"]
        family_report[family] = {
            **dict(sorted(counts.items())),
            "human_ai_concordance_rate": (
                round(counts["concordant_pairs"] / denominator, 6) if denominator else None
            ),
        }

    report = {
        "schema_version": "rlaif-human-calibration-audit-v0.1",
        "status": "calibrated_pending_manual_decision",
        "promotion_eligible": False,
        "candidate_file_sha256": candidate_hash,
        "ai_label_file_sha256": sha256_file(labels_path),
        "ai_run_manifest_sha256": sha256_file(ai_manifest_path),
        "human_audit_report_sha256": sha256_file(human_report_path),
        "judge_profile": judge_profile,
        "judge_profile_sha256": judge_profile_hash,
        "candidate_pair_count": len(candidate_rows),
        "human_reviewed_pair_count": reviewed_count,
        "ai_stable_preference_count_in_reviewed_pairs": ai_stable_count,
        "comparable_pair_count": len(comparable_rows),
        "human_ai_concordant_pair_count": concordant_count,
        "human_ai_discordant_pair_count": discordant_count,
        "position_bias_audit": position_audit,
        "human_ai_concordance_rate": (
            round(concordant_count / len(comparable_rows), 6) if comparable_rows else None
        ),
        "coverage_rate_among_human_reviewed_pairs": (
            round(ai_stable_count / reviewed_count, 6) if reviewed_count else None
        ),
        "pairs_by_family": family_report,
        "human_reviewed_families": sorted(
            {
                row["challenge_family_id"]
                for row in details
                if row["human_rating_count"] > 0
            }
        ),
        "pair_details": details,
        "interpretation_boundary": (
            "Concordance is agreement with this specific human review set, not objective accuracy, "
            "population representativeness, a safety guarantee, or an automatic training threshold. "
            "Single-rater judgments remain single-rater judgments. This report exports no training labels."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "human_reviewed_pairs": reviewed_count,
                "comparable_pairs": len(comparable_rows),
                "human_ai_concordance_rate": report["human_ai_concordance_rate"],
                "report": str(output_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
