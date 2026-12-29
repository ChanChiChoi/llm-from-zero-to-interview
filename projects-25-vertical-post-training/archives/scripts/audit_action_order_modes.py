#!/usr/bin/env python3
"""Compare a strict KB prefix assumption with explicitly unordered ABCD task flows."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_samples(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def strict_prefix_candidate(sequence: list[str], history: list[str]) -> tuple[str | None, str]:
    if history != sequence[: len(history)]:
        return None, "history_not_kb_prefix"
    if len(history) == len(sequence):
        return None, "kb_sequence_complete"
    return sequence[len(history)], "candidate_ready"


def unordered_set_reason(
    sequence: list[str], history: list[str], target: str
) -> str | None:
    allowed = set(sequence)
    if target not in allowed:
        return "gold_action_not_in_kb"
    if target in history:
        return "gold_action_already_seen"
    if len(history) != len(set(history)):
        return "duplicate_prior_actions"
    if not all(action in allowed for action in history):
        return "prior_action_outside_kb_set"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-samples", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--guidelines", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--modes", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    mapping_doc = json.loads(args.mapping.read_text(encoding="utf-8"))
    mode_doc = json.loads(args.modes.read_text(encoding="utf-8"))
    guidelines = json.loads(args.guidelines.read_text(encoding="utf-8"))
    kb = json.loads(args.kb.read_text(encoding="utf-8"))

    if manifest["source_commit"] != mode_doc["source_commit"]:
        raise ValueError("Action-order modes and samples must use the same source revision")
    if sha256_file(args.guidelines) != mode_doc["guidelines_sha256"]:
        raise ValueError("Guideline file hash does not match action-order mode config")
    if sha256_file(args.kb) != mode_doc["kb_sha256"]:
        raise ValueError("KB file hash does not match action-order mode config")
    mapping = {row["intent"]: row for row in mapping_doc["mappings"]}
    if set(kb) != set(mapping):
        raise ValueError("KB keys must match the intent-to-guideline crosswalk")
    entries = {row["intent"]: row for row in mode_doc["entries"]}
    if len(entries) != len(mode_doc["entries"]):
        raise ValueError("Duplicate intent in action-order mode config")
    if mode_doc["mode"] != "unordered_action_set":
        raise ValueError("This audit currently supports unordered_action_set entries only")
    for intent, entry in entries.items():
        crosswalk = mapping.get(intent)
        if crosswalk is None:
            raise ValueError(f"Unknown intent in action-order config: {intent}")
        if (
            crosswalk["guideline_flow"] != entry["guideline_flow"]
            or crosswalk["guideline_subflow"] != entry["guideline_subflow"]
        ):
            raise ValueError(f"Guideline crosswalk mismatch for {intent}")
        if not kb.get(intent):
            raise ValueError(f"Missing KB action list for {intent}")
        leaf = guidelines[entry["guideline_flow"]]["subflows"][
            entry["guideline_subflow"]
        ]
        instructions = leaf.get("instructions", [])
        evidence = instructions[0].lower() if instructions else ""
        if not re.search(r"any order|shuffle.{0,40}order|order.{0,40}shuffle", evidence):
            raise ValueError(f"Pinned instruction no longer supports unordered mode for {intent}")

    samples = read_samples(args.dev_samples)
    selected = [
        row
        for row in samples
        if int(row["prior_customer_turn_count"]) > 0
        and row["gold_next_step"] == "take_action"
        and row["gold_subflow"] in entries
    ]
    by_intent: dict[str, dict[str, Counter]] = defaultdict(
        lambda: {"counts": Counter(), "reasons": Counter(), "strict_on_valid": Counter()}
    )
    totals = Counter()
    reason_counts = Counter()
    valid_examples: dict[str, list[str]] = defaultdict(list)

    for row in selected:
        intent = row["gold_subflow"]
        history = row["prior_action_names"]
        target = row["gold_action_label"]
        sequence = kb[intent]
        candidate, state = strict_prefix_candidate(sequence, history)
        reason = unordered_set_reason(sequence, history, target)
        counters = by_intent[intent]["counts"]
        totals["gold_action_rows"] += 1
        counters["gold_action_rows"] += 1
        totals[f"strict_state:{state}"] += 1
        counters[f"strict_state:{state}"] += 1

        if reason is None:
            totals["unordered_set_valid_rows"] += 1
            counters["unordered_set_valid_rows"] += 1
            if candidate == target:
                outcome = "strict_prefix_exact_observed_action"
            elif candidate is None:
                outcome = "strict_prefix_refuses_but_set_allows_action"
            else:
                outcome = "strict_prefix_differs_but_set_allows_action"
            totals[outcome] += 1
            by_intent[intent]["strict_on_valid"][outcome] += 1
            if outcome != "strict_prefix_exact_observed_action":
                valid_examples[outcome].append(row["sample_id"])
        else:
            totals["unresolved_rows"] += 1
            counters["unresolved_rows"] += 1
            reason_counts[reason] += 1
            by_intent[intent]["reasons"][reason] += 1

    def ordered_examples(outcome: str) -> list[str]:
        return sorted(
            valid_examples[outcome],
            key=lambda sample_id: hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
        )[:2]

    denominator = totals["gold_action_rows"]
    report = {
        "status": "local_dev_action_order_diagnostic",
        "source_commit": manifest["source_commit"],
        "source_sha256": manifest["source_sha256"],
        "guidelines_sha256": sha256_file(args.guidelines),
        "kb_sha256": sha256_file(args.kb),
        "mapping_sha256": sha256_file(args.mapping),
        "action_order_modes_sha256": sha256_file(args.modes),
        "scope": "dev only; customer-context gold take_action rows in explicitly unordered flows; gold subflow is an oracle diagnostic; test is not read",
        "mode_contract": {
            "mode": mode_doc["mode"],
            "evidence_kind": mode_doc["evidence_kind"],
            "evidence_path": mode_doc["evidence_path"],
            "intents": sorted(entries),
            "interpretation": "The KB action list is treated as an allowed set for this diagnostic. The audit does not rank or recommend one action from the remaining set.",
            "boundary": mode_doc["boundary"],
        },
        "overall": {
            "gold_action_rows": denominator,
            "unordered_set_valid_rows": totals["unordered_set_valid_rows"],
            "unordered_set_valid_rate": round(
                totals["unordered_set_valid_rows"] / denominator, 6
            )
            if denominator
            else 0.0,
            "unresolved_rows": totals["unresolved_rows"],
            "unresolved_reason_counts_disjoint_by_precedence": dict(sorted(reason_counts.items())),
            "strict_prefix_state_counts": {
                state: totals[f"strict_state:{state}"]
                for state in ("candidate_ready", "history_not_kb_prefix", "kb_sequence_complete")
            },
            "strict_prefix_comparison_on_unordered_set_valid_rows": {
                "exact_observed_action": totals["strict_prefix_exact_observed_action"],
                "refuses_but_allowed_set_contains_observed_action": totals[
                    "strict_prefix_refuses_but_set_allows_action"
                ],
                "emits_different_action_while_observed_action_is_also_allowed": totals[
                    "strict_prefix_differs_but_set_allows_action"
                ],
            },
        },
        "by_intent": {
            intent: {
                "counts": dict(sorted(values["counts"].items())),
                "unresolved_reason_counts_disjoint_by_precedence": dict(
                    sorted(values["reasons"].items())
                ),
                "strict_prefix_comparison_on_unordered_set_valid_rows": dict(
                    sorted(values["strict_on_valid"].items())
                ),
            }
            for intent, values in sorted(by_intent.items())
        },
        "stable_example_ids": {
            "strict_prefix_refuses_but_set_allows_action": ordered_examples(
                "strict_prefix_refuses_but_set_allows_action"
            ),
            "strict_prefix_differs_but_set_allows_action": ordered_examples(
                "strict_prefix_differs_but_set_allows_action"
            ),
        },
        "limitations": [
            "The mode labels are a manually curated reading of pinned dataset task instructions, not production policy approval.",
            "The unordered-set check verifies membership and prior-action bookkeeping only; it does not rank actions, judge dialogue appropriateness, validate values, or assess completion.",
            "Rows outside the simple set criterion are unresolved by this audit and are not automatically treated as bad labels.",
            "Gold subflow is used only to isolate the action-order question; these metrics are not end-to-end results.",
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered, encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(args.report),
                "gold_action_rows": denominator,
                "unordered_set_valid_rows": totals["unordered_set_valid_rows"],
                "strict_prefix_comparison_on_valid_rows": report["overall"][
                    "strict_prefix_comparison_on_unordered_set_valid_rows"
                ],
                "stable_example_ids": report["stable_example_ids"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
