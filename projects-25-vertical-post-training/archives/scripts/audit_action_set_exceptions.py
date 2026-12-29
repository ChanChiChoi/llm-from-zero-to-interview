#!/usr/bin/env python3
"""Audit action events that do not fit the four explicitly unordered ABCD flows."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


BUTTON_TO_ACTION = {
    "Try Again": "try-again",
    "Log Out/In": "log-out-in",
    "Enter Details": "enter-details",
    "Make Purchase": "make-purchase",
    "Notify Internal Team": "notify-team",
    "Instructions": "instructions",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_ids(sample_ids: set[str], limit: int = 2) -> list[str]:
    return sorted(
        sample_ids,
        key=lambda sample_id: hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
    )[:limit]


def classify_exception(sequence: list[str], history: list[str], target: str) -> str:
    allowed = set(sequence)
    if target not in allowed:
        return "gold_action_not_in_flow_set"
    if target in history:
        return "gold_action_already_seen"
    if len(history) != len(set(history)):
        return "duplicate_prior_actions"
    if not all(action in allowed for action in history):
        return "prior_action_outside_flow_set"
    return "set_valid"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-samples", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--guidelines", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--modes", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    mapping_doc = json.loads(args.mapping.read_text(encoding="utf-8"))
    mode_doc = json.loads(args.modes.read_text(encoding="utf-8"))
    guidelines = json.loads(args.guidelines.read_text(encoding="utf-8"))
    kb = json.loads(args.kb.read_text(encoding="utf-8"))
    ontology = json.loads(args.ontology.read_text(encoding="utf-8"))

    if manifest["source_commit"] != mode_doc["source_commit"]:
        raise ValueError("Action-order modes and samples must use the same source revision")
    dev_metadata = manifest["split_reports"]["dev"]
    if args.dev_samples.name != dev_metadata["file"]:
        raise ValueError("The supplied sample file is not the dev file recorded by the manifest")
    if args.dev_samples.stat().st_size != dev_metadata["file_bytes"]:
        raise ValueError("The supplied dev sample file size does not match the manifest")
    if sha256_file(args.guidelines) != mode_doc["guidelines_sha256"]:
        raise ValueError("Guideline file hash does not match action-order mode config")
    if sha256_file(args.kb) != mode_doc["kb_sha256"]:
        raise ValueError("KB file hash does not match action-order mode config")
    if mapping_doc["source_commit"] != manifest["source_commit"]:
        raise ValueError("Intent crosswalk and samples must use the same source revision")
    if mapping_doc.get("ontology_sha256") != sha256_file(args.ontology):
        raise ValueError("Ontology file hash does not match intent crosswalk")

    mapping = {row["intent"]: row for row in mapping_doc["mappings"]}
    entries = {row["intent"]: row for row in mode_doc["entries"]}
    if len(entries) != len(mode_doc["entries"]):
        raise ValueError("Duplicate intent in action-order mode config")
    if len(mapping) != len(mapping_doc["mappings"]):
        raise ValueError("Duplicate intent in intent-to-guideline crosswalk")
    if mode_doc.get("mode") != "unordered_action_set":
        raise ValueError("This audit only covers explicitly unordered action sets")
    if set(kb) != set(mapping):
        raise ValueError("KB keys must match the intent-to-guideline crosswalk")

    guideline_sets: dict[str, set[str]] = {}
    for intent, entry in entries.items():
        crosswalk = mapping.get(intent)
        if crosswalk is None or (
            crosswalk["guideline_flow"] != entry["guideline_flow"]
            or crosswalk["guideline_subflow"] != entry["guideline_subflow"]
        ):
            raise ValueError(f"Guideline crosswalk mismatch for {intent}")
        leaf = guidelines[entry["guideline_flow"]]["subflows"][entry["guideline_subflow"]]
        try:
            guideline_actions = {
                BUTTON_TO_ACTION[action["button"]] for action in leaf.get("actions", [])
            }
        except KeyError as error:
            raise ValueError(f"No button-to-action mapping for {error.args[0]!r}") from error
        if guideline_actions != set(kb[intent]):
            raise ValueError(
                f"Guideline action buttons and KB action set differ for {intent}"
            )
        guideline_sets[intent] = guideline_actions

    action_to_type = {
        action: action_type
        for action_type, actions in ontology["actions"].items()
        for action in actions
    }
    all_kb_intents: dict[str, set[str]] = defaultdict(set)
    for intent, actions in kb.items():
        for action in actions:
            all_kb_intents[action].add(intent)

    selected = []
    with gzip.open(args.dev_samples, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (
                int(row["prior_customer_turn_count"]) > 0
                and row["gold_next_step"] == "take_action"
                and row["gold_subflow"] in entries
            ):
                selected.append(row)

    reason_counts: Counter[str] = Counter()
    independent_flags: Counter[str] = Counter()
    by_intent: dict[str, Counter[str]] = defaultdict(Counter)
    target_outside: dict[tuple[str, str], set[str]] = defaultdict(set)
    prior_outside: dict[tuple[str, str], set[str]] = defaultdict(set)
    prior_occurrences: Counter[tuple[str, str]] = Counter()
    target_outside_type_counts: Counter[str] = Counter()
    prior_outside_type_occurrences: Counter[str] = Counter()
    repeat_examples: dict[str, set[str]] = defaultdict(set)
    unresolved_ids: set[str] = set()
    outside_action_occurrences = 0
    outside_history_rows: set[str] = set()

    for row in selected:
        intent = row["gold_subflow"]
        sequence = kb[intent]
        allowed = set(sequence)
        history = row["prior_action_names"]
        target = row["gold_action_label"]
        sample_id = row["sample_id"]
        if any(action not in action_to_type for action in [target, *history]):
            raise ValueError("A selected target or prior action is missing from the ontology")

        target_out = target not in allowed
        history_out = any(action not in allowed for action in history)
        target_seen = target in history
        duplicate_history = len(history) != len(set(history))
        independent_flags["target_outside_flow_set"] += target_out
        independent_flags["history_contains_outside_flow_action"] += history_out
        independent_flags["target_action_already_seen"] += target_seen
        independent_flags["history_contains_duplicate_action"] += duplicate_history
        has_exception = target_out or history_out or target_seen or duplicate_history
        independent_flags["union_of_exception_flags"] += has_exception

        reason = classify_exception(sequence, history, target)
        if reason == "set_valid":
            continue
        unresolved_ids.add(sample_id)
        reason_counts[reason] += 1
        by_intent[intent][reason] += 1

        if target_out:
            if target not in action_to_type:
                raise ValueError(f"Target action missing from ontology: {target}")
            target_outside[(intent, target)].add(sample_id)
            target_outside_type_counts[action_to_type[target]] += 1
        if history_out:
            outside_history_rows.add(sample_id)
            for action in history:
                if action in allowed:
                    continue
                if action not in action_to_type:
                    raise ValueError(f"Prior action missing from ontology: {action}")
                prior_occurrences[(intent, action)] += 1
                prior_outside[(intent, action)].add(sample_id)
                outside_action_occurrences += 1
                prior_outside_type_occurrences[action_to_type[action]] += 1
        if target_seen:
            repeat_examples["target_action_already_seen"].add(sample_id)
        if duplicate_history:
            repeat_examples["history_contains_duplicate_action"].add(sample_id)

    if len(selected) != 283:
        raise ValueError(f"Expected 283 gold action rows in the four flows, got {len(selected)}")
    if len(unresolved_ids) != 74 or independent_flags["union_of_exception_flags"] != 74:
        raise ValueError("Unresolved rows and independent exception flags no longer reconcile")

    def action_rows(
        groups: dict[tuple[str, str], set[str]],
        occurrences: Counter[tuple[str, str]] | None = None,
    ) -> list[dict]:
        report_rows = []
        for (intent, action), sample_ids in sorted(
            groups.items(), key=lambda item: (-len(item[1]), item[0][1], item[0][0])
        ):
            report_rows.append(
                {
                    "intent": intent,
                    "action": action,
                    "action_type": action_to_type[action],
                    "decision_rows": len(sample_ids),
                    "event_occurrences": (
                        occurrences[(intent, action)] if occurrences is not None else len(sample_ids)
                    ),
                    "kb_intents_containing_action": len(all_kb_intents[action]),
                    "stable_example_ids": ordered_ids(sample_ids),
                }
            )
        return report_rows

    guideline_sets_equal = {
        intent: {
            "matches_kb_action_set": guideline_sets[intent] == set(kb[intent]),
            "action_count": len(guideline_sets[intent]),
        }
        for intent in sorted(entries)
    }
    report = {
        "status": "local_dev_unordered_flow_action_set_exception_audit",
        "source_commit": manifest["source_commit"],
        "source_sha256": manifest["source_sha256"],
        "dev_samples_sha256": sha256_file(args.dev_samples),
        "guidelines_sha256": sha256_file(args.guidelines),
        "kb_sha256": sha256_file(args.kb),
        "ontology_sha256": sha256_file(args.ontology),
        "intent_mapping_sha256": sha256_file(args.mapping),
        "action_order_modes_sha256": sha256_file(args.modes),
        "scope": (
            "dev only; customer-context gold take_action rows in the four explicitly unordered flows; "
            "gold subflow is an oracle diagnostic; test is not read; report contains no dialogue text"
        ),
        "counting_note": (
            "Prior-action event_occurrences count appearances within decision histories across rows. "
            "A raw action turn may appear in multiple later decision prefixes; this is not a count "
            "of unique source action turns."
        ),
        "guideline_action_set_crosscheck": guideline_sets_equal,
        "overall": {
            "gold_action_rows": len(selected),
            "unresolved_rows": len(unresolved_ids),
            "disjoint_reason_counts_by_precedence": dict(sorted(reason_counts.items())),
            "independent_exception_row_counts_may_overlap": dict(sorted(independent_flags.items())),
            "rows_with_any_prior_action_outside_flow_set": len(outside_history_rows),
            "prior_outside_action_event_occurrences": outside_action_occurrences,
            "unique_target_actions_outside_flow_set": len({action for _, action in target_outside}),
            "unique_prior_actions_outside_flow_set": len({action for _, action in prior_outside}),
            "target_outside_action_events_by_ontology_type": dict(
                sorted(target_outside_type_counts.items())
            ),
            "prior_outside_action_event_occurrences_by_ontology_type": dict(
                sorted(prior_outside_type_occurrences.items())
            ),
        },
        "by_intent": {
            intent: dict(sorted(counts.items())) for intent, counts in sorted(by_intent.items())
        },
        "target_action_outside_flow_set": action_rows(target_outside),
        "prior_action_outside_flow_set": action_rows(prior_outside, prior_occurrences),
        "repeat_examples": {
            reason: ordered_ids(sample_ids) for reason, sample_ids in sorted(repeat_examples.items())
        },
        "limitations": [
            "The guideline button-to-action mapping is manually enumerated and checked by set equality against pinned KB lists.",
            "An action outside one flow's menu is not thereby a bad label; all reported labels are checked against the global pinned ontology, but their task role remains unresolved.",
            "Ontology action families describe the dataset schema; they do not determine which events a production recommendation should expose.",
            "The audit does not decide whether an out-of-menu event is a prelude, retrieval/tool operation, annotation convention, cross-flow event, or policy exception.",
            "Repeated actions require action-specific repeatability and side-effect review; the counts do not authorize retries or duplicate execution.",
            "Gold subflow is used only to isolate action-set questions; these figures are not end-to-end results or policy-compliance rates.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(args.report),
                "overall": report["overall"],
                "disjoint_reason_counts_by_precedence": report["overall"][
                    "disjoint_reason_counts_by_precedence"
                ],
                "target_action_outside_flow_set": report["target_action_outside_flow_set"],
                "repeat_examples": report["repeat_examples"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
