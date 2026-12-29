#!/usr/bin/env python3
"""Audit dev-only action value candidates, repeated events, and terminal markers."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_dataset import SOURCE_COMMIT, audit_action_value_domains


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_dev(rows: list[dict]) -> dict:
    action_events = Counter()
    actions_seen_in_conversation: dict[str, set[str]] = defaultdict(set)
    repeated_actions = Counter()
    adjacent_repeated_actions = Counter()
    conversations_with_repeats = Counter()
    final_speakers = Counter()
    final_action_labels = Counter()
    raw_next_step_by_speaker: dict[str, Counter] = defaultdict(Counter)
    raw_terminal_labels = Counter()
    last_turn_next_step = Counter()
    last_turn_speaker = Counter()
    conversations_with_action_repeat: set[str] = set()
    raw_turn_count = 0
    action_conversation_count: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        convo_id = str(row.get("convo_id"))
        turns = row.get("delexed", [])
        seen_actions: set[str] = set()
        prior_raw_speaker = None
        prior_action = None
        conversation_repeated = False
        for turn in turns:
            raw_turn_count += 1
            speaker = str(turn.get("speaker", "unknown"))
            targets = turn.get("targets", [])
            next_step = targets[1] if len(targets) > 1 else None
            raw_next_step_by_speaker[speaker][str(next_step)] += 1
            if next_step == "end_conversation":
                raw_terminal_labels["raw_end_conversation_targets"] += 1

            if speaker == "action":
                action = targets[2] if len(targets) > 2 else None
                action_label = action if isinstance(action, str) else "unknown_action_label"
                action_events[action_label] += 1
                action_conversation_count[action_label].add(convo_id)
                if action_label in seen_actions:
                    repeated_actions[action_label] += 1
                    conversation_repeated = True
                    conversations_with_action_repeat.add(convo_id)
                if prior_raw_speaker == "action" and prior_action == action_label:
                    adjacent_repeated_actions[action_label] += 1
                seen_actions.add(action_label)
                prior_action = action_label
            else:
                prior_action = None

            prior_raw_speaker = speaker

        if turns:
            final = turns[-1]
            speaker = str(final.get("speaker", "unknown"))
            targets = final.get("targets", [])
            final_speakers[speaker] += 1
            last_turn_speaker[speaker] += 1
            final_next_step = targets[1] if len(targets) > 1 else None
            last_turn_next_step[str(final_next_step)] += 1
            if speaker == "action":
                action = targets[2] if len(targets) > 2 else None
                final_action_labels[
                    action if isinstance(action, str) else "unknown_action_label"
                ] += 1
        if conversation_repeated:
            conversations_with_repeats["any_repeated_action"] += 1

    by_action = {}
    for action in sorted(set(action_events) | set(repeated_actions) | set(adjacent_repeated_actions)):
        by_action[action] = {
            "action_events": action_events[action],
            "conversations_with_action": len(action_conversation_count[action]),
            "repeated_after_first_event_in_conversation": repeated_actions[action],
            "adjacent_repeated_action_events": adjacent_repeated_actions[action],
        }

    return {
        "dev_conversations": len(rows),
        "dev_raw_turns": raw_turn_count,
        "raw_end_conversation_targets": raw_terminal_labels["raw_end_conversation_targets"],
        "source_processor_terminal_derived_rows_expected": len(rows),
        "terminal_derived_behavior": "The pinned CDS processor appends one end_conversation decision after each non-empty conversation, using the final turn count; this is derived supervision, not a raw terminal event label.",
        "final_raw_turn_speaker_counts": dict(sorted(final_speakers.items())),
        "final_raw_action_label_counts": dict(sorted(final_action_labels.items())),
        "last_turn_next_step_target_counts": dict(sorted(last_turn_next_step.items())),
        "raw_next_step_target_counts_by_speaker": {
            speaker: dict(sorted(counts.items()))
            for speaker, counts in sorted(raw_next_step_by_speaker.items())
        },
        "action_event_count": sum(action_events.values()),
        "conversations_with_any_repeated_action": len(conversations_with_action_repeat),
        "repeated_action_event_occurrences_after_first_per_conversation": sum(
            repeated_actions.values()
        ),
        "adjacent_repeated_action_event_occurrences": sum(adjacent_repeated_actions.values()),
        "by_action": by_action,
        "retry_idempotency_interpretation": "Observed repeated labels are event-trace counts only. They do not establish retry intent, action safety, or idempotency.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dataset-audit", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source_audit = read_json(args.dataset_audit)
    ontology = read_json(args.ontology)
    if source_audit.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("Dataset audit source revision does not match this pinned audit")
    data_hash = sha256_file(args.data)
    if source_audit.get("sha256") != data_hash:
        raise ValueError("Raw dataset hash does not match the recorded dataset audit")

    # Compute all action/value/state counters from dev rows only.
    with gzip.open(args.data, "rt", encoding="utf-8") as stream:
        dataset = json.load(stream)
    if "dev" not in dataset:
        raise ValueError("The pinned dataset is missing its dev split")
    dev_rows = dataset["dev"]

    values = audit_action_value_domains(dev_rows, ontology)
    states = audit_dev(dev_rows)
    report = {
        "status": "dev_action_value_terminal_repeat_audit",
        "source_commit": SOURCE_COMMIT,
        "raw_dataset_sha256": data_hash,
        "dataset_audit_sha256": sha256_file(args.dataset_audit),
        "ontology_sha256": sha256_file(args.ontology),
        "scope": "dev split metrics only; no dialogue text, raw values, scenario content, or target values are written; test rows are not included in counters or decisions",
        "action_value_mapping_triage": values,
        "terminal_and_repeat_diagnostics": states,
        "valid_denominator_boundary": "source_value_slot_candidates are candidate slots before exact model-tokenizer mapping. Enumerable matches and prior entity-marker presence are diagnostic; the final retained training/evaluation denominator depends on the selected tokenizer and its filtering/truncation behavior.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "report": str(args.output),
        "dev_conversations": states["dev_conversations"],
        "raw_action_events": states["action_event_count"],
        "source_value_slot_candidates": values["source_value_slot_candidates"],
        "candidate_with_any_source_mapping_path": values[
            "candidate_with_any_source_mapping_path"
        ],
        "candidate_with_multiple_mapping_paths": values[
            "candidate_with_multiple_mapping_paths"
        ],
        "enumerable_value_matches": values["enumerable_value_matches"],
        "possible_copy_from_context_marker": values["possible_copy_from_context_marker"],
        "unresolved_value_targets": values["unresolved_value_targets"],
        "raw_end_conversation_targets": states["raw_end_conversation_targets"],
        "terminal_derived_rows_expected": states["source_processor_terminal_derived_rows_expected"],
        "repeated_action_events": states[
            "repeated_action_event_occurrences_after_first_per_conversation"
        ],
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
