#!/usr/bin/env python3
"""Audit the pinned ABCD dataset without printing dialogue or scenario values."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import re
import statistics
from pathlib import Path


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SOURCE_PATH = "data/abcd_v1.1.json.gz"
TARGET_NAMES = ["intent_subflow", "next_step", "action", "values", "utterance_rank"]
CDS_MULTI_VALUE_ACTIONS = {"verify-identity", "validate-purchase"}
CDS_MULTI_VALUE_POSITIONS = ("a", "b", "c")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gzip_uncompressed_size(path: Path) -> int:
    # The gzip ISIZE trailer stores the uncompressed size modulo 2^32.
    with path.open("rb") as stream:
        stream.seek(-4, 2)
        return int.from_bytes(stream.read(4), byteorder="little")


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def value_kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def speakers_from_original(original: object) -> list[str]:
    """Return speaker names only; never retain or emit original utterance text."""
    if not isinstance(original, list):
        return []
    speakers = []
    for item in original:
        if isinstance(item, (list, tuple)) and item:
            speakers.append(str(item[0]))
        elif isinstance(item, dict):
            speakers.append(str(item.get("speaker", "")))
        else:
            speakers.append("unknown")
    return speakers


def delexed_signature(row: dict) -> str:
    """Hash delexed speaker/text sequence without writing text or hashes."""
    material = [
        (turn.get("speaker"), turn.get("text"))
        for turn in row.get("delexed", [])
        if isinstance(turn, dict)
    ]
    return hashlib.sha256(canonical(material).encode("utf-8")).hexdigest()


def cds_source_logic_key_audit(
    rows: list[dict], include_stage_baseline: bool, include_expanded_baseline: bool
) -> dict:
    """Count CDS sample keys from the pinned processor's branches.

    This reconstructs the source's row-emission logic for key auditing. It
    does not execute the official preprocessing, model, or evaluation code.
    """
    key_kinds: dict[tuple[object, object], collections.Counter] = collections.defaultdict(collections.Counter)
    emitted_by_kind = collections.Counter()
    context_stage_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    context_stage_correct = collections.Counter()
    context_stage_rows = 0
    expanded_stage_counts = collections.Counter()
    expanded_stage_correct = 0
    expanded_stage_rows = 0

    def add(convo_id: object, turn_count: object, kind: str) -> None:
        key_kinds[(convo_id, turn_count)][kind] += 1
        emitted_by_kind[kind] += 1

    for row in rows:
        turns = row.get("delexed", [])
        so_far_speakers = []
        for turn in turns:
            speaker = turn.get("speaker")
            targets = turn.get("targets", [])
            turn_count = turn.get("turn_count")
            context_last_speaker = so_far_speakers[-1] if so_far_speakers else "empty_context"
            if speaker == "agent":
                add(row.get("convo_id"), turn_count, "agent_decision")
                multiplicity = 1
                if include_stage_baseline:
                    gold_next_step = targets[1] if len(targets) > 1 else None
                    predicted_next_step = (
                        "take_action" if context_last_speaker == "agent" else "retrieve_utterance"
                    )
                    context_stage_rows += 1
                    context_stage_counts[context_last_speaker][str(gold_next_step)] += 1
                    if predicted_next_step == gold_next_step:
                        context_stage_correct[context_last_speaker] += 1
                if include_expanded_baseline:
                    gold_next_step = targets[1] if len(targets) > 1 else None
                    predicted_next_step = (
                        "take_action" if context_last_speaker == "agent" else "retrieve_utterance"
                    )
                    expanded_stage_counts[gold_next_step] += multiplicity
                    expanded_stage_rows += multiplicity
                    if predicted_next_step == gold_next_step:
                        expanded_stage_correct += multiplicity
            elif speaker == "action":
                action = targets[2] if len(targets) > 2 else None
                values = targets[3] if len(targets) > 3 else None
                multiplicity = (
                    len(list(zip(CDS_MULTI_VALUE_POSITIONS, values)))
                    if action in CDS_MULTI_VALUE_ACTIONS and isinstance(values, list)
                    else 1
                )
                if include_stage_baseline:
                    gold_next_step = targets[1] if len(targets) > 1 else None
                    predicted_next_step = (
                        "take_action" if context_last_speaker == "agent" else "retrieve_utterance"
                    )
                    context_stage_rows += 1
                    context_stage_counts[context_last_speaker][str(gold_next_step)] += 1
                    if predicted_next_step == gold_next_step:
                        context_stage_correct[context_last_speaker] += 1
                if action in CDS_MULTI_VALUE_ACTIONS and isinstance(values, list):
                    for position, _ in zip(CDS_MULTI_VALUE_POSITIONS, values):
                        add(row.get("convo_id"), turn_count, f"action_value_{position}")
                else:
                    add(row.get("convo_id"), turn_count, "action_decision")
                if include_expanded_baseline:
                    gold_next_step = targets[1] if len(targets) > 1 else None
                    predicted_next_step = (
                        "take_action" if context_last_speaker == "agent" else "retrieve_utterance"
                    )
                    expanded_stage_counts[gold_next_step] += multiplicity
                    expanded_stage_rows += multiplicity
                    if predicted_next_step == gold_next_step:
                        expanded_stage_correct += multiplicity
            so_far_speakers.append(speaker)

        if turns:
            last_turn = turns[-1]
            add(row.get("convo_id"), last_turn.get("turn_count"), "terminal_derived")

    collision_groups = [kinds for kinds in key_kinds.values() if sum(kinds.values()) > 1]
    collision_type_counts = collections.Counter()
    for kinds in collision_groups:
        collision_type_counts["+".join(sorted(kinds))] += 1

    return {
        "method": "source_logic_reconstruction_not_official_processor_execution",
        "source_commit": SOURCE_COMMIT,
        "history_feature_handling": {
            "history_source": "prior delexed speaker|text turns",
            "feature_conversion_drops_speaker_prefix": True,
            "action_turn_history_appended_from": "raw delexed action turn text after the current sample is built",
            "target_action_or_values_appended_separately": False,
        },
        "multi_value_action_position_handling": {
            "loop_positions": list(CDS_MULTI_VALUE_POSITIONS),
            "source_computes_position_specific_action_name": True,
            "source_passes_position_specific_action_name_to_example": False,
            "position_preserved_in_feature_target": False,
            "note": "Position is inferred from source loop order for this audit; attach it as project metadata if rows are exported.",
        },
        "emitted_rows_by_kind": dict(sorted(emitted_by_kind.items())),
        "rows_total": sum(emitted_by_kind.values()),
        "duplicate_conversation_turn_key_groups": len(collision_groups),
        "duplicate_rows_beyond_first": sum(sum(kinds.values()) - 1 for kinds in collision_groups),
        "collision_group_kinds": dict(sorted(collision_type_counts.items())),
        "last_visible_speaker_stage_baseline": {
            "status": "computed_fixed_heuristic" if include_stage_baseline else "not_run",
            "scope": "raw agent/action decision rows only; terminal-derived rows excluded",
            "rule": "read prior speaker metadata; predict take_action after agent, otherwise retrieve_utterance",
            "input_view": "uses raw speaker metadata; fixed CDS feature conversion drops speaker prefixes",
            "rows": context_stage_rows,
            "correct": sum(context_stage_correct.values()),
            "accuracy": round(sum(context_stage_correct.values()) / context_stage_rows, 6)
            if context_stage_rows
            else None,
            "by_context_last_speaker": {
                speaker: {
                    "gold_next_step_counts": dict(sorted(counts.items())),
                    "correct": context_stage_correct[speaker],
                }
                for speaker, counts in sorted(context_stage_counts.items())
            },
        },
        "expanded_decision_stage_summary": {
            "status": "computed_on_train_or_dev" if include_expanded_baseline else "not_run_on_test",
            "scope": "source-expanded CDS decision rows; terminal rows excluded",
            "rows": expanded_stage_rows,
            "next_step_counts": dict(sorted(expanded_stage_counts.items(), key=lambda item: str(item[0]))),
            "last_visible_speaker_rule_correct": expanded_stage_correct,
            "last_visible_speaker_rule_accuracy": round(expanded_stage_correct / expanded_stage_rows, 6)
            if expanded_stage_rows
            else None,
        },
        "primary_key_recommendation": ["sample_id"],
        "recommended_lineage_columns": [
            "split",
            "convo_id",
            "turn_count",
            "sample_kind",
            "source_target_index",
            "value_position_if_applicable",
        ],
    }


def audit_action_value_domains(rows: list[dict], ontology: dict) -> dict:
    """Triage value targets against pinned enumerable values and prior entity markers.

    This mirrors the pinned processor's broad mapping branches, but deliberately
    does not claim tokenizer parity or an exact model/evaluation denominator.
    """
    enumerable = {
        category: {str(value).lower() for value in values}
        for category, values in ontology["values"]["enumerable"].items()
    }
    non_enumerable_fields = {
        field
        for fields in ontology["values"]["non_enumerable"].values()
        for field in fields
    }
    action_domains = {
        action: categories
        for section in ontology["actions"].values()
        for action, categories in section.items()
    }

    counters = collections.Counter()
    by_action: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    multi_value_actions = {"verify-identity", "validate-purchase"}
    for row in rows:
        prior_text: list[str] = []
        for turn in row.get("delexed", []):
            targets = turn.get("targets", [])
            if turn.get("speaker") == "action":
                counters["action_turns"] += 1
                action = targets[2] if len(targets) > 2 else None
                values = targets[3] if len(targets) > 3 else None
                action_key = action if isinstance(action, str) else "unknown_action_label"
                counts = by_action[action_key]
                counts["action_turns"] += 1

                if action not in action_domains:
                    counters["unknown_action_turns"] += 1
                    counts["unknown_action_turns"] += 1
                else:
                    categories = action_domains[action]
                    if not categories:
                        counters["actions_without_value_fields"] += 1
                        counts["actions_without_value_fields"] += 1
                        if isinstance(values, list) and values:
                            counters["no_value_actions_with_nonempty_target_values"] += 1
                            counts["no_value_actions_with_nonempty_target_values"] += 1
                    else:
                        counters["actions_with_value_fields"] += 1
                        counts["actions_with_value_fields"] += 1
                        if not isinstance(values, list):
                            counters["value_target_non_list_fields"] += 1
                            counts["value_target_non_list_fields"] += 1
                        else:
                            counters["raw_value_entries"] += len(values)
                            counts["raw_value_entries"] += len(values)
                            candidate_values = (
                                values[:3]
                                if action in multi_value_actions
                                else values[:1]
                            )
                            counters["source_value_slot_candidates"] += len(candidate_values)
                            counts["source_value_slot_candidates"] += len(candidate_values)
                            if action in multi_value_actions and len(values) != 3:
                                counters["multi_value_actions_not_arity_three"] += 1
                                counts["multi_value_actions_not_arity_three"] += 1
                            if action not in multi_value_actions and len(values) != 1:
                                counters["single_value_actions_not_arity_one"] += 1
                                counts["single_value_actions_not_arity_one"] += 1

                            context_text = " ".join(prior_text)
                            for value in candidate_values:
                                if value is None or str(value) == "":
                                    counters["null_or_empty_value_candidates"] += 1
                                    counts["null_or_empty_value_candidates"] += 1
                                value_as_text = str(value).lower() if value is not None else ""
                                enum_match = any(
                                    option in enumerable
                                    and value_as_text in enumerable[option]
                                    for option in categories
                                )
                                marker_fields = [
                                    option
                                    for option in categories
                                    if option in non_enumerable_fields
                                    and f"<{option}>" in context_text
                                ]
                                if enum_match:
                                    counters["enumerable_value_matches"] += 1
                                    counts["enumerable_value_matches"] += 1
                                if marker_fields:
                                    counters["possible_copy_from_context_marker"] += 1
                                    counts["possible_copy_from_context_marker"] += 1
                                if enum_match or marker_fields:
                                    counters["candidate_with_any_source_mapping_path"] += 1
                                    counts["candidate_with_any_source_mapping_path"] += 1
                                if enum_match and marker_fields:
                                    counters["candidate_with_multiple_mapping_paths"] += 1
                                    counts["candidate_with_multiple_mapping_paths"] += 1
                                if not enum_match and not marker_fields:
                                    counters["unresolved_value_targets"] += 1
                                    counts["unresolved_value_targets"] += 1

            prior_text.append(str(turn.get("text", "")))

    return {
        "check": "source-shaped value slot candidates; exact enumerable membership or a matching non-enumerable field marker in prior raw delexed text",
        "not_a_check_of": "exact tokenizer result, marker retention after token filtering/truncation, slot position correctness, value correctness in context, or business-policy correctness",
        "multi_value_actions": sorted(multi_value_actions),
        "action_turns": counters["action_turns"],
        "actions_with_value_fields": counters["actions_with_value_fields"],
        "actions_without_value_fields": counters["actions_without_value_fields"],
        "unknown_action_turns": counters["unknown_action_turns"],
        "raw_value_entries": counters["raw_value_entries"],
        "source_value_slot_candidates": counters["source_value_slot_candidates"],
        "candidate_with_any_source_mapping_path": counters[
            "candidate_with_any_source_mapping_path"
        ],
        "candidate_with_multiple_mapping_paths": counters[
            "candidate_with_multiple_mapping_paths"
        ],
        "enumerable_value_matches": counters["enumerable_value_matches"],
        "possible_copy_from_context_marker": counters["possible_copy_from_context_marker"],
        "unresolved_value_targets": counters["unresolved_value_targets"],
        "null_or_empty_value_candidates": counters["null_or_empty_value_candidates"],
        "multi_value_actions_not_arity_three": counters["multi_value_actions_not_arity_three"],
        "single_value_actions_not_arity_one": counters["single_value_actions_not_arity_one"],
        "no_value_actions_with_nonempty_target_values": counters[
            "no_value_actions_with_nonempty_target_values"
        ],
        "value_target_non_list_fields": counters["value_target_non_list_fields"],
        "by_action": {
            action: dict(sorted(counts.items()))
            for action, counts in sorted(by_action.items())
        },
    }


def token_sequence_occurs(text: object, target: object) -> bool:
    """Approximate lexical overlap without exposing text or claiming tokenizer parity."""
    token_pattern = re.compile(r"<[^>]+>|[a-z0-9]+", re.IGNORECASE)
    text_tokens = [token.casefold() for token in token_pattern.findall(str(text))]
    target_tokens = [token.casefold() for token in token_pattern.findall(str(target))]
    if not target_tokens or len(target_tokens) > len(text_tokens):
        return False
    width = len(target_tokens)
    return any(text_tokens[index : index + width] == target_tokens for index in range(len(text_tokens) - width + 1))


def audit_action_text_target_overlap(rows: list[dict]) -> dict:
    """Check whether labels also occur lexically in action-turn text, in aggregate only."""
    action_turns = 0
    action_label_matches = 0
    value_targets_checked = 0
    value_targets_skipped = 0
    value_target_matches = 0
    turns_with_value_match = 0
    for row in rows:
        for turn in row.get("delexed", []):
            if turn.get("speaker") != "action":
                continue
            action_turns += 1
            targets = turn.get("targets", [])
            text = turn.get("text", "")
            action = targets[2] if len(targets) > 2 else None
            if action is not None and token_sequence_occurs(text, action):
                action_label_matches += 1
            values = targets[3] if len(targets) > 3 and isinstance(targets[3], list) else []
            turn_has_value_match = False
            for value in values:
                if value is None or str(value) == "":
                    value_targets_skipped += 1
                    continue
                value_targets_checked += 1
                if token_sequence_occurs(text, value):
                    value_target_matches += 1
                    turn_has_value_match = True
            if turn_has_value_match:
                turns_with_value_match += 1
    return {
        "method": "casefolded_token_sequence_triage_not_official_tokenizer",
        "action_turns": action_turns,
        "action_labels_found_in_same_turn_text": action_label_matches,
        "value_targets_checked": value_targets_checked,
        "value_targets_skipped_null_or_empty": value_targets_skipped,
        "value_target_sequences_found_in_same_turn_text": value_target_matches,
        "action_turns_with_any_value_target_sequence": turns_with_value_match,
        "interpretation": "lexical overlap only; not proof of semantic leakage or exact feature visibility",
    }


def audit_split(
    rows: list[dict],
    include_stage_baseline: bool,
    include_expanded_baseline: bool,
    ontology: dict | None,
) -> tuple[dict, set, set]:
    conversation_ids = [row["convo_id"] for row in rows]
    turns = [turn for row in rows for turn in row.get("delexed", [])]
    lengths = [len(row.get("delexed", [])) for row in rows]
    speaker_counts = collections.Counter(turn.get("speaker") for turn in turns)
    last_turn_speakers = collections.Counter(
        row["delexed"][-1].get("speaker") for row in rows if row.get("delexed")
    )
    target_unique = [set() for _ in TARGET_NAMES]
    target_null = [0 for _ in TARGET_NAMES]
    target_absent_positions = [0 for _ in TARGET_NAMES]
    target_null_by_speaker = [collections.Counter() for _ in TARGET_NAMES]
    target_absent_by_speaker = [collections.Counter() for _ in TARGET_NAMES]
    target_kinds_by_speaker = [collections.defaultdict(collections.Counter) for _ in TARGET_NAMES]
    intent_counts = collections.Counter()
    action_counts = collections.Counter()
    next_steps = collections.Counter()
    next_steps_by_speaker = collections.defaultdict(collections.Counter)
    decision_next_steps = collections.Counter()
    candidate_lengths = collections.Counter()
    candidate_count_mismatches = 0
    rank_out_of_range = 0
    rank_wrong_type = 0
    value_arities_by_action = collections.defaultdict(collections.Counter)
    value_unique_combinations_by_action = collections.defaultdict(set)
    duplicate_turn_count_conversations = 0
    non_monotonic_turn_count_conversations = 0
    original_delexed_length_mismatches = 0
    original_delexed_speaker_mismatches = 0
    text_changed_turns = 0
    total_text_aligned_turns = 0
    empty_turn_texts = 0

    for row in rows:
        convo_turns = row.get("delexed", [])
        turn_counts = [turn.get("turn_count") for turn in convo_turns]
        if len(turn_counts) != len(set(turn_counts)):
            duplicate_turn_count_conversations += 1
        if any(
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
            and right <= left
            for left, right in zip(turn_counts, turn_counts[1:])
        ):
            non_monotonic_turn_count_conversations += 1

        original = row.get("original", [])
        original_speakers = speakers_from_original(original)
        delexed_speakers = [turn.get("speaker") for turn in convo_turns]
        if len(original_speakers) != len(convo_turns):
            original_delexed_length_mismatches += 1
        if original_speakers and original_speakers != delexed_speakers:
            original_delexed_speaker_mismatches += 1
        if isinstance(original, list) and len(original) == len(convo_turns):
            for original_turn, delexed_turn in zip(original, convo_turns):
                if isinstance(original_turn, (list, tuple)) and len(original_turn) > 1:
                    original_text = original_turn[1]
                elif isinstance(original_turn, dict):
                    original_text = original_turn.get("text")
                else:
                    original_text = None
                total_text_aligned_turns += 1
                if original_text != delexed_turn.get("text"):
                    text_changed_turns += 1

    for turn in turns:
        targets = turn.get("targets", [])
        speaker = turn.get("speaker")
        if not turn.get("text"):
            empty_turn_texts += 1
        for index in range(len(TARGET_NAMES)):
            if index < len(targets):
                value = targets[index]
                kind = value_kind(value)
                target_kinds_by_speaker[index][speaker][kind] += 1
                if value is None:
                    target_null[index] += 1
                    target_null_by_speaker[index][speaker] += 1
                elif index == 0 and isinstance(value, str):
                    intent_counts[value] += 1
                elif index == 2 and isinstance(value, str):
                    action_counts[value] += 1
                if index == 3 and isinstance(value, list):
                    action = targets[2] if len(targets) > 2 else None
                    action_key = str(action) if isinstance(action, str) else "no_action_label"
                    value_arities_by_action[action_key][str(len(value))] += 1
                    value_unique_combinations_by_action[action_key].add(canonical(value))
            else:
                value = None
                target_kinds_by_speaker[index][speaker]["absent"] += 1
                target_absent_positions[index] += 1
                target_absent_by_speaker[index][speaker] += 1
            target_unique[index].add(canonical(value))

        next_step = targets[1] if len(targets) > 1 else None
        next_steps[canonical(next_step)] += 1
        next_steps_by_speaker[speaker][canonical(next_step)] += 1
        if speaker in {"agent", "action"}:
            decision_next_steps[next_step] += 1
        if next_step == "retrieve_utterance":
            candidates = turn.get("candidates", [])
            candidate_lengths[len(candidates)] += 1
            if len(candidates) != 100:
                candidate_count_mismatches += 1
            rank = targets[4] if len(targets) > 4 else None
            if isinstance(rank, bool) or not isinstance(rank, int):
                rank_wrong_type += 1
            elif rank < 0 or rank >= len(candidates):
                rank_out_of_range += 1

    summary = {
        "conversations": len(rows),
        "duplicate_convo_ids_within_split": len(conversation_ids) - len(set(conversation_ids)),
        "turns": len(turns),
        "average_turns_per_conversation": round(statistics.mean(lengths), 2) if lengths else 0,
        "max_turns_per_conversation": max(lengths, default=0),
        "speaker_counts": dict(sorted(speaker_counts.items())),
        "last_turn_speaker_counts": dict(sorted(last_turn_speakers.items())),
        "turn_integrity": {
            "duplicate_turn_count_conversations": duplicate_turn_count_conversations,
            "non_monotonic_turn_count_conversations": non_monotonic_turn_count_conversations,
            "empty_turn_texts": empty_turn_texts,
        },
        "original_vs_delexed": {
            "conversation_length_mismatches": original_delexed_length_mismatches,
            "speaker_sequence_mismatches": original_delexed_speaker_mismatches,
            "text_changed_turns": text_changed_turns,
            "text_aligned_turns": total_text_aligned_turns,
        },
        # Distinct serialized outputs for list targets are distinct combinations,
        # not counts of individual slot values. Raw values are never written.
        "target_distinct_serialized_outputs": {
            name: len(values) for name, values in zip(TARGET_NAMES, target_unique)
        },
        "target_kinds_by_speaker": {
            name: {
                speaker: dict(sorted(counts.items()))
                for speaker, counts in sorted(by_speaker.items(), key=lambda item: str(item[0]))
            }
            for name, by_speaker in zip(TARGET_NAMES, target_kinds_by_speaker)
        },
        "target_null_counts": dict(zip(TARGET_NAMES, target_null)),
        "target_null_counts_by_speaker": {
            name: dict(sorted(counts.items(), key=lambda item: str(item[0])))
            for name, counts in zip(TARGET_NAMES, target_null_by_speaker)
        },
        "target_absent_position_counts": dict(zip(TARGET_NAMES, target_absent_positions)),
        "target_absent_position_counts_by_speaker": {
            name: dict(sorted(counts.items(), key=lambda item: str(item[0])))
            for name, counts in zip(TARGET_NAMES, target_absent_by_speaker)
        },
        "intent_subflow_counts": dict(sorted(intent_counts.items())),
        "action_counts": dict(sorted(action_counts.items())),
        "action_value_arity_counts": {
            action: dict(sorted(counts.items(), key=lambda item: int(item[0])))
            for action, counts in sorted(value_arities_by_action.items())
        },
        "distinct_value_combinations_by_action": {
            action: len(values) for action, values in sorted(value_unique_combinations_by_action.items())
        },
        "next_step_counts": dict(sorted(next_steps.items())),
        "decision_next_step_counts": dict(sorted(decision_next_steps.items())),
        "next_step_counts_by_speaker": {
            speaker: dict(sorted(counts.items()))
            for speaker, counts in sorted(next_steps_by_speaker.items(), key=lambda item: str(item[0]))
        },
        "retrieve_utterance_integrity": {
            "candidate_list_lengths": {str(size): count for size, count in sorted(candidate_lengths.items())},
            "candidate_count_mismatches_from_100": candidate_count_mismatches,
            "rank_out_of_range": rank_out_of_range,
            "rank_wrong_type": rank_wrong_type,
        },
        "scenario_keys": sorted(rows[0].get("scenario", {}).keys()) if rows else [],
        "turn_keys": sorted(rows[0].get("delexed", [{}])[0].keys())
        if rows and rows[0].get("delexed")
        else [],
        "cds_sample_key_audit": cds_source_logic_key_audit(
            rows, include_stage_baseline, include_expanded_baseline
        ),
        "action_text_target_overlap_audit": audit_action_text_target_overlap(rows),
        "action_value_domain_audit": audit_action_value_domains(rows, ontology)
        if ontology is not None
        else {"status": "not_run_ontology_not_provided"},
    }
    text_signatures = {delexed_signature(row) for row in rows}
    return summary, set(conversation_ids), text_signatures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to abcd_v1.1.json.gz")
    parser.add_argument("--ontology", type=Path, help="Pinned official ontology.json for value-domain checks")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    with gzip.open(args.data, "rt", encoding="utf-8") as stream:
        dataset = json.load(stream)

    ontology = None
    if args.ontology:
        ontology = json.loads(args.ontology.read_text(encoding="utf-8"))

    split_summaries = {}
    split_ids = {}
    split_signatures = {}
    for split in ("train", "dev", "test"):
        if split not in dataset:
            raise ValueError(f"Missing expected split: {split}")
        split_summaries[split], split_ids[split], split_signatures[split] = audit_split(
            dataset[split],
            include_stage_baseline=True,
            include_expanded_baseline=split != "test",
            ontology=ontology,
        )

    overlaps = {}
    exact_text_overlaps = {}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlaps[f"{left}_vs_{right}"] = len(split_ids[left] & split_ids[right])
        exact_text_overlaps[f"{left}_vs_{right}"] = len(
            split_signatures[left] & split_signatures[right]
        )

    train_decision_counts = split_summaries["train"]["decision_next_step_counts"]
    dev_decision_counts = split_summaries["dev"]["decision_next_step_counts"]
    majority_label = max(train_decision_counts, key=train_decision_counts.get)
    majority_baseline = {
        "chosen_label_from_train": majority_label,
        "train_rows": sum(train_decision_counts.values()),
        "train_correct": train_decision_counts[majority_label],
        "train_accuracy": round(
            train_decision_counts[majority_label] / sum(train_decision_counts.values()), 6
        ),
        "dev_rows": sum(dev_decision_counts.values()),
        "dev_correct": dev_decision_counts.get(majority_label, 0),
        "dev_accuracy": round(
            dev_decision_counts.get(majority_label, 0) / sum(dev_decision_counts.values()), 6
        ),
        "scope": "majority label chosen from train and assessed on dev only",
    }
    train_expanded = split_summaries["train"]["cds_sample_key_audit"]["expanded_decision_stage_summary"]
    dev_expanded = split_summaries["dev"]["cds_sample_key_audit"]["expanded_decision_stage_summary"]
    expanded_majority_label = max(train_expanded["next_step_counts"], key=train_expanded["next_step_counts"].get)
    expanded_majority_baseline = {
        "scope": "source-expanded CDS decision rows; terminal-derived rows excluded; majority chosen from train, assessed on dev",
        "chosen_label_from_train": expanded_majority_label,
        "train_rows": train_expanded["rows"],
        "train_correct": train_expanded["next_step_counts"][expanded_majority_label],
        "train_accuracy": round(
            train_expanded["next_step_counts"][expanded_majority_label] / train_expanded["rows"], 6
        ),
        "dev_rows": dev_expanded["rows"],
        "dev_correct": dev_expanded["next_step_counts"].get(expanded_majority_label, 0),
        "dev_accuracy": round(
            dev_expanded["next_step_counts"].get(expanded_majority_label, 0) / dev_expanded["rows"], 6
        ),
        "dev_last_visible_speaker_rule_accuracy": dev_expanded["last_visible_speaker_rule_accuracy"],
    }

    report = {
        "source_commit": SOURCE_COMMIT,
        "source_path": SOURCE_PATH,
        "file_name": args.data.name,
        "file_bytes": args.data.stat().st_size,
        "sha256": sha256_file(args.data),
        "decompressed_json_bytes": gzip_uncompressed_size(args.data),
        "ontology_file_name": args.ontology.name if args.ontology else None,
        "ontology_sha256": sha256_file(args.ontology) if args.ontology else None,
        "split_summaries": split_summaries,
        "split_convo_id_overlaps": overlaps,
        "next_step_majority_baseline_train_to_dev": majority_baseline,
        "next_step_cds_expanded_baseline_train_to_dev": expanded_majority_baseline,
        "test_behavioral_diagnostic_note": (
            "Test was read during exploratory structural audits, including a fixed last-visible-speaker heuristic and aggregate action-text/target overlap checks. "
            "These diagnostics were not used for model or threshold selection; subsequent iteration should use train/dev only."
        ),
        "exact_delexed_conversation_text_overlaps": exact_text_overlaps,
        "exact_delexed_conversation_text_duplicates_within_split": {
            split: split_summaries[split]["conversations"] - len(split_signatures[split])
            for split in ("train", "dev", "test")
        },
        "privacy_note": "No dialogue text, scenario values, target values, or text hashes are written to this report.",
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
