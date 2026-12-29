#!/usr/bin/env python3
"""Audit action-menu, ordering-language, and observed-event scope for all ABCD intents."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"

# Curated title-to-label crosswalk. Communication placeholders such as N/A and
# End Conversation are deliberately not mapped to action labels.
BUTTON_TO_ACTION = {
    "Ask the Oracle": "ask-the-oracle",
    "Boots": "search-boots",
    "Enter Detail": "enter-details",
    "Enter Details": "enter-details",
    "Instructions": "instructions",
    "Jacket": "search-jacket",
    "Jeans": "search-jeans",
    "Log Out/In": "log-out-in",
    "Make Password": "make-password",
    "Make Purchase": "make-purchase",
    "Membership": "search-membership",
    "Membership Privileges": "membership",
    "Notify Internal Team": "notify-team",
    "Offer Refund": "offer-refund",
    "Policy": "search-policy",
    "Pricing": "search-pricing",
    "Promo Code": "promo-code",
    "Pull up Account": "pull-up-account",
    "Record Reason": "record-reason",
    "Search FAQ": "search-faq",
    "Select Answer": "select-faq",
    "Send Link": "send-link",
    "Shipping Status": "shipping-status",
    "Shirt": "search-shirt",
    "Subscription Status": "subscription-status",
    "Timing": "search-timing",
    "Try Again": "try-again",
    "Update Account": "update-account",
    "Update Order": "update-order",
    "Validate Purchase": "validate-purchase",
    "Verify Identity": "verify-identity",
}
PLACEHOLDER_BUTTONS = {"N/A", "End Conversation"}
TYPE_ALIASES = {"faq/policy": "faq_policy", "kb query": "kb_query"}
ACTION_REFERENCE_RE = re.compile(r"\[([^\]]+)\]")
FREE_ORDER_RE = re.compile(
    r"any order|shuffle.{0,40}order|order.{0,40}shuffle", re.IGNORECASE
)
SEQUENCE_LANGUAGE_RE = re.compile(
    r"\b(start by|begin by|then|next step|next action|next|after|before|"
    r"finally|in order|sequence|skip|move onto|continue to|once|previously)\b",
    re.IGNORECASE,
)
CONDITION_LANGUAGE_RE = re.compile(
    r"\b(if|only if|unless|otherwise|whether|when|in case)\b", re.IGNORECASE
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_ids(sample_ids: set[str], limit: int = 3) -> list[str]:
    return sorted(
        sample_ids,
        key=lambda sample_id: hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
    )[:limit]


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
    parser.add_argument("--review-matrix", required=True, type=Path)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    mapping_doc = load_json(args.mapping)
    mode_doc = load_json(args.modes)
    guidelines = load_json(args.guidelines)
    kb = load_json(args.kb)
    ontology = load_json(args.ontology)

    source_hashes = {
        "guidelines_sha256": sha256_file(args.guidelines),
        "kb_sha256": sha256_file(args.kb),
        "ontology_sha256": sha256_file(args.ontology),
    }
    if manifest["source_commit"] != SOURCE_COMMIT:
        raise ValueError("Decision samples use an unexpected ABCD revision")
    if mode_doc["source_commit"] != SOURCE_COMMIT:
        raise ValueError("Action-order mode config uses an unexpected ABCD revision")
    if mapping_doc["source_commit"] != SOURCE_COMMIT:
        raise ValueError("Intent crosswalk uses an unexpected ABCD revision")
    dev_metadata = manifest["split_reports"]["dev"]
    if args.dev_samples.name != dev_metadata["file"]:
        raise ValueError("The supplied sample file is not the manifest's dev file")
    if args.dev_samples.stat().st_size != dev_metadata["file_bytes"]:
        raise ValueError("The supplied dev sample size does not match the manifest")
    if source_hashes["guidelines_sha256"] != mode_doc["guidelines_sha256"]:
        raise ValueError("Guideline hash does not match the pinned action-order config")
    if source_hashes["kb_sha256"] != mode_doc["kb_sha256"]:
        raise ValueError("KB hash does not match the pinned action-order config")
    if source_hashes["ontology_sha256"] != mapping_doc["ontology_sha256"]:
        raise ValueError("Ontology hash does not match the intent crosswalk")

    mappings = mapping_doc["mappings"]
    mapping = {row["intent"]: row for row in mappings}
    if len(mapping) != len(mappings) or len(mapping) != 55:
        raise ValueError("Expected exactly 55 unique intent mappings")
    if set(kb) != set(mapping):
        raise ValueError("KB action keys must exactly match the 55 mapped intents")
    if len({tuple((row["guideline_flow"], row["guideline_subflow"])) for row in mappings}) != 55:
        raise ValueError("The crosswalk must map each guideline leaf exactly once")

    mode_entries = {row["intent"]: row for row in mode_doc["entries"]}
    if set(mode_entries) != {"credit_card", "shopping_cart", "search_results", "slow_speed"}:
        raise ValueError("Expected the four explicitly unordered intents in mode config")

    action_types: dict[str, set[str]] = defaultdict(set)
    for ontology_type, labels in ontology["actions"].items():
        for label in labels:
            action_types[label].add(ontology_type)
    if set(action_types) != {
        label for labels in kb.values() for label in labels
    }:
        raise ValueError("KB action labels and ontology labels do not have the same coverage")

    by_intent: dict[str, dict] = {}
    action_nodes: list[dict] = []
    reference_edges: list[dict] = []
    menu_counts = Counter()
    source_cue_counts = Counter()
    type_mismatches: Counter[str] = Counter()
    type_mismatch_intents: dict[str, list[dict]] = defaultdict(list)

    for intent, row in mapping.items():
        leaf = guidelines[row["guideline_flow"]]["subflows"][row["guideline_subflow"]]
        actions = leaf.get("actions", [])
        buttons = {action.get("button") for action in actions}
        unknown_buttons = buttons - set(BUTTON_TO_ACTION) - PLACEHOLDER_BUTTONS
        if unknown_buttons:
            raise ValueError(f"Unmapped guideline buttons for {intent}: {sorted(unknown_buttons)}")
        direct_menu = {
            BUTTON_TO_ACTION[action["button"]]
            for action in actions
            if action.get("button") in BUTTON_TO_ACTION
        }
        kb_set = set(kb[intent])
        if not direct_menu <= kb_set:
            raise ValueError(
                f"Guideline buttons outside KB for {intent}: {sorted(direct_menu - kb_set)}"
            )

        instruction_texts = leaf.get("instructions", [])
        all_text = list(instruction_texts) + [
            value
            for action in actions
            for value in [action.get("text", ""), *action.get("subtext", [])]
        ]
        bracket_refs = {
            BUTTON_TO_ACTION[reference.strip()]
            for text in all_text
            for reference in ACTION_REFERENCE_RE.findall(text)
            if reference.strip() in BUTTON_TO_ACTION
        }
        kb_only = kb_set - direct_menu
        if not kb_only <= bracket_refs:
            raise ValueError(
                f"KB actions absent from direct buttons and references for {intent}: "
                f"{sorted(kb_only - bracket_refs)}"
            )
        crossflow_refs = bracket_refs - direct_menu - kb_set

        instruction_text = " ".join(leaf.get("instructions", []))
        description_text = " ".join(all_text[len(leaf.get("instructions", [])) :])
        free_order = bool(FREE_ORDER_RE.search(instruction_text))
        instruction_sequence_markers = len(SEQUENCE_LANGUAGE_RE.findall(instruction_text))
        action_sequence_markers = len(SEQUENCE_LANGUAGE_RE.findall(description_text))
        condition_markers = len(
            CONDITION_LANGUAGE_RE.findall(instruction_text + " " + description_text)
        )
        if free_order != (intent in mode_entries):
            raise ValueError(f"Free-order wording and explicit mode config disagree for {intent}")

        direct_matches_kb = direct_menu == kb_set
        menu_counts["direct_set_matches_kb"] += direct_matches_kb
        menu_counts["kb_only_actions_referenced_in_guidance"] += len(kb_only)
        menu_counts["crossflow_action_references_outside_kb"] += len(crossflow_refs)
        menu_counts["guideline_action_objects"] += len(actions)
        menu_counts["placeholder_buttons"] += sum(
            action.get("button") in PLACEHOLDER_BUTTONS for action in actions
        )
        source_cue_counts["explicit_unordered_intents"] += free_order
        source_cue_counts["intents_with_any_sequence_language_marker"] += bool(
            instruction_sequence_markers + action_sequence_markers
        )
        source_cue_counts["intents_with_instruction_sequence_marker"] += bool(
            instruction_sequence_markers
        )
        source_cue_counts["intents_with_action_description_sequence_marker"] += bool(
            action_sequence_markers
        )
        source_cue_counts["intents_with_no_sequence_language_marker"] += not bool(
            instruction_sequence_markers + action_sequence_markers
        )
        source_cue_counts["sequence_language_marker_occurrences"] += (
            instruction_sequence_markers + action_sequence_markers
        )
        source_cue_counts["condition_language_marker_occurrences"] += condition_markers

        mismatches = []
        for action_index, action in enumerate(actions):
            button = action.get("button")
            if button not in BUTTON_TO_ACTION:
                continue
            label = BUTTON_TO_ACTION[button]
            source_type = action.get("type", "")
            normalized_source_type = TYPE_ALIASES.get(source_type, source_type)
            ontology_types = action_types[label]
            if normalized_source_type not in ontology_types:
                key = f"{button}:{source_type}->{','.join(sorted(ontology_types))}"
                type_mismatches[key] += 1
                mismatches.append({
                    "button": button,
                    "action_label": label,
                    "guideline_type": source_type,
                    "ontology_types": sorted(ontology_types),
                })
            source_pointer = (
                f"guidelines.{row['guideline_flow']}.subflows."
                f"{row['guideline_subflow']}.actions[{action_index}]"
            )
            action_nodes.append({
                "intent": intent,
                "guideline_flow": row["guideline_flow"],
                "guideline_subflow": row["guideline_subflow"],
                "action_label": label,
                "button_title": button,
                "menu_position_in_source_array": action_index + 1,
                "direct_menu_member": True,
                "kb_member": label in kb_set,
                "guideline_type": source_type,
                "ontology_types": sorted(ontology_types),
                "ontology_value_fields": next(
                    (
                        fields
                        for section in ontology["actions"].values()
                        for candidate, fields in section.items()
                        if candidate == label
                    ),
                    [],
                ),
                "action_order_mode": (
                    "explicit_unordered_action_set" if free_order else "unresolved"
                ),
                "source_pointer": source_pointer,
                "retry_idempotency_status": "not_adjudicated",
                "terminal_transition_status": "not_adjudicated",
                "review_status": "source_node_only; no policy approval",
            })

        for instruction_index, text in enumerate(instruction_texts):
            for reference in ACTION_REFERENCE_RE.findall(text):
                title = reference.strip()
                target = BUTTON_TO_ACTION.get(title)
                if target:
                    reference_edges.append({
                        "intent": intent,
                        "from_action": None,
                        "to_action": target,
                        "reference_title": title,
                        "source_pointer": (
                            f"guidelines.{row['guideline_flow']}.subflows."
                            f"{row['guideline_subflow']}.instructions[{instruction_index}]"
                        ),
                        "reference_scope": (
                            "direct_menu" if target in direct_menu
                            else "kb_only_nested" if target in kb_set
                            else "crossflow_outside_menu_and_kb"
                        ),
                        "condition_language_marker_occurrences": len(
                            CONDITION_LANGUAGE_RE.findall(text)
                        ),
                        "sequence_language_marker_occurrences": len(
                            SEQUENCE_LANGUAGE_RE.findall(text)
                        ),
                        "relation_interpretation": "source_reference_only; not an adjudicated prerequisite or transition",
                    })

        for action_index, action in enumerate(actions):
            button = action.get("button")
            from_action = BUTTON_TO_ACTION.get(button)
            text_fields = [("text", action.get("text", ""))]
            text_fields.extend(
                (f"subtext[{subtext_index}]", value)
                for subtext_index, value in enumerate(action.get("subtext", []))
            )
            for field_pointer, text in text_fields:
                for reference in ACTION_REFERENCE_RE.findall(text):
                    title = reference.strip()
                    target = BUTTON_TO_ACTION.get(title)
                    if target:
                        reference_edges.append({
                            "intent": intent,
                            "from_action": from_action,
                            "to_action": target,
                            "reference_title": title,
                            "source_pointer": (
                                f"guidelines.{row['guideline_flow']}.subflows."
                                f"{row['guideline_subflow']}.actions[{action_index}].{field_pointer}"
                            ),
                            "reference_scope": (
                                "direct_menu" if target in direct_menu
                                else "kb_only_nested" if target in kb_set
                                else "crossflow_outside_menu_and_kb"
                            ),
                            "condition_language_marker_occurrences": len(
                                CONDITION_LANGUAGE_RE.findall(text)
                            ),
                            "sequence_language_marker_occurrences": len(
                                SEQUENCE_LANGUAGE_RE.findall(text)
                            ),
                            "relation_interpretation": "source_reference_only; not an adjudicated prerequisite or transition",
                        })
        by_intent[intent] = {
            "guideline_flow": row["guideline_flow"],
            "guideline_subflow": row["guideline_subflow"],
            "action_order_mode": "explicit_unordered_action_set" if free_order else "unresolved",
            "direct_button_set_matches_kb": direct_matches_kb,
            "direct_menu_actions_in_source_array_order": [
                BUTTON_TO_ACTION[action["button"]]
                for action in actions
                if action.get("button") in BUTTON_TO_ACTION
            ],
            "kb_actions": list(kb[intent]),
            "direct_button_action_count": len(direct_menu),
            "kb_action_count": len(kb_set),
            "kb_actions_only_referenced_in_guidance": sorted(kb_only),
            "guidance_action_references_outside_direct_menu_and_kb": sorted(crossflow_refs),
            "sequence_language_marker_occurrences": instruction_sequence_markers
            + action_sequence_markers,
            "instruction_sequence_language_marker_occurrences": instruction_sequence_markers,
            "action_description_sequence_language_marker_occurrences": action_sequence_markers,
            "condition_language_marker_occurrences": condition_markers,
            "guideline_ontology_type_mismatches": mismatches,
        }

    # Only the dev action-event rows are inspected. Gold intent is an oracle
    # diagnostic used to isolate per-intent action scope; no text is retained.
    aggregate = Counter()
    data_by_intent: dict[str, Counter] = defaultdict(Counter)
    outside_target_ids: dict[str, set[str]] = defaultdict(set)
    outside_history_ids: dict[str, set[str]] = defaultdict(set)
    outside_target_action_rows: dict[tuple[str, str], set[str]] = defaultdict(set)
    outside_target_action_counts: Counter[tuple[str, str]] = Counter()
    outside_history_action_rows: dict[tuple[str, str], set[str]] = defaultdict(set)
    outside_history_action_appearances: Counter[tuple[str, str]] = Counter()
    seen_target_ids: set[str] = set()
    repeat_history_ids: set[str] = set()
    seen_sample_ids: set[str] = set()
    with gzip.open(args.dev_samples, "rt", encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            if sample.get("split") != "dev":
                raise ValueError("The supplied decision samples contain a non-dev row")
            if sample["sample_id"] in seen_sample_ids:
                raise ValueError("Duplicate dev sample_id")
            seen_sample_ids.add(sample["sample_id"])
            if (
                int(sample["prior_customer_turn_count"]) <= 0
                or sample["gold_next_step"] != "take_action"
            ):
                continue
            intent = sample["gold_subflow"]
            if intent not in mapping:
                raise ValueError(f"Unknown gold intent in dev samples: {intent}")
            target = sample["gold_action_label"]
            history = sample["prior_action_names"]
            if not isinstance(target, str) or not isinstance(history, list):
                raise ValueError("Action target/history schema is invalid")
            if not all(isinstance(action, str) for action in history):
                raise ValueError("Action history must contain strings")

            sequence = kb[intent]
            allowed = set(sequence)
            prefix = history == sequence[: len(history)]
            target_outside = target not in allowed
            outside_history = [action for action in history if action not in allowed]
            duplicate_history = len(history) != len(set(history))
            target_seen = target in history
            set_valid = (
                not target_outside
                and not outside_history
                and not duplicate_history
                and not target_seen
            )
            strict_exact = (
                prefix
                and len(history) < len(sequence)
                and sequence[len(history)] == target
            )
            c = data_by_intent[intent]
            aggregate["gold_action_rows"] += 1
            c["gold_action_rows"] += 1
            aggregate["target_outside_kb_rows"] += target_outside
            c["target_outside_kb_rows"] += target_outside
            aggregate["rows_with_prior_action_outside_kb"] += bool(outside_history)
            c["rows_with_prior_action_outside_kb"] += bool(outside_history)
            aggregate["prior_action_outside_kb_event_occurrences"] += len(outside_history)
            c["prior_action_outside_kb_event_occurrences"] += len(outside_history)
            aggregate["duplicate_prior_action_rows"] += duplicate_history
            c["duplicate_prior_action_rows"] += duplicate_history
            aggregate["target_already_seen_rows"] += target_seen
            c["target_already_seen_rows"] += target_seen
            aggregate["history_is_kb_array_prefix_rows"] += prefix
            c["history_is_kb_array_prefix_rows"] += prefix
            aggregate["strict_kb_next_action_matches_observed_rows"] += strict_exact
            c["strict_kb_next_action_matches_observed_rows"] += strict_exact
            aggregate["simple_action_set_contract_rows"] += set_valid
            c["simple_action_set_contract_rows"] += set_valid
            aggregate["simple_set_valid_and_strict_kb_exact_rows"] += set_valid and strict_exact
            c["simple_set_valid_and_strict_kb_exact_rows"] += set_valid and strict_exact
            exception = target_outside or bool(outside_history) or duplicate_history or target_seen
            aggregate["rows_with_any_scope_or_repeat_exception"] += exception
            c["rows_with_any_scope_or_repeat_exception"] += exception
            if target_outside:
                outside_target_ids[intent].add(sample["sample_id"])
                outside_target_action_rows[(intent, target)].add(sample["sample_id"])
                outside_target_action_counts[(intent, target)] += 1
            if outside_history:
                outside_history_ids[intent].add(sample["sample_id"])
                for action in outside_history:
                    outside_history_action_rows[(intent, action)].add(sample["sample_id"])
                    outside_history_action_appearances[(intent, action)] += 1
            if target_seen:
                seen_target_ids.add(sample["sample_id"])
            if duplicate_history:
                repeat_history_ids.add(sample["sample_id"])

    expected_dev_actions = manifest["split_reports"]["dev"]["label_counts"]["take_action"]
    if aggregate["gold_action_rows"] != expected_dev_actions:
        raise ValueError(
            "Customer-context dev action rows do not match the manifest: "
            f"{aggregate['gold_action_rows']} != {expected_dev_actions}"
        )
    if set(data_by_intent) != set(mapping):
        raise ValueError("Every mapped intent must have customer-context dev action rows")

    unordered_intents = set(mode_entries)
    unordered_rows = sum(data_by_intent[intent]["gold_action_rows"] for intent in unordered_intents)
    unresolved_rows = aggregate["gold_action_rows"] - unordered_rows
    unresolved_valid = sum(
        data_by_intent[intent]["simple_action_set_contract_rows"]
        for intent in set(mapping) - unordered_intents
    )
    unresolved_exact = sum(
        data_by_intent[intent]["simple_set_valid_and_strict_kb_exact_rows"]
        for intent in set(mapping) - unordered_intents
    )

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 6) if denominator else None

    report = {
        "status": "local_dev_all_intent_action_contract_audit",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": manifest["source_sha256"],
        "dev_samples_sha256": sha256_file(args.dev_samples),
        "manifest_sha256": sha256_file(args.manifest),
        **source_hashes,
        "intent_mapping_sha256": sha256_file(args.mapping),
        "action_order_modes_sha256": sha256_file(args.modes),
        "scope": "dev only; customer-context gold take_action rows; gold subflow is an oracle diagnostic; no dialogue text is stored; test is not read",
        "source_semantics": {
            "intent_count": len(mapping),
            "explicit_unordered_intents": sorted(unordered_intents),
            "unresolved_order_mode_intent_count": len(mapping) - len(unordered_intents),
            "intents_with_any_sequence_language_marker": source_cue_counts[
                "intents_with_any_sequence_language_marker"
            ],
            "unresolved_intents_with_sequence_language_markers": sum(
                by_intent[intent]["sequence_language_marker_occurrences"] > 0
                for intent in set(mapping) - unordered_intents
            ),
            "unresolved_intents_without_sequence_language_markers": sum(
                by_intent[intent]["sequence_language_marker_occurrences"] == 0
                for intent in set(mapping) - unordered_intents
            ),
            "sequence_language_marker_occurrences": source_cue_counts[
                "sequence_language_marker_occurrences"
            ],
            "condition_language_marker_occurrences": source_cue_counts[
                "condition_language_marker_occurrences"
            ],
            "interpretation": "Sequence/condition markers can describe field-entry order, a local button operation, a branch, or conversation wrap-up; they are not automatically a complete inter-action ordering contract. All non-explicitly-unordered intents remain unresolved as a global action_order_mode until reviewed against policy ownership and event semantics.",
        },
        "guideline_menu_crosscheck": {
            "intent_count": len(mapping),
            "direct_button_sets_equal_kb_sets": menu_counts["direct_set_matches_kb"],
            "kb_actions_not_direct_buttons_but_referenced_in_guidance": menu_counts[
                "kb_only_actions_referenced_in_guidance"
            ],
            "guidance_action_references_outside_direct_menu_and_kb": menu_counts[
                "crossflow_action_references_outside_kb"
            ],
            "guideline_action_objects": menu_counts["guideline_action_objects"],
            "placeholder_buttons": menu_counts["placeholder_buttons"],
            "guideline_ontology_type_mismatches": dict(sorted(type_mismatches.items())),
            "type_mismatch_instance_count": sum(type_mismatches.values()),
            "interpretation": "The direct menu and KB are not interchangeable lists: two KB members are only named in conditional/nested guidance; other flows mention cross-flow actions outside both sets. Button type labels are preserved as source metadata and not silently rewritten.",
        },
        "dev_event_diagnostics": {
            "unresolved_mode_action_rows": unresolved_rows,
            "explicit_unordered_mode_action_rows": unordered_rows,
            "overall": dict(sorted(aggregate.items())),
            "target_outside_kb_rate": rate(
                aggregate["target_outside_kb_rows"], aggregate["gold_action_rows"]
            ),
            "rows_with_prior_action_outside_kb_rate": rate(
                aggregate["rows_with_prior_action_outside_kb"], aggregate["gold_action_rows"]
            ),
            "rows_with_any_scope_or_repeat_exception_rate": rate(
                aggregate["rows_with_any_scope_or_repeat_exception"], aggregate["gold_action_rows"]
            ),
            "strict_kb_exact_rate_among_simple_valid_rows": rate(
                aggregate["simple_set_valid_and_strict_kb_exact_rows"],
                aggregate["simple_action_set_contract_rows"],
            ),
            "unresolved_modes_simple_valid_rows": unresolved_valid,
            "unresolved_modes_strict_exact_rows_within_simple_valid": unresolved_exact,
            "unresolved_modes_strict_exact_rate_within_simple_valid": rate(
                unresolved_exact, unresolved_valid
            ),
            "interpretation": "These are recorded action-event comparisons under a gold-intent oracle. KB array-prefix match is a diagnostic of observed traces, not a policy-compliance score or proof that array order is mandatory.",
        },
        "by_intent": {
            intent: {
                **by_intent[intent],
                "dev_action_rows": dict(sorted(data_by_intent[intent].items())),
                "stable_ids_target_outside_kb": stable_ids(outside_target_ids[intent]),
                "stable_ids_prior_history_outside_kb": stable_ids(outside_history_ids[intent]),
            }
            for intent in sorted(mapping)
        },
        "action_scope_exceptions": {
            "target_outside_kb": [
                {
                    "intent": intent,
                    "action": action,
                    "ontology_types": sorted(action_types[action]),
                    "decision_rows": len(sample_ids),
                    "stable_sample_ids": stable_ids(sample_ids),
                }
                for (intent, action), sample_ids in sorted(
                    outside_target_action_rows.items()
                )
            ],
            "prior_history_outside_kb": [
                {
                    "intent": intent,
                    "action": action,
                    "ontology_types": sorted(action_types[action]),
                    "decision_rows_with_action": len(sample_ids),
                    "history_appearances_across_decision_rows": (
                        outside_history_action_appearances[(intent, action)]
                    ),
                    "stable_sample_ids": stable_ids(sample_ids),
                }
                for (intent, action), sample_ids in sorted(
                    outside_history_action_rows.items()
                )
            ],
            "counting_note": (
                "Target rows count one observed label per decision. Prior-history appearances "
                "are counted in each later decision prefix, so the same raw action turn may "
                "appear more than once; these are not unique source action-turn counts."
            ),
        },
        "stable_ids_target_already_seen": stable_ids(seen_target_ids),
        "stable_ids_duplicate_prior_actions": stable_ids(repeat_history_ids),
        "limitations": [
            "The four unordered modes are supported by explicit wording in the pinned task instructions; this is not approval of a production policy.",
            "The other 51 intent modes are not frozen as fixed order merely because KB contains an array or guidance contains local sequence language.",
            "The source-language marker scan is descriptive and is not a semantic parser.",
            "Two direct-menu/KB differences are explicitly referenced in nested guidance; references may indicate a conditional or cross-flow operation and are kept separate from direct buttons.",
            "The raw action event stream includes actions outside the current intent KB set and repeated labels; those rows are not automatically bad labels.",
            "No SME adjudication, action-value audit, terminal-state audit, retry/idempotency review, or production-policy approval is included.",
            "Gold subflow is used only to isolate per-intent action scope; results are not end-to-end.",
        ],
    }
    review_matrix = {
        "status": "source_linked_action_contract_review_matrix",
        "source_commit": SOURCE_COMMIT,
        "source_sha256": manifest["source_sha256"],
        **source_hashes,
        "scope": "Pinned guideline action nodes and bracketed action references; no dialogue text or target values; dev-derived event counts remain in the companion audit report.",
        "interpretation": "Menu-array position is recorded for traceability only. Reference edges preserve source locations and lexical cues but do not assert prerequisites, action order, retry safety, or terminal transitions.",
        "intent_summaries": {
            intent: {
                "guideline_flow": by_intent[intent]["guideline_flow"],
                "guideline_subflow": by_intent[intent]["guideline_subflow"],
                "action_order_mode": by_intent[intent]["action_order_mode"],
                "direct_button_set_matches_kb": by_intent[intent]["direct_button_set_matches_kb"],
                "direct_menu_actions_in_source_array_order": by_intent[intent][
                    "direct_menu_actions_in_source_array_order"
                ],
                "kb_actions": by_intent[intent]["kb_actions"],
                "kb_actions_only_referenced_in_guidance": by_intent[intent][
                    "kb_actions_only_referenced_in_guidance"
                ],
                "guidance_action_references_outside_direct_menu_and_kb": by_intent[intent][
                    "guidance_action_references_outside_direct_menu_and_kb"
                ],
                "guideline_ontology_type_mismatches": by_intent[intent][
                    "guideline_ontology_type_mismatches"
                ],
            }
            for intent in sorted(by_intent)
        },
        "action_nodes": action_nodes,
        "reference_edges": reference_edges,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.review_matrix.parent.mkdir(parents=True, exist_ok=True)
    args.review_matrix.write_text(
        json.dumps(review_matrix, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(args.report),
                "gold_action_rows": aggregate["gold_action_rows"],
                "intent_count": len(mapping),
                "direct_button_sets_equal_kb_sets": menu_counts["direct_set_matches_kb"],
                "explicit_unordered_intents": sorted(unordered_intents),
                "unresolved_mode_intents": len(mapping) - len(unordered_intents),
                "target_outside_kb_rows": aggregate["target_outside_kb_rows"],
                "rows_with_any_scope_or_repeat_exception": aggregate[
                    "rows_with_any_scope_or_repeat_exception"
                ],
                "strict_kb_exact_rate_among_simple_valid_rows": report[
                    "dev_event_diagnostics"
                ]["strict_kb_exact_rate_among_simple_valid_rows"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
