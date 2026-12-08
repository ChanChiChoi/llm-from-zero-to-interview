#!/usr/bin/env python3
"""Audit the pinned ABCD intent-to-guideline catalog join on train/dev only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SOURCE_COMMIT = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
SPLITS = ("train", "dev")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--guidelines", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    ontology = json.loads(args.ontology.read_text(encoding="utf-8"))
    guidelines = json.loads(args.guidelines.read_text(encoding="utf-8"))
    kb = json.loads(args.kb.read_text(encoding="utf-8"))
    mapping_doc = json.loads(args.mapping.read_text(encoding="utf-8"))
    intent_catalog = ontology["intents"]["subflows"]
    expected = {
        (flow_id, intent)
        for flow_id, intents in intent_catalog.items()
        for intent in intents
    }
    mappings = mapping_doc["mappings"]
    mapping_pairs = [(row["flow_id"], row["intent"]) for row in mappings]
    if len(mapping_pairs) != len(set(mapping_pairs)):
        raise ValueError("Crosswalk contains duplicate flow/intent pairs")
    if set(mapping_pairs) != expected:
        raise ValueError(
            f"Crosswalk coverage mismatch: missing={sorted(expected - set(mapping_pairs))}; "
            f"extra={sorted(set(mapping_pairs) - expected)}"
        )
    intent_labels = {intent for _, intent in expected}
    if set(kb) != intent_labels:
        raise ValueError("Pinned KB keys do not exactly match the 55 ontology intent labels")
    kb_actions = {action for sequence in kb.values() for action in sequence}
    if any(not isinstance(action, str) or not action for action in kb_actions):
        raise ValueError("KB action sequences must contain non-empty action labels")
    expected_guideline_leaves = {
        (flow_name, subflow_name)
        for flow_name, body in guidelines.items()
        for subflow_name in body.get("subflows", {})
    }
    mapped_guideline_leaves = {
        (row["guideline_flow"], row["guideline_subflow"]) for row in mappings
    }
    if len(mapped_guideline_leaves) != len(mappings):
        raise ValueError("Crosswalk maps multiple intents to the same guideline leaf")
    if mapped_guideline_leaves != expected_guideline_leaves:
        raise ValueError(
            "Crosswalk does not cover all pinned guideline leaves exactly once: "
            f"missing={sorted(expected_guideline_leaves - mapped_guideline_leaves)}; "
            f"extra={sorted(mapped_guideline_leaves - expected_guideline_leaves)}"
        )

    guide_by_flow = {slug(flow_name): (flow_name, body) for flow_name, body in guidelines.items()}
    if len(guide_by_flow) != len(guidelines):
        raise ValueError("Guideline flow names collide after normalization")
    by_intent: dict[str, dict] = {}
    for row in mappings:
        flow_id = row["flow_id"]
        if flow_id not in guide_by_flow:
            raise ValueError(f"No guideline flow for {flow_id}")
        actual_flow_name, flow_body = guide_by_flow[flow_id]
        if row["guideline_flow"] != actual_flow_name:
            raise ValueError(f"Wrong guideline flow for {flow_id}/{row['intent']}")
        if row["guideline_subflow"] not in flow_body.get("subflows", {}):
            raise ValueError(f"Missing guideline leaf for {flow_id}/{row['intent']}")
        if row["intent"] in by_intent:
            raise ValueError(f"Intent label is not globally unique: {row['intent']}")
        by_intent[row["intent"]] = row

    if len({row["intent"] for row in mappings}) != 55:
        raise ValueError("Expected 55 distinct intent labels in the pinned ontology")

    with gzip.open(args.data, "rt", encoding="utf-8") as source:
        dataset = json.load(source)

    split_reports: dict[str, dict] = {}
    observed_action_counts: Counter[str] = Counter()
    for split in SPLITS:
        conversations = dataset.get(split)
        if not isinstance(conversations, list):
            raise ValueError(f"Dataset is missing split {split}")
        label_counts: Counter[str] = Counter()
        flow_label_mismatches: Counter[str] = Counter()
        scenario_exact = 0
        scenario_prefix_variant = 0
        scenario_other = 0
        scenario_variants: set[str] = set()
        nonconstant_conversations = 0
        missing_labels = 0
        turn_rows = 0
        for conversation in conversations:
            scenario = conversation.get("scenario", {})
            flow_id = scenario.get("flow")
            scenario_subflow = scenario.get("subflow")
            if not isinstance(scenario_subflow, str):
                scenario_subflow = ""
            scenario_variants.add(scenario_subflow)
            conversation_labels: set[str] = set()
            for turn in conversation.get("delexed", []):
                turn_rows += 1
                targets = turn.get("targets", [])
                label = targets[0] if isinstance(targets, list) and targets else None
                if not isinstance(label, str) or not label:
                    missing_labels += 1
                    continue
                label_counts[label] += 1
                conversation_labels.add(label)
                if (flow_id, label) not in expected:
                    flow_label_mismatches[f"{flow_id}:{label}"] += 1
                if (
                    isinstance(targets, list)
                    and len(targets) > 2
                    and len(targets) > 1
                    and targets[1] == "take_action"
                ):
                    action_label = targets[2]
                    if not isinstance(action_label, str) or not action_label:
                        raise ValueError(f"{split}: take_action has no action label")
                    observed_action_counts[action_label] += 1
            if len(conversation_labels) > 1:
                nonconstant_conversations += 1
            if len(conversation_labels) == 1:
                label = next(iter(conversation_labels))
                if scenario_subflow == label:
                    scenario_exact += 1
                elif scenario_subflow.startswith(label + "_"):
                    scenario_prefix_variant += 1
                else:
                    scenario_other += 1

        unknown_labels = sorted(set(label_counts) - set(by_intent))
        if unknown_labels:
            raise ValueError(f"Observed target labels missing from crosswalk: {unknown_labels}")
        if flow_label_mismatches:
            raise ValueError(
                f"Observed targets outside their scenario flow's ontology: "
                f"{dict(flow_label_mismatches)}"
            )
        if missing_labels or nonconstant_conversations:
            raise ValueError(
                f"Unexpected target0 shape in {split}: missing={missing_labels}, "
                f"nonconstant_conversations={nonconstant_conversations}"
            )
        split_reports[split] = {
            "conversations": len(conversations),
            "decision_prefix_turn_rows": turn_rows,
            "target0_label_count": len(label_counts),
            "target0_turn_counts": dict(sorted(label_counts.items())),
            "target0_constant_within_conversation": True,
            "target0_valid_for_scenario_flow": True,
            "scenario_subflow_code_comparison": {
                "exact_label": scenario_exact,
                "label_prefix_with_variant_suffix": scenario_prefix_variant,
                "other_name_difference": scenario_other,
                "distinct_scenario_subflow_codes": len(scenario_variants),
                "note": "scenario.subflow is a generated scenario code; it is not the prediction label or an input feature.",
            },
        }

    if set(observed_action_counts) != kb_actions:
        raise ValueError(
            "Observed train/dev action labels differ from the pinned KB action catalog: "
            f"missing={sorted(kb_actions - set(observed_action_counts))}; "
            f"extra={sorted(set(observed_action_counts) - kb_actions)}"
        )

    report = {
        "status": "local_schema_audit",
        "source_commit": SOURCE_COMMIT,
        "source_hashes": {
            "data": sha256_file(args.data),
            "ontology": sha256_file(args.ontology),
            "guidelines": sha256_file(args.guidelines),
            "kb": sha256_file(args.kb),
            "crosswalk": sha256_file(args.mapping),
        },
        "scope": "The monolithic JSON file is parsed, but only train/dev branches are traversed; test labels are not inspected or scored by this audit.",
        "catalog": {
            "ontology_flows": len(intent_catalog),
            "ontology_intents": len(expected),
            "guideline_flows": len(guidelines),
            "crosswalk_entries": len(mappings),
            "crosswalk_coverage": "complete one-to-one coverage of ontology (flow, intent) pairs and guideline leaves",
            "intent_label_is_globally_unique": True,
            "kb_intent_sequences": len(kb),
            "distinct_kb_actions": len(kb_actions),
            "observed_train_dev_action_labels": len(observed_action_counts),
            "kb_actions_match_observed_action_catalog": set(observed_action_counts) == kb_actions,
            "observed_action_counts_train_dev": dict(sorted(observed_action_counts.items())),
        },
        "splits": split_reports,
        "limitations": [
            "This validates source-key coverage and target structure, not policy correctness or whether a guideline is appropriate for a real business.",
            "It does not evaluate intent prediction, action recommendation, or guideline text retrieval quality.",
            "scenario.flow/subflow are audited as metadata only and are not exported as model features.",
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
