#!/usr/bin/env python3
"""Replay the pinned ABCD CDS value-label mapper without writing sample text."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Callable

import tokenizers
import transformers
from transformers import BertTokenizer

from audit_dataset import SOURCE_COMMIT


TOKENIZER_REPO = "google-bert/bert-base-uncased"
TOKENIZER_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
TOKENIZERS_VERSION = "0.21.4"
TRANSFORMERS_VERSION = "4.48.3"
VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
MULTI_VALUE_ACTIONS = {"verify-identity", "validate-purchase"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_label_maps(ontology: dict) -> tuple[dict, dict, dict, list[str]]:
    enumerable: dict[str, list[str]] = {}
    value_list: list[str] = []
    for category, values in ontology["values"]["enumerable"].items():
        enumerable[category] = [value.lower() for value in values]
        for value in values:
            # Keep the pinned processor's exact duplicate check and label order.
            if value not in value_list:
                value_list.append(value.lower())

    value_to_id = {value: idx for idx, value in enumerate(value_list)}
    action_values = {
        action: fields
        for actions in ontology["actions"].values()
        for action, fields in actions.items()
    }
    non_enumerable_fields = {
        field
        for fields in ontology["values"]["non_enumerable"].values()
        for field in fields
    }
    special_tokens = [
        f"<{field}>"
        for fields in ontology["values"]["non_enumerable"].values()
        for field in fields
    ]
    return value_to_id, action_values, non_enumerable_fields, special_tokens


def map_value(
    context: list[str],
    action: str,
    value,
    potential_values: list[str],
    tokenize_text: Callable[[str], tuple[str, ...]],
    value_to_id: dict,
    enumerable: dict,
) -> tuple[int, str, dict]:
    """Mirror BaseProcessor.value_to_id, returning only non-text diagnostics."""
    action_tokens = tokenize_text(action)
    filtered: list[str] = []
    seen_tokens: set[str] = set()
    for utterance in context:
        # Deliberately use the source split behavior: this is speaker|text input.
        _speaker, text = utterance.split("|")
        for token in tokenize_text(text):
            if token in seen_tokens:
                continue
            if len(token) > 2:
                filtered.append(token)
                seen_tokens.add(token)

    effective_max = 100 - (len(action_tokens) + 3)
    context_tokens = filtered[-effective_max:]
    target_id = -1
    route = "unmapped"
    for option in potential_values:
        if option in enumerable:
            if value in enumerable[option]:
                target_id = value_to_id[value]
                route = "enumerable"
        else:
            entity = f"<{option}>"
            if entity in context_tokens:
                target_id = len(value_to_id) + context_tokens.index(entity)
                route = "context_copy"
        if target_id >= 0:
            break

    diagnostics = {
        "action_token_count": len(action_tokens),
        "filtered_context_token_count": len(filtered),
        "context_token_count_after_100_token_window": len(context_tokens),
        "effective_context_limit": effective_max,
    }
    return target_id, route, diagnostics


def audit_split(rows: list[dict], ontology: dict, tokenizer: BertTokenizer) -> dict:
    value_to_id, action_values, _non_enumerable_fields, _ = build_label_maps(ontology)
    enumerable = {
        category: [value.lower() for value in values]
        for category, values in ontology["values"]["enumerable"].items()
    }

    totals = Counter()
    routes = Counter()
    by_action: dict[str, Counter] = defaultdict(Counter)
    max_context_limit_events = 0

    @lru_cache(maxsize=65536)
    def tokenize_text(text: str) -> tuple[str, ...]:
        return tuple(tokenizer.tokenize(text))

    for row in rows:
        turns = row.get("delexed", [])
        context: list[str] = []
        for turn in turns:
            speaker = turn.get("speaker")
            text = turn.get("text", "")
            utterance = f"{speaker}|{text}"
            if speaker == "agent":
                totals["cds_feature_rows"] += 1
                totals["agent_decision_rows"] += 1
            elif speaker == "action":
                targets = turn.get("targets", [])
                action = targets[2]
                values = targets[3]
                if action not in action_values:
                    raise ValueError("Found an action missing from the pinned ontology")
                potential_values = action_values[action]
                totals["raw_action_events"] += 1
                by_action[action]["raw_action_events"] += 1

                if not potential_values:
                    totals["cds_feature_rows"] += 1
                    totals["action_rows_without_value_fields"] += 1
                    by_action[action]["action_rows_without_value_fields"] += 1
                else:
                    if not isinstance(values, list):
                        raise ValueError("A value-bearing action has a non-list target")
                    if action in MULTI_VALUE_ACTIONS:
                        # The pinned CDS source expands with zip(a/b/c, values).
                        values_to_map = list(zip(("a", "b", "c"), values))
                    else:
                        values_to_map = [(None, values[0])]

                    totals["action_rows_with_value_fields"] += 1
                    by_action[action]["action_rows_with_value_fields"] += 1
                    for _position, value in values_to_map:
                        label_id, route, diagnostics = map_value(
                            context,
                            action,
                            value,
                            potential_values,
                            tokenize_text,
                            value_to_id,
                            enumerable,
                        )
                        totals["source_value_slot_candidates"] += 1
                        totals["cds_feature_rows"] += 1
                        by_action[action]["source_value_slot_candidates"] += 1
                        by_action[action]["cds_feature_rows"] += 1
                        routes[route] += 1
                        by_action[action][f"mapping_route_{route}"] += 1
                        if label_id >= 0:
                            totals["value_label_nonnegative"] += 1
                            by_action[action]["value_label_nonnegative"] += 1
                        else:
                            totals["value_label_minus_one_for_candidate_slot"] += 1
                            by_action[action]["value_label_minus_one_for_candidate_slot"] += 1
                        if diagnostics["effective_context_limit"] <= 0:
                            max_context_limit_events += 1
            else:
                totals["other_raw_turns"] += 1
            context.append(utterance)

        if turns:
            totals["terminal_derived_rows"] += 1
            totals["cds_feature_rows"] += 1

    totals["value_label_minus_one_or_not_applicable_rows"] = (
        totals["cds_feature_rows"] - totals["value_label_nonnegative"]
    )
    denominator = totals["value_label_nonnegative"]
    candidate_slots = totals["source_value_slot_candidates"]
    return {
        "conversations": len(rows),
        "raw_action_events": totals["raw_action_events"],
        "action_rows_with_value_fields": totals["action_rows_with_value_fields"],
        "action_rows_without_value_fields": totals["action_rows_without_value_fields"],
        "source_value_slot_candidates": candidate_slots,
        "value_label_nonnegative": denominator,
        "value_evaluator_denominator": denominator,
        "candidate_slots_excluded_from_value_evaluator": totals[
            "value_label_minus_one_for_candidate_slot"
        ],
        "candidate_slot_mapping_routes": dict(sorted(routes.items())),
        "all_cds_feature_rows_including_agent_and_terminal_rows": totals[
            "cds_feature_rows"
        ],
        "cds_rows_with_value_label_minus_one_or_not_applicable": totals[
            "value_label_minus_one_or_not_applicable_rows"
        ],
        "terminal_derived_rows": totals["terminal_derived_rows"],
        "action_token_length_made_context_limit_nonpositive": max_context_limit_events,
        "by_action": {
            action: dict(sorted(counts.items()))
            for action, counts in sorted(by_action.items())
        },
        "denominator_definition": "The exact count of emitted CDS value labels >= 0; the pinned evaluator uses the same predicate for Value_Accuracy, and CrossEntropyLoss(ignore_index=-1) excludes -1 targets.",
        "validity_boundary": "A nonnegative label means the pinned mapper assigned an enumerable class or a context-copy token position. It does not establish that the chosen value is semantically correct or policy-approved.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--dataset-audit", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--vocab", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"Expected transformers=={TRANSFORMERS_VERSION}")
    if tokenizers.__version__ != TOKENIZERS_VERSION:
        raise RuntimeError(f"Expected tokenizers=={TOKENIZERS_VERSION}")

    source_audit = read_json(args.dataset_audit)
    ontology = read_json(args.ontology)
    if source_audit.get("source_commit") != SOURCE_COMMIT:
        raise ValueError("Dataset audit source revision does not match this pinned audit")
    data_hash = sha256_file(args.data)
    if source_audit.get("sha256") != data_hash:
        raise ValueError("Raw dataset hash does not match the recorded dataset audit")
    vocab_hash = sha256_file(args.vocab)
    if vocab_hash != VOCAB_SHA256:
        raise ValueError("BERT vocabulary hash does not match the pinned tokenizer revision")

    tokenizer = BertTokenizer(vocab_file=str(args.vocab), do_lower_case=True)
    base_vocab_size = len(tokenizer)
    if base_vocab_size != 30522:
        raise ValueError("Pinned BERT vocabulary did not load with the expected base size")
    _value_to_id, _action_values, _non_enumerable_fields, special_tokens = build_label_maps(
        ontology
    )
    added_token_count = tokenizer.add_tokens(special_tokens)

    with gzip.open(args.data, "rt", encoding="utf-8") as stream:
        dataset = json.load(stream)
    missing_splits = {"train", "dev", "test"} - set(dataset)
    if missing_splits:
        raise ValueError("Pinned dataset must contain train/dev/test splits")

    splits = {
        name: audit_split(rows, ontology, tokenizer)
        for name, rows in dataset.items()
        if name in {"train", "dev", "test"}
    }
    for name, split_report in splits.items():
        split_audit = source_audit["split_summaries"][name]
        candidate_audit = split_audit["action_value_domain_audit"]
        row_audit = split_audit["cds_sample_key_audit"]
        if split_report["source_value_slot_candidates"] != candidate_audit[
            "source_value_slot_candidates"
        ]:
            raise ValueError(f"{name} slot expansion differs from the structural audit")
        if split_report["all_cds_feature_rows_including_agent_and_terminal_rows"] != row_audit[
            "rows_total"
        ]:
            raise ValueError(f"{name} CDS row expansion differs from the structural audit")
        split_report["independent_source_derived_count_checks"] = {
            "candidate_slots_match_static_audit": True,
            "expanded_cds_rows_match_static_audit": True,
        }
        split_report["comparison_with_prior_static_value_triage"] = {
            "static_candidates_with_any_mapping_path": candidate_audit[
                "candidate_with_any_source_mapping_path"
            ],
            "exact_nonnegative_labels_minus_static_any_path": split_report[
                "value_label_nonnegative"
            ] - candidate_audit["candidate_with_any_source_mapping_path"],
            "static_triage_scope": "case-insensitive raw text/ontology membership only; it does not apply BERT token filtering, deduplication, or context truncation",
        }
    report = {
        "status": "exact_source_mapper_replay_with_pinned_bert_tokenizer",
        "source_commit": SOURCE_COMMIT,
        "raw_dataset_sha256": data_hash,
        "dataset_audit_sha256": sha256_file(args.dataset_audit),
        "ontology_sha256": sha256_file(args.ontology),
        "tokenizer": {
            "repo": TOKENIZER_REPO,
            "revision": TOKENIZER_REVISION,
            "vocab_sha256": vocab_hash,
            "vocab_size_before_added_entity_tokens": base_vocab_size,
            "non_enumerable_entity_tokens_registered": len(special_tokens),
            "new_tokens_added": added_token_count,
            "vocab_size_after_added_entity_tokens": len(tokenizer),
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "class": "transformers.BertTokenizer",
            "do_lower_case": True,
        },
        "scope": "Aggregate train/dev/test value-mapper replay only; no dialogue text, target value, scenario value, or sample-level token sequence is written. The test counts are descriptive audit results; prior project work has already inspected test for fixed structural diagnostics, and no model or threshold is selected here.",
        "source_mapper_semantics": "Replays the pinned CDS value_to_id behavior: tokenize action and prior context; preserve first occurrence while deduplicating tokens; retain only token strings longer than two characters; keep the final 100-(action_tokens+3) context tokens; select the first enumerable or entity-marker mapping in ontology field order.",
        "upstream_configuration_boundary": "The pinned ABCD CDS run.sh selects model_type=bert, while load_tokenizer calls BertTokenizer.from_pretrained('bert-base-uncased') without a model revision. This replay freezes the current Hugging Face tokenizer revision and library versions for this project; it does not claim to recover the exact tokenizer artifact used for the authors' original run.",
        "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "report": str(args.output),
        "tokenizer_revision": TOKENIZER_REVISION,
        "vocab_sha256": vocab_hash,
        "splits": {
            name: {
                "conversations": values["conversations"],
                "source_value_slot_candidates": values["source_value_slot_candidates"],
                "value_evaluator_denominator": values["value_evaluator_denominator"],
                "candidate_slots_excluded_from_value_evaluator": values[
                    "candidate_slots_excluded_from_value_evaluator"
                ],
            }
            for name, values in splits.items()
        },
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
