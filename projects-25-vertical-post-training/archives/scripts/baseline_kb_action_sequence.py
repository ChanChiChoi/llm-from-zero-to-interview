#!/usr/bin/env python3
"""Evaluate a conservative action-order rule from prior action logs and KB plans."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


INTENT_VIEWS = ("text_only", "role_tagged")
NEXT_STEP_VIEW = "role_tagged"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_gzip(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_jsonl(path: Path) -> dict[str, dict]:
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            sample_id = row["sample_id"]
            if sample_id in result:
                raise ValueError(f"Duplicate prediction ID: {sample_id}")
            result[sample_id] = row
    return result


def recommend_next_action(intent: str, prior_actions: list[str], kb: dict) -> tuple[str | None, str]:
    sequence = kb.get(intent)
    if not isinstance(sequence, list) or not sequence:
        return None, "missing_kb_sequence"
    if prior_actions != sequence[: len(prior_actions)]:
        return None, "history_not_kb_prefix"
    if len(prior_actions) == len(sequence):
        return None, "kb_sequence_complete"
    return sequence[len(prior_actions)], "candidate_ready"


def summarize_action_candidates(
    records: list[dict], candidate_results: list[tuple[str | None, str]]
) -> dict:
    action_rows = [index for index, row in enumerate(records) if row["gold_next_step"] == "take_action"]
    status_counts = Counter(candidate_results[index][1] for index in action_rows)
    available = [index for index in action_rows if candidate_results[index][0] is not None]
    correct = [
        index
        for index in available
        if candidate_results[index][0] == records[index]["gold_action_label"]
    ]
    wrong_pairs = Counter(
        (candidate_results[index][0], records[index]["gold_action_label"])
        for index in available
        if candidate_results[index][0] != records[index]["gold_action_label"]
    )
    return {
        "gold_take_action_rows": len(action_rows),
        "candidate_coverage": round(len(available) / len(action_rows), 6) if action_rows else 0.0,
        "candidate_accuracy_when_present": round(len(correct) / len(available), 6) if available else 0.0,
        "correct_action_rate_over_all_take_action_rows": round(len(correct) / len(action_rows), 6) if action_rows else 0.0,
        "state_counts_on_gold_take_action_rows": dict(sorted(status_counts.items())),
        "top_wrong_action_pairs": [
            {"candidate": candidate, "gold_action": gold, "count": count}
            for (candidate, gold), count in wrong_pairs.most_common(15)
        ],
    }


def summarize_combined_route(
    records: list[dict],
    next_step_predictions: list[str],
    candidate_results: list[tuple[str | None, str]],
) -> dict:
    correct_step_or_action = 0
    action_suggestions = 0
    correct_action_suggestions = 0
    predicted_take_action = 0
    fallback_reviews = 0
    for index, row in enumerate(records):
        predicted_step = next_step_predictions[index]
        candidate, _ = candidate_results[index]
        if predicted_step == "retrieve_utterance":
            correct_step_or_action += row["gold_next_step"] == "retrieve_utterance"
        elif predicted_step == "take_action":
            predicted_take_action += 1
            if candidate is None:
                fallback_reviews += 1
            else:
                action_suggestions += 1
                if (
                    row["gold_next_step"] == "take_action"
                    and candidate == row["gold_action_label"]
                ):
                    correct_action_suggestions += 1
                    correct_step_or_action += 1
    return {
        "rows": len(records),
        "next_step_prediction_accuracy": round(
            sum(
                prediction == row["gold_next_step"]
                for prediction, row in zip(next_step_predictions, records)
            )
            / len(records),
            6,
        ),
        "predicted_take_action_rows": predicted_take_action,
        "action_suggestion_rows_after_prefix_gate": action_suggestions,
        "manual_review_fallback_rows_after_prefix_gate": fallback_reviews,
        "action_suggestion_precision": round(
            correct_action_suggestions / action_suggestions, 6
        )
        if action_suggestions
        else 0.0,
        "action_suggestion_recall_over_gold_take_action": round(
            correct_action_suggestions
            / sum(row["gold_next_step"] == "take_action" for row in records),
            6,
        ),
        "step_type_plus_exact_action_accuracy": round(
            correct_step_or_action / len(records), 6
        ),
        "metric_boundary": "retrieve_utterance is scored only as next-step type; no reply text/rank is generated or evaluated",
    }


def first_per_conversation(records: list[dict]) -> list[int]:
    seen: set[object] = set()
    indexes = []
    for index, row in enumerate(records):
        if row["convo_id"] not in seen:
            seen.add(row["convo_id"])
            indexes.append(index)
    return indexes


def write_error_ledger(
    path: Path,
    records: list[dict],
    intent_predictions: dict[str, dict[str, str]],
    step_predictions: list[str],
    candidates: dict[str, list[tuple[str | None, str]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(records):
            result = {
                "sample_id": row["sample_id"],
                "gold_subflow": row["gold_subflow"],
                "gold_next_step": row["gold_next_step"],
                "gold_action_label": row["gold_action_label"],
                "prior_action_count": len(row["prior_action_names"]),
                "predicted_next_step": step_predictions[index],
                "routes": {},
            }
            for route, candidate_results in candidates.items():
                candidate, status = candidate_results[index]
                result["routes"][route] = {
                    "intent": intent_predictions[route][row["sample_id"]],
                    "candidate_action": candidate,
                    "sequence_status": status,
                }
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-samples", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--next-step-predictions", required=True, type=Path)
    parser.add_argument("--intent-predictions", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--errors-output", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    mapping_doc = json.loads(args.mapping.read_text(encoding="utf-8"))
    intent_labels = {row["intent"] for row in mapping_doc["mappings"]}
    kb = json.loads(args.kb.read_text(encoding="utf-8"))
    if set(kb) != intent_labels:
        raise ValueError("KB subflow keys must exactly match the 55-label intent crosswalk")
    if any(not isinstance(steps, list) or not steps for steps in kb.values()):
        raise ValueError("Every intent must have a non-empty KB action sequence")

    all_samples = read_jsonl_gzip(args.dev_samples)
    step_predictions_by_id = read_jsonl(args.next_step_predictions)
    intent_predictions_by_id = read_jsonl(args.intent_predictions)
    all_sample_ids = {row["sample_id"] for row in all_samples}
    if set(step_predictions_by_id) != all_sample_ids:
        raise ValueError("Next-step predictions do not align exactly with dev sample IDs")
    eligible_samples = [
        row for row in all_samples if int(row["prior_customer_turn_count"]) > 0
    ]
    eligible_ids = {row["sample_id"] for row in eligible_samples}
    if set(intent_predictions_by_id) != eligible_ids:
        raise ValueError("Intent predictions do not align exactly with customer-context dev IDs")
    for row in eligible_samples:
        if row["gold_next_step"] == "take_action" and not row["gold_action_label"]:
            raise ValueError("take_action row is missing its action label")

    route_intents: dict[str, dict[str, str]] = {
        "oracle_subflow": {},
        "predicted_text_only": {},
        "predicted_role_tagged": {},
    }
    predicted_steps: list[str] = []
    for row in eligible_samples:
        intent_row = intent_predictions_by_id[row["sample_id"]]
        route_intents["oracle_subflow"][row["sample_id"]] = row["gold_subflow"]
        route_intents["predicted_text_only"][row["sample_id"]] = intent_row["predictions"][
            "text_only"
        ]["top1_intent"]
        route_intents["predicted_role_tagged"][row["sample_id"]] = intent_row[
            "predictions"
        ]["role_tagged"]["top1_intent"]
        predicted_steps.append(
            step_predictions_by_id[row["sample_id"]]["predictions"][NEXT_STEP_VIEW]
        )

    candidates_by_route = {
        route: [
            recommend_next_action(
                route_intents[route][row["sample_id"]], row["prior_action_names"], kb
            )
            for row in eligible_samples
        ]
        for route in route_intents
    }
    first_indexes = first_per_conversation(eligible_samples)
    route_metrics = {}
    for route, candidates in candidates_by_route.items():
        route_metrics[route] = {
            "action_candidates_on_gold_take_action_rows": summarize_action_candidates(
                eligible_samples, candidates
            ),
            "combined_with_role_tagged_next_step_model": summarize_combined_route(
                eligible_samples, predicted_steps, candidates
            ),
            "combined_on_first_eligible_decision_per_conversation": summarize_combined_route(
                [eligible_samples[index] for index in first_indexes],
                [predicted_steps[index] for index in first_indexes],
                [candidates[index] for index in first_indexes],
            ),
            "sequence_status_counts": dict(sorted(Counter(state for _, state in candidates).items())),
        }

    report = {
        "status": "local_dev_rule_baseline",
        "source_commit": manifest["source_commit"],
        "source_sha256": manifest["source_sha256"],
        "kb_sha256": sha256_file(args.kb),
        "mapping_sha256": sha256_file(args.mapping),
        "scope": "dev only; test predictions and labels are not used",
        "eligible_dev_rows": len(eligible_samples),
        "eligible_dev_conversations": len(first_indexes),
        "gold_take_action_rows": sum(
            row["gold_next_step"] == "take_action" for row in eligible_samples
        ),
        "rule_contract": {
            "intent_source": "gold target0 only in the explicitly labeled oracle route; otherwise the train-fitted subflow classifier top-1",
            "state_source": "structured action labels from prior completed action turns; current action target is excluded",
            "candidate_rule": "emit the first KB action only when all prior action events exactly match a prefix of that intent's pinned KB sequence",
            "fallback": "no automatic action suggestion when the prior action log is off the KB list prefix, the list is complete, or the KB list is missing",
        },
        "routes": route_metrics,
        "limitations": [
            "The KB arrays are not proven to be normative total-order policies. Four pinned ABCD task instructions explicitly permit arbitrary action order, so strict-prefix exact-match scores cannot be read as policy-validity scores for those intents.",
            "The strict-prefix rule ignores conditional branches and repetitions; off-sequence histories are held for review rather than forced into a guess.",
            "The prior action log is reconstructed from earlier raw action targets. A live system would need an equivalent audited workflow event log.",
            "Oracle-subflow metrics are an upper-bound diagnostic and must not be mixed with predicted-intent results.",
            "The rule evaluates action names only; it does not generate or evaluate values, replies, end_conversation, or the policy rationale text.",
            "The combined score checks next-step type and exact action only; retrieve_utterance is scored as a type, not as a response candidate or customer-facing reply.",
            "This is one dev comparison, not a production estimate or business-policy approval.",
        ],
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered, encoding="utf-8")
    if args.errors_output:
        write_error_ledger(
            args.errors_output,
            eligible_samples,
            route_intents,
            predicted_steps,
            candidates_by_route,
        )
    print(
        json.dumps(
            {
                "report": str(args.report),
                "eligible_dev_rows": len(eligible_samples),
                "routes": {
                    route: {
                        "action_candidate_coverage": metrics[
                            "action_candidates_on_gold_take_action_rows"
                        ]["candidate_coverage"],
                        "action_candidate_accuracy_when_present": metrics[
                            "action_candidates_on_gold_take_action_rows"
                        ]["candidate_accuracy_when_present"],
                        "combined_step_type_and_action_accuracy": metrics[
                            "combined_with_role_tagged_next_step_model"
                        ]["step_type_plus_exact_action_accuracy"],
                    }
                    for route, metrics in route_metrics.items()
                },
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
