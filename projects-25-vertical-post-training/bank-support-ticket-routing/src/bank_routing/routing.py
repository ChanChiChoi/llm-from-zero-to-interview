from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from bank_routing.catalog import compute_catalog_version
from bank_routing.data import PROJECT_ROOT


CATALOG_PATH = PROJECT_ROOT / "configs" / "intent-catalog.json"
POLICY_PATH = PROJECT_ROOT / "configs" / "routing-policy.json"
PREDICTION_FIELDS = {
    "request_id",
    "model_revision",
    "intent_id",
    "score_type",
    "top_score",
    "top_two_margin",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_catalog(path: Path = CATALOG_PATH) -> dict:
    catalog = read_json(path)
    intents = catalog.get("intents")
    if not isinstance(intents, list):
        raise ValueError("Intent catalog must contain an intents list.")
    ids = [item.get("intent_id") for item in intents if isinstance(item, dict)]
    if len(ids) != len(intents) or any(not isinstance(value, str) for value in ids):
        raise ValueError("Every catalog entry must have a string intent_id.")
    if len(ids) != len(set(ids)):
        raise ValueError("Intent catalog contains duplicate intent_id values.")
    if catalog.get("catalog_version") != compute_catalog_version(catalog):
        raise ValueError("Intent catalog content changed without a new catalog_version.")
    return catalog


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def route_prediction(prediction: object, catalog: dict, policy: dict) -> dict:
    canonical_policy = json.dumps(
        policy,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    policy_sha256 = hashlib.sha256(canonical_policy.encode("utf-8")).hexdigest()
    request_id = None
    if isinstance(prediction, dict):
        candidate_id = prediction.get("request_id")
        if isinstance(candidate_id, str) and candidate_id.strip():
            request_id = candidate_id

    intent_id = None
    model_revision = None
    if isinstance(prediction, dict):
        candidate_intent = prediction.get("intent_id")
        if isinstance(candidate_intent, str):
            intent_id = candidate_intent
        candidate_revision = prediction.get("model_revision")
        if isinstance(candidate_revision, str):
            model_revision = candidate_revision

    result = {
        "request_id": request_id,
        "decision": "manual_review",
        "reason_code": "invalid_prediction",
        "intent_id": None,
        "queue_id": None,
        "catalog_version": catalog.get("catalog_version"),
        "routing_policy_version": policy.get("policy_version"),
        "routing_policy_sha256": policy_sha256,
        "model_revision": model_revision,
    }

    if policy.get("fallback_action") != "manual_review":
        result["reason_code"] = "fallback_policy_invalid"
        return result
    if not isinstance(prediction, dict) or request_id is None:
        result["reason_code"] = "missing_request_id"
        return result
    if set(prediction) - PREDICTION_FIELDS:
        result["reason_code"] = "unexpected_prediction_fields"
        return result
    if model_revision is None or not model_revision.strip():
        result["reason_code"] = "missing_model_revision"
        return result

    known_intents = {item["intent_id"]: item for item in catalog["intents"]}
    if intent_id is None or intent_id not in known_intents:
        result["reason_code"] = "unknown_intent"
        return result
    result["intent_id"] = intent_id

    intent = known_intents[intent_id]
    if intent.get("source_status") != "active":
        result["reason_code"] = "retired_intent"
        return result
    always_review = policy.get("always_manual_review_intents", [])
    if not isinstance(always_review, list) or any(not isinstance(item, str) for item in always_review):
        result["reason_code"] = "manual_review_policy_invalid"
        return result
    if intent_id in always_review:
        result["reason_code"] = "manual_review_required_by_policy"
        return result
    if (
        intent.get("approval_status") != "approved"
        or not isinstance(intent.get("business_definition"), str)
        or not intent["business_definition"].strip()
        or not isinstance(intent.get("business_owner"), str)
        or not intent["business_owner"].strip()
    ):
        result["reason_code"] = "intent_definition_unapproved"
        return result

    intent_to_queue = policy.get("intent_to_queue")
    if not isinstance(intent_to_queue, dict):
        result["reason_code"] = "queue_mapping_invalid"
        return result
    mapping = intent_to_queue.get(intent_id)
    if (
        not isinstance(mapping, dict)
        or mapping.get("status") != "approved"
        or not isinstance(mapping.get("approved_by"), str)
        or not mapping["approved_by"].strip()
        or not isinstance(mapping.get("approved_at"), str)
        or not mapping["approved_at"].strip()
    ):
        result["reason_code"] = "queue_mapping_unapproved"
        return result
    queue_id = mapping.get("queue_id")
    queues = policy.get("queues", {})
    queue = queues.get(queue_id) if isinstance(queues, dict) and isinstance(queue_id, str) else None
    if (
        not isinstance(queue, dict)
        or queue.get("status") != "approved"
        or not isinstance(queue.get("owner"), str)
        or not queue["owner"].strip()
        or not isinstance(queue.get("approved_at"), str)
        or not queue["approved_at"].strip()
    ):
        result["reason_code"] = "queue_not_approved"
        return result

    if policy.get("status") != "approved" or policy.get("automatic_routing_enabled") is not True:
        result["reason_code"] = "automatic_routing_disabled"
        return result

    confidence = policy.get("confidence_policy", {})
    if not isinstance(confidence, dict):
        result["reason_code"] = "confidence_policy_unapproved"
        return result
    thresholds_by_intent = confidence.get("thresholds_by_intent")
    thresholds = (
        thresholds_by_intent.get(intent_id)
        if isinstance(thresholds_by_intent, dict)
        else None
    )
    report_hash = confidence.get("validation_report_sha256")
    if (
        confidence.get("status") != "approved"
        or confidence.get("model_revision") != model_revision
        or not isinstance(prediction.get("score_type"), str)
        or prediction.get("score_type") != confidence.get("score_type")
        or not isinstance(report_hash, str)
        or re.fullmatch(r"[0-9a-f]{64}", report_hash) is None
    ):
        result["reason_code"] = "confidence_policy_unapproved"
        return result
    if not isinstance(thresholds, dict):
        result["reason_code"] = "confidence_threshold_missing"
        return result

    top_score = prediction.get("top_score")
    margin = prediction.get("top_two_margin")
    score_floor = thresholds.get("minimum_top_score")
    margin_floor = thresholds.get("minimum_top_two_margin")
    if not all(_finite_number(value) for value in (top_score, margin, score_floor, margin_floor)) or margin < 0 or margin_floor < 0:
        result["reason_code"] = "confidence_values_missing_or_invalid"
        return result
    if top_score < score_floor or margin < margin_floor:
        result["reason_code"] = "below_review_threshold"
        return result

    result.update(
        {
            "decision": "queue_suggestion",
            "reason_code": "approved_mapping_and_thresholds",
            "queue_id": queue_id,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve a model intent into a reviewed queue suggestion or manual review."
    )
    parser.add_argument("--request-id", default="demo-request-001")
    parser.add_argument("--model-revision", default="contract-demo-model")
    parser.add_argument("--intent", required=True)
    parser.add_argument("--score-type")
    parser.add_argument("--top-score", type=float)
    parser.add_argument("--top-two-margin", type=float)
    args = parser.parse_args()

    prediction = {
        "request_id": args.request_id,
        "model_revision": args.model_revision,
        "intent_id": args.intent,
        "score_type": args.score_type,
        "top_score": args.top_score,
        "top_two_margin": args.top_two_margin,
    }
    catalog = read_catalog()
    policy = read_json(POLICY_PATH)
    print(json.dumps(route_prediction(prediction, catalog, policy), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
