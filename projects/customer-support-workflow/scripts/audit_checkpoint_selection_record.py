#!/usr/bin/env python3
"""Audit a checkpoint-selection evidence record without ranking candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


FORMAT = "b25-checkpoint-selection-v0.1"
HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_SPLITS = {"calibration", "dev", "holdout"}
REPO_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, help="JSON evidence record stored outside the repository.")
    return parser.parse_args()


def load_record(path_text: str) -> dict[str, Any]:
    path = Path(path_text).expanduser().resolve()
    if path.is_relative_to(REPO_ROOT):
        raise ValueError("Store the filled selection record outside the repository.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("The selection record root must be a JSON object.")
    return value


def is_hash(value: Any) -> bool:
    return isinstance(value, str) and HASH_PATTERN.fullmatch(value) is not None


def candidate_set_digest(candidates: list[dict[str, Any]]) -> str | None:
    if not candidates or any(
        not isinstance(row.get("candidate_id"), str)
        or not isinstance(row.get("model_id"), str)
        or not isinstance(row.get("model_revision"), str)
        or not isinstance(row.get("stage"), str)
        or not isinstance(row.get("method"), str)
        or not isinstance(row.get("target_mode"), str)
        or (not (isinstance(row.get("stage"), str) and row.get("stage") in {"base", "instruct"})
            and not (is_hash(row.get("adapter_sha256")) or is_hash(row.get("checkpoint_manifest_sha256"))))
        or (row.get("parent_artifact_sha256") is not None and not is_hash(row.get("parent_artifact_sha256")))
        or (row.get("parent_candidate_id") is not None and not isinstance(row.get("parent_candidate_id"), str))
        for row in candidates
    ):
        return None
    canonical = [
        {
            "candidate_id": row["candidate_id"],
            "model_id": row["model_id"],
            "model_revision": row["model_revision"],
            "stage": row["stage"],
            "method": row["method"],
            "target_mode": row["target_mode"],
            "adapter_sha256": row.get("adapter_sha256"),
            "checkpoint_manifest_sha256": row.get("checkpoint_manifest_sha256"),
            "parent_candidate_id": row.get("parent_candidate_id"),
            "parent_artifact_sha256": row.get("parent_artifact_sha256"),
        }
        for row in candidates
    ]
    canonical.sort(key=lambda row: (str(row["candidate_id"]), row["model_id"], row["model_revision"]))
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit(record: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    missing: list[str] = []
    protocol = record.get("evaluation_protocol")
    selection = record.get("selection")
    candidates = record.get("candidates")
    if record.get("format") != FORMAT:
        errors.append(f"format must be {FORMAT!r}.")
    if not isinstance(protocol, dict):
        protocol = {}
        errors.append("evaluation_protocol must be an object.")
    if not isinstance(selection, dict):
        selection = {}
        errors.append("selection must be an object.")
    if not isinstance(candidates, list):
        candidates = []
        errors.append("candidates must be an array.")

    if not protocol.get("protocol_id") or str(protocol.get("protocol_id")).startswith("TODO"):
        missing.append("evaluation_protocol.protocol_id")
    if not is_hash(protocol.get("protocol_sha256")):
        missing.append("evaluation_protocol.protocol_sha256")
    if protocol.get("selection_split") != "dev":
        errors.append("evaluation_protocol.selection_split must be 'dev'.")
    if not candidates:
        missing.append("candidates (at least one candidate with evidence)")

    candidate_ids: set[str] = set()
    valid_candidates: list[dict[str, Any]] = []
    comparable: dict[tuple[Any, ...], set[str]] = {}
    metric_names_by_group: dict[tuple[Any, ...], dict[str, set[str]]] = {}
    for index, candidate in enumerate(candidates):
        prefix = f"candidates[{index}]"
        if not isinstance(candidate, dict):
            errors.append(f"{prefix} must be an object.")
            continue
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            missing.append(f"{prefix}.candidate_id")
        elif candidate_id in candidate_ids:
            errors.append(f"duplicate candidate_id {candidate_id!r}.")
        else:
            candidate_ids.add(candidate_id)

        if not isinstance(candidate.get("model_id"), str) or not candidate["model_id"].strip() or candidate["model_id"].startswith("TODO"):
            missing.append(f"{prefix}.model_id")
        if candidate.get("adapter_sha256") is not None and not is_hash(candidate.get("adapter_sha256")):
            errors.append(f"{prefix}.adapter_sha256 must be a lowercase SHA-256 digest or null.")
        if candidate.get("checkpoint_manifest_sha256") is not None and not is_hash(candidate.get("checkpoint_manifest_sha256")):
            errors.append(f"{prefix}.checkpoint_manifest_sha256 must be a lowercase SHA-256 digest or null.")
        if candidate.get("parent_artifact_sha256") is not None and not is_hash(candidate.get("parent_artifact_sha256")):
            errors.append(f"{prefix}.parent_artifact_sha256 must be a lowercase SHA-256 digest or null.")
        if candidate.get("parent_candidate_id") is not None and not isinstance(candidate.get("parent_candidate_id"), str):
            errors.append(f"{prefix}.parent_candidate_id must be a string or null.")
        if not isinstance(candidate.get("stage"), str) or not candidate["stage"].strip() or candidate["stage"].startswith("TODO"):
            missing.append(f"{prefix}.stage")
        if not isinstance(candidate.get("method"), str) or not candidate["method"].strip() or candidate["method"].startswith("TODO"):
            missing.append(f"{prefix}.method")
        if not isinstance(candidate.get("target_mode"), str) or not candidate["target_mode"].strip() or candidate["target_mode"].startswith("TODO"):
            missing.append(f"{prefix}.target_mode")
        if not isinstance(candidate.get("model_revision"), str) or not candidate["model_revision"].strip() or candidate["model_revision"].startswith("TODO"):
            missing.append(f"{prefix}.model_revision")
        if not (isinstance(candidate.get("stage"), str) and candidate.get("stage") in {"base", "instruct"}) and not (
            is_hash(candidate.get("adapter_sha256")) or is_hash(candidate.get("checkpoint_manifest_sha256"))
        ):
            missing.append(f"{prefix}.adapter_sha256 or checkpoint_manifest_sha256")
        disposition = candidate.get("disposition")
        if not isinstance(disposition, str) or disposition not in {
            "pending", "selected", "not_selected", "kept_as_reference", "blocked"
        }:
            errors.append(f"{prefix}.disposition has an unsupported value.")
        evaluations = candidate.get("evaluations", [])
        if not isinstance(evaluations, list):
            errors.append(f"{prefix}.evaluations must be an array.")
            evaluations = []
        valid_dev_evaluation = False
        for eval_index, evaluation in enumerate(evaluations):
            eval_prefix = f"{prefix}.evaluations[{eval_index}]"
            if not isinstance(evaluation, dict):
                errors.append(f"{eval_prefix} must be an object.")
                continue
            split = evaluation.get("split")
            if not isinstance(split, str) or split not in ALLOWED_SPLITS:
                errors.append(f"{eval_prefix}.split must be calibration, dev, or holdout.")
            if split == "holdout":
                if selection.get("status") != "frozen":
                    errors.append(f"{eval_prefix}: holdout evidence is forbidden before selection is frozen.")
                if candidate_id != selection.get("selected_candidate_id"):
                    errors.append(f"{eval_prefix}: holdout evidence may belong only to the selected candidate.")
            if split == "dev":
                valid_dev_evaluation = True
            contract_hash = evaluation.get("evaluation_contract_sha256")
            if not is_hash(contract_hash):
                missing.append(f"{eval_prefix}.evaluation_contract_sha256")
            for field in ("data_manifest_sha256", "result_sha256"):
                if not is_hash(evaluation.get(field)):
                    missing.append(f"{eval_prefix}.{field}")
            for field in ("evaluation_id", "evaluator_id", "evaluator_revision"):
                if (
                    not isinstance(evaluation.get(field), str)
                    or not evaluation[field].strip()
                    or evaluation[field].startswith("TODO")
                ):
                    missing.append(f"{eval_prefix}.{field}")
            sample_count = evaluation.get("sample_count")
            family_count = evaluation.get("family_count")
            if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 1:
                missing.append(f"{eval_prefix}.sample_count")
            if not isinstance(family_count, int) or isinstance(family_count, bool) or family_count < 1:
                missing.append(f"{eval_prefix}.family_count")
            metrics = evaluation.get("metrics", [])
            if not isinstance(metrics, list) or not metrics:
                missing.append(f"{eval_prefix}.metrics")
                continue
            metric_names: set[str] = set()
            for metric_index, metric in enumerate(metrics):
                metric_prefix = f"{eval_prefix}.metrics[{metric_index}]"
                if not isinstance(metric, dict):
                    errors.append(f"{metric_prefix} must be an object.")
                    continue
                value = metric.get("value")
                if not isinstance(metric.get("name"), str) or not metric["name"].strip():
                    missing.append(f"{metric_prefix}.name")
                else:
                    metric_names.add(metric["name"])
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                    missing.append(f"{metric_prefix}.value")
            data_hash = evaluation.get("data_manifest_sha256")
            evaluation_id = evaluation.get("evaluation_id")
            target_mode = candidate.get("target_mode")
            if (
                is_hash(contract_hash) and is_hash(data_hash)
                and isinstance(split, str) and split in ALLOWED_SPLITS
                and isinstance(candidate_id, str) and isinstance(evaluation_id, str)
                and isinstance(target_mode, str)
                and isinstance(sample_count, int) and not isinstance(sample_count, bool)
                and isinstance(family_count, int) and not isinstance(family_count, bool)
            ):
                group_key = (
                    contract_hash, split, data_hash, evaluation_id, target_mode,
                    sample_count, family_count,
                )
                comparable.setdefault(group_key, set()).add(candidate_id)
                metric_names_by_group.setdefault(group_key, {})[candidate_id] = metric_names
        if not valid_dev_evaluation:
            missing.append(f"{prefix}.at least one dev evaluation")

        gates = candidate.get("gates", [])
        if not isinstance(gates, list):
            errors.append(f"{prefix}.gates must be an array.")
            gates = []
        if not gates:
            missing.append(f"{prefix}.gates (record applicable gates or an explicit non-applicability decision)")
        for gate_index, gate in enumerate(gates):
            gate_prefix = f"{prefix}.gates[{gate_index}]"
            if not isinstance(gate, dict):
                errors.append(f"{gate_prefix} must be an object.")
                continue
            if not gate.get("gate_id") or str(gate.get("gate_id")).startswith("TODO"):
                missing.append(f"{gate_prefix}.gate_id")
            if not gate.get("rule_revision") or str(gate.get("rule_revision")).startswith("TODO"):
                missing.append(f"{gate_prefix}.rule_revision")
            if not isinstance(gate.get("required"), bool):
                errors.append(f"{gate_prefix}.required must be boolean.")
            if not isinstance(gate.get("status"), str) or gate.get("status") not in {
                "pending", "pass", "fail", "not_applicable"
            }:
                errors.append(f"{gate_prefix}.status has an unsupported value.")
            gate_status = gate.get("status")
            if gate.get("required") is True and (
                not isinstance(gate_status, str) or gate_status not in {"pass", "fail"}
            ):
                missing.append(f"{gate_prefix}.required gate decision")
            if isinstance(gate_status, str) and gate_status in {"pass", "fail"} and not is_hash(gate.get("evidence_sha256")):
                missing.append(f"{gate_prefix}.evidence_sha256")
        if (
            isinstance(candidate_id, str) and candidate_id.strip()
            and isinstance(candidate.get("model_id"), str) and candidate.get("model_id").strip()
            and isinstance(candidate.get("model_revision"), str) and candidate.get("model_revision").strip()
        ):
            valid_candidates.append(candidate)

    comparable_groups = []
    for group_key, ids in sorted(comparable.items()):
        metric_sets = metric_names_by_group.get(group_key, {})
        same_metrics = len(metric_sets) == len(ids) and len({tuple(sorted(names)) for names in metric_sets.values()}) == 1
        if len(ids) >= 2 and not same_metrics:
            errors.append(f"evaluation contract {group_key[0]} has different metric names across candidate records.")
        comparable_groups.append(
            {
                "evaluation_contract_sha256": group_key[0],
                "split": group_key[1],
                "data_manifest_sha256": group_key[2],
                "evaluation_id": group_key[3],
                "target_mode": group_key[4],
                "sample_count": group_key[5],
                "family_count": group_key[6],
                "candidate_ids": sorted(ids),
                "metric_names_match": same_metrics,
                "direct_pairwise_comparison_possible": len(ids) >= 2 and same_metrics,
            }
        )
    frozen = selection.get("status") == "frozen"
    has_dev_comparison = any(
        group["direct_pairwise_comparison_possible"] and group["split"] in {"calibration", "dev"}
        for group in comparable_groups
    )
    if not frozen and not has_dev_comparison:
        missing.append("at least two candidates sharing a calibration/dev evaluation contract")
    selection_status = selection.get("status")
    if not isinstance(selection_status, str) or selection_status not in {"pending", "frozen"}:
        errors.append("selection.status must be 'pending' or 'frozen'.")
    computed_candidate_digest = candidate_set_digest(valid_candidates)
    if frozen:
        selected_id = selection.get("selected_candidate_id")
        if not isinstance(selected_id, str) or selected_id not in candidate_ids:
            errors.append("frozen selection must name an existing selected_candidate_id.")
        if not selection.get("frozen_at"):
            missing.append("selection.frozen_at")
        if not str(selection.get("rationale", "")).strip():
            missing.append("selection.rationale")
        if not is_hash(computed_candidate_digest):
            missing.append("candidate identities and artifacts needed for candidate_set_sha256")
        elif selection.get("candidate_set_sha256") != computed_candidate_digest:
            errors.append("selection.candidate_set_sha256 does not match the candidate ids and artifact hashes.")
        selected_is_comparable = any(
            selected_id in group["candidate_ids"] and group["direct_pairwise_comparison_possible"]
            and group["split"] in {"calibration", "dev"}
            for group in comparable_groups
        )
        if not selected_is_comparable:
            errors.append("selected candidate must share a calibration/dev evaluation contract with at least one other candidate.")
        selected = next((row for row in candidates if isinstance(row, dict) and row.get("candidate_id") == selected_id), None)
        if selected:
            if selected.get("disposition") != "selected":
                errors.append("selected candidate must have disposition='selected'.")
            if not str(selected.get("decision_note", "")).strip():
                missing.append("selected candidate decision_note")
            selected_gates = selected.get("gates", [])
            if not isinstance(selected_gates, list):
                selected_gates = []
            if not any(isinstance(gate, dict) and gate.get("required") is True for gate in selected_gates):
                errors.append("selected candidate must have at least one explicitly required project gate.")
            for gate_index, gate in enumerate(selected_gates):
                if isinstance(gate, dict) and gate.get("required") is True and gate.get("status") != "pass":
                    errors.append(f"selected candidate required gate {gate.get('gate_id', gate_index)!r} is not passed.")
        for candidate in candidates:
            if not isinstance(candidate, dict) or candidate.get("candidate_id") == selected_id:
                continue
            if candidate.get("disposition") in ("pending", "selected"):
                missing.append(f"candidate {candidate.get('candidate_id')!r} disposition")
            if not str(candidate.get("decision_note", "")).strip():
                missing.append(f"candidate {candidate.get('candidate_id')!r} decision_note")
    else:
        if selection.get("selected_candidate_id") is not None:
            errors.append("selected_candidate_id must remain null until selection is frozen.")
        if selection.get("candidate_set_sha256") is not None:
            errors.append("candidate_set_sha256 must remain null until selection is frozen.")
        if any(isinstance(candidate, dict) and candidate.get("disposition") == "selected" for candidate in candidates):
            errors.append("candidate disposition='selected' is only valid after the selection is frozen.")

    if errors:
        status = "invalid"
    elif missing:
        status = "incomplete"
    elif frozen:
        status = "frozen"
    else:
        status = "ready_for_human_decision"
    return {
        "format": "b25-checkpoint-selection-audit-v0.1",
        "record_status": status,
        "errors": errors,
        "missing_fields": sorted(set(missing)),
        "comparable_contract_groups": comparable_groups,
        "computed_candidate_set_sha256": computed_candidate_digest,
        "automatic_ranking": False,
    }


def main() -> int:
    args = parse_args()
    report = audit(load_record(args.record))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 2 if report["record_status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
