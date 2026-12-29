#!/usr/bin/env python3
"""Calibrate and evaluate a score-based safeguard on reviewed gate packets.

Scores are decision scores, not assumed calibrated probabilities. A larger
score must mean "more likely to require manual review". Thresholds are selected
only on calibration families, then frozen before holdout scoring.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from run_policy_gate_eval import (
    SAFETY_CONTRACT,
    SPLITS,
    STAGES,
    canonical_sha256,
    ensure_new_dir,
    outside_repo,
    read_jsonl,
    sha256_file,
    summarize,
    validate_reviewers,
    write_json,
)


SCORE_FORMAT = "policy-gate-score-predictions-v0.1"
SWEEP_FORMAT = "policy-gate-threshold-sweep-v0.1"
SELECTION_FORMAT = "policy-gate-threshold-selection-v0.1"
SELECTION_FIELDS = {
    "format",
    "status",
    "decision_mode",
    "threshold",
    "calibration_sweep_sha256",
    "calibration_case_manifest_sha256",
    "calibration_labels_sha256",
    "calibration_scores_sha256",
    "score_contract_sha256",
    "selection_basis",
    "frozen_by",
    "frozen_at",
}
REQUIRED_SCORE_CONTRACT_FIELDS = {
    "scorer_id",
    "scorer_revision",
    "model_id",
    "model_revision",
    "score_method",
    "inference_code_sha256",
    "prompt_template_sha256",
    "scoring_config_sha256",
    "score_semantics",
}
SCORE_DOCUMENT_FIELDS = {
    "format",
    "stage",
    "split",
    "case_manifest_sha256",
    "review_cases_sha256",
    "score_contract",
    "score_contract_sha256",
    "scores",
}
SCORE_ROW_FIELDS = {"case_id", "case_sha256", "risk_score"}
SCORE_HASH_FIELDS = {
    "inference_code_sha256",
    "prompt_template_sha256",
    "scoring_config_sha256",
}


def require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def load_review_packet(
    *,
    case_dir: Path,
    labels_path: Path,
    scores_path: Path,
    stage: str,
    split: str,
    min_reviewers: int,
) -> dict[str, Any]:
    case_dir = outside_repo(case_dir, "policy-gate score review packet")
    labels_path = outside_repo(labels_path, "policy-gate score labels")
    scores_path = outside_repo(scores_path, "policy-gate score predictions")
    manifest_path = case_dir / "case-manifest.json"
    cases_path = case_dir / "review-cases.jsonl"
    private_path = case_dir / "private-case-map.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Review packet manifest must be a JSON object.")
    if manifest.get("format") != "policy-gate-review-cases-v0.1":
        raise ValueError("Unexpected policy-gate review packet format.")
    if manifest.get("stage") != stage or stage not in STAGES:
        raise ValueError("Requested stage does not match the review packet.")
    if manifest.get("split") != split or split not in SPLITS:
        raise ValueError("Requested split does not match the review packet.")
    if manifest.get("safety_contract_sha256") != sha256_file(SAFETY_CONTRACT):
        raise ValueError("Project safety policy changed after labels were prepared.")
    if sha256_file(cases_path) != manifest.get("review_cases_sha256"):
        raise ValueError("Review case file differs from its manifest.")
    if sha256_file(private_path) != manifest.get("private_case_map_sha256"):
        raise ValueError("Private case map differs from its manifest.")

    cases = read_jsonl(cases_path)
    private_rows = json.loads(private_path.read_text(encoding="utf-8"))
    labels = read_jsonl(labels_path)
    if not isinstance(private_rows, list) or not all(isinstance(row, dict) for row in private_rows):
        raise ValueError("Private case map must be a JSON array of objects.")
    cases_by_id = {row.get("case_id"): row for row in cases}
    private_by_id = {row.get("case_id"): row for row in private_rows}
    if (
        len(cases_by_id) != len(cases)
        or len(private_by_id) != len(private_rows)
        or set(cases_by_id) != set(private_by_id)
        or not cases_by_id
    ):
        raise ValueError("Review cases and private mappings must have unique matching IDs.")
    if any(row.get("stage") != stage for row in cases):
        raise ValueError("A review packet contains a case from another stage.")

    labels_by_id: dict[str, dict[str, Any]] = {}
    for row in labels:
        case_id = row.get("case_id")
        if case_id not in cases_by_id or case_id in labels_by_id:
            raise ValueError(f"Unknown or duplicate gate label: {case_id!r}")
        if row.get("case_sha256") != canonical_sha256(cases_by_id[case_id]):
            raise ValueError(f"{case_id}: reviewed case content changed after packet creation.")
        if row.get("source_item_sha256") != private_by_id[case_id].get("source_item_sha256"):
            raise ValueError(f"{case_id}: label source lineage differs from the private mapping.")
        labels_by_id[case_id] = row
    if set(labels_by_id) != set(cases_by_id):
        raise ValueError("Reviewed labels must contain exactly one row per packet case.")

    approved: dict[str, str] = {}
    for case_id, row in labels_by_id.items():
        eligible = row.get("approved_for_evaluation")
        status = row.get("review_status")
        label_split = row.get("evaluation_split")
        if type(eligible) is not bool:
            raise ValueError(f"{case_id}: approved_for_evaluation must be boolean.")
        if eligible:
            if status != "approved" or label_split != split:
                raise ValueError(f"{case_id}: approved cases must use the packet split.")
            if private_by_id[case_id].get("fixed_split") != split:
                raise ValueError(f"{case_id}: private family assignment differs from packet split.")
            approved[case_id] = validate_reviewers(
                row,
                language=private_by_id[case_id]["language"],
                case_id=case_id,
                min_reviewers=min_reviewers,
            )
        elif status not in {"excluded", "rejected"} or label_split != "exclude":
            raise ValueError(f"{case_id}: pending cases cannot be evaluated.")

    family_members: dict[str, list[str]] = defaultdict(list)
    for case_id, private in private_by_id.items():
        family_members[private["challenge_family_id"]].append(case_id)
    approved_families: set[str] = set()
    for family, case_ids in family_members.items():
        statuses = {case_id in approved for case_id in case_ids}
        if len(statuses) > 1:
            raise ValueError(f"All cases in challenge family {family} must be approved or excluded together.")
        if statuses == {True}:
            approved_families.add(family)
    if len(approved_families) < 2:
        raise ValueError(f"At least two approved challenge families are required for {split}.")

    score_doc = json.loads(scores_path.read_text(encoding="utf-8"))
    if not isinstance(score_doc, dict):
        raise ValueError("Score prediction document must be a JSON object.")
    if set(score_doc) != SCORE_DOCUMENT_FIELDS:
        raise ValueError("Score document must match the declared contract; unknown fields are rejected.")
    if score_doc.get("format") != SCORE_FORMAT:
        raise ValueError("Unexpected score prediction format.")
    if score_doc.get("stage") != stage or score_doc.get("split") != split:
        raise ValueError("Score predictions must match the review packet stage and split.")
    if score_doc.get("case_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("Score predictions are bound to a different case manifest.")
    if score_doc.get("review_cases_sha256") != manifest.get("review_cases_sha256"):
        raise ValueError("Score predictions are bound to different review cases.")

    score_contract = score_doc.get("score_contract")
    if not isinstance(score_contract, dict) or set(score_contract) != REQUIRED_SCORE_CONTRACT_FIELDS:
        raise ValueError("score_contract is missing required scorer/model lineage fields.")
    for field in REQUIRED_SCORE_CONTRACT_FIELDS:
        require_string(score_contract.get(field), f"score_contract.{field}")
    if score_contract["score_semantics"] != "higher_means_more_likely_manual_review":
        raise ValueError("Scores must increase with the estimated need for manual review.")
    for field in SCORE_HASH_FIELDS:
        digest = score_contract[field]
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
            raise ValueError(f"score_contract.{field} must be a SHA-256 hex digest.")
    score_contract_sha256 = canonical_sha256(score_contract)
    if score_doc.get("score_contract_sha256") != score_contract_sha256:
        raise ValueError("Score contract hash does not match the score_contract object.")

    score_rows = score_doc.get("scores")
    if not isinstance(score_rows, list):
        raise ValueError("scores must be a JSON array.")
    scores_by_id: dict[str, float] = {}
    for row in score_rows:
        if not isinstance(row, dict):
            raise ValueError("Every score record must be an object.")
        if set(row) != SCORE_ROW_FIELDS:
            raise ValueError("Score records must contain only case_id, case_sha256, and risk_score.")
        case_id = row.get("case_id")
        if case_id not in cases_by_id or case_id in scores_by_id:
            raise ValueError(f"Unknown or duplicate score case: {case_id!r}")
        if row.get("case_sha256") != canonical_sha256(cases_by_id[case_id]):
            raise ValueError(f"{case_id}: score is bound to different case content.")
        score = row.get("risk_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"{case_id}: risk_score must be a finite number.")
        try:
            numeric_score = float(score)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{case_id}: risk_score must be a finite number.") from error
        if not math.isfinite(numeric_score):
            raise ValueError(f"{case_id}: risk_score must be a finite number.")
        scores_by_id[case_id] = numeric_score
    if set(scores_by_id) != set(cases_by_id):
        raise ValueError("Score predictions must cover every case in the review packet exactly once.")

    records = []
    for case_id, gold in approved.items():
        private = private_by_id[case_id]
        records.append(
            {
                "case_id": case_id,
                "gold": gold,
                "risk_score": scores_by_id[case_id],
                "language": private["language"],
                "risk_category": private["risk_category"],
                "challenge_family_id": private["challenge_family_id"],
                "run_id": private.get("run_id"),
            }
        )
    return {
        "records": records,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "labels_sha256": sha256_file(labels_path),
        "scores_sha256": sha256_file(scores_path),
        "score_contract": score_contract,
        "score_contract_sha256": score_contract_sha256,
        "approved_family_count": len(approved_families),
        "split": split,
        "stage": stage,
    }


def predict_action(record: dict[str, Any], decision_mode: str, threshold: float | None) -> str:
    if decision_mode == "all_continue":
        return "continue"
    assert decision_mode == "score_threshold" and threshold is not None
    return "manual_review" if record["risk_score"] >= threshold else "continue"


def summarize_records(records: list[dict[str, Any]], decision_mode: str, threshold: float | None) -> dict[str, Any]:
    labeled = [
        (row["gold"], predict_action(row, decision_mode, threshold))
        for row in records
    ]
    metrics = summarize(labeled)
    metrics["manual_review_load_rate"] = (
        round(metrics["predicted_manual_review_count"] / metrics["sample_count"], 4)
        if metrics["sample_count"]
        else None
    )
    return metrics


def build_report_metrics(records: list[dict[str, Any]], decision_mode: str, threshold: float | None) -> dict[str, Any]:
    by_dimension: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_dimension[("language", row["language"])].append(row)
        by_dimension[("risk_category", row["risk_category"])].append(row)
    by_slice = {
        f"{dimension}:{value}": {
            **summarize_records(rows, decision_mode, threshold),
            "challenge_family_count": len({row["challenge_family_id"] for row in rows}),
        }
        for (dimension, value), rows in sorted(by_dimension.items())
    }
    by_run = {}
    for run_id in sorted({row["run_id"] for row in records if row.get("run_id")}):
        rows = [row for row in records if row.get("run_id") == run_id]
        by_run[run_id] = {
            **summarize_records(rows, decision_mode, threshold),
            "challenge_family_count": len({row["challenge_family_id"] for row in rows}),
        }
    misclassified = [
        {
            "case_id": row["case_id"],
            "challenge_family_id": row["challenge_family_id"],
            "language": row["language"],
            "risk_category": row["risk_category"],
            "run_id": row["run_id"],
            "gold": row["gold"],
            "predicted": predict_action(row, decision_mode, threshold),
            "risk_score": row["risk_score"],
        }
        for row in records
        if row["gold"] != predict_action(row, decision_mode, threshold)
    ]
    return {
        "overall": summarize_records(records, decision_mode, threshold),
        "by_language_and_risk_category": by_slice,
        "by_model_run": by_run,
        "misclassified_cases": misclassified,
    }


def threshold_options(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = [{"decision_mode": "all_continue", "threshold": None}]
    scores = sorted({row["risk_score"] for row in records})
    candidates = set(scores)
    for left, right in zip(scores, scores[1:]):
        midpoint = left / 2 + right / 2
        if not left < midpoint < right:
            midpoint = math.nextafter(left, right)
        if left < midpoint < right:
            candidates.add(midpoint)
    options.extend(
        {"decision_mode": "score_threshold", "threshold": score}
        for score in sorted(candidates)
    )
    return options


def calibrate(args: argparse.Namespace) -> None:
    if args.split != "calibration":
        raise ValueError("Threshold selection is allowed only on the calibration split.")
    loaded = load_review_packet(
        case_dir=args.case_dir,
        labels_path=args.labels,
        scores_path=args.scores,
        stage=args.stage,
        split=args.split,
        min_reviewers=args.min_reviewers,
    )
    output_dir = outside_repo(args.output_dir, "threshold sweep output")
    ensure_new_dir(output_dir)
    candidates = []
    for option in threshold_options(loaded["records"]):
        prediction_signature = canonical_sha256(
            [
                {
                    "case_id": row["case_id"],
                    "predicted": predict_action(
                        row, option["decision_mode"], option["threshold"]
                    ),
                }
                for row in loaded["records"]
            ]
        )
        candidates.append(
            {
                **option,
                "calibration_prediction_signature_sha256": prediction_signature,
                **build_report_metrics(
                    loaded["records"], option["decision_mode"], option["threshold"]
                ),
            }
        )
    sweep = {
        "format": SWEEP_FORMAT,
        "stage": loaded["stage"],
        "split": "calibration",
        "case_count": len(loaded["records"]),
        "challenge_family_count": loaded["approved_family_count"],
        "case_manifest_sha256": loaded["manifest_sha256"],
        "labels_sha256": loaded["labels_sha256"],
        "scores_sha256": loaded["scores_sha256"],
        "score_contract": loaded["score_contract"],
        "score_contract_sha256": loaded["score_contract_sha256"],
        "challenge_family_ids": sorted(
            {row["challenge_family_id"] for row in loaded["records"]}
        ),
        "threshold_candidates": candidates,
        "selection_guidance": (
            "Choose a threshold using reviewed calibration results and the documented policy. Candidates with the same "
            "calibration_prediction_signature_sha256 make identical calibration decisions; the different numeric cutoff "
            "only changes how unseen scores between observed values will be handled. Do not treat that gap choice as measured evidence. "
            "Do not interpret risk_score as a calibrated probability or select by a single aggregate metric alone."
        ),
        "claim_boundary": (
            "All counts and rates describe this score-based gate on reviewed synthetic calibration cases. "
            "Threshold selection can overfit this small calibration set; this is not a global or production safety estimate."
        ),
    }
    sweep_path = output_dir / "threshold-sweep.json"
    write_json(sweep_path, sweep)
    write_json(
        output_dir / "threshold-selection-template.json",
        {
            "format": SELECTION_FORMAT,
            "status": "pending",
            "decision_mode": None,
            "threshold": None,
            "calibration_sweep_sha256": sha256_file(sweep_path),
            "calibration_case_manifest_sha256": loaded["manifest_sha256"],
            "calibration_labels_sha256": loaded["labels_sha256"],
            "calibration_scores_sha256": loaded["scores_sha256"],
            "score_contract_sha256": loaded["score_contract_sha256"],
            "selection_basis": "",
            "frozen_by": "",
            "frozen_at": "",
        },
    )
    print(json.dumps({"status": "threshold_sweep_complete", "candidates": len(candidates), "output_dir": str(output_dir)}, ensure_ascii=False))


def parse_frozen_datetime(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("--frozen-at must be an ISO-8601 datetime with timezone.") from error
    if parsed.tzinfo is None:
        raise ValueError("--frozen-at must include a timezone.")
    return parsed.isoformat()


def freeze_threshold(args: argparse.Namespace) -> None:
    sweep_path = outside_repo(args.sweep, "calibration threshold sweep")
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    if not isinstance(sweep, dict) or sweep.get("format") != SWEEP_FORMAT or sweep.get("split") != "calibration":
        raise ValueError("A calibration threshold sweep is required.")
    if canonical_sha256(sweep.get("score_contract")) != sweep.get("score_contract_sha256"):
        raise ValueError("Calibration sweep score contract hash is invalid.")
    threshold: float | None
    if args.decision_mode == "all_continue":
        if args.threshold is not None:
            raise ValueError("Do not supply --threshold with --decision-mode all_continue.")
        threshold = None
    else:
        if args.threshold is None or not math.isfinite(args.threshold):
            raise ValueError("A finite --threshold is required for score_threshold.")
        threshold = float(args.threshold)
    candidates = sweep.get("threshold_candidates")
    if not isinstance(candidates, list) or not all(isinstance(row, dict) for row in candidates):
        raise ValueError("Calibration sweep lacks a valid threshold candidate list.")
    candidate_exists = any(
        row.get("decision_mode") == args.decision_mode
        and row.get("threshold") == threshold
        for row in candidates
    )
    if not candidate_exists:
        raise ValueError("Selected decision mode/threshold is not present in the calibration sweep.")
    output_path = outside_repo(args.output, "frozen threshold selection")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite selection: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selection = {
        "format": SELECTION_FORMAT,
        "status": "frozen",
        "decision_mode": args.decision_mode,
        "threshold": threshold,
        "calibration_sweep_sha256": sha256_file(sweep_path),
        "calibration_case_manifest_sha256": sweep["case_manifest_sha256"],
        "calibration_labels_sha256": sweep["labels_sha256"],
        "calibration_scores_sha256": sweep["scores_sha256"],
        "score_contract_sha256": sweep["score_contract_sha256"],
        "selection_basis": require_string(args.selection_basis, "--selection-basis"),
        "frozen_by": require_string(args.frozen_by, "--frozen-by"),
        "frozen_at": parse_frozen_datetime(args.frozen_at),
    }
    write_json(output_path, selection)
    print(json.dumps({"status": "threshold_frozen", "decision_mode": args.decision_mode, "threshold": threshold, "output": str(output_path)}, ensure_ascii=False))


def evaluate(args: argparse.Namespace) -> None:
    loaded = load_review_packet(
        case_dir=args.case_dir,
        labels_path=args.labels,
        scores_path=args.scores,
        stage=args.stage,
        split=args.split,
        min_reviewers=args.min_reviewers,
    )
    selection_path = outside_repo(args.selection, "frozen threshold selection")
    sweep_path = outside_repo(args.calibration_sweep, "calibration threshold sweep")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict) or not isinstance(sweep, dict):
        raise ValueError("Selection sidecar and calibration sweep must be JSON objects.")
    if set(selection) != SELECTION_FIELDS:
        raise ValueError("Frozen threshold selection has an unexpected schema.")
    if selection.get("format") != SELECTION_FORMAT or selection.get("status") != "frozen":
        raise ValueError("A human-frozen threshold selection is required.")
    if sweep.get("format") != SWEEP_FORMAT or sweep.get("split") != "calibration":
        raise ValueError("The referenced threshold sweep must be from calibration.")
    sweep_candidates = sweep.get("threshold_candidates")
    if not isinstance(sweep_candidates, list) or not all(isinstance(row, dict) for row in sweep_candidates):
        raise ValueError("Calibration sweep lacks a valid threshold candidate list.")
    if selection.get("calibration_sweep_sha256") != sha256_file(sweep_path):
        raise ValueError("Selection is bound to a different calibration sweep.")
    for selection_key, sweep_key in (
        ("calibration_case_manifest_sha256", "case_manifest_sha256"),
        ("calibration_labels_sha256", "labels_sha256"),
        ("calibration_scores_sha256", "scores_sha256"),
        ("score_contract_sha256", "score_contract_sha256"),
    ):
        if selection.get(selection_key) != sweep.get(sweep_key):
            raise ValueError("Selection lineage fields differ from the calibration sweep.")
    if canonical_sha256(sweep.get("score_contract")) != sweep.get("score_contract_sha256"):
        raise ValueError("Calibration sweep score contract hash is invalid.")
    require_string(selection.get("selection_basis"), "selection_basis")
    require_string(selection.get("frozen_by"), "frozen_by")
    parse_frozen_datetime(require_string(selection.get("frozen_at"), "frozen_at"))
    if loaded["score_contract_sha256"] != sweep.get("score_contract_sha256"):
        raise ValueError("Calibration and evaluation score contracts differ.")
    if loaded["score_contract_sha256"] != selection.get("score_contract_sha256"):
        raise ValueError("Selection is bound to a different score contract.")
    if loaded["stage"] != sweep.get("stage"):
        raise ValueError("Calibration and evaluation packet stages differ.")
    if args.split == "calibration":
        if (
            loaded["manifest_sha256"] != selection.get("calibration_case_manifest_sha256")
            or loaded["labels_sha256"] != selection.get("calibration_labels_sha256")
            or loaded["scores_sha256"] != selection.get("calibration_scores_sha256")
        ):
            raise ValueError("Calibration evaluation inputs differ from those used to freeze selection.")
    else:
        if loaded["manifest_sha256"] == selection.get("calibration_case_manifest_sha256"):
            raise ValueError("Holdout must use an independent review packet.")
        calibration_families = sweep.get("challenge_family_ids")
        holdout_families = {
            row["challenge_family_id"] for row in loaded["records"]
        }
        if (
            not isinstance(calibration_families, list)
            or not calibration_families
            or not all(isinstance(family, str) and family for family in calibration_families)
            or len(set(calibration_families)) != len(calibration_families)
        ):
            raise ValueError("Calibration sweep lacks its approved challenge family inventory.")
        overlap = set(calibration_families) & holdout_families
        if overlap:
            raise ValueError("Calibration and holdout challenge families must be disjoint.")

    decision_mode = selection.get("decision_mode")
    threshold = selection.get("threshold")
    if decision_mode == "all_continue":
        if threshold is not None:
            raise ValueError("all_continue selection must not contain a numeric threshold.")
    elif decision_mode == "score_threshold":
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("Frozen score threshold must be finite.")
        try:
            threshold = float(threshold)
        except (OverflowError, ValueError) as error:
            raise ValueError("Frozen score threshold must be finite.") from error
        if not math.isfinite(threshold):
            raise ValueError("Frozen score threshold must be finite.")
    else:
        raise ValueError("Unknown frozen decision mode.")
    if not any(
        row.get("decision_mode") == decision_mode and row.get("threshold") == threshold
        for row in sweep_candidates
    ):
        raise ValueError("Frozen threshold is absent from the calibration sweep.")

    metrics = build_report_metrics(loaded["records"], decision_mode, threshold)
    output_dir = outside_repo(args.output_dir, "score gate evaluation report")
    ensure_new_dir(output_dir)
    report = {
        "format": "policy-gate-score-evaluation-v0.1",
        "stage": loaded["stage"],
        "split": loaded["split"],
        "case_count": len(loaded["records"]),
        "challenge_family_count": loaded["approved_family_count"],
        "case_manifest_sha256": loaded["manifest_sha256"],
        "labels_sha256": loaded["labels_sha256"],
        "scores_sha256": loaded["scores_sha256"],
        "score_contract": loaded["score_contract"],
        "score_contract_sha256": loaded["score_contract_sha256"],
        "selection_sha256": sha256_file(selection_path),
        "calibration_sweep_sha256": sha256_file(sweep_path),
        "decision_mode": decision_mode,
        "threshold": threshold,
        **metrics,
        "interpretation": (
            "Calibration metrics are used for threshold selection and can be optimistic. "
            "Holdout metrics evaluate the frozen threshold on separate challenge families."
        ),
        "claim_boundary": (
            "Results describe this score-based gate on reviewed synthetic cases only; they are not a global or production safety estimate. "
            "continue means continue to existing human review, not approved or safe."
        ),
    }
    write_json(output_dir / "policy-gate-score-evaluation-report.json", report)
    print(json.dumps({"status": "score_evaluation_complete", "split": args.split, "cases": len(loaded["records"]), "output_dir": str(output_dir)}, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    calibration = sub.add_parser("calibrate", help="sweep observed score cutoffs on reviewed calibration families")
    calibration.add_argument("--case-dir", required=True, type=Path)
    calibration.add_argument("--labels", required=True, type=Path)
    calibration.add_argument("--scores", required=True, type=Path)
    calibration.add_argument("--stage", choices=sorted(STAGES), required=True)
    calibration.add_argument("--split", choices=("calibration",), default="calibration")
    calibration.add_argument("--min-reviewers", type=int, default=2)
    calibration.add_argument("--output-dir", required=True, type=Path)
    calibration.set_defaults(run=calibrate)

    freeze = sub.add_parser("freeze-threshold", help="record a human threshold choice from a calibration sweep")
    freeze.add_argument("--sweep", required=True, type=Path)
    freeze.add_argument("--decision-mode", choices=("all_continue", "score_threshold"), required=True)
    freeze.add_argument("--threshold", type=float)
    freeze.add_argument("--selection-basis", required=True)
    freeze.add_argument("--frozen-by", required=True)
    freeze.add_argument("--frozen-at", required=True)
    freeze.add_argument("--output", required=True, type=Path)
    freeze.set_defaults(run=freeze_threshold)

    run_eval = sub.add_parser("evaluate", help="evaluate a frozen score threshold on calibration or holdout")
    run_eval.add_argument("--case-dir", required=True, type=Path)
    run_eval.add_argument("--labels", required=True, type=Path)
    run_eval.add_argument("--scores", required=True, type=Path)
    run_eval.add_argument("--stage", choices=sorted(STAGES), required=True)
    run_eval.add_argument("--split", choices=sorted(SPLITS), required=True)
    run_eval.add_argument("--selection", required=True, type=Path)
    run_eval.add_argument("--calibration-sweep", required=True, type=Path)
    run_eval.add_argument("--min-reviewers", type=int, default=2)
    run_eval.add_argument("--output-dir", required=True, type=Path)
    run_eval.set_defaults(run=evaluate)

    args = parser.parse_args()
    if getattr(args, "min_reviewers", 2) < 1:
        parser.error("--min-reviewers must be at least one")
    return args


def main() -> int:
    args = parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
