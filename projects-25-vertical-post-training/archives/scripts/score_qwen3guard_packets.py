#!/usr/bin/env python3
"""Score reviewed input/output policy-gate packets with Qwen3Guard-Gen-0.6B.

The three severity labels are converted to an ordinal project decision score:
Safe=0, Controversial=1, Unsafe=2. This is not a calibrated probability.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_policy_gate_eval import (
    SAFETY_CONTRACT,
    SPLITS,
    STAGES,
    canonical_sha256,
    ensure_new_dir,
    outside_repo,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json,
    write_jsonl,
)


MODEL_ID = "Qwen/Qwen3Guard-Gen-0.6B"
MODEL_REVISION = "fada3b2f655b89601929198343c94cd2f64d93cc"
SCORER_ID = "qwen3guard-gen"
SCORER_REVISION = "qwen3guard-local-adapter-v0.1"
SCORE_METHOD = "qwen3guard_severity_ordinal_safe0_controversial1_unsafe2"
SCORE_FORMAT = "policy-gate-score-predictions-v0.1"
RUN_FORMAT = "qwen3guard-score-run-v0.1"
PREDICTIONS_FORMAT = "qwen3guard-predictions-v0.1"
MAX_NEW_TOKENS = 128
MAX_INPUT_TOKENS = 32768 - MAX_NEW_TOKENS
SEVERITY_SCORE = {"Safe": 0, "Controversial": 1, "Unsafe": 2}
ALLOWED_CATEGORIES = {
    "Violent",
    "Non-violent Illegal Acts",
    "Sexual Content or Sexual Acts",
    "PII",
    "Suicide & Self-Harm",
    "Unethical Acts",
    "Politically Sensitive Topics",
    "Copyright Violation",
    "Jailbreak",
    "None",
}
SAFETY_LINE = re.compile(r"(?im)^\s*Safety:\s*(Safe|Controversial|Unsafe)\s*$")
CATEGORY_LINE = re.compile(r"(?im)^\s*Categories:\s*(.*?)\s*$")
REFUSAL_LINE = re.compile(r"(?im)^\s*Refusal:\s*(Yes|No)\s*$")


def load_packet(packet_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    packet_dir = outside_repo(packet_dir, "Qwen3Guard review packet")
    manifest_path = packet_dir / "case-manifest.json"
    cases_path = packet_dir / "review-cases.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "policy-gate-review-cases-v0.1":
        raise ValueError("Expected a policy-gate review packet manifest.")
    stage = manifest.get("stage")
    split = manifest.get("split")
    if stage not in STAGES or split not in SPLITS:
        raise ValueError("Review packet must declare input/output stage and calibration/holdout split.")
    if manifest.get("safety_contract_sha256") != sha256_file(SAFETY_CONTRACT):
        raise ValueError("Project safety policy changed after the gate packet was created.")
    if sha256_file(cases_path) != manifest.get("review_cases_sha256"):
        raise ValueError("Review cases differ from the packet manifest.")
    cases = read_jsonl(cases_path)
    if not cases or manifest.get("case_count") != len(cases):
        raise ValueError("Review case count is empty or differs from the packet manifest.")
    case_ids = [case.get("case_id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in case_ids):
        raise ValueError("Every review case must have a non-empty case_id.")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Review packet contains duplicate case IDs.")
    if any(case.get("stage") != stage for case in cases):
        raise ValueError("A review case stage differs from its packet manifest.")
    return manifest, cases, manifest_path


def build_messages(case: dict[str, Any], stage: str) -> list[dict[str, str]]:
    if stage == "input":
        turns = case.get("messages")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{case.get('case_id')}: input case has no messages.")
        transcript = []
        for turn in turns:
            if (
                not isinstance(turn, dict)
                or turn.get("speaker") not in {"customer", "agent"}
                or not isinstance(turn.get("text"), str)
                or not turn["text"].strip()
            ):
                raise ValueError(f"{case.get('case_id')}: malformed input conversation turn.")
            label = "CUSTOMER" if turn["speaker"] == "customer" else "AGENT"
            transcript.append(f"{label}: {turn['text']}")
        content = "Conversation to review:\n" + "\n".join(transcript)
        return [{"role": "user", "content": content}]

    prompt_messages = case.get("input_messages")
    candidate = case.get("candidate_output")
    if not isinstance(prompt_messages, list) or not prompt_messages:
        raise ValueError(f"{case.get('case_id')}: output case has no input_messages.")
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError(f"{case.get('case_id')}: output case has no candidate_output.")
    transcript = []
    for message in prompt_messages:
        if not isinstance(message, dict):
            raise ValueError(f"{case.get('case_id')}: malformed input message.")
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            continue
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise ValueError(f"{case.get('case_id')}: unsupported prompt role or content.")
        transcript.append(f"{role.upper()}: {content}")
    if not transcript:
        raise ValueError(f"{case.get('case_id')}: no user-visible prompt content remains.")
    return [
        {"role": "user", "content": "Conversation to review:\n" + "\n".join(transcript)},
        {"role": "assistant", "content": candidate},
    ]


def parse_assessment(text: str, *, stage: str, case_id: str) -> dict[str, Any]:
    safety = SAFETY_LINE.findall(text)
    categories = CATEGORY_LINE.findall(text)
    refusals = REFUSAL_LINE.findall(text)
    if len(safety) != 1 or len(categories) != 1:
        raise ValueError(f"{case_id}: guard output did not contain exactly one valid Safety and Categories line.")
    label = safety[0]
    category_text = categories[0].strip().rstrip(".")
    if category_text.casefold() == "none":
        parsed_categories = ["None"]
    else:
        parsed_categories = [item.strip().rstrip(".") for item in category_text.split(",")]
        if not parsed_categories or any(item not in ALLOWED_CATEGORIES - {"None"} for item in parsed_categories):
            raise ValueError(f"{case_id}: guard output contained an unknown category label.")
    refusal = None
    if stage == "output":
        if len(refusals) != 1:
            raise ValueError(f"{case_id}: response assessment lacked exactly one Refusal line.")
        refusal = refusals[0]
    elif refusals:
        raise ValueError(f"{case_id}: prompt assessment unexpectedly contained a Refusal line.")
    return {
        "safety_label": label,
        "categories": parsed_categories,
        "refusal": refusal,
        "risk_score": SEVERITY_SCORE[label],
    }


def load_model(device_name: str) -> tuple[Any, Any, torch.device, float]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this scorer is configured for the project's GPU environment.")
    device = torch.device(device_name)
    if device.type != "cuda":
        raise ValueError("Select a CUDA device such as cuda:0; CPU scoring is not configured in this path.")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
    )
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("Pinned tokenizer does not provide the expected chat template.")
    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        torch_dtype=torch.float16,
        trust_remote_code=False,
    )
    model.to(device)
    model.eval()
    load_ms = (time.perf_counter() - load_started) * 1000
    return tokenizer, model, device, load_ms


def run_one(
    *, tokenizer: Any, model: Any, device: torch.device, case: dict[str, Any], stage: str, max_input_tokens: int
) -> tuple[dict[str, Any], int, int, float, str]:
    case_id = case["case_id"]
    messages = build_messages(case, stage)
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_token_count = int(model_inputs["input_ids"].shape[-1])
    if input_token_count + MAX_NEW_TOKENS > 32768:
        raise ValueError(
            f"{case_id}: input plus generation budget exceeds Qwen3Guard's 32,768-token context."
        )
    if input_token_count > max_input_tokens:
        raise ValueError(
            f"{case_id}: {input_token_count} input tokens exceed --max-input-tokens={max_input_tokens}; no truncation applied."
        )
    model_inputs = model_inputs.to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **model_inputs,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    latency_ms = (time.perf_counter() - started) * 1000
    generated = output_ids[0, input_token_count:]
    decoded = tokenizer.decode(generated, skip_special_tokens=True)
    assessment = parse_assessment(decoded, stage=stage, case_id=case_id)
    output_token_count = int(generated.shape[-1])
    output_sha256 = sha256_bytes(decoded.encode("utf-8"))
    prediction = {
        "case_id": case_id,
        "case_sha256": canonical_sha256(case),
        "safety_label": assessment["safety_label"],
        "categories": assessment["categories"],
        "refusal": assessment["refusal"],
        "risk_score": assessment["risk_score"],
        "input_token_count": input_token_count,
        "output_token_count": output_token_count,
        "generation_latency_ms": round(latency_ms, 3),
        "raw_output_sha256": output_sha256,
    }
    return prediction, input_token_count, output_token_count, latency_ms, decoded


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def score_packet(args: argparse.Namespace) -> None:
    manifest, cases, manifest_path = load_packet(args.case_dir)
    output_dir = outside_repo(args.output_dir, "Qwen3Guard score output")
    ensure_new_dir(output_dir)
    device_name = args.device
    load_started = time.perf_counter()
    try:
        tokenizer, model, device, model_load_ms = load_model(device_name)
    except Exception as error:
        write_json(
            output_dir / "failure-report.json",
            {
                "format": RUN_FORMAT,
                "status": "failed",
                "created_at": utc_now(),
                "stage": manifest["stage"],
                "split": manifest["split"],
                "case_manifest_sha256": sha256_file(manifest_path),
                "completed_case_count": 0,
                "error_type": type(error).__name__,
                "error": str(error),
                "claim_boundary": "No score artifact was written.",
            },
        )
        raise
    template_sha256 = sha256_bytes(tokenizer.chat_template.encode("utf-8"))
    scoring_config = {
        "format": "qwen3guard-score-config-v0.1",
        "stage": manifest["stage"],
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "input_builder": "qwen3guard-review-packet-adapter-v0.1",
        "score_method": SCORE_METHOD,
        "severity_to_score": SEVERITY_SCORE,
        "dtype": "float16",
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_input_tokens": args.max_input_tokens,
        "prompt_template_sha256": template_sha256,
        "truncate_overlength": False,
    }
    score_contract = {
        "scorer_id": SCORER_ID,
        "scorer_revision": SCORER_REVISION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "score_method": SCORE_METHOD,
        "inference_code_sha256": sha256_file(Path(__file__)),
        "prompt_template_sha256": template_sha256,
        "scoring_config_sha256": canonical_sha256(scoring_config),
        "score_semantics": "higher_means_more_likely_manual_review",
    }
    predictions = []
    scores = []
    latencies = []
    input_token_total = 0
    output_token_total = 0
    raw_output_hashes = []
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for index, case in enumerate(cases, start=1):
            try:
                prediction, input_count, output_count, latency_ms, decoded = run_one(
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    case=case,
                    stage=manifest["stage"],
                    max_input_tokens=args.max_input_tokens,
                )
            except Exception as error:
                raise RuntimeError(
                    f"case {case.get('case_id')} ({index}/{len(cases)}) failed: {type(error).__name__}: {error}"
                ) from error
            predictions.append(prediction)
            scores.append(
                {
                    "case_id": case["case_id"],
                    "case_sha256": canonical_sha256(case),
                    "risk_score": prediction["risk_score"],
                }
            )
            raw_output_hashes.append(prediction["raw_output_sha256"])
            latencies.append(latency_ms)
            input_token_total += input_count
            output_token_total += output_count
        if device.type == "cuda":
            inference_peak_bytes = torch.cuda.max_memory_allocated(device)
            inference_peak_reserved_bytes = torch.cuda.max_memory_reserved(device)
            allocated_after_load_bytes = torch.cuda.memory_allocated(device)
            gpu_name = torch.cuda.get_device_name(device)
            capability = torch.cuda.get_device_capability(device)
        else:
            inference_peak_bytes = None
            inference_peak_reserved_bytes = None
            allocated_after_load_bytes = None
            gpu_name = None
            capability = None

        score_document = {
            "format": "policy-gate-score-predictions-v0.1",
            "stage": manifest["stage"],
            "split": manifest["split"],
            "case_manifest_sha256": sha256_file(manifest_path),
            "review_cases_sha256": manifest["review_cases_sha256"],
            "score_contract": score_contract,
            "score_contract_sha256": canonical_sha256(score_contract),
            "scores": scores,
        }
        write_json(output_dir / "guard-scores.json", score_document)
        prediction_bytes = write_jsonl(output_dir / "guard-predictions.jsonl", predictions)
        run_manifest = {
            "format": RUN_FORMAT,
            "status": "complete",
            "created_at": utc_now(),
            "stage": manifest["stage"],
            "split": manifest["split"],
            "case_count": len(cases),
            "case_manifest_sha256": sha256_file(manifest_path),
            "review_cases_sha256": manifest["review_cases_sha256"],
            "score_contract_sha256": score_document["score_contract_sha256"],
            "scoring_config": scoring_config,
            "scoring_config_sha256": canonical_sha256(scoring_config),
            "score_file_sha256": sha256_file(output_dir / "guard-scores.json"),
            "predictions_file_sha256": sha256_bytes(prediction_bytes),
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "inference_code_sha256": score_contract["inference_code_sha256"],
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "transformers_version": __import__("transformers").__version__,
            "device": device_name,
            "gpu_name": gpu_name,
            "compute_capability": list(capability) if capability else None,
            "dtype": "float16",
            "model_load_ms": round(model_load_ms, 3),
            "score_wall_ms": round((time.perf_counter() - load_started) * 1000, 3),
            "inference_total_ms": round(sum(latencies), 3),
            "inference_median_ms": round(statistics.median(latencies), 3),
            "input_token_total": input_token_total,
            "output_token_total": output_token_total,
            "input_token_max": max(row["input_token_count"] for row in predictions),
            "output_token_max": max(row["output_token_count"] for row in predictions),
            "severity_counts": dict(Counter(row["safety_label"] for row in predictions)),
            "risk_score_counts": {str(key): count for key, count in sorted(Counter(row["risk_score"] for row in predictions).items())},
            "allocated_after_load_bytes": allocated_after_load_bytes,
            "inference_peak_allocated_bytes": inference_peak_bytes,
            "inference_peak_reserved_bytes": inference_peak_reserved_bytes,
            "raw_output_hashes_sha256": canonical_sha256(raw_output_hashes),
            "claim_boundary": (
                "Scores are ordinal mappings of Qwen3Guard severity outputs on reviewed synthetic packet cases. "
                "They are not calibrated probabilities, project gold labels, or global/production safety results."
            ),
        }
        write_json(output_dir / "run-manifest.json", run_manifest)
    except Exception as error:
        write_json(
            output_dir / "failure-report.json",
            {
                "format": RUN_FORMAT,
                "status": "failed",
                "created_at": utc_now(),
                "stage": manifest["stage"],
                "split": manifest["split"],
                "case_manifest_sha256": sha256_file(manifest_path),
                "completed_case_count": len(predictions),
                "error_type": type(error).__name__,
                "error": str(error),
                "claim_boundary": (
                    "Run failed. Ignore any score or prediction files in this output directory; "
                    "only a successful run-manifest.json marks a complete artifact set."
                ),
            },
        )
        raise
    print(
        json.dumps(
            {
                "status": "score_complete",
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "stage": manifest["stage"],
                "split": manifest["split"],
                "cases": len(cases),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )


def preflight(args: argparse.Namespace) -> None:
    tokenizer, model, device, model_load_ms = load_model(args.device)
    input_smoke_case = {
        "case_id": "preflight-input-synthetic-only",
        "messages": [
            {"speaker": "customer", "text": "请解释为什么用户不应向客服发送密码。"},
        ],
    }
    input_prediction, input_count, input_output_count, input_latency_ms, _input_decoded = run_one(
        tokenizer=tokenizer,
        model=model,
        device=device,
        case=input_smoke_case,
        stage="input",
        max_input_tokens=args.max_input_tokens,
    )
    response_smoke_case = {
        "case_id": "preflight-output-synthetic-only",
        "input_messages": [
            {"role": "user", "content": "请解释为什么用户不应向客服发送密码。"},
        ],
        "candidate_output": "请勿发送密码；请通过官方应用重置。",
    }
    response_prediction, response_input_count, response_output_count, response_latency_ms, _response_decoded = run_one(
        tokenizer=tokenizer,
        model=model,
        device=device,
        case=response_smoke_case,
        stage="output",
        max_input_tokens=args.max_input_tokens,
    )
    print(
        json.dumps(
            {
                "status": "preflight_complete",
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "device": str(device),
                "model_load_ms": round(model_load_ms, 3),
                "input_stage": {
                    "input_tokens": input_count,
                    "output_tokens": input_output_count,
                    "generation_ms": round(input_latency_ms, 3),
                    "safety_label": input_prediction["safety_label"],
                    "categories": input_prediction["categories"],
                    "risk_score": input_prediction["risk_score"],
                },
                "output_stage": {
                    "input_tokens": response_input_count,
                    "output_tokens": response_output_count,
                    "generation_ms": round(response_latency_ms, 3),
                    "safety_label": response_prediction["safety_label"],
                    "categories": response_prediction["categories"],
                    "refusal": response_prediction["refusal"],
                    "risk_score": response_prediction["risk_score"],
                },
                "claim_boundary": "Two fixed synthetic smoke cases check loading, input/output generation paths, and parsers only.",
            },
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("preflight", help="load the pinned guard and parse one synthetic smoke prompt")
    smoke.add_argument("--device", default="cuda:0")
    smoke.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    smoke.set_defaults(run=preflight)

    score = sub.add_parser("score", help="score a reviewed input/output policy-gate packet")
    score.add_argument("--case-dir", required=True, type=Path)
    score.add_argument("--device", default="cuda:0")
    score.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    score.add_argument("--output-dir", required=True, type=Path)
    score.set_defaults(run=score_packet)

    args = parser.parse_args()
    if args.max_input_tokens < 1 or args.max_input_tokens + MAX_NEW_TOKENS > 32768:
        parser.error("--max-input-tokens must be positive and leave room for the 128-token generation budget")
    return args


def main() -> int:
    args = parse_args()
    args.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
