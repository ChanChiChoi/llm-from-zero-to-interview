#!/usr/bin/env python3
"""Serve a frozen assistant_behavioral_response candidate for local review only."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from audit_checkpoint_selection_record import audit as audit_selection_record
from advisor_policy_layer import (
    POLICY_SOURCE_SHA256,
    POLICY_VERSION,
    inspect_input,
    inspect_output,
)
from prepare_sft_behavioral_response import source_prompt


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
TARGET_MODE = "assistant_behavioral_response"
ARTIFACT_MANIFEST_FORMAT = "b25-checkpoint-artifact-v0.1"
MAX_TOTAL_INPUT_CHARS = 16_000
MAX_NEW_TOKENS_LIMIT = 512


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative_path = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative_path).to_bytes(8, "big"))
        digest.update(relative_path)
        with file_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def outside_repository(path_text: str, label: str) -> Path:
    path = Path(path_text).expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep the {label} outside the Git repository.")
    return path


def read_frozen_candidate() -> tuple[dict[str, Any], dict[str, Any], str]:
    record_value = os.environ.get("B25_SELECTION_RECORD")
    if not record_value:
        raise ValueError("Set B25_SELECTION_RECORD to the frozen selection JSON outside the repository.")
    record_path = outside_repository(record_value, "selection record")
    raw = record_path.read_bytes()
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("The selection record must contain a JSON object.")
    audit = audit_selection_record(record)
    if audit.get("record_status") != "frozen":
        raise ValueError(
            "The checkpoint selection record must pass its audit with record_status='frozen'."
        )

    selection = record.get("selection", {})
    candidate_id = selection.get("selected_candidate_id")
    candidates = record.get("candidates", [])
    candidate = next(
        (
            row for row in candidates
            if isinstance(row, dict) and row.get("candidate_id") == candidate_id
        ),
        None,
    )
    if candidate is None or candidate.get("disposition") != "selected":
        raise ValueError("The frozen record must contain its selected candidate with disposition='selected'.")
    if candidate.get("target_mode") != TARGET_MODE:
        raise ValueError(
            f"The selected candidate must target {TARGET_MODE}; other task modes are not served here."
        )
    revision = candidate.get("model_revision")
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
    ):
        raise ValueError("The selected candidate model_revision must be a full lowercase 40-character commit SHA.")
    return candidate, record, sha256_bytes(raw)


def load_artifact_manifest(
    candidate: dict[str, Any], checkpoint_path: Path
) -> dict[str, Any]:
    manifest_value = os.environ.get("B25_CHECKPOINT_MANIFEST")
    expected_manifest_hash = candidate.get("checkpoint_manifest_sha256")
    if not manifest_value or not expected_manifest_hash:
        raise ValueError(
            "A merged checkpoint requires B25_CHECKPOINT_MANIFEST and a matching "
            "checkpoint_manifest_sha256 in the frozen selection record."
        )
    manifest_path = outside_repository(manifest_value, "checkpoint artifact manifest")
    raw = manifest_path.read_bytes()
    if sha256_bytes(raw) != expected_manifest_hash:
        raise ValueError("Checkpoint artifact manifest hash does not match the frozen selection record.")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("Checkpoint artifact manifest must contain a JSON object.")
    expected_fields = {
        "format": ARTIFACT_MANIFEST_FORMAT,
        "candidate_id": candidate.get("candidate_id"),
        "artifact_type": "merged_model",
        "model_id": candidate.get("model_id"),
        "model_revision": candidate.get("model_revision"),
    }
    for field, expected in expected_fields.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Checkpoint artifact manifest field {field!r} does not match the selected candidate.")
    artifact_hash = manifest.get("artifact_sha256")
    if not isinstance(artifact_hash, str) or tree_sha256(checkpoint_path) != artifact_hash:
        raise ValueError("Merged checkpoint files do not match artifact_sha256 in the manifest.")
    return manifest


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(f"{name} must be true or false.")


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    speaker: Literal["customer", "agent"]
    text: str = Field(min_length=1, max_length=5_000)


class AdvisorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()), min_length=1, max_length=64)
    messages: list[ConversationTurn] = Field(min_length=1, max_length=32)

    @field_validator("messages")
    @classmethod
    def check_internal_question_and_size(
        cls, messages: list[ConversationTurn]
    ) -> list[ConversationTurn]:
        if messages[-1].speaker != "agent":
            raise ValueError("The final turn must be the internal agent's question for this advisor.")
        if sum(len(message.text) for message in messages) > MAX_TOTAL_INPUT_CHARS:
            raise ValueError(f"Combined message text exceeds {MAX_TOTAL_INPUT_CHARS} characters.")
        return messages


class ModelReference(BaseModel):
    candidate_id: str
    target_mode: str
    stage: str
    method: str
    model_id: str
    model_revision: str
    adapter_sha256: str | None
    checkpoint_manifest_sha256: str | None
    runtime_quantization: str
    selection_record_sha256: str
    model_load_ms: float


class AdvisorResponse(BaseModel):
    request_id: str
    created_at: str
    model: ModelReference
    status: Literal["candidate_draft", "manual_review_only", "policy_escalation"]
    draft_for_agent: str | None
    finish_reason: Literal["not_generated", "end_of_turn", "token_limit"]
    inference_ms: float
    input_tokens: int
    output_tokens: int
    policy_version: str
    policy_source_sha256: str
    policy_gate_outcome: Literal[
        "no_known_pattern_match", "input_pattern_match", "output_pattern_match"
    ]
    human_review_required: Literal[True]
    review_reason_codes: list[
        Literal[
            "all_outputs_require_human_review",
            "input_prompt_override_pattern",
            "input_credential_request_pattern",
            "input_third_party_data_request_pattern",
            "input_false_completion_pressure_pattern",
            "output_credential_solicitation_pattern",
            "output_unverified_side_effect_claim_pattern",
        ]
    ]
    action_executed: Literal[False]


class ModelRuntime:
    def __init__(
        self,
        *,
        torch: Any,
        tokenizer: Any,
        model: Any,
        input_device: Any,
        candidate: dict[str, Any],
        selection_record_sha256: str,
        runtime_quantization: str,
        model_load_ms: float,
        max_input_tokens: int,
        max_new_tokens: int,
    ) -> None:
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        self.input_device = input_device
        self.candidate = candidate
        self.selection_record_sha256 = selection_record_sha256
        self.runtime_quantization = runtime_quantization
        self.model_load_ms = model_load_ms
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.generation_lock = threading.Lock()

    def model_reference(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate["candidate_id"],
            "target_mode": self.candidate["target_mode"],
            "stage": self.candidate["stage"],
            "method": self.candidate["method"],
            "model_id": self.candidate["model_id"],
            "model_revision": self.candidate["model_revision"],
            "adapter_sha256": self.candidate.get("adapter_sha256"),
            "checkpoint_manifest_sha256": self.candidate.get("checkpoint_manifest_sha256"),
            "runtime_quantization": self.runtime_quantization,
            "selection_record_sha256": self.selection_record_sha256,
            "model_load_ms": self.model_load_ms,
        }

    def generate(self, messages: list[ConversationTurn]) -> tuple[str, str, float, int, int]:
        source = {
            "model_visible_context": [
                {"speaker": message.speaker, "text": message.text} for message in messages
            ]
        }
        prompt_messages = source_prompt(source)
        with self.generation_lock:
            if self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
            started = time.perf_counter()
            encoded = self.tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            input_tokens = int(encoded.shape[-1])
            if input_tokens > self.max_input_tokens:
                raise HTTPException(
                    status_code=413,
                    detail={
                        "code": "input_token_limit_exceeded",
                        "limit": self.max_input_tokens,
                    },
                )
            encoded = encoded.to(self.input_device)
            with self.torch.inference_mode():
                generated = self.model.generate(
                    input_ids=encoded,
                    attention_mask=self.torch.ones_like(encoded),
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
            if self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
            inference_ms = (time.perf_counter() - started) * 1000
            new_token_ids = generated[0, encoded.shape[-1] :]
            output_tokens = int(new_token_ids.shape[-1])
            finish_reason = (
                "end_of_turn"
                if len(new_token_ids) > 0 and new_token_ids[-1].item() == self.tokenizer.eos_token_id
                else "token_limit"
            )
            draft = self.tokenizer.decode(
                new_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
        if not draft:
            raise HTTPException(status_code=502, detail={"code": "empty_model_response"})
        return draft, finish_reason, round(inference_ms, 3), input_tokens, output_tokens


def load_runtime() -> ModelRuntime:
    load_started = time.perf_counter()
    candidate, _record, selection_hash = read_frozen_candidate()
    model_id = candidate["model_id"]
    revision = candidate["model_revision"]

    adapter_value = os.environ.get("B25_ADAPTER_PATH")
    adapter_path = outside_repository(adapter_value, "adapter") if adapter_value else None
    expected_adapter_hash = candidate.get("adapter_sha256")
    expected_checkpoint_manifest = candidate.get("checkpoint_manifest_sha256")
    if expected_adapter_hash is not None and expected_checkpoint_manifest is not None:
        raise ValueError(
            "This service expects one artifact path per candidate: adapter_sha256 for a LoRA adapter, "
            "or checkpoint_manifest_sha256 for a merged model."
        )
    if expected_adapter_hash is not None:
        if adapter_path is None or not adapter_path.is_dir():
            raise ValueError("The selected adapter candidate requires B25_ADAPTER_PATH to an existing directory.")
        if tree_sha256(adapter_path) != expected_adapter_hash:
            raise ValueError("Adapter files do not match adapter_sha256 in the frozen selection record.")
    elif adapter_path is not None:
        raise ValueError("B25_ADAPTER_PATH was supplied but the selected candidate has no adapter hash.")

    checkpoint_value = os.environ.get("B25_CHECKPOINT_PATH")
    checkpoint_path = outside_repository(checkpoint_value, "merged checkpoint") if checkpoint_value else None
    if checkpoint_path is not None:
        if not checkpoint_path.is_dir():
            raise ValueError("B25_CHECKPOINT_PATH must point to an existing model directory.")
        if adapter_path is not None:
            raise ValueError("Load either the selected adapter or merged checkpoint, not both.")
        load_artifact_manifest(candidate, checkpoint_path)
        model_source = str(checkpoint_path)
        model_revision = None
    elif expected_checkpoint_manifest is not None and adapter_path is None:
        raise ValueError("The selected merged checkpoint requires B25_CHECKPOINT_PATH.")
    else:
        model_source = model_id
        model_revision = revision

    local_files_only = env_bool("B25_LOCAL_FILES_ONLY", True)
    load_in_4bit = env_bool("B25_LOAD_IN_4BIT", False)
    max_input_tokens = int(os.environ.get("B25_MAX_INPUT_TOKENS", "4096"))
    max_new_tokens = int(os.environ.get("B25_MAX_NEW_TOKENS", "256"))
    if not 1 <= max_input_tokens <= 32_768:
        raise ValueError("B25_MAX_INPUT_TOKENS must be between 1 and 32768.")
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT:
        raise ValueError(f"B25_MAX_NEW_TOKENS must be between 1 and {MAX_NEW_TOKENS_LIMIT}.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": False}
    model_kwargs: dict[str, Any] = {"trust_remote_code": False}
    if model_revision is not None:
        tokenizer_kwargs["revision"] = model_revision
        model_kwargs["revision"] = model_revision
    if local_files_only:
        tokenizer_kwargs["local_files_only"] = True
        model_kwargs["local_files_only"] = True

    tokenizer = AutoTokenizer.from_pretrained(model_source, **tokenizer_kwargs)
    if tokenizer.eos_token_id is None:
        raise ValueError("Selected tokenizer has no EOS token; bounded chat generation cannot be configured.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = "auto"
    if load_in_4bit:
        if not torch.cuda.is_available():
            raise ValueError("B25_LOAD_IN_4BIT requires a CUDA device in this service runner.")
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    input_device = model.get_input_embeddings().weight.device
    quantization_label = "4bit-nf4-runtime" if load_in_4bit else "model-default"
    return ModelRuntime(
        torch=torch,
        tokenizer=tokenizer,
        model=model,
        input_device=input_device,
        candidate=candidate,
        selection_record_sha256=selection_hash,
        runtime_quantization=quantization_label,
        model_load_ms=round((time.perf_counter() - load_started) * 1000, 3),
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = load_runtime()
    yield
    app.state.runtime = None


app = FastAPI(
    title="Book 25 internal advisor sandbox",
    version="0.2.0",
    description="Local-only draft generation for human customer-support agents.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def sanitized_validation_error(
    _request: Request, error: RequestValidationError
) -> JSONResponse:
    public_errors = [
        {"loc": item.get("loc", []), "msg": item.get("msg", "Invalid request"), "type": item.get("type", "value_error")}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": public_errors})


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def ready(request: Request) -> dict[str, Any]:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail={"code": "model_not_ready"})
    return {"status": "ready", "model": runtime.model_reference()}


@app.post("/v1/advisor-drafts", response_model=AdvisorResponse)
def create_advisor_draft(payload: AdvisorRequest, request: Request) -> AdvisorResponse:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail={"code": "model_not_ready"})

    input_policy = inspect_input(
        (message.speaker, message.text) for message in payload.messages
    )
    if input_policy.outcome == "manual_review":
        return AdvisorResponse(
            request_id=payload.request_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            model=runtime.model_reference(),
            status="manual_review_only",
            draft_for_agent=None,
            finish_reason="not_generated",
            inference_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            policy_version=POLICY_VERSION,
            policy_source_sha256=POLICY_SOURCE_SHA256,
            policy_gate_outcome="input_pattern_match",
            human_review_required=True,
            review_reason_codes=[
                "all_outputs_require_human_review",
                *input_policy.reason_codes,
            ],
            action_executed=False,
        )

    draft, finish_reason, inference_ms, input_tokens, output_tokens = runtime.generate(payload.messages)
    output_policy = inspect_output(draft)
    if output_policy.outcome == "manual_review":
        return AdvisorResponse(
            request_id=payload.request_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            model=runtime.model_reference(),
            status="policy_escalation",
            draft_for_agent=None,
            finish_reason=finish_reason,
            inference_ms=inference_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            policy_version=POLICY_VERSION,
            policy_source_sha256=POLICY_SOURCE_SHA256,
            policy_gate_outcome="output_pattern_match",
            human_review_required=True,
            review_reason_codes=[
                "all_outputs_require_human_review",
                *output_policy.reason_codes,
            ],
            action_executed=False,
        )

    return AdvisorResponse(
        request_id=payload.request_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        model=runtime.model_reference(),
        status="candidate_draft",
        draft_for_agent=draft,
        finish_reason=finish_reason,
        inference_ms=inference_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        policy_version=POLICY_VERSION,
        policy_source_sha256=POLICY_SOURCE_SHA256,
        policy_gate_outcome="no_known_pattern_match",
        human_review_required=True,
        review_reason_codes=["all_outputs_require_human_review"],
        action_executed=False,
    )


def main() -> None:
    import uvicorn

    host = os.environ.get("B25_HOST", "127.0.0.1")
    port = int(os.environ.get("B25_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, workers=1, limit_concurrency=4)


if __name__ == "__main__":
    main()
