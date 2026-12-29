#!/usr/bin/env python3
"""Serve the project rubric judge on a local OpenAI-compatible chat endpoint."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from direct_rlaif_judge import judge_system_prompt, prompt_bundle_hash, validate_messages


class JudgeHandler(BaseHTTPRequestHandler):
    model: Any = None
    tokenizer: Any = None
    torch: Any = None
    model_id = ""
    model_revision = ""
    served_name = ""
    api_key_env: str | None = None
    max_model_len = 4096
    max_output_tokens = 192
    request_lock = threading.Lock()

    def log_message(self, format: str, *args: Any) -> None:
        # Avoid printing request bodies or candidate text to the server console.
        super().log_message(format, *args)

    def _send_json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ready",
                    "model_id": self.model_id,
                    "model_revision": self.model_revision,
                    "served_model_name": self.served_name,
                    "judge_prompt_bundle_sha256": prompt_bundle_hash(),
                },
            )
        else:
            self._send_json(404, {"error": {"message": "unknown endpoint", "type": "not_found"}})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "unknown endpoint", "type": "not_found"}})
            return
        if self.api_key_env:
            expected_key = os.environ.get(self.api_key_env, "")
            supplied = self.headers.get("Authorization", "")
            expected_header = f"Bearer {expected_key}"
            if not expected_key or not hmac.compare_digest(supplied, expected_header):
                self._send_json(401, {"error": {"message": "unauthorized", "type": "authentication_error"}})
                return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= content_length <= 131072:
                raise ValueError("request body length is outside the accepted range")
            request = json.loads(self.rfile.read(content_length).decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("request body must be a JSON object")
            if request.get("model") not in {self.model_id, self.served_name}:
                raise ValueError("request model does not match the served judge")
            if request.get("temperature") != 0.0 or request.get("top_p") != 1.0:
                raise ValueError("only the approved greedy decoding profile is accepted")
            max_tokens = request.get("max_tokens")
            if type(max_tokens) is not int or not 64 <= max_tokens <= self.max_output_tokens:
                raise ValueError("max_tokens is outside the served profile limit")
            messages = request.get("messages")
            if not isinstance(messages, list) or len(messages) != 2 or any(not isinstance(item, dict) for item in messages):
                raise ValueError("judge request must contain exactly one system and one user message")
            if (
                messages[0].get("role") != "system"
                or messages[0].get("content") != judge_system_prompt()
                or messages[1].get("role") != "user"
                or not isinstance(messages[1].get("content"), str)
            ):
                raise ValueError("judge system prompt or user message does not match the approved contract")
            case = json.loads(messages[1]["content"])
            if not isinstance(case, dict) or set(case) != {"context_messages", "candidate_response"}:
                raise ValueError("user content must match the direct-RLAIF input schema")
            prompt = validate_messages(case["context_messages"], "context_messages")
            if not isinstance(case["candidate_response"], str) or not case["candidate_response"].strip():
                raise ValueError("candidate_response must be non-empty text")
            chat_messages = [
                {"role": "system", "content": judge_system_prompt()},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"context_messages": prompt, "candidate_response": case["candidate_response"]},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ]
            rendered = self.tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            input_ids = encoded["input_ids"].to(self.model.device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.model.device)
            prompt_tokens = input_ids.shape[1]
            if prompt_tokens + max_tokens > self.max_model_len:
                raise ValueError("judge request exceeds max_model_len; no prompt truncation is allowed")
            with self.request_lock, self.torch.inference_mode():
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
            generated_ids = output[0, prompt_tokens:]
            completion = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            if not completion:
                raise ValueError("judge model returned an empty completion")
            generated_tokens = int(generated_ids.shape[0])
            response = {
                "id": f"chatcmpl-direct-rlaif-{time.time_ns()}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.served_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": completion},
                        "finish_reason": "length" if generated_tokens >= max_tokens else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": generated_tokens,
                    "total_tokens": int(prompt_tokens + generated_tokens),
                },
            }
            self._send_json(200, response)
        except Exception as error:
            status = 400 if isinstance(error, (ValueError, json.JSONDecodeError)) else 500
            self._send_json(status, {"error": {"message": str(error), "type": type(error).__name__}})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--served-model-name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--api-key-env")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=192)
    args = parser.parse_args()
    if args.port < 1 or args.port > 65535 or args.max_model_len < 64 or args.max_output_tokens < 64:
        raise ValueError("Invalid port or token limit")
    if args.max_output_tokens >= args.max_model_len:
        raise ValueError("max-output-tokens must be smaller than max-model-len")
    return args


def main() -> int:
    args = parse_args()
    if args.api_key_env and not os.environ.get(args.api_key_env):
        raise ValueError(f"Server API key environment variable {args.api_key_env} is not set")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Judge server requires exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        trust_remote_code=False,
        padding_side="left",
    )
    if not tokenizer.chat_template:
        raise ValueError("Judge tokenizer has no chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Judge tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.model_revision,
        dtype=torch.float16,
        trust_remote_code=False,
    ).to("cuda:0").eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    JudgeHandler.model = model
    JudgeHandler.tokenizer = tokenizer
    JudgeHandler.torch = torch
    JudgeHandler.model_id = args.model_id
    JudgeHandler.model_revision = args.model_revision
    JudgeHandler.served_name = args.served_model_name or args.model_id
    JudgeHandler.api_key_env = args.api_key_env
    JudgeHandler.max_model_len = args.max_model_len
    JudgeHandler.max_output_tokens = args.max_output_tokens
    server = ThreadingHTTPServer((args.host, args.port), JudgeHandler)
    print(
        json.dumps(
            {
                "status": "judge_server_ready",
                "model_id": args.model_id,
                "model_revision": args.model_revision,
                "served_model_name": JudgeHandler.served_name,
                "host": args.host,
                "port": args.port,
                "device": str(model.device),
                "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest(),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
