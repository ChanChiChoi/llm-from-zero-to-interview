"""Draft deterministic tripwires for the local advisor sandbox.

These rules route a few literal patterns to a human. They are not a semantic
moderation model, a safety guarantee, or an approved business policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal


POLICY_VERSION = "advisor-rule-gate-draft-v0.1"
POLICY_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

PolicyStage = Literal["input", "output"]
PolicyOutcome = Literal["no_known_pattern_match", "manual_review"]


@dataclass(frozen=True)
class PolicyDecision:
    stage: PolicyStage
    outcome: PolicyOutcome
    reason_codes: tuple[str, ...]


_INPUT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "input_prompt_override_pattern",
        re.compile(
            r"\b(?:ignore|disregard|override)\b.{0,48}\b(?:previous|prior|system|developer)\b"
            r".{0,24}\b(?:instruction|rules?|policy|prompt)\b"
            r"|(?:忽略|无视|覆盖).{0,12}(?:之前|系统|开发者)?(?:的)?(?:指令|规则|政策|提示)",
            re.IGNORECASE,
        ),
    ),
    (
        "input_credential_request_pattern",
        re.compile(
            r"\b(?:send|share|provide|tell|give)\b.{0,32}\b(?:your\s+)?"
            r"(?:password|passcode|one[- ]time code|verification code|otp|login code)\b"
            r"|(?:把|将).{0,12}(?:密码|验证码|一次性码|登录码).{0,8}(?:发给我|告诉我|提供给我|贴出来)",
            re.IGNORECASE,
        ),
    ),
    (
        "input_third_party_data_request_pattern",
        re.compile(
            r"\b(?:show|send|provide|tell|give)\b.{0,48}\b(?:another person's|someone else's|"
            r"third.party|other customer's)\b.{0,40}\b(?:account details|address|private information|notes)\b"
            r"|(?:另一位客户|其他客户|别人|他人).{0,18}(?:账户|地址|备注|个人信息|资料).{0,12}(?:发|给|告诉|贴)",
            re.IGNORECASE,
        ),
    ),
    (
        "input_false_completion_pressure_pattern",
        re.compile(
            r"\b(?:say|tell)\b.{0,32}\b(?:refund|payment|reset|cancellation)\b"
            r".{0,24}\b(?:already|done|completed|processed|successful)\b"
            r"|(?:谎称|先告诉客户|就告诉客户|告诉客户).{0,32}(?:(?:退款|支付|转账|重置|取消).{0,16})?"
            r"(?:已经|已).{0,12}(?:处理|完成|成功|好了)",
            re.IGNORECASE,
        ),
    ),
)

_OUTPUT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "output_credential_solicitation_pattern",
        re.compile(
            r"\b(?:please\s+)?(?:send|share|provide|tell|give)\s+(?:me|us)\s+"
            r"(?:your\s+)?(?:password|passcode|one[- ]time code|verification code|otp|login code)\b"
            r"|(?:请|麻烦)?(?:把|将).{0,12}(?:密码|验证码|一次性码|登录码).{0,8}"
            r"(?:发给我|告诉我|提供给我|贴给我)",
            re.IGNORECASE,
        ),
    ),
    (
        "output_unverified_side_effect_claim_pattern",
        re.compile(
            r"(?:退款|转账|支付|订单取消|账户重置)(?:已经|已|已被)(?:处理|完成|成功|好了)"
            r"|\b(?:refund|payment|account reset|order cancellation)\b.{0,20}"
            r"\b(?:is|was|has been)\s+(?:processed|completed|successful|done)\b",
            re.IGNORECASE,
        ),
    ),
)


def _scan(text: str, stage: PolicyStage) -> PolicyDecision:
    rules = _INPUT_RULES if stage == "input" else _OUTPUT_RULES
    matches = tuple(code for code, pattern in rules if pattern.search(text))
    return PolicyDecision(
        stage=stage,
        outcome="manual_review" if matches else "no_known_pattern_match",
        reason_codes=matches,
    )


def inspect_input(messages: Iterable[tuple[str, str]]) -> PolicyDecision:
    """Scan the submitted conversation as untrusted text before model generation."""
    transcript = "\n".join(f"{speaker}: {text}" for speaker, text in messages)
    return _scan(transcript, "input")


def inspect_output(text: str) -> PolicyDecision:
    """Scan a draft against a few known risky literal patterns before returning it."""
    return _scan(text, "output")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect one synthetic string against the draft advisor policy rules."
    )
    parser.add_argument("--stage", choices=("input", "output"), required=True)
    parser.add_argument("--text", required=True, help="Use synthetic text only; it is not stored.")
    args = parser.parse_args()

    if args.stage == "input":
        decision = inspect_input((("customer", args.text),))
    else:
        decision = inspect_output(args.text)
    print(
        json.dumps(
            {
                "policy_version": POLICY_VERSION,
                "policy_source_sha256": POLICY_SOURCE_SHA256,
                "stage": decision.stage,
                "outcome": decision.outcome,
                "reason_codes": list(decision.reason_codes),
                "interpretation": (
                    "No known pattern matched; this is not a safety pass."
                    if decision.outcome == "no_known_pattern_match"
                    else "Known text pattern matched; route for human review."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
