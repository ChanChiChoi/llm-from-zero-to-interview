"""Shared token-boundary handling for pairwise preference runners."""

from __future__ import annotations

from typing import Any


def as_token_ids(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError("Expected one tokenized preference sequence.")
        value = value[0]
    return [int(token_id) for token_id in value]


def encode_preference_pair(row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Render and encode one preference pair like TRL's decoder-only trainers.

    The function intentionally does not truncate. Callers can reject overlength rows
    before handing reviewed text to a trainer that would otherwise alter it.
    """
    from trl.data_utils import common_prefix_length, maybe_apply_chat_template

    formatted = maybe_apply_chat_template(
        {key: row[key] for key in ("prompt", "chosen", "rejected")}, tokenizer
    )
    prompt = formatted["prompt"]
    prompt_ids = as_token_ids(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    candidate_ids: dict[str, tuple[list[int], list[int]]] = {}
    boundary_recovery: dict[str, int] = {}

    for name in ("chosen", "rejected"):
        full_ids = as_token_ids(
            tokenizer(prompt + formatted[name], add_special_tokens=False)["input_ids"]
        )
        prefix_length = common_prefix_length(prompt_ids, full_ids)
        recovery = len(prompt_ids) - prefix_length
        if recovery > 1:
            return {
                "status": "prompt_boundary_mismatch",
                "candidate": name,
                "prompt_tokens_to_recover": recovery,
            }
        boundary_recovery[name] = recovery
        candidate_ids[name] = (full_ids[:prefix_length], full_ids[prefix_length:])

    chosen_prompt, chosen_completion = candidate_ids["chosen"]
    rejected_prompt, rejected_completion = candidate_ids["rejected"]
    shared_prompt_length = min(len(chosen_prompt), len(rejected_prompt))
    prompt_token_differences = sum(
        left != right
        for left, right in zip(
            chosen_prompt[:shared_prompt_length],
            rejected_prompt[:shared_prompt_length],
            strict=False,
        )
    )
    prompt_length_difference = abs(len(chosen_prompt) - len(rejected_prompt))
    if prompt_token_differences > 1 or prompt_length_difference > 1:
        return {
            "status": "prompt_boundary_mismatch",
            "prompt_token_differences": prompt_token_differences,
            "prompt_length_difference": prompt_length_difference,
        }
    if not chosen_completion or not rejected_completion:
        return {"status": "empty_completion"}
    if tokenizer.eos_token_id is None:
        raise ValueError("Pairwise preference training requires a tokenizer EOS token.")

    bos_token_id = tokenizer.bos_token_id
    if bos_token_id is not None:
        if not chosen_prompt or chosen_prompt[0] != bos_token_id:
            chosen_prompt = [int(bos_token_id), *chosen_prompt]
        if not rejected_prompt or rejected_prompt[0] != bos_token_id:
            rejected_prompt = [int(bos_token_id), *rejected_prompt]

    eos_token_id = int(tokenizer.eos_token_id)
    if chosen_completion[-1] != eos_token_id:
        chosen_completion = [*chosen_completion, eos_token_id]
    if rejected_completion[-1] != eos_token_id:
        rejected_completion = [*rejected_completion, eos_token_id]

    chosen_input_ids = [*chosen_prompt, *chosen_completion]
    rejected_input_ids = [*rejected_prompt, *rejected_completion]
    return {
        "status": "ok",
        "prompt_tokens": max(len(chosen_prompt), len(rejected_prompt)),
        "chosen_prompt_tokens": len(chosen_prompt),
        "rejected_prompt_tokens": len(rejected_prompt),
        "chosen_completion_tokens": len(chosen_completion),
        "rejected_completion_tokens": len(rejected_completion),
        "chosen_sequence_tokens": len(chosen_input_ids),
        "rejected_sequence_tokens": len(rejected_input_ids),
        "prompt_boundary_recovery": boundary_recovery,
        "prepared": {
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": [1] * len(chosen_input_ids),
            "chosen_completion_mask": [0] * len(chosen_prompt) + [1] * len(chosen_completion),
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": [1] * len(rejected_input_ids),
            "rejected_completion_mask": [0] * len(rejected_prompt) + [1] * len(rejected_completion),
        },
    }
