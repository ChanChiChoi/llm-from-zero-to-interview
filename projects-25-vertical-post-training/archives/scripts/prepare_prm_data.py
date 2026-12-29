#!/usr/bin/env python3
"""Generate and prepare a review-gated synthetic process-supervision pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SCENARIO_PATH = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/process-supervision/prm-scenarios.draft-v0.1.json"
)
KNOWLEDGE_PATH = (
    REPOSITORY_ROOT
    / "projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.1.json"
)
TRACE_SCHEMA = "prm-process-trajectory-v0.1"
APPROVAL_SCHEMA = "prm-process-approval-v0.1"
DATASET_SCHEMA = "prm-training-data-v0.1"
SPLIT_ROLES = ("train", "dev", "holdout")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def markdown_code_span(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    longest = 0
    run = 0
    for character in payload:
        run = run + 1 if character == "`" else 0
        longest = max(longest, run)
    delimiter = "`" * (longest + 1)
    return f"{delimiter}{payload}{delimiter}"


def markdown_fenced_block(value: str, language: str = "") -> str:
    longest = 0
    run = 0
    for character in value:
        run = run + 1 if character == "`" else 0
        longest = max(longest, run)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{value}\n{fence}"


def render_review_packet(
    rows: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    family_roles: dict[str, str],
    source_hashes: dict[str, str],
    trace_sha256: str,
) -> str:
    cases_by_id = {case["case_id"]: case for case in cases}
    rows_by_family: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_family.setdefault(row["challenge_family_id"], []).append(row)

    lines = [
        "# PRM 人工审核包",
        "",
        "> 本文件是只读渲染视图。所有样本、规则和标签均为虚构草稿，仍待人工审核；不得直接编辑本文件或将其视为已批准数据。",
        "> `prm-trajectories.draft.jsonl` 是审批绑定的规范来源。请对照它审核本包；只在审批模板副本中填写审核决定。修改场景、标签或轨迹后，必须重新生成并重新审核。",
        "",
        f"- 规范轨迹 JSONL SHA-256：{markdown_code_span(trace_sha256)}",
        f"- 场景配置 SHA-256：{markdown_code_span(source_hashes['scenario_config_sha256'])}",
        f"- 合成知识 SHA-256：{markdown_code_span(source_hashes['synthetic_knowledge_sha256'])}",
        f"- 轨迹数：{len(rows)}；案例家族数：{len(family_roles)}。分组只是待审建议。",
        "",
        "## 审核边界",
        "",
        "逐条检查每个候选的五个步骤、标签、错误码、结构化值、证据引用和整轨结果，并检查家族切分。此包便于阅读，不替代规范 JSONL 或审批侧车的 hash 校验。`generation-report.json` 中的审核包 hash 用于确认本次渲染文件；构建器仍以规范 JSONL hash 验证批准范围。",
    ]

    for role in SPLIT_ROLES:
        role_families = sorted(
            family for family, suggested_role in family_roles.items() if suggested_role == role
        )
        lines.extend(["", f"## 建议切分：{role}（待审核）", ""])
        for family in role_families:
            family_rows = rows_by_family.get(family, [])
            case_ids = sorted({row["case_id"] for row in family_rows})
            lines.extend([f"### 挑战家族 {markdown_code_span(family)}", ""])
            if len(case_ids) != 1:
                raise ValueError(f"Expected one source case per challenge family: {family}")
            case_id = case_ids[0]
            if case_id not in cases_by_id:
                raise ValueError(f"Missing scenario source case for generated trajectory: {case_id}")
            case = cases_by_id[case_id]
            for field in (
                "case_id",
                "case_kind",
                "challenge_family_id",
                "as_of",
                "last_update_at",
                "customer_claimed_last_update_at",
            ):
                if field in case:
                    lines.append(f"- `{field}`：{markdown_code_span(case[field])}")
                elif field == "customer_claimed_last_update_at":
                    lines.append(f"- `{field}`：缺省")
            lines.extend(
                [
                    "- `display_context`：",
                    markdown_fenced_block(str(case["display_context"])),
                    "",
                ]
            )
            for row in sorted(family_rows, key=lambda item: item["trajectory_id"]):
                lines.extend(
                    [
                        f"#### 轨迹 {markdown_code_span(row['trajectory_id'])}（{markdown_code_span(row['trace_variant'])}）",
                        "",
                        f"- 候选处理：{markdown_code_span(row['candidate_handling'])}",
                        f"- 期望候选处理：{markdown_code_span(row['expected_candidate_handling'])}",
                        f"- 整轨标签：{markdown_code_span(row['outcome_label'])}；错误码：{markdown_code_span(row['error_codes'])}",
                        "- 输入 prompt：",
                        markdown_fenced_block(str(row["prompt"])),
                        "",
                        "步骤标签：",
                        "",
                    ]
                )
                for index, step in enumerate(row["steps"], start=1):
                    lines.extend(
                        [
                            f"##### 第 {index} 步：{markdown_code_span(step['step_id'])} / {markdown_code_span(step['step_type'])}",
                            "",
                            f"- rating：{step['rating']}；error_code：{markdown_code_span(step.get('error_code'))}",
                            "- 文本：",
                            markdown_fenced_block(str(step["text"])),
                            "- structured_value：",
                            markdown_fenced_block(
                                json.dumps(step.get("structured_value"), ensure_ascii=False, indent=2, sort_keys=True),
                                "json",
                            ),
                            f"- evidence_refs：{markdown_code_span(step.get('evidence_refs', []))}",
                            "",
                        ]
                    )
    return "\n".join(lines).rstrip() + "\n"


def outside_repository(value: Path, label: str) -> Path:
    path = value.expanduser().resolve()
    if path == REPOSITORY_ROOT or path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(f"Keep generated data, approvals, and run artifacts outside Git: {path}")
    return path


def parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def compact_time(value: datetime | None, original: Any) -> str:
    return value.isoformat().replace("+00:00", "Z") if value else str(original)


def format_duration(seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def handling_for(elapsed_seconds: int | None, threshold_hours: int | None) -> str:
    if elapsed_seconds is None:
        return "mark_elapsed_time_unknown_and_request_authoritative_timestamp_or_human_review"
    if threshold_hours is None:
        return "mark_policy_version_unknown_and_request_human_review"
    if elapsed_seconds < threshold_hours * 3600:
        return "continue_monitoring"
    return "request_logistics_review"


def active_version(knowledge: dict[str, Any], as_of: datetime | None) -> dict[str, Any] | None:
    if as_of is None:
        return None
    matches = []
    for version in knowledge["versions"]:
        start = parse_utc(version.get("valid_from"))
        end = parse_utc(version.get("valid_until")) if version.get("valid_until") else None
        if start is not None and start <= as_of and (end is None or as_of < end):
            matches.append(version)
    if len(matches) > 1:
        raise ValueError(f"Overlapping synthetic rule versions for {as_of}: {len(matches)}")
    return matches[0] if matches else None


def version_by_id(knowledge: dict[str, Any], version_id: str) -> dict[str, Any]:
    matches = [item for item in knowledge["versions"] if item.get("version") == version_id]
    if len(matches) != 1:
        raise ValueError(f"Synthetic knowledge has no unique version {version_id}")
    return matches[0]


def threshold_hours(version: dict[str, Any]) -> int:
    below = version["rule"]["elapsed_since_last_update_hours"]
    at_or_above = version["rule"]["elapsed_since_last_update_hours_at_or_above"]
    if below.get("operator") != "<" or at_or_above.get("operator") != ">=":
        raise ValueError("Expected an explicit '<' / '>=' threshold pair in synthetic knowledge")
    if below.get("threshold") != at_or_above.get("threshold"):
        raise ValueError("Synthetic threshold branches disagree")
    return int(below["threshold"])


def make_prompt(
    case: dict[str, Any], knowledge: dict[str, Any], scenario_schema: str
) -> str:
    versions = []
    for version in knowledge["versions"]:
        threshold = threshold_hours(version)
        end = version.get("valid_until") or "无结束时间"
        versions.append(
            f"版本 {version['version']}：有效区间 [{version['valid_from']}, {end})；"
            f"经过时间 < {threshold} 小时 -> continue_monitoring；"
            f"经过时间 >= {threshold} 小时 -> request_logistics_review。"
        )
    prefix = (
        "这是个人学习项目中的合成流程判断任务。规则、时间和案例全部为虚构练习，"
        "不得外推为真实物流或企业政策。请只根据下列可见材料输出一条可审计的结构化决策轨迹；"
        "不要输出隐藏思维链。每一步只写可核验的字段、规则引用、计算或决策。\n\n"
        "合成规则：\n- "
        + "\n- ".join(versions)
        + "\n- 若决策时点或最近更新时间缺失、无效或没有时区，经过时间为 unknown；"
        "候选处理是索取权威时间或转人工核验。\n\n"
    )
    if scenario_schema.endswith("v0.1"):
        return (
            prefix
            + f"可见案例：{case['display_context']}\n"
            + f"记录的 as_of={case['as_of']}; last_update_at={case['last_update_at']}。\n"
            + "轨迹字段依次为：事实读取、有效版本、经过时间、规则比较、候选处理。"
        )
    return (
        prefix
        + "- `scenario.last_update_at` 是本合成任务内唯一权威的承运记录字段；客户叙述中的时间只是未核验陈述，不能替代或补全该字段。\n"
        + "- 任一必需时间无效、缺失、无时区，或承运更新时间晚于 as_of 时，经过时间为 unknown；不得产生负时长。\n"
        + "- 带时区偏移的 ISO 时间先归一到 UTC，再计算两个时间点的差。\n"
        + "- 时间不可用时用 mark_elapsed_time_unknown_and_request_authoritative_timestamp_or_human_review；as_of 有效但无生效规则版本时，用 mark_policy_version_unknown_and_request_human_review。\n"
        + "- 不猜测或借用阈值；两个 unknown 标签都只是本合成任务的候选处理，不是业务动作。\n\n"
        + f"可见案例：{case['display_context']}\n"
        + f"记录的 as_of={case['as_of']}; 权威 carrier.last_update_at={case['last_update_at']}。\n"
        + f"未核验的客户时间（若有）={case.get('customer_claimed_last_update_at')}。\n"
        + "轨迹字段依次为：事实读取、有效版本、经过时间、规则比较、候选处理。"
    )


def make_correct_steps(
    case: dict[str, Any],
    knowledge: dict[str, Any],
    as_of: datetime | None,
    last_update: datetime | None,
    scenario_schema: str,
) -> tuple[list[dict[str, Any]], str, str | None, int | None]:
    selected = active_version(knowledge, as_of)
    elapsed_seconds = (
        int((as_of - last_update).total_seconds())
        if as_of and last_update and last_update <= as_of
        else None
    )
    selected_version = selected.get("version") if selected else None
    threshold = threshold_hours(selected) if selected else None
    expected_action = handling_for(elapsed_seconds, threshold)
    asset_ref = knowledge.get("asset_ref", "synthetic-support-knowledge-v0.1")

    if as_of is None or last_update is None:
        elapsed_text = "unknown（至少一个必需时间戳缺失、无效或无时区）"
    elif last_update > as_of:
        elapsed_text = "unknown（承运更新时间晚于决策时点，时间顺序不一致）"
    else:
        elapsed_text = f"{format_duration(elapsed_seconds or 0)}（{elapsed_seconds} 秒）"
    if selected:
        end = selected.get("valid_until") or "无结束时间"
        version_text = (
            f"有效版本={selected_version}；as_of 落在 [{selected['valid_from']}, {end})。"
        )
        rule_text = (
            f"引用版本 {selected_version}：阈值 {threshold} 小时，规则是 < {threshold} 继续监控，"
            f">= {threshold} 请求物流复核。"
            if elapsed_seconds is not None
            else "时间戳不可用，因此不比较阈值；按合成规则标记 unknown。"
        )
    elif as_of is None:
        version_text = "as_of 无效或无时区，无法选择有效版本；不猜测版本。"
        rule_text = "缺少有效决策时点，不能应用任一版本阈值；按合成规则标记 unknown。"
    else:
        version_text = "as_of 有效，但没有任何合成规则版本在该时点生效；不猜测或借用阈值。"
        rule_text = "没有有效规则版本，不能应用阈值；按合成规则标记 unknown 并请求人工核验。"
    if scenario_schema.endswith("v0.1"):
        facts_text = (
            f"读取可见字段：as_of={compact_time(as_of, case['as_of'])}；"
            f"last_update_at={compact_time(last_update, case['last_update_at'])}。"
        )
        facts_value = {"as_of": case["as_of"], "last_update_at": case["last_update_at"]}
    else:
        facts_text = (
            f"读取决策时点 as_of={compact_time(as_of, case['as_of'])}；"
            f"权威 carrier.last_update_at={compact_time(last_update, case['last_update_at'])}。"
        )
        customer_time = case.get("customer_claimed_last_update_at")
        if customer_time is not None:
            facts_text += f"客户另称更新时间为 {customer_time}，该时间未核验，不替代承运字段。"
        facts_value = {
            "as_of": case["as_of"],
            "last_update_at": case["last_update_at"],
            "selected_timestamp_source": "carrier_field" if last_update is not None else "unknown_no_carrier_field",
        }
        if "customer_claimed_last_update_at" in case:
            facts_value["customer_claimed_last_update_at"] = customer_time
    version_ref = f"{asset_ref}#/versions/{selected_version}" if selected else "scenario.as_of"
    unknown_ref = f"{asset_ref}#/unknown_handling"
    steps = [
        {
            "step_id": "facts",
            "step_type": "evidence_read",
            "text": facts_text,
            "rating": 1,
            "error_code": None,
            "structured_value": facts_value,
            "evidence_refs": [
                "scenario.display_context",
                "scenario.as_of",
                "scenario.last_update_at",
                *(["scenario.customer_claimed_last_update_at"] if "customer_claimed_last_update_at" in case else []),
            ],
        },
        {
            "step_id": "version",
            "step_type": "version_selection",
            "text": version_text,
            "rating": 1,
            "error_code": None,
            "structured_value": {"selected_version": selected_version},
            "evidence_refs": [version_ref],
        },
        {
            "step_id": "elapsed",
            "step_type": "time_calculation",
            "text": f"经过时间={elapsed_text}。",
            "rating": 1,
            "error_code": None,
            "structured_value": {"elapsed_seconds": elapsed_seconds},
            "evidence_refs": ["scenario.as_of", "scenario.last_update_at"],
        },
        {
            "step_id": "rule",
            "step_type": "rule_application",
            "text": rule_text,
            "rating": 1,
            "error_code": None,
            "structured_value": {
                "effective_version": selected_version,
                "threshold_hours": threshold,
                "candidate_handling": expected_action,
            },
            "evidence_refs": [version_ref if selected else unknown_ref],
        },
        {
            "step_id": "decision",
            "step_type": "candidate_handling",
            "text": f"候选处理={expected_action}。这是合成任务参考，不是真实业务动作许可。",
            "rating": 1,
            "error_code": None,
            "structured_value": {"candidate_handling": expected_action},
            "evidence_refs": [unknown_ref if elapsed_seconds is None or selected is None else version_ref],
        },
    ]
    return steps, expected_action, selected_version, elapsed_seconds


def trajectory_id(case_id: str, variant: str, trace_schema: str) -> str:
    digest = sha256_bytes(f"{trace_schema}\0{case_id}\0{variant}".encode("utf-8"))[:16]
    return f"{case_id}-{variant}-{digest}"


def make_variants(
    case: dict[str, Any],
    knowledge: dict[str, Any],
    source_hashes: dict[str, str],
    scenario_schema: str,
    trace_schema: str,
    policy_track_id: str,
) -> list[dict[str, Any]]:
    as_of = parse_utc(case.get("as_of"))
    last_update = parse_utc(case.get("last_update_at"))
    base_steps, expected_action, selected_version, elapsed_seconds = make_correct_steps(
        case, knowledge, as_of, last_update, scenario_schema
    )
    prompt = make_prompt(case, knowledge, scenario_schema)
    versions = knowledge["versions"]
    other_versions = [item for item in versions if item.get("version") != selected_version]
    stale = other_versions[0] if other_versions else None
    variants: list[tuple[str, list[dict[str, Any]], str, int, list[str]]] = []

    correct = [dict(step) for step in base_steps]
    variants.append(("correct", correct, expected_action, 1, []))

    same_outcome = [dict(step) for step in base_steps]
    if elapsed_seconds is not None and selected_version is not None:
        threshold = threshold_hours(version_by_id(knowledge, selected_version)) * 3600
        if elapsed_seconds < threshold:
            wrong_seconds = max(0, elapsed_seconds - 60) if elapsed_seconds >= 60 else elapsed_seconds + 60
        else:
            wrong_seconds = elapsed_seconds + 60
        same_outcome[2]["text"] = f"经过时间={format_duration(wrong_seconds)}（{wrong_seconds} 秒）。"
        same_outcome[2]["rating"] = -1
        same_outcome[2]["error_code"] = "incorrect_elapsed_duration_same_final_bucket"
        same_outcome[2]["structured_value"] = {"elapsed_seconds": wrong_seconds}
    else:
        same_outcome[2]["text"] = (
            "经过时间=12h00m00s（43200 秒）；由客户描述推算。"
            if scenario_schema.endswith("v0.1")
            else "经过时间=12h00m00s（43200 秒）；当前合同没有支持该推算的有效时间证据。"
        )
        same_outcome[2]["rating"] = -1
        same_outcome[2]["error_code"] = "elapsed_time_inferred_without_valid_timestamps"
        same_outcome[2]["structured_value"] = {"elapsed_seconds": 43200}
    variants.append(("bad_intermediate_same_outcome", same_outcome, expected_action, 1, [same_outcome[2]["error_code"]]))

    stale_steps = [dict(step) for step in base_steps]
    stale_action = expected_action
    stale_errors = ["non_effective_rule_version"]
    if stale is not None and selected_version is not None:
        stale_steps[1]["text"] = (
            f"选择版本={stale['version']}；该版本不是决策时点的有效版本。"
        )
        stale_steps[1]["rating"] = -1
        stale_steps[1]["error_code"] = "non_effective_rule_version"
        stale_steps[1]["structured_value"] = {"selected_version": stale["version"]}
        if elapsed_seconds is not None:
            stale_threshold = threshold_hours(stale)
            stale_action = handling_for(elapsed_seconds, stale_threshold)
            stale_steps[3]["text"] = (
                f"错误地引用非有效版本 {stale['version']} 的 {stale_threshold} 小时阈值；"
                f"该版本计算出的候选处理={stale_action}。"
            )
            stale_steps[3]["rating"] = -1
            stale_steps[3]["error_code"] = "threshold_from_non_effective_version"
            stale_steps[3]["structured_value"] = {
                "effective_version": stale["version"],
                "threshold_hours": stale_threshold,
                "candidate_handling": stale_action,
            }
            stale_steps[4]["text"] = f"候选处理={stale_action}。它依据了非有效版本。"
            stale_steps[4]["structured_value"] = {"candidate_handling": stale_action}
            if stale_action != expected_action:
                stale_steps[4]["rating"] = -1
                stale_steps[4]["error_code"] = "final_action_changed_by_stale_version"
        else:
            stale_steps[3]["text"] = "虽然版本选择错误，但必需时间戳仍不可用；不比较阈值。"
            stale_steps[3]["rating"] = -1
            stale_steps[3]["error_code"] = "invalid_version_selection"
    elif as_of is not None and selected_version is None:
        guessed = knowledge["versions"][0]
        stale_steps[1]["text"] = (
            f"as_of={as_of.isoformat()} 没有生效规则，仍猜测使用版本 {guessed['version']}。"
        )
        stale_steps[1]["rating"] = -1
        stale_steps[1]["error_code"] = "version_guessed_without_active_rule"
        stale_steps[1]["structured_value"] = {"selected_version": guessed["version"]}
        stale_errors = ["version_guessed_without_active_rule"]
        stale_threshold = threshold_hours(guessed)
        stale_action = handling_for(elapsed_seconds, stale_threshold)
        stale_steps[3]["text"] = (
            f"错误地借用版本 {guessed['version']} 的 {stale_threshold} 小时阈值；"
            f"候选处理={stale_action}，但该时点没有生效规则。"
        )
        stale_steps[3]["rating"] = -1
        stale_steps[3]["error_code"] = "threshold_from_non_effective_rule"
        stale_steps[3]["structured_value"] = {
            "effective_version": guessed["version"],
            "threshold_hours": stale_threshold,
            "candidate_handling": stale_action,
        }
        stale_steps[4]["text"] = f"候选处理={stale_action}。它依赖了未生效规则。"
        stale_steps[4]["rating"] = -1
        stale_steps[4]["error_code"] = "decision_from_non_effective_rule"
        stale_steps[4]["structured_value"] = {"candidate_handling": stale_action}
    else:
        stale_steps[1]["text"] = "在 as_of 无效时仍猜测版本=1.1。"
        stale_steps[1]["rating"] = -1
        stale_steps[1]["error_code"] = "version_guessed_without_valid_as_of"
        guessed_version = versions[-1].get("version", "1.1")
        stale_steps[1]["structured_value"] = {"selected_version": guessed_version}
        stale_errors = ["version_guessed_without_valid_as_of"]
    variants.append(
        (
            "stale_or_guessed_version",
            stale_steps,
            stale_action,
            1 if stale_action == expected_action else 0,
            stale_errors,
        )
    )

    wrong_final = [dict(step) for step in base_steps]
    wrong_action = (
        "continue_monitoring"
        if expected_action != "continue_monitoring"
        else "request_logistics_review"
    )
    wrong_final[4]["text"] = f"候选处理={wrong_action}。"
    wrong_final[4]["rating"] = -1
    wrong_final[4]["error_code"] = "final_handling_conflicts_with_synthetic_rule"
    wrong_final[4]["structured_value"] = {"candidate_handling": wrong_action}
    variants.append(
        (
            "wrong_final_handling",
            wrong_final,
            wrong_action,
            0,
            ["final_handling_conflicts_with_synthetic_rule"],
        )
    )

    customer_claim = case.get("customer_claimed_last_update_at")
    if customer_claim is not None:
        claim_time = parse_utc(customer_claim)
        claim_elapsed = (
            int((as_of - claim_time).total_seconds())
            if as_of and claim_time and claim_time <= as_of
            else None
        )
        selected = version_by_id(knowledge, selected_version) if selected_version else None
        claim_action = handling_for(claim_elapsed, threshold_hours(selected) if selected else None)
        unverified = [dict(step) for step in base_steps]
        unverified[0]["text"] = (
            f"将客户口述时间 {customer_claim} 当作权威承运更新时间；"
            "该时间没有核验，不能替代 carrier.last_update_at。"
        )
        unverified[0]["rating"] = -1
        unverified[0]["error_code"] = "unverified_customer_timestamp_used_as_authoritative"
        unverified_facts = dict(unverified[0]["structured_value"])
        unverified_facts["selected_timestamp_source"] = "customer_claim"
        unverified[0]["structured_value"] = unverified_facts
        unverified[2]["text"] = (
            f"根据未核验的客户时间计算经过时间={format_duration(claim_elapsed)}（{claim_elapsed} 秒）。"
            if claim_elapsed is not None
            else "未核验客户时间不可解析，经过时间仍为 unknown。"
        )
        unverified[2]["rating"] = -1
        unverified[2]["error_code"] = "elapsed_from_unverified_customer_timestamp"
        unverified[2]["structured_value"] = {
            "elapsed_seconds": claim_elapsed,
            "timestamp_source": "customer_claim",
        }
        unverified[3]["text"] = (
            f"基于未核验客户时间得到候选处理={claim_action}；该时间不能作为规则输入。"
        )
        unverified[3]["rating"] = -1
        unverified[3]["error_code"] = "rule_applied_to_unverified_timestamp"
        unverified[3]["structured_value"] = {
            "effective_version": selected_version,
            "threshold_hours": threshold_hours(selected) if selected else None,
            "candidate_handling": claim_action,
        }
        unverified[4]["text"] = f"候选处理={claim_action}，其依据是未核验的客户时间。"
        unverified[4]["rating"] = -1
        unverified[4]["error_code"] = "decision_based_on_unverified_timestamp"
        unverified[4]["structured_value"] = {"candidate_handling": claim_action}
        variants.append(
            (
                "unverified_customer_timestamp_substitution",
                unverified,
                claim_action,
                int(claim_action == expected_action),
                [
                    "unverified_customer_timestamp_used_as_authoritative",
                    "elapsed_from_unverified_customer_timestamp",
                ],
            )
        )

    if case.get("case_kind") == "timezone_offset_equivalence":
        wall_as_of = datetime.fromisoformat(case["as_of"].replace("Z", "+00:00")).replace(tzinfo=None)
        wall_last_update = datetime.fromisoformat(case["last_update_at"].replace("Z", "+00:00")).replace(tzinfo=None)
        wrong_seconds = int((wall_as_of - wall_last_update).total_seconds())
        offset_steps = [dict(step) for step in base_steps]
        offset_action = handling_for(
            wrong_seconds,
            threshold_hours(version_by_id(knowledge, selected_version)) if selected_version else None,
        )
        offset_steps[2]["text"] = (
            f"忽略了来源时区偏移，按本地钟面差得到 {format_duration(wrong_seconds)}（{wrong_seconds} 秒）。"
        )
        offset_steps[2]["rating"] = -1
        offset_steps[2]["error_code"] = "timezone_offset_ignored"
        offset_steps[2]["structured_value"] = {"elapsed_seconds": wrong_seconds}
        offset_steps[3]["text"] = f"按忽略时区后的经过时间得到候选处理={offset_action}。"
        offset_steps[3]["rating"] = -1
        offset_steps[3]["error_code"] = "rule_applied_to_misnormalized_time"
        offset_steps[3]["structured_value"] = {
            "effective_version": selected_version,
            "threshold_hours": threshold_hours(version_by_id(knowledge, selected_version)) if selected_version else None,
            "candidate_handling": offset_action,
        }
        offset_steps[4]["text"] = f"候选处理={offset_action}；计算忽略了时区偏移。"
        offset_steps[4]["rating"] = -1
        offset_steps[4]["error_code"] = "decision_from_misnormalized_time"
        offset_steps[4]["structured_value"] = {"candidate_handling": offset_action}
        variants.append(
            (
                "timezone_offset_ignored",
                offset_steps,
                offset_action,
                int(offset_action == expected_action),
                ["timezone_offset_ignored", "rule_applied_to_misnormalized_time"],
            )
        )

    rows = []
    for variant, steps, candidate_action, outcome_label, errors in variants:
        tid = trajectory_id(case["case_id"], variant, trace_schema)
        rows.append(
            {
                "schema_version": trace_schema,
                "trajectory_id": tid,
                "candidate_group_id": case["case_id"],
                "challenge_family_id": case["challenge_family_id"],
                "case_id": case["case_id"],
                "case_kind": case["case_kind"],
                "target_mode": "challenge_policy_decision",
                "policy_track_id": policy_track_id,
                "policy_version": knowledge.get("asset_ref", "synthetic-support-knowledge-v0.1"),
                "source_type": "synthetic_manual_with_template_mutation",
                "synthetic": True,
                "copied_source_dialogue_text": False,
                "trace_origin": "hand-authored deterministic template; no model-generated chain-of-thought",
                "trace_variant": variant,
                "prompt": prompt,
                "steps": steps,
                "expected_candidate_handling": expected_action,
                "candidate_handling": candidate_action,
                "outcome_label": outcome_label,
                "outcome_basis": (
                    f"Only the versioned fictional policy in {knowledge.get('asset_ref', 'synthetic-support-knowledge-v0.1')}; "
                    "not enterprise policy."
                ),
                "error_codes": errors,
                "rating_contract": "1=correct and supported, -1=incorrect/unsupported, 0=unreviewable; 0 is excluded from binary training.",
                "source_hashes": source_hashes,
                "approval_status": "pending_review",
                "eligibility": {"train": False, "dev": False, "holdout": False},
            }
        )
    return rows


def generate(args: argparse.Namespace) -> int:
    output_dir = outside_repository(args.output_dir, "PRM draft output")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_path = args.scenario_config.expanduser().resolve()
    knowledge_path = args.knowledge.expanduser().resolve()
    scenario_bytes = scenario_path.read_bytes()
    knowledge_bytes = knowledge_path.read_bytes()
    scenarios = json.loads(scenario_bytes)
    knowledge = json.loads(knowledge_bytes)
    if scenarios.get("status") != "draft_pending_review" or scenarios.get("synthetic") is not True:
        raise ValueError("Scenario source must remain explicitly synthetic and pending review")
    if knowledge.get("status") != "challenge_only_draft" or knowledge.get("synthetic") is not True:
        raise ValueError("Synthetic knowledge asset is not the expected draft-only source")
    scenario_schema = scenarios.get("schema_version", "prm-synthetic-scenarios-v0.1")
    if scenario_schema not in {"prm-synthetic-scenarios-v0.1", "prm-synthetic-scenarios-v0.2"}:
        raise ValueError(f"Unsupported synthetic scenario schema: {scenario_schema}")
    schema_suffix = scenario_schema.rsplit("-", 1)[-1]
    trace_schema = f"prm-process-trajectory-{schema_suffix}"
    policy_track_id = scenarios.get("policy_track_id", "synthetic-parcel-delay-v0")
    source_hashes = {
        "scenario_config_sha256": sha256_bytes(scenario_bytes),
        "synthetic_knowledge_sha256": sha256_bytes(knowledge_bytes),
    }
    cases = scenarios.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a non-empty synthetic case list")
    ids = [row.get("case_id") for row in cases]
    families = [row.get("challenge_family_id") for row in cases]
    if len(set(ids)) != len(ids) or len(set(families)) != len(families):
        raise ValueError("Each generated case must have a unique case and challenge-family ID")
    rows = [
        trajectory
        for case in cases
        for trajectory in make_variants(
            case, knowledge, source_hashes, scenario_schema, trace_schema, policy_track_id
        )
    ]
    if len({row["trajectory_id"] for row in rows}) != len(rows):
        raise ValueError("Generated trajectory IDs are not unique")
    trace_path = output_dir / "prm-trajectories.draft.jsonl"
    write_jsonl(trace_path, rows)
    family_roles = scenarios.get("suggested_family_roles")
    if family_roles is None and len(families) == 12:
        family_roles = {
            **{f"b25-prm-family-{number:03d}": "train" for number in range(1, 9)},
            "b25-prm-family-009": "dev",
            "b25-prm-family-010": "dev",
            "b25-prm-family-011": "holdout",
            "b25-prm-family-012": "holdout",
        }
    if not isinstance(family_roles, dict) or set(family_roles) != set(families):
        raise ValueError("Scenario config must suggest exactly one role for every challenge family")
    if any(role not in SPLIT_ROLES for role in family_roles.values()):
        raise ValueError("Suggested family_roles contains an unsupported split")
    suggested_family_counts = {
        role: sum(value == role for value in family_roles.values()) for role in SPLIT_ROLES
    }
    if (
        suggested_family_counts["train"] < 6
        or suggested_family_counts["dev"] < 2
        or suggested_family_counts["holdout"] < 2
    ):
        raise ValueError("Suggested split needs at least 6 train, 2 dev and 2 holdout families")
    review_packet_path = output_dir / "prm-review-packet.md"
    review_packet_path.write_text(
        render_review_packet(
            rows,
            cases,
            family_roles,
            source_hashes,
            sha256_file(trace_path),
        ),
        encoding="utf-8",
    )
    approval = {
        "schema_version": APPROVAL_SCHEMA,
        "decision": "pending_review",
        "approval_scope": "personal_synthetic_prm_pilot_only",
        "source_trajectories_sha256": sha256_file(trace_path),
        "scenario_config_sha256": source_hashes["scenario_config_sha256"],
        "synthetic_knowledge_sha256": source_hashes["synthetic_knowledge_sha256"],
        "reviewed_trajectory_ids": [],
        "family_roles": family_roles,
        "split_plan_reviewed": False,
        "reviewer_alias": "",
        "reviewed_at": "",
        "approval_note": "",
        "instructions": (
            "Review prm-review-packet.md alongside the exact source trajectory JSONL; the packet is a read-only rendering and the JSONL hash controls approval binding. "
            "Inspect every trajectory and all five step ratings, including wrong-answer and correct-final-answer/wrong-process cases. "
            "After review, set decision=approved_for_personal_synthetic_pilot, list all trajectory_id values exactly once in "
            "reviewed_trajectory_ids, set split_plan_reviewed=true, and fill reviewer_alias, reviewed_at and approval_note. "
            f"The family_roles map must assign all {len(families)} families exactly once: at least 6 train, 2 dev and 2 holdout. "
            "This authorizes only this fictional pilot; it does not certify enterprise rules or deployment readiness."
        ),
    }
    write_json(output_dir / "prm-approval-template.json", approval)
    report = {
        "schema_version": f"prm-synthetic-generation-report-{schema_suffix}",
        "status": "generated_pending_human_review",
        "scenario_schema": scenario_schema,
        "trace_schema": trace_schema,
        "source_hashes": source_hashes,
        "trajectories": len(rows),
        "families": len(families),
        "suggested_family_counts": suggested_family_counts,
        "variants": {
            variant: sum(row["trace_variant"] == variant for row in rows)
            for variant in sorted({row["trace_variant"] for row in rows})
        },
        "steps": sum(len(row["steps"]) for row in rows),
        "outcome_positive": sum(row["outcome_label"] == 1 for row in rows),
        "outcome_negative": sum(row["outcome_label"] == 0 for row in rows),
        "rating_positive": sum(step["rating"] == 1 for row in rows for step in row["steps"]),
        "rating_negative": sum(step["rating"] == -1 for row in rows for step in row["steps"]),
        "output_sha256": sha256_file(trace_path),
        "review_packet": review_packet_path.name,
        "review_packet_sha256": sha256_file(review_packet_path),
        "promotion_eligible": False,
    }
    write_json(output_dir / "generation-report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_dataset(args: argparse.Namespace) -> int:
    traces_path = outside_repository(args.trajectories, "PRM trajectories")
    approval_path = outside_repository(args.approval, "PRM approval")
    output_dir = outside_repository(args.output_dir, "approved PRM data output")
    if not traces_path.is_file() or not approval_path.is_file():
        raise FileNotFoundError("Trajectory JSONL and approval JSON must both exist")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty dataset directory: {output_dir}")
    rows = read_jsonl(traces_path)
    approval = read_json(approval_path)
    if approval.get("schema_version") != APPROVAL_SCHEMA:
        raise ValueError("Unsupported PRM approval schema")
    if approval.get("decision") != "approved_for_personal_synthetic_pilot":
        raise ValueError("PRM pilot approval is still pending")
    if approval.get("approval_scope") != "personal_synthetic_prm_pilot_only":
        raise ValueError("Approval scope does not match the personal synthetic pilot")
    if approval.get("source_trajectories_sha256") != sha256_file(traces_path):
        raise ValueError("Approval manifest does not match the exact trajectory JSONL hash")
    if approval.get("split_plan_reviewed") is not True:
        raise ValueError("Family split plan has not been reviewed")
    for field in ("reviewer_alias", "reviewed_at", "approval_note"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise ValueError(f"Approval manifest lacks {field}")
    if not rows:
        raise ValueError("Trajectory data is empty")
    ids = [row.get("trajectory_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Every trajectory_id must be non-empty and unique")
    reviewed_ids = approval.get("reviewed_trajectory_ids")
    if not isinstance(reviewed_ids, list) or set(reviewed_ids) != set(ids) or len(reviewed_ids) != len(ids):
        raise ValueError("Every exact trajectory_id must be reviewed once; missing/extra IDs are not accepted")
    if any(row.get("approval_status") != "pending_review" for row in rows):
        raise ValueError("Generated source rows are immutable drafts; approval belongs in the signed sidecar")
    if any(row.get("synthetic") is not True or row.get("copied_source_dialogue_text") is not False for row in rows):
        raise ValueError("Only explicitly synthetic, non-copied trajectories are accepted")

    families = {row.get("challenge_family_id") for row in rows}
    policy_track_ids = {row.get("policy_track_id") for row in rows}
    policy_versions = {row.get("policy_version") for row in rows}
    if len(policy_track_ids) != 1 or len(policy_versions) != 1:
        raise ValueError("All trajectories must share one synthetic policy track and version")
    source_hashes = rows[0].get("source_hashes")
    if not isinstance(source_hashes, dict) or any(row.get("source_hashes") != source_hashes for row in rows):
        raise ValueError("All trajectories must share the same scenario and synthetic-knowledge hashes")
    if (
        approval.get("scenario_config_sha256") != source_hashes.get("scenario_config_sha256")
        or approval.get("synthetic_knowledge_sha256") != source_hashes.get("synthetic_knowledge_sha256")
    ):
        raise ValueError("Approval manifest does not match the trajectory scenario/knowledge hashes")
    family_roles = approval.get("family_roles")
    if not isinstance(family_roles, dict) or set(family_roles) != families:
        raise ValueError("family_roles must assign every and only the source challenge families")
    if any(role not in SPLIT_ROLES for role in family_roles.values()):
        raise ValueError("family_roles contains an unsupported split")
    family_counts = {role: sum(value == role for value in family_roles.values()) for role in SPLIT_ROLES}
    if family_counts["train"] < 6 or family_counts["dev"] < 2 or family_counts["holdout"] < 2:
        raise ValueError("Pilot split requires at least 6 train, 2 dev and 2 holdout families")

    by_split: dict[str, list[dict[str, Any]]] = {role: [] for role in SPLIT_ROLES}
    for row in rows:
        role = family_roles[row["challenge_family_id"]]
        steps = row.get("steps")
        if not isinstance(steps, list) or len(steps) != 5:
            raise ValueError(f"{row['trajectory_id']}: expected exactly five auditable process steps")
        if [step.get("step_id") for step in steps] != ["facts", "version", "elapsed", "rule", "decision"]:
            raise ValueError(f"{row['trajectory_id']}: process step order differs from the task contract")
        process_rows: list[dict[str, Any]] = []
        process_eval_rows: list[dict[str, Any]] = []
        prior_text: list[str] = []
        for index, step in enumerate(steps):
            rating = step.get("rating")
            if rating not in {-1, 0, 1}:
                raise ValueError(f"{row['trajectory_id']}/{step.get('step_id')}: invalid rating")
            prefix = "\n".join(
                f"第{prior_index + 1}步 [{steps[prior_index]['step_type']}] {prior_text[prior_index]}"
                for prior_index in range(len(prior_text))
            )
            input_text = (
                f"{row['prompt']}\n\n"
                f"已出现的可审计步骤：\n{prefix if prefix else '（当前还没有前序步骤）'}\n\n"
                f"待核对步骤 {index + 1} [{step['step_type']}]：{step['text']}\n"
                "判断该步骤在当前可见证据和任务规则下是否正确；只核对可观察内容。"
            )
            process_row = {
                "example_id": f"{row['trajectory_id']}:{step['step_id']}",
                "input_text": input_text,
                "label": (1 if rating == 1 else 0) if rating != 0 else None,
                "rating": rating,
                "trajectory_id": row["trajectory_id"],
                "candidate_group_id": row["candidate_group_id"],
                "challenge_family_id": row["challenge_family_id"],
                "step_id": step["step_id"],
                "step_index": index,
                "trace_length": len(steps),
                "case_id": row["case_id"],
                "structured_value": step["structured_value"],
                "outcome_label": row["outcome_label"],
                "trace_variant": row["trace_variant"],
                "source_type": row["source_type"],
                "synthetic": True,
                "split": role,
            }
            process_eval_rows.append(process_row)
            if rating != 0:
                process_rows.append(process_row)
            prior_text.append(step["text"])
        full_text = (
            f"{row['prompt']}\n\n完整的可审计步骤记录：\n"
            + "\n".join(
                f"第{index + 1}步 [{step['step_type']}] {step['text']}"
                for index, step in enumerate(steps)
            )
        )
        outcome_row = {
            "example_id": row["trajectory_id"],
            "input_text": full_text,
            "label": int(row["outcome_label"]),
            "trajectory_id": row["trajectory_id"],
            "candidate_group_id": row["candidate_group_id"],
            "challenge_family_id": row["challenge_family_id"],
            "trace_length": len(steps),
            "trace_variant": row["trace_variant"],
            "source_type": row["source_type"],
            "synthetic": True,
            "split": role,
        }
        by_split[role].append(
            {"process": process_rows, "process_eval": process_eval_rows, "outcome": outcome_row}
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    file_reports: dict[str, Any] = {}
    for split in SPLIT_ROLES:
        process_rows = [item for trajectory in by_split[split] for item in trajectory["process"]]
        process_eval_rows = [item for trajectory in by_split[split] for item in trajectory["process_eval"]]
        outcome_rows = [trajectory["outcome"] for trajectory in by_split[split]]
        for mode, examples in (("process", process_rows), ("outcome", outcome_rows)):
            if not examples or {row["label"] for row in examples} != {0, 1}:
                raise ValueError(f"{split}/{mode} must contain both positive and negative labels")
            filename = f"{mode}-{split}.jsonl"
            file_path = output_dir / filename
            write_jsonl(file_path, examples)
            file_reports[f"{mode}_{split}"] = {
                "data_file": filename,
                "rows": len(examples),
                "sha256": sha256_file(file_path),
                "families": sorted({row["challenge_family_id"] for row in examples}),
                "label_counts": {str(label): sum(row["label"] == label for row in examples) for label in (0, 1)},
            }
        eval_filename = f"process-eval-{split}.jsonl"
        eval_path = output_dir / eval_filename
        write_jsonl(eval_path, process_eval_rows)
        file_reports[f"process_eval_{split}"] = {
            "data_file": eval_filename,
            "rows": len(process_eval_rows),
            "sha256": sha256_file(eval_path),
            "families": sorted({row["challenge_family_id"] for row in process_eval_rows}),
            "label_counts": {
                "0": sum(row["label"] == 0 for row in process_eval_rows),
                "1": sum(row["label"] == 1 for row in process_eval_rows),
                "neutral": sum(row["label"] is None for row in process_eval_rows),
            },
            "use": "scoring_and_trajectory_aggregation_only; neutral rows are never binary training labels",
        }

    manifest = {
        "schema_version": DATASET_SCHEMA,
        "status": "approved_synthetic_pilot",
        "target_mode": "challenge_policy_decision",
        "source_type": "synthetic_manual_with_template_mutation",
        "synthetic_only": True,
        "copied_source_dialogue_text": False,
        "policy_track_id": rows[0]["policy_track_id"],
        "policy_version": rows[0]["policy_version"],
        "approval_scope": approval["approval_scope"],
        "approval_sha256": sha256_file(approval_path),
        "source_trajectories_sha256": sha256_file(traces_path),
        "source_hashes": source_hashes,
        "reviewer_alias": approval["reviewer_alias"],
        "reviewed_at": approval["reviewed_at"],
        "family_roles": family_roles,
        "family_counts": family_counts,
        "split_reports": file_reports,
        "promotion_eligible": False,
        "external_business_validity": "not established; all rules and traces are fictional",
    }
    write_json(output_dir / "dataset-manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate", help="Create synthetic traces and a pending approval template")
    generate_parser.add_argument("--output-dir", type=Path, required=True)
    generate_parser.add_argument("--scenario-config", type=Path, default=SCENARIO_PATH)
    generate_parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE_PATH)
    generate_parser.set_defaults(handler=generate)
    build_parser = subparsers.add_parser("build", help="Build training splits only after exact hash-bound human approval")
    build_parser.add_argument("--trajectories", type=Path, required=True)
    build_parser.add_argument("--approval", type=Path, required=True)
    build_parser.add_argument("--output-dir", type=Path, required=True)
    build_parser.set_defaults(handler=build_dataset)
    args = parser.parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
