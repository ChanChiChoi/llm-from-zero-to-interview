# 第二十册 Agent Harness 与 Runtime：2026-12-25 复核

复核日期：2026-12-25。用途：在 2026-12-07 各章证据/refinement 基础上复核 OpenTelemetry GenAI 语义约定迁移与现有 2026 来源边界；本轮未运行产品/Runtime 代码，未逐条在线复核全部外链。

## 1. OpenTelemetry GenAI 语义约定

- 官方旧入口 https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/ 已提示语义约定迁移至独立仓库 open-telemetry/semantic-conventions-genai；该仓库包含 GenAI 客户端、MCP、provider-specific conventions 的 spans/metrics/events，使用 Weaver 管理依赖，发布对应 semconv-genai-dev/X.Y.Z-dev 开发 schema URL，文档/YAML model 位于 docs/model（2026-12-25 访问仓库 README）。
- 检索到的 agent spans 规范/中文镜像（v1.36.0 或之前版本说明）指出默认不静默改变已发出的 GenAI 约定版本；可用 OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental 选择最新实验约定并停止旧版，默认保留旧版；完整 prompt/响应/工具内容属于选择性采集敏感数据，应控制采集、脱敏、保留和访问。
- 正文写入第 9 章 9.11/9.16 附近 OTel 段落，强调独立仓库、schema/opt-in、固定 revision 和 SDK/平台核对；第 2 章 tracing 与第 11 章 Claude Code 监控说明保留原有版本/功能/日期条件，未改写成通用承诺。

## 2. 既有 2026 来源（保留边界）

- 第 1/2/16 章：OpenAI Agents SDK tracing/models/timeout 文档、LangGraph fault tolerance、Google ADK logging/Environment Simulation、Google Agents CLI debugging/evaluation、OpenTelemetry recording-errors、Google SRE Incident Response；版本/产品行为仅限公开材料，不保证目标系统。
- 第 9/10/15/17/18/19 章：OpenAI Agents SDK tracing、OpenAI Evals/Agent evals（Evals dashboard/trace grading 2026-11-30 关闭与迁移说明）、Anthropic/Claude Code 公开文档、OpenTelemetry trace/metrics/sampling、厂商/框架文档；基准与产品状态需按目标版本核对。
- 第 11—14 章：Claude Code、OpenCode、Codex、Cursor/Grok Build、Aider、SWE-agent/mini-SWE-agent、OpenHands、MCP/A2A 等公开文档/源码/仓库，均记录访问日期与版本；未披露内部架构保留未知。
- 第 20—24 章：OpenAI Responses API、OpenAI-compatible 文档、Gemini Interactions/thought signatures、Claude Messages API/Sonnet 5.5 thinking/tool 文档（2026-12-07 核对）；接口字段/状态/保留/路由随版本变化，本轮未重新逐条打开全部官方页面。

## 3. 使用边界

- 产品/API/框架文档、公开源码、社区资料、合成教学轨迹和本地观察证据等级不同；模型/产品/版本/账户/配置/环境/权限/预算变化会改变行为，不能把某一版结果推为通用保证。
- 本轮未运行 Runtime/工具/终端/沙箱/模型、未独立复现论文/基准/产品声明，未做 GitHub/PDF 渲染、外链全量在线复核或 PDF 重建。
