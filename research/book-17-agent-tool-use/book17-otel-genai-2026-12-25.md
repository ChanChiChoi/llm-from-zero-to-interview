# 第十七册 Agent 与工具调用：2026-12-25 资料复核

复核日期：2026-12-25。用途：在 2026-12-24 两轮精修基础上，复核 OpenTelemetry GenAI 语义约定与 Agent 可观测性表述；并保留第 17 册既有 2026 研究的条件边界。本轮未运行代码、benchmark 或模型，未逐条复核全部外链。

## 1. OpenTelemetry GenAI 语义约定状态

- 旧入口 https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/ 已提示 GenAI semantic conventions 迁移到独立仓库 open-telemetry/semantic-conventions-genai，不再是核心仓库中维护的页面。
- 仓库 README（2026-12-25 访问）：https://github.com/open-telemetry/semantic-conventions-genai 说明其包含 GenAI 客户端、MCP（Model Context Protocol）和 provider-specific conventions（如 OpenAI 等）的 spans、metrics、events，扩展核心 OpenTelemetry semantic conventions，并使用 Weaver 管理依赖；发布版本对应 https://opentelemetry.io/schemas/semconv-genai-dev/X.Y.Z-dev 形式的开发 schema URL，文档与 YAML model 位于仓库 docs/model 目录。
- 检索到的 GenAI agent spans 文档（中文镜像同源于规范，v1.36.0/之前版本说明）显示：默认不应静默更改已发出的 GenAI 约定版本；可通过 OTEL_SEMCONV_STABILITY_OPT_IN 逗号分隔值选择 gen_ai_latest_experimental（输出最新实验约定并停止旧版），默认继续使用仪器先前的版本；该过渡计划在约定稳定前更新。部分 span 类型区分 CLIENT/INTERNAL，并定义 gen_ai.operation.name、gen_ai.provider.name、gen_ai.agent.id/name、模型/usage 等属性；完整 prompt/响应常通过选择加入或事件承载以控制敏感内容。
- 正文写入第 3 章 3.7、第 14 章 14.9、第 17 章 17.2/17.10 的 OTel 表述，强调独立仓库、实验/版本迁移和 schema/opt-in 核对，不把字段名或 Development 状态写死为跨平台稳定标准。

## 2. 既有研究的范围

- 第 17 册 2026-12-24 的 research/book-17-agent-tool-use/book17-full-book-refinement-2026-12-24.md 与 research/book-17-agent-tool-use/book17-deepening-2026-12-24.md 已记录 Agent 评估综述、context engineering/harness、memory 架构与基准、SWE-bench/Verified/Pro、WebArena/OSWorld、τ-bench、MAST、CaMeL/AgentDojo、Anthropic 多代理工程数据和 AP2/Mandate 等资料；正文均按来源、版本、模型/任务/预算条件引用。
- 上述资料中的数字（如多 Agent 的 90.2% 内部评测提升、约 15x token、MAST 14 种故障模式/200+ 任务、SWE-bench 2,294/Verified 500、Terminal-Bench 2.0 等）只支持其对应论文/发布方设置，不构成通用 Agent 能力、生产提升或安全性保证。本轮未重新独立复现。

## 3. 使用边界

- Agent 框架、API、telemetry 规范、benchmark 与模型发布更新快；字段、任务版本、权限、预算、harness、环境和日期都会改变结论。正文中的教学数值/合成轨迹为说明机制，不能当生产测量。
- 本轮只完成源码/文本检查与静态校验；未做 GitHub/PDF 公式与 Mermaid 实际渲染、外链全量在线打开、代码运行或 PDF 重建。
