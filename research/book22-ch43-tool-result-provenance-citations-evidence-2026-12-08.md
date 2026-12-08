# 第 22 册第 43 章：工具结果来源追踪与引用——研究证据

研究日期：2026-12-08

本记录只保存本章联网研究所得事实、来源与适用边界。逐章修改和验收状态归档于 `progress/`。

## 主要证据

### W3C PROV-DM

- 来源：[W3C PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/)
- 证据：PROV-DM 是通用来源描述数据模型，包含 Entity、Activity、Agent，以及使用、生成、派生、归属和委派等来源关系。
- 章节用途：把“材料、处理步骤、参与主体”映射到通用 PROV 概念，帮助初学者理解回答来源链。
- 边界：PROV-DM 不验证实体内容的真实性或推断的正确性，也不是 Agent 引用标准；具体系统要定义标识符、关系粒度和保留策略。

### OpenTelemetry：GenAI Execute Tool 语义约定

- 来源：[OpenTelemetry Semantic Conventions for GenAI — Execute Tool](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md)
- 证据：页面定义 `gen_ai.execute_tool` 工具执行 span；`gen_ai.tool.name` 为必需属性，`gen_ai.conversation.id` 和 `gen_ai.tool.call.id` 在可用时记录，后者仅应使用模型或 provider 实际提供的调用标识。工具参数和结果是 Opt-In 属性，文档明确指出它们可能含敏感信息。研究检查时页面状态标为 Development。
- 章节用途：说明可用观测字段如何串起工具执行，以及为什么不应把所有参数、结果都默认写入通用日志。
- 边界：语义约定用于观测字段的一致表示，不等于完整业务审计、证据来源模型或留存/删除政策；Development 状态会变化，应引用检查日期并在采用时核验当前版本。

### OpenAI：Web Search 与 Citation Formatting

- 来源：[OpenAI API — Web Search](https://developers.openai.com/api/docs/guides/tools-web-search)；[OpenAI API — Citation Formatting](https://developers.openai.com/api/docs/guides/citation-formatting)
- 证据：Web Search 的 `url_citation` 注释包括来源 URL、标题及其在回答中的字符起止位置。Citation Formatting 指南演示了稳定 source ID 与行/块 locator 的分离，并说明引用标记的解析和展示需要由集成应用处理。
- 章节用途：说明 API citation 可为 UI 提供引用位置和来源链接，但引用元数据自身不证明语义支持关系；同时示范 source ID 与定位符的职责区分。
- 边界：这是具体 OpenAI API 的实现文档和示例，不是跨供应商统一标准，也不保证生成的回答内容被来源语义支持。章节标注截至 2026-12-08 的页面检查日期。

