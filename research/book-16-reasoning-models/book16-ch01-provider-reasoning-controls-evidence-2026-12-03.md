# 第16册第1章：推理接口控制项证据

记录日期：2026-12-03

本记录只保留当前官方接口文档支持的事实及其边界。CoT、Self-Consistency、verifier、process supervision、Tree-of-Thought、test-time compute、pass@k 与 DeepSeek-R1 的论文证据已分别记录在 `research/跨册专题/评测与安全/test-time-compute-and-evaluation-2026.md`，此处不重复实验数字。

## OpenAI Reasoning 指南

- 来源：[Reasoning models](https://developers.openai.com/api/docs/guides/reasoning)，访问日期 2026-12-03。
- 来源支持：`reasoning.effort` 是由具体模型支持的引导参数；文档将不可见 reasoning tokens 与可见回答区分，并说明 reasoning tokens 会占用上下文、计入输出 token 使用量。具体字段与取值应按目标模型和 API 版本判断。
- 证据等级：source-backed（官方 API 文档）。
- 适用边界：该文档说明公开接口行为，不披露闭源模型的完整内部计算；effort 标签不构成跨模型通用 token 数、GPU 时间或质量增益单位。

## Anthropic Thinking 文档

- 来源：[Thinking](https://platform.claude.com/docs/en/build-with-claude/thinking)，访问日期 2026-12-03。
- 来源支持：thinking 的可用模式与返回内容由模型和配置决定；文档按模型列出 adaptive、enabled 等支持差异，并区分用户可见内容与接口中的 thinking 处理方式。
- 证据等级：source-backed（官方 API 文档）。
- 适用边界：该页面支持 Anthropic 当前公开接口合同，不支持对其他供应商或模型内部机制作类推；thinking 的模式名称不能单独换算为固定 token 或算力。

## 工程含义

从两家当前文档的差异可以得出一条工程约束：比较推理设置时应固定供应商、模型、API 版本和任务成功定义，并同时记录请求配置、usage、任务检查结果、成本与延迟。这个建议是对不同接口合同的工程推论，不是文档承诺的跨产品可比尺度。使用前应重新核对目标 endpoint 的当前文档。
