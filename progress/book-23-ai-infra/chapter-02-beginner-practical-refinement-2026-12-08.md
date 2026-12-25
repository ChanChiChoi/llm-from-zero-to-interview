# 第 23 册第 2 章精修复核：AI Infra、MLOps、LLMOps 与 Platform Engineering

日期：2026-12-08

## 复核结论

已完整阅读有效 02a 和正文。章节从 GPU 排队、实验无法复现、prompt 回归和部署入口等读者遇到的问题出发，按“检查什么状态/产物—谁提供能力—交接什么—怎样验收”解释四种视角；用模型版本交接表、RAG 故障走查、跨团队接口问题和练习建立可操作的判断方法，并给出面试回答结构。内容不依赖学术前置，且反复说明 LLMOps 与团队归属不是统一标准，因此主体不需重写。

按 02a 末尾锚点补齐“证据与教学边界”一节，说明 Google Cloud、CNCF、MLflow 与 OpenTelemetry 来源分别支持什么、不支持什么，并将 research 链接改为正确的相对路径。其他正文顺序与内容保持原样。

## 证据与核验

- 2026-12-08 重新核对 Google Cloud MLOps、CNCF Platforms White Paper、MLflow LLM tracing/prompt evaluation 和 OpenTelemetry signals；原文的来源边界仍成立，核查记录已追加至 `research/book-23-ai-infra/book23-platform-roles-2026-12-01.md`。
- 有效 02a 的十个 H2（含证据与教学边界）与正文逐字一致；研究记录相对链接可解析。
- 章节 `git diff --check` 通过；未运行测试或 PDF 构建。

当前状态：第 2 章已完成本轮读者目标复核与大纲锚点修整；不代表第 23 册已完成。
