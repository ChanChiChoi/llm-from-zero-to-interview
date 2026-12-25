# 第十七册第一章：Agent 总览的研究证据

检索日期：2026-12-03

## 检索增强生成

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*（NeurIPS 2020；arXiv:2005.11401）https://arxiv.org/abs/2005.11401 | 论文将检索增强生成作为把预训练模型的参数化记忆与外部非参数化记忆结合起来的建模路线，并在知识密集型 NLP 任务上评估。 | 论文提供代表性研究设计，不规定所有生产 RAG 系统的架构、证据质量门槛、权限或 Agent 循环。正文只用它支持“检索外部证据后再生成”的入门解释。 |

## 公开 Agent SDK 的接口说明

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| OpenAI Agents SDK, Quickstart / Tracing 文档 https://openai.github.io/openai-agents-python/quickstart/ https://openai.github.io/openai-agents-python/tracing/ | 当前公开文档展示了工具调用、Agent 间交接和运行轨迹记录等接口概念；Trace 可记录模型生成、工具调用、handoff、guardrail 与自定义事件。 | 这是特定 SDK 的公开实现文档，会随版本变化；不说明所有 Agent 的标准定义，也不代表其他 Harness 的行为。正文用它作为 SDK 文档入口，不把接口当作通用标准。 |

## 证据使用边界

- 本章把 Agent 定义明确标为便于工程责任分析的工作定义；不声称这是跨论文和产品统一接受的定义。
- RAG 论文支持的是其模型与任务中的检索增强路线，不构成所有检索系统的效果保证。
- SDK 文档仅描述相应公开接口；用户权限、外部状态和生产系统的安全性仍需在具体实现中独立核验。
