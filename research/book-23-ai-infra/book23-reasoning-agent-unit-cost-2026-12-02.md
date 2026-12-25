# Book23 第63章 Reasoning/Agent 单位成本：研究记录

检索日期：2026-12-02

本记录整理任务级 Agent/Reasoning 成本度量的研究证据、官方 usage 文档和适用限制；不记录章节审阅进度。

## 研究发现

### 资源单位与业务结果单位需要并列

FinOps Foundation 的 Unit Economics 将 cost/API call、cost/token 等资源效率指标与 customer、transaction、successful task 等业务结果指标区分开，并要求单位定义能映射组织目标。其 FinOps for AI Overview 也建议按 inference、user 和 successful outcome 等范围观察 AI 成本。本章因此将 token/call 用于定位资源驱动因素，将固定任务 cohort 的 cost per accepted task 用于结果口径；完整成本与共享分摊归第48章处理。

来源：

- FinOps Foundation, [Unit Economics](https://www.finops.org/framework/capabilities/unit-economics/)，页面于2026-12-02检索。
- FinOps Foundation, [FinOps for AI Overview](https://www.finops.org/wg/finops-for-ai-overview/)，页面于2026-12-02检索。

### reasoning usage 需读取对应 API 的服务端字段

OpenAI 当前 Reasoning guide 说明 Responses API usage 可通过 output token details 暴露 reasoning token，并指出输出上限包含 reasoning 与可见输出等生成 token；Token Counting guide 说明 reported output token 不必等于可见文本 token。字段、计费方式和模型能力属于产品/模型特定行为，不能据此推断所有 provider 都暴露或采用同一字段。

来源：

- OpenAI, [Reasoning models guide](https://developers.openai.com/api/docs/guides/reasoning?api-mode=responses&site_locale=en)，检索于2026-12-02。
- OpenAI, [Token counting guide](https://developers.openai.com/api/docs/guides/token-counting?site_locale=en)，检索于2026-12-02。

### Agent 基准中可把完成度绑定到可执行的终态检查

TheAgentCompany（NeurIPS 2025）将任务拆为可检查的 checkpoint，并对实例完成度和效率进行评价。此设计支持“用外部状态或检查点验收任务”的方法论，不支持将该基准的任务成功率、价格或成本直接转成任意生产 workload 的估计。

来源：

- TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks, NeurIPS 2025, [论文 PDF](https://papers.nips.cc/paper_files/paper/2025/file/0d744742f6fac4d1134c019b7cef3c8a-Paper-Datasets_and_Benchmarks_Track.pdf)，检索于2026-12-02。

### 近期研究以成功完成任务作为 Agent 效率功能单位

2026 年预印本 *When Is Smaller Greener? Right-Sizing Language Models for Agentic AI* 明确将完成任务作为成本、能源和时间的评估单位，并指出失败尝试也会消耗资源。摘要报告的 pilot 范围为15个开放权重模型、两类多步任务。它支持任务级评估思路，但不能单独证明某种模型在其它任务、硬件或商业环境中更便宜，也不是经生产计费对账的价格表。

来源：

- Siraj & Barbati, [When Is Smaller Greener? Right-Sizing Language Models for Agentic AI](https://arxiv.org/abs/2610.19345)，arXiv:2610.19345，2026-10-14提交版本，检索于2026-12-02。

## 未验证边界

- 未对真实产品任务重放 benchmark，也没有复现上述论文实验。
- 未收集任何企业账单、当前模型价格或人工工时费率；示例成本单位仅用于算术说明。
- 任务验收、零成功 cohort 报告方式、人工接管分组及自托管 GPU 分摊需由具体产品、财务与安全政策确定。
- OpenAI usage 文档不能代表其它供应商或模型的 schema 和价格。
