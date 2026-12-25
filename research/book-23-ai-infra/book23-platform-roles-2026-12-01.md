# 第二十三册：平台职责与 MLOps 边界证据

## 研究问题与范围

- 研究日期：2026-12-01。
- 问题：如何说明 AI Infra、MLOps、LLMOps 和 Platform Engineering 的关系，同时避免把团队名称写成行业标准，或把内部平台误解为必须亲自运行所有底层服务。
- 范围：机器学习生命周期自动化、内部平台的产品与接口、LLM 应用生命周期工具实例、遥测术语。此记录支撑第2章的边界解释，不定义所有组织的团队划分。
- 检索入口：Google Cloud MLOps 文档、CNCF Platforms White Paper、OpenTelemetry signals、MLflow GenAI 文档。

## 主要发现与边界

1. **MLOps 可用生命周期活动来解释。** [Google Cloud 的 MLOps 文档](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) 将 MLOps 作为应用 DevOps 原则来统一 ML 系统开发与运维，并覆盖自动化、测试、发布、部署、基础设施管理和监控。该文档注明主要针对预测型 AI；可支撑 MLOps 的生命周期视角，不能单独定义生成式 AI 的全部实践。
2. **Platform Engineering 的责任重点是能力接口和用户体验。** [CNCF Platforms White Paper](https://tag-app-delivery.cncf.io/whitepapers/platforms/) 将内部平台描述为按用户需求整合并呈现的能力集合，并指出平台团队不一定直接运行计算、网络或存储服务；平台团队可以管理 GUI、CLI、API、模板、文档等接口，同时与实际运维服务的团队协作。因此，“平台工程就是 Infra 团队多做一层 portal”并不充分，实施归属也不能仅从能力名称推断。
3. **LLMOps 的具体范围应作为本章的分析框架，而非跨组织强制分类。** [MLflow 的 GenAI 文档](https://mlflow.org/docs/latest/genai/tracing) 和 [prompt evaluation 文档](https://mlflow.org/docs/latest/genai/prompt-registry/evaluate-prompts/) 展示了 LLM/Agent trace、prompt 版本与评测结果追踪等工具能力。这些是产品实例，支持举例说明大模型应用工程中会出现的生命周期任务，但不能证明所有公司都用 LLMOps 这个名称或把这些任务交给同一个团队。
4. **可观测性术语要按信号定义描述。** [OpenTelemetry Signals](https://opentelemetry.io/docs/concepts/signals/) 当前列出 traces、metrics、logs 和 baggage；events 被描述为一种 log，profiles 仍在开发或提案阶段。该页适合核准本章出现的术语，不用于给可观测性团队定责。
5. **职责边界宜由交付物和交接接口判断。** 结合上述公开资料，章节可将“谁是用户、需要什么结果、谁提供接口、谁运行后端、交接依赖什么状态/指标”作为分析问题。把 GPU 排队、prompt 回归、文档新鲜度、模型版本和自助部署作为场景例子，是编辑上的分析框架，不是来源中规定的组织标准。

## 正文可支持的判断

- MLOps 可围绕模型相关的数据、代码、训练、验证、部署和监控流程解释。
- LLMOps 可在本章中用来讨论 prompt、RAG、Agent、模型输出评估和应用 trace 等大模型应用任务；具体归属由团队接口和交付物决定。
- Platform Engineering 重点是把内部用户需要的能力组织为可发现、可使用、可反馈的产品接口；底层服务可由其他团队或托管服务实现。
- AI Infra、MLOps、LLMOps、Data/Model Platform、SRE 与内部平台之间会有协作和重叠；场景中的主责判断必须结合组织责任、接口和运行约定。

## 未验证或不可外推

- 未进行企业访谈或跨组织责任矩阵调查，不声称存在唯一正确的团队拆分或统一 LLMOps 定义。
- Google 文档主要覆盖预测型 AI；MLflow 的分类和功能反映其产品文档，不能推广为行业完整清单。
- CNCF 白皮书提供云原生内部平台视角，不为 AI Infra 或模型运行时规定统一架构。
- OpenTelemetry 的支持状态可能变化；逐项术语以访问时在线文档为准。

## 来源索引

| 来源 | 作者/机构与版本 | 阅读位置 | 用途与边界 |
| --- | --- | --- | --- |
| [MLOps: Continuous delivery and automation pipelines](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) | Google Cloud；页面注明 2024-08-28 review；访问于 2026-12-01 | MLOps definition / CI, CD, CT differences | 生命周期与自动化视角；文档主要面向预测型 AI |
| [CNCF Platforms White Paper](https://tag-app-delivery.cncf.io/whitepapers/platforms/) | CNCF TAG App Delivery；在线白皮书，访问于 2026-12-01 | What is a platform / platform teams | 内部平台、用户接口、平台团队责任边界；不是 AI 专属组织图 |
| [LLM Tracing and Agent Observability](https://mlflow.org/docs/latest/genai/tracing) | MLflow 项目；latest 文档，访问于 2026-12-01 | Overview / use cases | LLM/Agent trace 工具能力实例；不定义行业组织归属 |
| [Evaluating Prompts](https://mlflow.org/docs/latest/genai/prompt-registry/evaluate-prompts/) | MLflow 项目；latest 文档，访问于 2026-12-01 | Prompt evaluation overview | prompt、模型、数据集和评测结果关联实例；产品功能会随版本变化 |
| [Signals](https://opentelemetry.io/docs/concepts/signals/) | OpenTelemetry 项目；在线概念页，访问于 2026-12-01 | Supported signals / Events and Profiles | 遥测术语与成熟状态；不用于团队定责 |

## 2026-12-08 第 2 章来源复核

重新打开正文引用的官方和项目资料，原判断仍由当前页面支持：

- [Google Cloud MLOps](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) 仍以 ML 系统开发、测试、交付、部署、基础设施和监控的生命周期活动说明 MLOps；正文继续说明这份资料主要针对预测型 AI。
- [CNCF Platforms White Paper](https://tag-app-delivery.cncf.io/whitepapers/platforms/) 仍将平台描述为面向内部用户整合和呈现基础能力、框架与体验，并讨论平台团队与后端服务提供方的责任接口；不据此推导 AI 团队的统一组织图。
- [MLflow LLM Tracing](https://mlflow.org/docs/latest/genai/tracing) 当前文档说明 trace 可记录请求中间步骤的输入、输出和元数据，并用于调试、反馈、评估与生产观测；[Prompt Evaluation](https://mlflow.org/docs/latest/genai/prompt-registry/evaluate-prompts/) 支持按模型和数据集比较 prompt 并留存评估结果。正文仅用作产品能力示例。
- [OpenTelemetry signals](https://opentelemetry.io/docs/concepts/signals/) 当前仍将 traces、metrics、logs、baggage 列为支持信号；events 和 profiles 仍处于开发/提案状态，正文术语表述无需调整。

本次核查没有发现需要改变第 2 章核心责任框架的事实变化。
