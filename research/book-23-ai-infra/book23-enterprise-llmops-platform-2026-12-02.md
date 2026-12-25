# 第23册第54章：企业级 LLMOps 平台研究记录

日期：2026-12-02

## 范围

核对 LLM 应用评估、Agent workflow 诊断与回归、GenAI tracing 语义、trace 内容隐私及 Prompt/评估注册能力，用于修订企业级 LLMOps 平台的资源模型、质量闭环、发布与可观测性论述。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)；[Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals) | 官方产品文档/工程指南 | 评估应围绕目标、代表性数据、适用指标和版本对比；可从观察到的 trace 故障提取重复测试；Agent 评估可同时检查最终响应与工具调用、handoff 等中间行为。 | 具体判分器、样本量、阈值和生产数据采集策略需按任务与数据策略设计；文档示例不构成通用质量门槛。 |
| [OpenAI Evals deprecation/migration](https://developers.openai.com/api/docs/guides/evals)；[OpenAI deprecations](https://developers.openai.com/api/docs/deprecations) | 官方产品公告 | OpenAI Evals API 与 dashboard 已于 2026-11-30 停止服务；当前官方指南指向基于 Agent trace 诊断、可重复 workflow 测试和第三方 CLI 工作流。 | 这是特定供应商产品变化，不代表评估方法或其他工具停止；旧引用不可作为当前可用产品能力的证据。 |
| [OpenTelemetry GenAI spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)；[GenAI agent spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-agent-spans.md) | 官方开源项目语义规范 | 约定涵盖模型推理、检索、工具、Agent、memory 等操作；GenAI span 可表达调用者看到的逻辑操作。当前规范标记为 Development，需核对版本与语言实现状态。 | 不是所有 SDK/exporter/后端都实现全部字段；语义约定仍在演进，采用时需锁定适用版本并允许扩展。 |
| [OpenTelemetry GenAI content recording](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md#capturing-instructions-inputs-and-outputs) | 官方开源项目语义规范 | Prompt、用户输入、模型输出可能敏感且体积大；instrumentation 默认不应捕获，应该由显式 opt-in 控制。可选模式包含不记录、在 span 记录、或将内容存到外部并通过受控引用关联；生产中需评估访问控制、成本与合规。 | 是遥测采集建议，不自动满足组织的数据留存、删除、地域或合规义务。 |
| [MLflow GenAI evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/)；[Evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/)；[Prompt evaluation](https://mlflow.org/docs/latest/genai/prompt-registry/evaluate-prompts/) | 官方产品文档 | 产品实例支持数据集、scorer、predict function、prompt 版本对比、trace 检视以及从真实 trace 构建评估集等工作流。 | 仅作当前平台实例示例；API、部署条件、功能成熟度和托管方式随 MLflow 版本变化，不构成 LLMOps 的标准对象模型。 |
| [MLflow production tracing and monitoring](https://mlflow.org/docs/latest/genai/tracing/prod-tracing) | 官方产品文档 | 文档建议生产 trace logging 可异步执行并通过采样控制遥测成本；队列、重试与丢弃策略是可靠性和存储成本的一部分。 | 产品特定选项；企业需按自身采集管道、丢失容忍度和隐私要求设计。 |

## 修订结论

- 将 LLMOps 定义为贯穿应用开发、评估、发布、运行与改进的一组能力，不描述为单体产品或与 MLOps 截然分离的统一行业标准。
- 用 Application、Environment、Prompt Version、Knowledge Snapshot、Tool/Agent Version、Eval Run、Release Manifest、Trace、Feedback、Policy 和 Cost Record 表达跨系统生命周期关系。
- 评估结果与数据集、指标、判分器、模型/Prompt/工具版本绑定；同时保留代表性线上问题样例和人工复核，不把单一 LLM judge 分数作为普遍发布门槛。
- Agent 评估覆盖 final response 和关键中间动作，例如工具选择、参数、handoff、guardrail 与人工审批。
- Trace 用于诊断和回放候选案例；经过权限检查、脱敏与筛选后，才把样例加入评估数据集。用户反馈不直接等同训练标签。
- 将 GenAI semantic conventions 标注为 Development，说明版本及 SDK 支持度需要核对。
- 将 Prompt、用户输入、输出和工具参数视为敏感遥测内容，采用默认不采集、按用途 opt-in、最小化、受控外部引用和访问审计等选项。
- 删除覆盖率、变量完整率、RAG 阻断率、确认率和 trace 覆盖率构成的统一 LLMOps 准入公式，并删除大型 toy Python 审计器；保留围绕目标、分母、owner、窗口和来源构建局部可解释指标的验收方法。
- 检查旧稿中的 OpenAI Evals 引用，因 API 与 dashboard 已停止服务，不将其保留为当前可用实现。

## 未验证边界

- 未运行 MLflow、OpenAI Agents SDK、OTel instrumentation 或其他 LLMOps 产品；文档能力不等于仓库团队选定的架构。
- LLM judge 与自动评估可能有偏差；质量结论需要结合任务特定的规则、人工校准和线上表现。
- trace 具体内容、保存期限、删除传播、数据驻留和权限必须由企业数据分类与合规要求决定。
- 模型供应商、评估产品、SDK 和语义约定快速变化；上线前要核对实际版本和当前产品状态。
