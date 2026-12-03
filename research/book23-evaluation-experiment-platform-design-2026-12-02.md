# 第23册第56章：大模型评估与实验平台设计研究记录

日期：2026-12-02

## 范围

本记录针对评估平台的系统架构和质量决策流程，补充第41章“评估方法”与第40章“实验追踪”已有研究；核对评估数据与 workflow、judge 风险、批作业执行语义、线上实验数据完整性、样本/trace 敏感性及评估服务产品生命周期。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)；[Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals) | 官方产品文档/工程指南 | 评估应从目标、代表性任务数据、指标、比较和持续更新展开；Agent 评估可同时检查最终输出与工具调用/handoff 等中间动作，并将 trace 问题变成重复测试。 | 示例阈值和产品建议不应作为跨任务通用发布标准；判分器需按领域验证。 |
| [OpenAI Evals migration guide](https://developers.openai.com/api/docs/guides/evals) | 官方产品状态公告 | OpenAI Evals API 和 dashboard 已于 2026-11-30 停止服务；当前迁移指南指向通用测试案例、assertions 与外部 CLI 工作流。 | 仅是特定产品生命周期变化；不代表评估方法或其他实现不可用。 |
| [MLflow GenAI evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/)；[Evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/) | 官方产品文档 | Eval dataset 可以保存有/无 ground truth 的代表样例；可从 traces 选择失败或生产案例形成数据集，并用于版本回归、问题定位和应用比较。 | 这是产品工作流实例；API、存储要求和版本能力随 MLflow 发行变化。样例从生产 trace 纳入评估仍需权限、脱敏和人工筛选。 |
| [HELM: Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) | TMLR 同行评审论文（2023） | HELM 用场景覆盖和多指标呈现能力、风险与效率取舍，并显式报告覆盖缺口；支持不把一个 benchmark 分数作为完整能力结论。 | 论文选定的任务、模型和指标不代表所有企业产品；正文只采用多维覆盖的设计思想。 |
| [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | NeurIPS Datasets and Benchmarks Track 论文 | 论文研究 LLM judge 的位置、冗长/长度、自我增强偏差与推理能力限制，并考察 judge 与人工偏好的一致性。 | 论文报告依赖其模型、数据和评测协议；不能据此认为所有 judge 达到固定人类一致水平，需在目标任务中校准。 |
| [Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/) | 上游官方文档 | Job 适合 run-to-completion 批任务，支持并行 Pod、成功 completion 数、backoff/retry 与 active deadline；单个运行也可能重复启动，应用需处理重试与副作用。 | Job 提供控制器和批任务状态，不提供评估语义、结果版本、数据质量或 sample-level artifact 管理。 |
| [Microsoft Research: Diagnosing Sample Ratio Mismatch in A/B Testing](https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/) | 工业实验平台实践/研究引用 | 分流样本比例与设计比例不符可能表明随机化、曝光或日志数据问题；应先调查数据质量，再解释 treatment effect。 | 这是 Microsoft ExP 的实践与案例，不将其内部门槛和政策迁移为通用规则。 |
| [OpenTelemetry GenAI spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md) | 官方开源项目语义规范 | GenAI spans 覆盖推理、检索、工具等运行操作；当前规范标记 Development。输入、输出和 system instructions 可能敏感且体积大，默认不应采集，应显式 opt-in。 | SDK/exporter 实现度和字段会随规范版本变化；trace 采样和内容访问策略仍由部署方决定。 |

## 修订结论

- 将评估平台建模为 DatasetVersion、EvalSuite、MetricDefinition、JudgeConfig、EvalRun、SampleResult、ReviewTask、Experiment、Report、ReleaseDecision 与 OnlineExperiment 的有版本引用关系。
- 每次 EvalRun 固定被测对象、数据、推理参数、运行环境、指标和 judge 版本；保存样本级状态，区分成功、失败、跳过、重试和部分完成。
- 评估的总分结合目标、任务样例、切片、样本量/不确定性、错误类型和人工复核；不设统一综合分数公式或 coverage gate。
- LLM judge 要按目标任务对比人工意见，并检查位置、长度和自偏好等偏差；一致率不是构念效度或质量证明。
- 从 trace 生成回归数据前要筛选、授权、脱敏并补足预期/标注；生产反馈不直接等于 gold label。
- Kubernetes Job 用于执行一次或并行的批工作，但重试/调度语义意味着评估调用需幂等或可去重，Job 本身不负责评估数据与报告血缘。
- Online A/B 与 canary 分开：前者服务效果估计，后者可服务风险控制；解释效果前检查分流比例、曝光和事件日志。
- OpenTelemetry GenAI conventions 标注 Development；sample content 与模型输入/输出作为敏感字段，默认不写入普通 trace。
- 更新 OpenAI Evals 产品引用，记录 2026-11-30 API/dashboard 停服，不再把它作为当前评估平台依赖。
- 删除样本切片覆盖、污染率、加权分数、pairwise、人评一致率、在线 guardrail 公式拼出的统一 gate，以及大型 toy Python 审计器；改为目标驱动、可解释、有 owner 与窗口的验收场景。

## 未验证边界

- 未在仓库部署 Kubernetes Job、MLflow、Judge 服务或线上 A/B 系统；实际吞吐、成本和故障语义需在目标执行环境验证。
- HELM 与 MT-Bench 论文结果受其场景、数据、模型和判分协议限制；不能推出企业应用的固定指标权重或通用 judge 可靠性数值。
- 线上随机实验涉及分桶单位、重复用户、跨组干扰、曝光日志和统计功效，需由实验/统计责任人结合产品设计。
- Eval 数据集可能含个人信息、许可受限内容或供应商输入/输出；采集、缓存、导出、保留和删除策略需按组织数据制度执行。
- 产品/API、semantic conventions、推理服务和可用 GPU 配置变化较快，评估 run 应记录实际版本并复核兼容性。
