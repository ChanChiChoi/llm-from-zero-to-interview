# Book23 配套导读：平台工程官方证据与实现边界

检索日期：2026-12-02

本记录整理六篇 Book23 跨模块导读重写时核对的官方文档与标准事实；不记录审阅进度。

## 研究发现

### Kubernetes Job 的重建不等于应用层 exactly-once

Kubernetes Jobs 文档说明，失败 Pod 会按 backoff/failure policy 处理；即使单并发、单完成数的 Job，程序仍可能偶尔重复启动。平台任务、训练 attempt 与外部产物必须有应用层状态、幂等和提交语义。Job controller 的某个 retry 规则不能替代训练 checkpoint 或副作用恢复协议。

来源：[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)；检索于2026-12-02。

### 分布式 checkpoint 是有版本边界的框架能力

PyTorch Distributed Checkpoint 文档说明其支持多 rank 并行保存/加载，并在支持路径中提供 load-time resharding。文档中的异步接口还涉及 staging 与 future；具体状态集合、API 稳定性和兼容性取决于 PyTorch 版本、并行策略与模型状态。因此导读仅将其作为一个 PyTorch 实现，不将其提升为所有训练平台的通用 checkpoint 标准。

来源：[PyTorch Distributed Checkpoint 2.15 stable docs](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)；页面显示最近更新2026-07-08，检索于2026-12-02。

### GPU profiling 与诊断具有不同证据能力

NVIDIA DCGM 文档区分持续 profiling metrics 与诊断测试。profiling 值属于设备活动/带宽等区间观测，不能单独指出某个 kernel 的代码行瓶颈；diagnostics 能针对具体 GPU、链路或计算路径运行检查，但通过硬件诊断不代表应用 workload 的吞吐、质量或 SLA 已验证。

来源：

- [DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)，检索于2026-12-02。
- [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html)，页面更新2026-11-18，检索于2026-12-02。

### NCCL collectives 要求 rank 间操作一致

NCCL Collective Operations 文档说明 collective 需由对应 ranks 以一致 count 和 datatype 参与；不一致可能产生未定义行为，包括 hang、崩溃或数据损坏。性能估算还需绑定 collective 算法、消息大小、拓扑、软件版本和测量路径。本轮硬件导读把 ring 公式限定为教学假设，不称其为 NCCL 对任意场景的算法保证。

来源：[NCCL Collective Operations, NCCL 2.32.3](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，检索于2026-12-02。

### vLLM 当前调度与 prefix cache 仅代表其实现

vLLM Architecture Overview 文档描述 token-budget scheduler、chunked prefill、prefix cache 和 speculative decoding 等当前版本机制。Automatic Prefix Caching 文档描述按相同 prompt prefix 复用已有 KV 状态并减少相应 prefill；它不减少生成新 token 的 decode 计算。vLLM Security 文档明确指出共享 server process 不提供租户隔离，cache_salt 只缓解特定 prefix timing 风险，不能替代部署隔离。

来源：

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)，检索于2026-12-02。
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)，检索于2026-12-02。
- [vLLM Security](https://docs.vllm.ai/en/stable/usage/security/)，检索于2026-12-02。

以上为版本化 vLLM 行为，不能推广为其他 serving engine 或通用平台边界。

### OpenTelemetry、OpenLineage 与 MLflow 的实体模型各有范围

OpenTelemetry Tracing API 用 Span 描述一次操作，Span 可包含时间、属性、状态、事件和 links；它定义遥测 API 语义，不负责业务实体和权限 policy。OpenLineage 区分 Job、Run 和 Dataset，并支持运行状态事件与设计态元数据。MLflow Tracking 以 experiment/run 组织 parameters、metrics 和 artifacts；Model Registry 管理模型版本及来源 lineage。它们可帮助设计平台对象模型，但各自不会自动定义完整的 AI 实验、数据治理或租户安全合同。

来源：

- [OpenTelemetry Tracing API](https://opentelemetry.io/docs/specs/otel/trace/api/)，检索于2026-12-02。
- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/)，检索于2026-12-02。
- [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking)，检索于2026-12-02。
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)，检索于2026-12-02。

### SLO、FinOps outcome 与生成式 AI 风险框架的职责不同

Google SRE Workbook 将 SLO 告警与错误预算连接到运维动作；服务目标本身仍须由产品风险与用户期望确定。FinOps for AI Overview 提醒按 use case 衡量 cost per successful outcome，并将其作为具有分布的单位经济指标；完整成本边界与分摊政策仍由组织确定。NIST AI 600-1 Generative AI Profile 列举治理、预部署测试、内容来源和事故披露等风险管理关注点，但它不是合规意见或特定系统认证。

来源：

- [Google SRE Workbook: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)，检索于2026-12-02。
- [FinOps for AI Overview](https://www.finops.org/wg/finops-for-ai-overview/)，页面于2026-12-02检索。
- [NIST AI 600-1: Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)，检索于2026-12-02。

## 未验证边界

- 未在目标 GPU 集群上执行 NCCL、DCGM、存储或训练性能实验。
- 未运行 Kubernetes Job、PyTorch DCP、vLLM、OpenTelemetry、OpenLineage 或 MLflow 实例；文档说明不证明目标部署配置正确。
- 未基于组织业务数据设定 SLO、FinOps 分摊方法、隐私保留规则或风险等级。
- 性能数字、状态机和接口示例属于教学与设计模板，不承诺产品容量、可靠性或合规结果。
