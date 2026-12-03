# 第二十四册：Engine 演进、分布式与部署接口证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 47–60 章，重点是教学项目抽象、scheduler 与 paged KV 演进、prefix cache、preemption、统一调度、benchmark、异步服务、多 worker、多 GPU、API、部署、容量与面试准备。
- 实现章节用于描述需要验证的状态与接口；没有把示例代码或检查清单当作生产验收标准。

## 可支持的正文判断

1. 从同步 engine loop 演进到异步服务，需要显式管理生产者/消费者背压、取消传播、并发访问、请求完成通知和资源回收；异步本身不保证吞吐更高或延迟更低。
2. 多 worker/router 的健康、队列、KV 容量和模型版本信号都可能过期。路由决策需要说明观测时间、请求粘性、失败重试和幂等边界，不把一个“最空闲 worker”公式当成普遍最优策略。
3. Tensor/Pipeline parallel、distributed KV 与跨节点服务会增加通信、拓扑和故障恢复状态；参数值和支持组合绑定具体 runtime、模型与 hardware topology。
4. OpenAI-compatible endpoint 只表示一部分协议兼容。字段、streaming event、错误码、取消、usage 和 tool call 行为应按具体 server 实现逐项确认。
5. Kubernetes Deployment 的 rollout、readiness/liveness/startup probe 是平台机制；它们不能单独证明模型权重已加载、预热完成或请求可满足 SLO。应用 readiness 应与 engine 实际服务能力绑定。
6. 容量规划必须使用目标模型、硬件、并行配置和请求分布的实测服务曲线；单一 QPS、GPU utilization 或静态 token 公式不能推导尾延迟或生产容量。

## 来源与用途

| 来源 | 机构/版本 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM latest | 当前 engine/worker/process 架构实例 | 版本敏感 |
| [vLLM online serving](https://docs.vllm.ai/en/latest/serving/online_serving/) | vLLM latest | server API 和运行入口实例 | 不代表所有 compatible server |
| [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) | vLLM latest | 支持端点及字段边界 | 兼容性不是全字段一致承诺 |
| [vLLM NIXL compatibility](https://docs.vllm.ai/en/stable/features/nixl_connector_compatibility/) | vLLM stable | 某个 KV connector 的兼容路径 | 版本和平台受限 |
| [Kubernetes Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) | Kubernetes 官方文档 | Deployment rollout 与更新机制 | 不保证模型服务 readiness/SLO |
| [Kubernetes probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/) | Kubernetes 官方文档 | startup/readiness/liveness probe 的用途 | 应用须提供正确健康语义 |
| [Google SRE Workbook](https://sre.google/workbook/table-of-contents/) | Google SRE 官方书籍 | SLO、负载测试和服务可靠性方法入口 | 通用方法不替代 GPU serving 实测 |

## 未验证事项

- 没有部署 Kubernetes 或压测线上服务；不声称具体 rollout 时间、容量或 fault recovery 能力。
- 没有针对某个 OpenAI-compatible server 做完整协议一致性测试。
- 示例系统设计问题用于检查推理机制理解，不等于真实面试题统计或标准答案保证。
