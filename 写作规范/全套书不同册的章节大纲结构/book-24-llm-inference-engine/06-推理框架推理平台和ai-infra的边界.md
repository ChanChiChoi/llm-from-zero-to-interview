# 第 6 章 推理框架、推理平台和 AI Infra 的边界

## 中心思想与范围

本章划分 Serving Engine、推理平台和 AI Infra 的责任边界。vLLM 文档用于观察 engine 与 worker 的当前公开分层；Triton 文档用于通用 model repository、scheduler 和 backend 示例；Kubernetes 文档用于资源与 Pod 管理；SRE 资料用于 SLO 和运营职责。

## 结构与知识范围

### 6.0 本讲范围与资料

本章划分 Serving Engine、推理平台和 AI Infra 的责任边界。vLLM 文档用于观察 engine 与 worker 的当前公开分层；Triton 文档用于通用 model repository、scheduler 和 backend 示例；Kubernetes 文档用于资源与 Pod 管理；SRE 资料用于 SLO 和运营职责。

### 6.1 为什么边界重要

如果不区分层次，就会出现错误修复方向：明明是平台扩容慢，却去调 vLLM 参数；明明是 engine KV Cache 不够，却去改 API 网关；明明是模型路由不合理，却去升级 GPU 驱动。

### 6.2 三层结构总览

三者不是完全隔离的。平台需要读取 engine 指标，engine 依赖 infra 提供 GPU，infra 的资源约束会影响 engine 调度。

### 6.3 推理框架负责什么

典型项目包括 vLLM、SGLang、TGI，以及一些基于 TensorRT-LLM、Triton、自研 runtime 的 engine。

### 6.4 推理框架不应该负责什么

当然，一些开源 engine 会内置 HTTP server、OpenAI-compatible API、基础 metrics。这些是为了易用性，不代表它应该承担全部平台职责。

### 6.5 推理平台负责什么

如果说 engine 关注“一个模型实例怎么跑得快”，平台关注的是“一组模型服务怎么稳定、可控、可治理地对外提供”。

### 6.6 推理平台和 engine 的接口

例如，平台做扩缩容时，如果只看 GPU 利用率，可能不够；还需要看 queue length、KV Cache 使用率、TTFT p95、TPOT p95。平台做灰度发布时，需要 engine 支持优雅下线，避免正在 decode 的请求被直接杀掉。

### 6.7 AI Infra 负责什么

AI Infra 更关心：GPU 有没有、放在哪里、怎么调度、怎么隔离、怎么监控、坏了怎么恢复、成本怎么控制。

### 6.8 三层各自的指标

本节按 engine、推理平台和基础设施分层讨论观测指标，说明 TTFT、TPOT、prefill latency 等引擎指标与配额、路由、设备和网络指标分别回答什么问题。

### 6.9 一个例子：TTFT 变差怎么分层排查

本节用 TTFT p99 明显升高的场景串联平台、路由和 engine 层的排查顺序，说明请求量、输入长度、租户额度、排队和执行阶段怎样成为诊断线索。

### 6.10 一个例子：成本过高怎么分层优化

成本优化通常不是单层能解决的，需要平台、engine 和 infra 协同。

### 6.11 常见架构反模式

结果是 engine 越来越复杂，执行路径变重，升级困难。

### 6.12 面试中如何讲边界

如果面试官让你“设计一个大模型推理服务平台”，不要一上来只说 vLLM 部署。

### 6.13 三层能力如何逐步连接

学习 vLLM 时，重点转向 engine 的调度、KV Cache 和 executor，以及这些模块如何承受在线 workload。

### 6.14 常见误区

部署只是开始。平台还要处理路由、灰度、限流、观测、成本、SLO 和多租户。

### 6.15 面试追问

本节集中追问“推理框架、推理平台和 AI Infra 分别负责什么”、“vLLM 属于哪一层？Kubernetes 属于哪一层？模型路由属于哪一层”、“为什么平台扩缩容不能只看 QPS”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 6.16 小练习

本节围绕“推理框架、推理平台和 AI Infra 的边界”安排调度或系统设计、场景推演等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 6.17 本章小结

推理框架负责模型执行，包括 scheduler、prefill、decode、KV Cache、sampling 和 streaming。推理平台负责服务治理，包括接入、鉴权、路由、限流、灰度、观测、成本和 SLO。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
