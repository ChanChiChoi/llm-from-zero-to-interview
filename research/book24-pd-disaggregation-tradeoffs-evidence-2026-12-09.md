# PD 分离收益、成本与落地边界：研究证据记录

检索日期：2026-12-09。本文记录本章使用的第一手论文和官方文档。系统能力、默认值和支持范围会随版本变化；涉及具体实现时，以部署版本的文档和实测为准。

## 1. DistServe：分离收益依赖工作负载、SLO 和资源放置

- 来源：[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)；[论文全文](https://arxiv.org/abs/2401.09670)。
- 证据：论文把 Prefill 和 Decode 放到不同 GPU，目标是减少两阶段干扰；同时按照 TTFT/TPOT 目标为两阶段分别配置资源和并行策略。论文还把集群带宽纳入阶段放置，以控制 KV 中间状态传输。
- 边界：论文的 goodput、SLO 与传输开销数字来自指定模型、工作负载、硬件和部署设计，不构成任意集群的性能保证。尤其不能把论文中的低传输开销外推到所有网络拓扑。
- 本章用途：支持“收益是条件性的”“要同时看阶段资源配置和网络位置”，不支持“PD 分离必然提高吞吐”这类普遍结论。

## 2. vLLM：尾延迟控制与吞吐保证要分开

- 来源：[vLLM 官方文档：Disaggregated Prefilling（页面标注 experimental）](https://docs.vllm.ai/en/stable/features/disagg_prefill/)。
- 证据：文档将分别调节 TTFT 与 inter-token latency、控制尾部 inter-token latency 列为用途；同时明确提示该功能不提升吞吐，并说明 chunked prefill 在适当配置下也能达到尾延迟控制目标。文档指出生产级分离依赖 KV connector，并列出多种 connector。
- 边界：这是 vLLM 当前文档对该功能和该实现的说明。它不能替代对其他 runtime、其他 workload 和资源布局的测量；文档中的 connector 名称与功能状态会变化。
- 本章用途：区分尾延迟、goodput 与原始吞吐，并提醒读者先与 chunked prefill 等较简单方案比较。

## 3. SGLang：KV 容量时序与支持范围属于真实的实现变量

- 来源：[SGLang 官方文档：PD Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)。
- 证据：文档描述 PD 模式下的传输后端、阶段配置与运行方式；当前文档还给出 decode 目标 KV 槽位的不同预留策略。较早预留可能让长 Prefill 请求占着 Decode 侧空间等待 KV，推迟预留会改变容量占用和传输重叠，并带有明确的兼容范围和配置限制。
- 边界：该页面跟随项目更新，具体选项、默认值和兼容矩阵不能泛化到其他版本或框架。文档描述的是实现选择，不代表某个策略对所有流量都更优。
- 本章用途：说明“Prefill 算完”不等于“Decode 可立即开始”，并提醒评估 decode admission、目标 KV 容量、transfer queue 和兼容约束。

## 4. Mooncake：KV 中心化架构是一个系统实例，不是通用配方

- 来源：[Mooncake: Trading More Storage for Less Computation，FAST 2025 / USENIX](https://www.usenix.org/conference/fast25/presentation/qin)。
- 证据：论文摘要介绍了面向 Kimi 的 serving 平台，其 KV 中心化架构将 Prefill 与 Decode 集群分开，并利用 CPU、DRAM、SSD 和 NIC 建立分离的 KV Cache。
- 边界：这是特定产品平台和资源条件下的体系结构与部署经验；不能仅凭论文架构推断任意团队都需要搭建远端 KV 层，或远端 KV 会自动降低端到端延迟。
- 本章用途：作为系统能力可以继续扩展的例子，同时强调必须有实际的 KV 复用/容量需求和端到端成本依据。

## 5. 本章表述约束

1. 不承诺 PD 分离必然提升吞吐、平均延迟、资源利用率或成本效率。
2. 讨论收益时写清目标指标、工作负载、阶段资源是否真正隔离、KV 传输和排队条件。
3. 讨论成本时区分网络传输、排队、目标 KV 容量、资源池空转、路由与分布式状态管理。
4. 框架页面是可变文档；涉及框架特定功能、状态、默认值和选项时，发布前复核读者正在使用的版本。
