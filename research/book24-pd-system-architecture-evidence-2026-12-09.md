# PD 分离系统架构：资料核验与证据边界

检索日期：2026-12-09

## 资料与发现

### SGLang 官方 PD 文档

- 来源版本：`sgl-project/sglang` 文档 `main` 分支，检索日读取；分支内容可变，未固定 commit。
- 来源：[PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)。
- 证据等级：A，项目官方一手文档；本文仅复述文档明确描述的实现事实。
- 文档将 Prefill、Decode、transfer backend 与 Router 集成作为 PD 部署路径；当前 Router 可根据服务信息发现 worker 角色和 Prefill bootstrap 端口，并提供 readiness 检查。
- Decode KV 目标空间的分配时机不是普遍不变的约定。当前文档描述默认较早预留，并提供 `prefill_complete` 等策略选择；文档同时说明该策略有适用限制，通信 worker 需要匹配版本与策略。
- 文档描述了不经过 Decode 的单 token 请求边界路径，也描述了特定不等 TP 配置下 staging buffer 的支持和限制。
- 这些内容只能证明检索时的 SGLang 实现边界，不能推导为所有 PD 系统的通用架构规则。

### vLLM 官方 disaggregated prefill 文档

- 来源版本：vLLM `latest` 官方文档，检索日读取；文档未在本记录中绑定到具体 release。
- 来源：[Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)。
- 证据等级：A，项目官方一手文档。
- 文档明确将该功能标为 experimental；目标包括分别调节 TTFT 和 ITL，并明确提示该实现不保证吞吐提升。
- 文档描述 KV connector 连接 producer 与 consumer，并将 transfer 的具体能力交给 connector 实现。
- 不能据此推断每个 connector、模型或网络组合都已达到生产级稳定性。

### DistServe

- 来源版本：OSDI 2024 论文，USENIX 官方会议页面。
- 来源：[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)。
- 证据等级：A，同行评审会议论文及官方页面。
- 论文将 P/D 分离与阶段级资源/并行策略配置联系起来，也讨论按集群带宽安排两个阶段以控制通信成本。
- 论文的实验结果不能直接作为本项目或其他硬件部署的性能承诺。

### Mooncake

- 来源版本：FAST 2025 论文，USENIX 官方会议页面。
- 来源：[Mooncake: Trading More Storage for Less Computation](https://www.usenix.org/conference/fast25/presentation/qin)。
- 证据等级：A，同行评审会议论文及官方页面。
- 论文介绍了 KVCache 中心化架构，将 P/D 集群与 CPU、DRAM、SSD、NIC 等资源纳入整体系统设计。
- 这是具体系统的设计和评测结果，不表示普通 PD 部署都需要构建独立的全局 KV 层。

## 未验证边界

- 本次未启动 SGLang、vLLM 或 transfer backend，也未验证任何硬件拓扑、网络、worker 注册、故障恢复或 KV 传输。
- 未测量本项目流量下的 TTFT、TPOT/ITL、吞吐、网络带宽和显存成本。
- SGLang `main` 与 vLLM `latest` 均为滚动文档；部署时须按选定 release/commit 重新核对功能和限制。
