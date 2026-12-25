# 单机 Serving Engine 演进到 PD 分离：研究证据记录

检索日期：2026-12-09。这里记录本章用于架构边界和接口讲解的第一手资料。官方代码 `main` 分支和在线文档会变化；示例用于解释概念，不是可直接复制到生产系统的稳定 API。

## 1. vLLM：KV 传输包含调度侧、worker 侧和异步完成状态

- 来源：[vLLM Distributed KV Cache Transfer README](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/README.md)；[vLLM V1 KVConnector API](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py)。
- 证据：README 将传输路径分成 tensor pipe、按请求匹配 KV 的 lookup buffer 和接入引擎的 connector。它解释 FIFO 数据传输与请求完成顺序可能不同，因此需要按请求查找对应 KV。V1 API 中 scheduler-side connector 管理元数据，worker-side connector 加载/保存 KV，并提供异步完成和失败结果；request 完成回调还涉及块是否可释放或由 connector 延迟释放。
- 边界：README 与 `main` 分支代码的具体接口可能演进；V1 connector API 在源码中标注为 experimental。不要把教学接口签名当成当前 vLLM 稳定 API，也不要假设每个 runtime 都使用相同分层。
- 本章用途：说明跨进程交接必须使用可序列化的请求/传输标识和状态；KV 物理块生命周期要与异步传输完成协调；不要仅依赖 FIFO 顺序或进程内对象引用。

## 2. vLLM 官方文档：PD 运行时使用独立实例和 connector

- 来源：[vLLM 官方文档：Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/)。
- 证据：文档描述 Prefill 和 Decode 使用两个 vLLM instance，由 connector 传递 KV cache 与结果；文档区分 scheduler connector 和 worker connector，并将 production connector 的基础设施集成列为重要部分。
- 边界：文档页面将功能标记为 experimental，接口、connector 数量和兼容范围可能变化。本文只用它支撑“模型计算、调度、KV 连接需要协同”的概念，不把其部署命令当作通用步骤。

## 3. SGLang 官方文档：路由、传输和 Decode 容量策略是分离运行时的一部分

- 来源：[SGLang 官方文档：PD Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)。
- 证据：文档将 PD worker、router、transfer backend 和 Decode KV allocation policy 放在同一条部署路径里。文档说明 Decode 侧可在 Prefill 结束前预留目标 KV 空间，长 Prefill 可能占用这些槽位等待传输；其他策略可改变预留时机，但适用条件与兼容范围有限。
- 边界：选项、默认行为和支持范围属于特定 SGLang 版本。本文只抽取系统设计事实：router 要协调状态，Decode 准入与 KV 容量时序影响端到端等待；不泛化具体 flag。

## 4. DistServe：阶段分离需要结合 SLO、资源配置和带宽放置

- 来源：[DistServe，OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)。
- 证据：论文摘要说明两阶段分配到不同 GPU，并根据 TTFT/TPOT 要求分别选择资源配置和并行策略，同时按集群带宽安排 P/D 位置以减少通信成本。
- 边界：论文数值和具体部署方法属于论文实验环境。它支持“迁移改造要把网络拓扑和端到端目标一起考虑”，不构成任意集群的收益保证。

## 5. 本章表述约束

1. 先讲请求、阶段和 KV 的所有权，再讲服务拆分；不把函数拆分描述成 PD 架构。
2. 区分可序列化的逻辑 KV 元数据、transfer handle 与 worker 本地物理 block id。物理 id 通常不能直接当作跨节点地址。
3. 将示例代码标明为教学接口，重点展示所有权、状态转换、异步完成和清理责任。
4. 容量规划分别估算 Prefill token 工作量、Decode 活跃序列与输出工作量、KV 容量和传输积压；不使用固定比例代替测量。
5. same-node 到 cross-node 是验证范围逐渐扩大的路线，不是对所有部署都最优的固定拓扑顺序。
