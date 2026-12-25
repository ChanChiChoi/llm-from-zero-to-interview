# Book24 第 39 章研究证据：Chunked Prefill 与 Disaggregated Prefill

检索日期：2026-12-09。研究用于精修书籍第 39 章，重点是区分分块执行与 Prefill/Decode 资源拆分，核对调度策略、延迟影响、KV 流水传输和实现边界。本文记录来源与证据边界，不记录章节完成状态。

## 主要来源与证据等级

| 来源 | 类型与版本 | 可支持的内容 | 边界 |
|---|---|---|---|
| [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369) | Microsoft Research 论文，2023 | 将 prefill 拆分为计算块；论文提出 decode-maximal batching，把一段 prefill 与 decode 工作组合，以提高其方案的计算利用率并改善批次均匀性 | 论文方法与评测配置，不是所有 serving engine 的调度标准 |
| [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) | USENIX OSDI 2024 论文 | chunked-prefills 与 stall-free batching 的组合；token budget 按延迟目标确定；在论文所测模型、A100、并行配置和 SLO 下报告服务能力提升 | 数值只适用于论文实验；chunking 单独使用不能保证相同收益 |
| [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | USENIX OSDI 2024 论文 | P 与 D 放在不同 GPU/实例；分别优化资源分配和并行策略；需考虑集群带宽和阶段间通信 | 论文方案及其评测条件；不意味着分离必然降低端到端延迟 |
| [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf) | ACM Transactions on Storage / FAST 2025 系统论文 | Mooncake 的增量 Prefill、按层异步 KV 传输及传输与 Prefill 重叠；Decode 在 KV 接收后进入连续批处理 | 描述特定系统的设计，不能推广为所有 connector 的能力或时序 |
| [vLLM Chunked Prefill 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/) | vLLM stable 滚动文档；检索于 2026-12-09 | 当前文档描述 V1 中尽可能默认启用的 chunked prefill、decode 优先、max_num_batched_tokens、TTFT 与 ITL 的策略性权衡 | stable 文档不是固定版本；部署时需核对实际 release 与 scheduler |
| [vLLM v0.15.1 Scheduler API](https://docs.vllm.ai/en/v0.15.1/api/vllm/config/scheduler/) | v0.15.1 版本文档 | 说明 scheduler 配置中 chunking 与 token budget 的关系；用于版本边界核查 | API 参数和启用条件属于该版本 |
| [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/) | vLLM stable 滚动文档，页面标为 experimental | 两个实例和 connector 传递 KV；connector、lookup buffer、pipe 等抽象；生产级 connector 与基础实现的边界 | 明确实验性且依赖 connector；实现可能变化 |
| [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) | SGLang main 分支文档，检索于 2026-12-09 | Prefill / Decode 分离、transfer backend、路由与版本配置差异；文档说明特定请求可能由 Prefill 侧直接回答，以及特定 decode allocation policy 的效果边界 | main 分支持续变化；不把字段、默认值和支持矩阵推广成通用规则 |

## 证据判断

1. **分块的收益来自“分块 + 调度”，而不是切块本身。** SARATHI-Serve 的核心安排是受 token budget 约束的 stall-free batching；vLLM 当前文档描述 decode-first 的调度策略。因此正文写成“分块提供调度机会，实际顺序由策略决定”。
2. **延迟指标必须按请求类型和调度策略拆开讨论。** 小 budget 与大 budget 的取舍是框架文档中的调优案例；不能声称 Chunked Prefill 必然降低 TTFT、TPOT 或整体吞吐。正文要求同时看 TTFT、TPOT/ITL 分位数、队列和吞吐。
3. **PD 分离引入 KV transfer 和控制面成本。** DistServe 支持资源拆分和网络放置的系统动机；vLLM 与 SGLang 文档展示 connector/backend 的实现责任。正文把 PD 分离写作架构选择，而非无成本开关。
4. **增量 KV 传输与计算重叠是实现能力。** Mooncake 论文直接描述特定系统的按层异步传输和 overlap。正文明确这不能推出所有 connector 都支持同样时序。
5. **“Decode 何时开始”需要区分状态接收、常规生成和首 token 归属。** SGLang 当前文档包含 Prefill 侧单 token 请求路径；vLLM 文档说明 Prefill / Decode 实例之间传输 KV 与结果。正文不将首 token 生成位置写成统一规定，并说明基于完整 prompt 的标准后续生成需要足够的上下文 KV。
6. **分块和 block 边界不是天然相同。** 论文和运行时实现体现的是 token 工作单元与 KV 内存管理可能各有粒度；正文提醒按具体 kernel 与 KV manager 检查，不声称全局必须对齐。

## 未验证边界

- 未对任何特定模型、GPU、流量或引擎运行 benchmark；文中调参步骤是工程验证方法，不是测得的参数建议。
- 未核验所有开源引擎的 chunk scheduling、position/mask、prefix-cache、speculative decoding 与 PD 组合支持矩阵。
- 滚动 stable 和 GitHub main 文档可能在后续版本改变；所有实现参数需按目标部署版本重新核验。
- 论文报告的提升数字没有被当成通用收益写入正文。
