# 第二十四册：vLLM 调度、KV 管理与并行证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 16–25 章；用于说明 vLLM 解决的问题、PagedAttention、block manager、continuous batching、V1 调度、worker/executor、prefix caching、并行和性能诊断。
- 本轮使用 vLLM 官方文档及 PagedAttention 原论文；没有复现论文 benchmark 或检查指定 release 的源码。

## 可支持的正文判断

1. PagedAttention 论文提出按 block 管理 KV 状态并减少连续分配所需的内存浪费；论文报告的吞吐结果只适用于其模型、硬件、基线和负载配置，不应改写成任意场景的固定倍数。
2. vLLM 当前 V1 文档描述的 scheduler 在 token budget 下选择 running 与 waiting 请求，并覆盖 chunked prefill、prefix caching、speculative decoding、抢占等机制。文档描述的是当前实现实例，不应外推成所有 vLLM 版本或所有引擎的通用调度算法。
3. Automatic Prefix Caching 复用匹配前缀对应的 KV，主要减少重复 prefill；它不直接减少生成阶段每个后续 token 的 decode 工作。缓存命中、缓存块粒度和混合状态模型的行为须按版本及模型路径核实。
4. worker、executor、scheduler、KV manager 和 output processor 是职责抽象。实际类名、进程数、通信传输和 API 边界可能随版本变化。

## 来源与用途

| 来源 | 版本/机构 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [PagedAttention / vLLM SOSP 2023 paper](https://doi.org/10.1145/3600006.3613165) | Kwon et al., SOSP 2023 | 分页 KV 管理机制与论文实验 | 论文吞吐倍数只限其测试条件 |
| [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM latest V1 文档 | process architecture、scheduler、worker 和 KV 路径 | latest 会变化；写内部细节须注明版本 |
| [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) | vLLM latest 文档 | prefix reuse 的基本效果与限制 | 命中率和速度提升取决于请求前缀与部署 |
| [Prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/) | vLLM stable 文档 | block 复用设计说明 | stable 跟 latest 功能存在发布差异 |
| [Optimization and tuning](https://docs.vllm.ai/en/latest/configuration/optimization/) | vLLM latest 文档 | preemption、KV 容量和调度参数实例 | 参数/默认值随版本、模型与硬件变化 |
| [Distributed serving](https://docs.vllm.ai/en/latest/serving/online_serving/) | vLLM latest 文档 | online serving 入口与部署接口 | 不构成跨框架系统设计标准 |

## 未验证或不可外推

- 没有基于某个 pinned vLLM release 审阅源码，因此章节不得把类名和配置默认值写成永恒架构。
- 没有比较 vLLM 与其他 engine 的性能；架构图和论文数字不支持跨代性能排名。
- Prefix caching、hybrid cache、抢占和并行能力会随模型路径和 release 改变，部署前应核对目标版本文档并在相同 workload 上测量。
