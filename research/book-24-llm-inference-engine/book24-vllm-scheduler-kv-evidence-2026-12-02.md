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

## 2026-12-08 补充：面向请求生命周期的 vLLM 讲解

本次用于精修第十六章。检索重点是把论文提出的机制、Orca 的调度思想与 vLLM 当前 V1 文档中的实现描述分开，避免把它们讲成同一个固定版本的内部结构。

### 可支持的正文判断

1. PagedAttention 论文把请求的逻辑 KV block 与 GPU 上的物理 block 分开映射，block table 记录映射；请求可按需取得 block，完成后可释放。尾部 block 仍可能有未用位置，block 粒度和 kernel 实现也有成本，因此不应说“完全没有浪费”。论文只支持在其测试配置下的性能观察，不能据此声称任意 workload 都有固定倍数提升。
2. Orca 的 OSDI 2022 论文提出按模型迭代边界重新安排请求：一次迭代完成后检查已完成请求，并考虑新的请求。它可用于说明 iteration-level scheduling 的思想，但 Orca 与 vLLM 是不同系统，不应混淆实现。
3. 检索时的 vLLM `latest` 架构文档把 Engine Core、scheduler、KV cache 管理与 GPU worker 列为协作组件，并描述 V1 scheduler 在 token budget 下统一处理 running/waiting 请求。抢占、chunked prefill 等行为属于该文档所描述的版本范围；不应外推到所有历史版本。
4. Prefix caching 依赖可复用的完整 token/block 前缀，命中可省去对应前缀的重复计算；文本语义相似本身不足以保证命中。引用关系和 block 驻留影响资源是否可回收。
5. 操作系统分页是帮助理解“逻辑位置映射到物理位置”的类比，不表示 GPU KV cache 自动发生磁盘换页或传统虚拟内存 page fault。

### 来源与边界

| 来源 | 检索版本/时间 | 本次用途 | 边界 |
| --- | --- | --- | --- |
| [PagedAttention: Efficient Memory Management for LLM Serving](https://doi.org/10.1145/3600006.3613165) | SOSP 2023；2026-12-08 复核 | 逻辑/物理 block、block table、按需分配、论文实验边界 | 论文结构及测试结果不能替代当前 release 实现与部署 benchmark |
| [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) | OSDI 2022；2026-12-08 复核 | iteration-level scheduling 的历史思想 | Orca 与 vLLM 的代码、策略和系统实现不同 |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | 检索时 `latest`；2026-12-08 | V1 文档中的 Engine Core、scheduler、worker 与 token-budget loop | `latest` 会变；部署说明需固定目标 release |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) | 检索时 `latest`；2026-12-08 | 前缀 KV 复用的基本效果和命中边界 | 命中与收益依赖 token 前缀、block 边界、模型和配置 |
| [vLLM Prefix Caching Design](https://docs.vllm.ai/en/stable/design/prefix_caching/) | 检索时 `stable`；2026-12-08 | block 引用、缓存映射与回收概念 | `stable` 与 `latest` 文档可能不是同一发布状态 |
| [vLLM PagedAttention](https://docs.vllm.ai/en/v0.12.0/design/paged_attention/) | v0.12.0 文档；2026-12-08 | 仅作为特定版本 kernel/block 说明的补充 | 正文未把它说成当前所有版本实现 |

本次未 checkout 指定 vLLM tag、未审阅该 tag 源码，也未运行 vLLM、模型或 benchmark；章节中的当前 V1 描述是文档级架构说明，不是本仓库实测。
