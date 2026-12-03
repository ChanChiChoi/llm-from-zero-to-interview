# Long Context、MoE、RAG 与 Agent 论文证据（2026-12-01）

本记录只汇总本次核对的论文事实、来源和证据边界。

| 论文 | 本次核对的事实 | 证据边界 |
| --- | --- | --- |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | 论文提出使用 tiling 和 online softmax 减少 GPU HBM 与片上 SRAM 之间的读写；所述 attention 仍为 exact attention。 | 论文的速度与质量数字绑定其模型、硬件、序列长度和任务，不能直接作为其他 serving 配置的收益预估。 |
| [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180) | 论文把 KV cache 管理设计为分页式分配，以减少碎片和冗余，并评估 vLLM serving。 | 实际吞吐依赖模型、请求分布、并发、硬件和 runtime；内存管理不会直接证明长上下文理解能力。 |
| [Lost in the Middle](https://arxiv.org/abs/2307.03172) | 在其多文档问答和 key-value 检索任务中，相关信息位置会影响表现；中间位置在所测模型和设置中可能更难使用。 | 不是对每种模型、任务和长文档工作的普遍定律。 |
| [Switch Transformers](https://arxiv.org/abs/2101.03961) | 论文研究稀疏专家路由、top-1 选择及其训练、通信和稳定性设计。 | 不同 MoE 的路由、容量、硬件和训练预算不同；不能从论文外推某专家具备确定的语义分工。 |
| [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) | 论文将参数化模型记忆与可检索的非参数外部记忆结合，并评估知识密集型任务。 | 企业索引更新、文档权限、来源追溯和 claim 级引用需要在目标数据上额外设计和评估。 |
| [Toolformer](https://arxiv.org/abs/2302.04761) | 论文研究模型何时调用 API、调用时传什么参数以及如何利用返回结果。 | 论文中的工具任务不能替代生产环境的服务端授权、幂等和副作用控制。 |
| [ReAct](https://arxiv.org/abs/2210.03629) | 论文交替生成 reasoning traces 与 actions，并使用环境 observation 更新行动过程。 | 效果依赖具体任务、工具和交互环境；模型文本计划本身不是环境任务成功。 |
| [Tree of Thoughts](https://arxiv.org/abs/2305.10601) | 论文让模型探索多个中间步骤、评估候选并选择或回溯。 | 搜索增加采样、评估和延迟成本；论文任务上的结果不代表普遍业务收益。 |
| [WebArena](https://arxiv.org/abs/2307.13854) | 论文提供有状态、可复现的网站任务环境，并以任务功能正确性评估 Agent。 | benchmark 环境仍不能覆盖特定企业的权限、状态副作用、回滚和人工接管。 |
| [AgentBench](https://arxiv.org/abs/2308.03688) | 论文用多个交互环境评估 Agent 推理和决策，并报告长程规划、决策和指令遵循类失败。 | 指标与结论受其环境、任务定义、模型和评分协议限制。 |

本次章内的案例数字均明确标成教学构造。没有把上述论文的实验数值写成项目实测或通用产品承诺。

