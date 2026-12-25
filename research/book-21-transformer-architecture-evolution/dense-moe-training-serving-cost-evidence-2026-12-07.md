# Dense 与 MoE 训练、通信和服务成本证据

- 核验日期：2026-12-07
- 用途：支撑第二十二章的参数口径、训练效率、通信暴露、prefill/decode 和公平比较示例。
- 证据规则：下列论文测量只支持作者所述模型、硬件、工作负载和计时范围；教学中的 token 数字会标明为假设。系统优化前后的速度不能自动归因于 MoE 结构本身。

## 论文证据

| 来源 | 已核对的事实 | 适用边界 |
| --- | --- | --- |
| [MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/html/2211.15841) | 以 block-sparse 操作和 GPU kernel 处理动态 expert 批次；论文训练 decoder-only 模型，使用 8 张 A100 SXM4 80GB、8 路 expert parallelism，MoE 设置含 64 个 top-1 expert。作者报告相同验证损失对照中，相比 Dense Megatron-LM 达到目标损失的训练时间为 1.8–2.4 倍加速 | 数据为 The Pile，比较涉及论文构造的模型、微批大小和 loss 对照；不是对任意规模、硬件与训练栈的 MoE 保证 |
| [DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437v2) | 报告 671B 总参数、每 token 激活 37B，以及官方完整训练 2.788M H800 GPU hours；该总数包括预训练、上下文扩展和后训练，报告明确排除早期架构、算法、数据研究与消融 | 作者没有提供同条件、同质量的 Dense 训练对照；GPU-hours 是设备时间累计，不等于日历时间，也不应作为 MoE 通用单位成本 |
| [Scalable Training of Mixture-of-Experts Models with Megatron Core Technical Report](https://arxiv.org/html/2603.07685v2) | 报告指出 DeepSeek-V3 EP64 在优化 dispatcher 后，EP all-to-all 仍占 iteration time 约 30%–40%；通信与计算重叠后，在 H100 的论文设置中报告低于 5%。同报告指出 DeepEP 使用 GPU SM 会产生 GEMM 效率开销 | 这是 Megatron-Core 的实现/调度/硬件设置报告；“暴露时间减少”不等于传输数据量减少，不能迁移成其他集群的端到端加速比例 |
| [DuoServe-MoE: Dual-Phase Expert Prefetch and Caching for LLM Inference QoS Assurance](https://arxiv.org/html/2509.07379v2) | 将 prefill 与 decode 分别调度；论文报告在单 GPU、资源受限的 MoE 权重 offload 部署中，TTFT 改善 1.78–5.34 倍，端到端延迟改善 1.42–7.55 倍；模型包含 Mixtral、Qwen3 等，实验使用 A5000/A6000 等设置 | 改善幅度相对论文选定基线，并取决于量化、模型、数据集、设备和负载；不代表多 GPU 常驻推理或其他 runtime |
| [Efficient MoE Serving in the Memory-Bound Regime: Balance Activated Experts, Not Tokens (METRO)](https://arxiv.org/html/2512.09277v1) | 研究 memory-bound decode 中按 token 数均衡可能增加每 GPU 激活 expert 的数量和权重压力；提出按激活 expert 负载路由。论文报告 vLLM 8×A100 实机及 8–16×B200 模拟设置，评估 Qwen3 与 DeepSeek-V3 | 结论限定于论文的模型、解码负载和 memory-bound 条件；路由质量、并发及 prefill/decode 混部仍需按目标系统验证 |

## 本章采用的教学组织推断

1. 先把总参数、每 token 激活参数、权重驻留和实测时间分开，再解释每个数字能回答什么。这是对读者评审任务的组织建议，不是新测量结论。
2. 用带明确“教学数字”标签的 expert 收件量示例说明长尾等待与 padding 浪费；不把示例数值写成实验结果。
3. 用一次请求的 prefill 与逐步 decode 解释 token 批次差异，并提醒并发会改变实际批量。
4. 公平比较按问题分别固定训练预算、目标质量或服务 SLO；这把论文比较条件转化为项目审查清单，不声称所有论文都能满足同一套条件。

以上组织方式服务于入门教学和工程面试，所有性能数字仍以对应论文原文及其范围为准。
