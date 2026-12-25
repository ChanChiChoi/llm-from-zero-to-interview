# MoE 路由与专家结构：实战教学证据

- 核验日期：2026-12-07
- 用途：支撑第二十一章对 token 路由、代表性模型、DeepSeekMoE 结构和专家专业化证据边界的重写。
- 证据原则：论文报告用于限定模型结构与实验主张；课程讲义用于改善讲解顺序，不作为模型性能结论的依据。下文“教学建议”是写作推断，不是论文作者的实验结论。

## 主要论文证据

| 来源 | 可支持的事实 | 适用范围与边界 |
| --- | --- | --- |
| [GShard: Scaling Giant Models with Conditional Computation](https://arxiv.org/html/2006.16668) | 论文在多语机器翻译 Transformer 中将隔层 FFN 替换为逐位置 MoE，使用 top-2 gating 变体；MoE 被放在自动分片和 XLA 编译系统中训练 | “隔层”“top-2”及规模结果属于论文研究设置。路由结构与系统并行能力相关，但不能混为同一机制，也不表示所有 MoE 都使用 GShard 的分配规则 |
| [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/html/2101.03961) | router 对 expert 计算概率并选择最高者；选中 expert 的 gate 值会缩放其输出，属于 top-1 路由 | “top-1”不等于 gate 权重恒为 1；质量、速度和容量处理只适用于论文模型与训练设置 |
| [Mixtral of Experts](https://arxiv.org/html/2401.04088) | Mixtral 8x7B 的每个 MoE 层含八个 FFN expert，router 对每个 token 选两个 expert | 只描述论文给出的 Mixtral 8x7B 配置；不推断其他模型或运行环境的延迟、吞吐和成本 |
| [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://aclanthology.org/2024.acl-long.70/) | 提出细粒度 expert 切分（将 N 个 expert 细分为 mN 个较窄 expert，并按设计激活 mK 个）及 shared expert isolation（固定激活一部分 shared experts） | 结构描述可直接引用；“共享路径学到通用知识”“专业化更强”等是论文动机或实验观察，需限制到该论文的模型、消融和评估范围，不是架构保证 |
| [Expert Choice Routing](https://arxiv.org/html/2202.09368) | 由每个 expert 选择固定 bucket 的 token，而非每 token 固定选择 k 个 expert；于是每 token 接收的 expert 数量可不同 | 论文对自回归生成及较小 serving batch 的适用性有讨论；不应把训练基准直接推广为所有在线服务的收益 |
| [DeepSeek-V2](https://arxiv.org/html/2405.04434v5) | 同一架构中使用 MLA 和 DeepSeekMoE，MLA 作用于 attention 的 latent key/value 表示，MoE 作用于 FFN 路径 | 两种结构可以共存，但联合模型结果不能未经消融归因给其中一项 |

## 路由流程的教学材料

- [CMU 15-780 Lecture 19: Mixture of Experts](https://www.cs.cmu.edu/~aditirag/teaching/15780S26_files/Lecture19.pdf)：以 token-to-expert assignment 和路由变体讲清数据路径，可辅助采用“先追踪 token，再比较策略”的讲解顺序。
- [Stanford MS&E 319 Lecture 4 notes](https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf)：用 token-wise expert 变换和 shared/fine-grained 结构介绍 MoE；可支撑“expert 是 hidden representation 上学到的变换，不天然等于可命名学科”的教学说明。

## 本章采用的教学推断

1. 用一个虚构的 token 路由表说明分数排序、top-k、按 expert 打包、执行、逆置换和输出合并，明确该表是教学示例，不冒充任何论文的 router trace。
2. 用“谁固定选择数量”对照 token-choice 与 expert-choice，降低第一次接触时对选择方向的混淆。
3. 把 capacity overflow 讲成需查实现的运行边界，并将公式、辅助损失与训练调参留给第五册第四章。
4. 把 expert specialization 作为待验证的模型分析结论，建议阅读定义、跨任务/反事实证据和消融；单一 router histogram 只能说明频率。

上述四点是教学组织及工程审查建议，不是论文直接验证的普遍定律。
