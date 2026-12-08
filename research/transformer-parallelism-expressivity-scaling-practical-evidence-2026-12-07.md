# Transformer 并行性、表达力与 scaling：正文教学证据

> 本文整理可支持正文机制、工程判断与证据边界的来源，不记录章节修改进度。

## 主要来源

| 来源 | 类型 | 可支持的内容 | 边界 |
| --- | --- | --- | --- |
| [Attention Is All You Need，v7](https://arxiv.org/html/1706.03762v7) | 原始 Transformer 论文 | 标准 self-attention、循环层、卷积层的每层计算量、序列串行操作和最长信息路径比较 | 表格依论文对层结构的复杂度定义；不是现代 kernel/硬件的墙钟时间预测 |
| [NVIDIA Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) | NVIDIA 性能指南 | GPU GEMM 的分块/tile 执行与矩阵计算相关性能因素 | 是工程背景材料，不能从 GEMM 支持推导某个 Transformer 配置一定更快 |
| [Google Cloud TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) | Google 官方架构文档 | TPU TensorCore/MXU 矩阵计算硬件组成 | 文档描述的芯片版本和执行系统会迭代；不用于跨硬件性能对比结论 |
| [Yun 等人，Universal Approximation Theorem for Transformers](https://openreview.net/forum?id=ByxRM0Ntvr) | ICLR 2020 理论论文 | 在连续性、输入域、紧支撑/位置编码等前提下的 Transformer 序列函数逼近结果 | 存在性逼近不表示训练容易、高效、样本少或可长度外泛化 |
| [Hahn，Theoretical Limitations of Self-Attention in Neural Sequence Models](https://aclanthology.org/2020.tacl-1.11/) | TACL 2020 理论论文 | 特定形式语言任务和固定模型容量/深度条件下的自注意力局限 | 形式语言与长度增长设定不能直接变成自然语言任务无效结论 |
| [Chiang 与 Cholak，Overcoming a Theoretical Limitation of Self-Attention](https://aclanthology.org/2022.acl-long.527/) | ACL 2022 理论/实验论文 | PARITY、FIRST 等形式任务中的准确率、交叉熵置信度和长度泛化差异 | 结果依论文构造和训练设置，不直接预测产品/自然语言表现 |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | Kaplan 等人 2020 经验研究 | GPT 类模型在其数据和预算范围内，held-out cross-entropy 随参数量、数据量和训练计算量的幂律变化 | 曲线和指数绑定模型、数据、tokenization、训练与测量范围；loss 不是所有下游能力的替代指标 |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | Hoffmann 等人 2022 经验研究 | 400 多个模型、约 70M–16B 参数和 5B–500B token 的预算研究；报告 compute-optimal 下模型规模和 token 数近似同比例扩张；Chinchilla 70B/1.4T token 与 Gopher 预算比较 | 不等于跨架构、数据分布和推理需求通用的固定参数-token 比例 |
| [How Text Quality Interventions Reshape Neural Scaling Laws for LLMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6544c0b53cc1ea51d0c7086b536830a8-Abstract-Conference.html) | ICLR 2026 经验研究 | QualityPajama 23 组数据、2,000 多模型、去重/过滤/改写干预与 scaling 拟合及预算选择之间的联系 | 研究范围和处理方法限定论文结论，不产生可跨语料直接使用的统一数据质量比例 |
| [PaLM: Scaling Language Modeling with Pathways](https://jmlr.org/papers/v24/22-1144.html) | JMLR 论文 | PaLM 8B/62B/540B 在 BIG-Bench 上的实验；作者用 log-linear 预期差定义并报告部分任务的不连续提升 | “突增”依赖模型系列、任务集合、拟合方式和评分口径 |
| [Are Emergent Abilities of Large Language Models a Mirage?](https://papers.neurips.cc/paper_files/paper/2023/hash/adc98a266f45005c403b8311ca7e8bd7-Abstract-Conference.html) | NeurIPS 2023 研究 | 指标的非线性/离散性会影响“突现”外观；论文在 InstructGPT/GPT-3、BIG-Bench、视觉任务中检查指标选择 | 其结论提醒评估者测试连续指标和统计分辨率，不证明所有能力变化都是幻象 |

## 教学锚点与使用边界

- 用“项目是否应训练更大模型”作为贯穿问题，分别要求证据回答计算依赖、理论可表示性和经验性能预测，不让三种“优势”互相代替。
- 复杂度表前先解释层内位置可否同时计算和跨层依赖，再用序列长度从 4,096 增至 8,192 说明平方位置配对项变为 4 倍。该倍数只指固定其他维度时的 pair 项，不等于总延迟必定 4 倍。
- “存在一组参数”用可调整的机器旋钮作直觉类比，再明确训练搜索、计算成本、数据要求和分布外表现仍未知。
- Scaling law 先定义评估对象为 held-out cross-entropy，再讲拟合曲线；不要把 token/parameter 曲线写成准确率或业务能力保证。
- Chinchilla 讨论固定预训练计算预算下的参数量与 token 分配；服务阶段推理成本是额外目标，需单独核算。
- PaLM 与 Schaeffer 研究应并列呈现：模型/任务报告了非线性跳升，评分方法研究说明测量可改变跳升外观。不能简单断言“普遍突现”或“全部是假象”。
