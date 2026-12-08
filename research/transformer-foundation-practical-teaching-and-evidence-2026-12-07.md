# Transformer 成为大模型基础架构：机制、成本与教学来源

核对日期：2026-12-07。用于第二十一册第一章。论文结论按各自模型、数据、训练预算、任务和硬件范围使用；以下资料不代表本地复现或模型间同口径 benchmark。

## 机制与历史证据

- **Attention Is All You Need**：原论文在两项机器翻译任务上报告质量、并行性和训练时间结果。第 4 节比较论文定义的 self-attention、recurrent、convolutional 层的计算量、序列维串行操作数和最长路径。表中的复杂度与路径分析不是现代 GPU 的实测延迟结论，也不覆盖所有循环/SSM 变体。
- **Next-token prediction 与 ICL**：GPT-3 论文在 few-shot 评估中不更新模型权重，通过文本任务说明和示例完成多类任务；论文同时报告较弱任务和评估边界。观察到 ICL 不证明 attention 是其充分原因。
- **Scaling**：Kaplan 等人在 GPT 类模型的指定训练与数据范围中研究 cross-entropy loss 随模型规模、数据和计算的经验变化。Chinchilla 论文报告在其 compute budget 下训练 70B 参数、1.4T token 模型，与同训练计算预算的 280B Gopher 进行比较；该配置不构成跨数据和模型的通用参数/token 比例。
- **开源与生态**：LLaMA 论文作者报告使用公开可得数据集训练，并向研究社区发布模型。该报告支持论文自己的数据来源声明与发布，不证明训练文件、筛选后全部样本和所有模型数据都可公开获得，也不证明成绩由架构单独造成。
- **递推替代路线**：Mamba 论文提出输入相关的 selective state updates 和硬件感知并行扫描，并在其模型/任务设置中报告语言建模比较。Mamba-2/SSD 论文给出特定结构化状态空间运算的递推与矩阵计算形式。两者支持研究路线存在及其论文结果，不代表所有 SSM、硬件或服务工作负载都优于 Transformer。
- **标准 full-attention 成本**：Transformer 原论文的 attention 层复杂度分析为位置对计算提供理论数量级；FlashAttention 的原论文讨论分块 IO 优化。IO 与中间存储优化不等于不再计算完整位置交互。KV cache 容量估算依据 Transformer K/V 张量形状；具体开销仍取决于模型层数、KV heads、head dimension、数据类型、并行切分和服务元数据。
- **代码例子**：Python `datetime.strptime(date_string, format)` 按提供的格式解析文本；教学代码通过 `"%Y-%m-%d"` 与 `"2026/12/07"` 分隔符不同说明配置与调用之间的依赖，不作为运行结果或 production fix。可接受日期范围和时区行为属于业务契约，应另行确认。

## 教学与工程说明来源

- Stanford CS224N 2021 Lecture 9 先回顾 recurrence 的长距离路径问题，再介绍 attention/Transformer、结果与局限，可作为公开课程的一种讲解顺序参考；它不证明这一顺序适用于所有读者，也不证明学习效果。
- Jay Alammar 的 *The Illustrated Transformer* 从句子中的代词指代问题切入，再依次展示单个位置的表示、Q/K/V 投影、匹配分数、权重和加权 Value，最后转到矩阵形式。正文借鉴“先有可观察问题，再追踪一个位置如何读取其他位置”的教学原则，不复用其示意数值或把简化类比当作模型解释。
- NVIDIA 的 Matrix Multiplication Background 指南说明 GPU 使用分块 GEMM，Tensor Core 使用与效率受数据类型、矩阵尺寸和库/硬件条件影响。该资料支持“Transformer 常见矩阵运算可映射到加速器”的工程联系，但不支持具体模型一定高利用率或更快。

## 来源

- [Attention Is All You Need](https://arxiv.org/html/1706.03762v7)
- [Language Models are Few-Shot Learners](https://arxiv.org/html/2005.14165)
- [Scaling Laws for Neural Language Models](https://arxiv.org/html/2001.08361)
- [Training Compute-Optimal Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2022/file/c1e2faff6f588870935f114ebe04a3e5-Paper-Conference.pdf)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/html/2302.13971)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/html/2312.00752)
- [Transformers are SSMs / Mamba-2](https://arxiv.org/html/2405.21060)
- [FlashAttention](https://arxiv.org/html/2205.14135v2)
- [Stanford CS224N 2021 Lecture 9: Self-Attention and Transformers](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1214/slides/cs224n-2021-lecture09-transformers.pdf)
- [Jay Alammar, The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [NVIDIA Matrix Multiplication Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
- [Python datetime documentation](https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes)

