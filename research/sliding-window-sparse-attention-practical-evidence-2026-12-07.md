# Sliding Window 与稀疏注意力的实战讲解证据（2026-12-07）

## 本轮核验的事实

- **Longformer pattern**：论文分开介绍 sliding window、dilated sliding window 和 task-global connections。其双向版本中，global 位置读取全文，普通位置也读取 global 位置；小且固定的 global 位置数与固定窗口使论文 pattern 的关系数随序列长度线性增长。论文实现章节指出稀疏带状运算需要特定 kernel，不同实现速度不同。正文据此区分结构关系、因果 decoder 规则和硬件实测。
  - 来源：[Beltagy et al., Longformer: The Long-Document Transformer](https://arxiv.org/html/2004.05150)
- **Sliding window 实例**：Mistral 7B 原论文把 SWA 用于 causal LLM，说明多层窗口可形成跨层信息路径。正文仅将其作为结构案例，不把理论信息跨度写成有效上下文或检索成功。
  - 来源：[Jiang et al., Mistral 7B](https://arxiv.org/html/2310.06825)
- **结构化 sparse factorization**：Sparse Transformer 原论文报告其特定 factorization 将 attention 复杂度降到 O(n√n)。该阶数不能推广到所有稀疏连接图。
  - 来源：[Child et al., Generating Long Sequences with Sparse Transformers](https://arxiv.org/html/1904.10509)
- **BigBird**：原论文组合 local、random、global connections，并在论文理论设定下讨论表达能力；不据此断言任意模型质量或硬件加速。
  - 来源：[Zaheer et al., Big Bird: Transformers for Longer Sequences](https://papers.neurips.cc/paper_files/paper/2020/file/c8512d142a2d849725f31a9a7a361ab9-Paper.pdf)
- **DeepSeek-V3.2 DSA**：技术报告描述 query-conditioned lightning indexer 对历史位置评分、Top-K 选择 KV entries，再在被选项上计算主 attention；主 attention 的计算随 L 与 k 增长，indexer 仍是 L² 级但单项打分较轻。报告还说明通过 dense warm-up 和 sparse training 适配。正文以此强调 Top-K mask、完整 DSA 训练流程和高效部署不能互相替代。
  - 来源：[DeepSeek-AI, DeepSeek-V3.2 Technical Report, §§2.1–2.3](https://arxiv.org/html/2512.02556)
- **FlashAttention 的边界**：原论文把 FlashAttention 定义为 IO-aware exact attention，并另行扩展 block-sparse attention。正文因此将标准精确 attention 的执行优化与改变可见连接的 pattern 区分。
  - 来源：[Dao et al., FlashAttention](https://arxiv.org/html/2205.14135)

## 教学与实践组织来源

- [Stanford MS&E 319 Lecture 5, §2.2: KV Caching, Sparse Attention, and Compression](https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf)：用图示对齐窗口可见关系，并将 indexer 的扫描、Top-K 选择、主 attention 权重、缓存状态分开说明。本章借鉴其“选择分数不等于主 attention 权重”的讲解顺序，模型事实仍回到 DeepSeek 原报告。
- [Longformer 原论文 §3.2](https://arxiv.org/html/2004.05150)：同一结构的实现路径影响实际速度，是说明渐近连接数和 GPU 加速需要分别验证的直接材料。

## 正文实施的工程建议及其边界

本章用同一张长工单和位置 0–4 对照多种 pattern；再沿两层 hidden-state 路径解释“能传递”与“实际保留证据”的差别。验证建议是固定 checkpoint、tokenizer、mask、推理版本和硬件，分别测试证据位置/干扰下的任务结果以及 prefill、decode、显存、延迟与吞吐。这是工程评估建议，不是上述论文共同采用的统一协议。
