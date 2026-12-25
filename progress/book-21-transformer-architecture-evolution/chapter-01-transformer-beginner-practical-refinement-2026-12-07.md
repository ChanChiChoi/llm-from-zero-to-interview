# 第二十一册第一章精修记录

- **范围**：直接重写原章节 `chapters/01-transformer为什么能成为大模型基础架构.md`，维持章名和现有内部编号层级，中心仍是 Transformer 成为大模型常见基础架构的原因、条件与代价。
- **原稿理解断点**：旧稿先出现研究资料和多项架构结论，之后才用代码小例子作说明；self-attention、并行性、next-token、scale、生态和取舍之间有重复归纳，读者需要先接受很多术语才能看见机制如何落到一个实际问题。
- **重写路径**：从日期解析问题引出“分散的配置、函数和调用如何关联”，并在 attention、训练并行、上下文示例、架构选择及面试回答中复用。先讲输入对象、信息传递和执行过程，再介绍数学表达、复杂度及 KV cache 容量估算；用对齐表区分经典 RNN/LSTM、CNN、full-attention Transformer 和选择性 SSM 的信息路径及成本。
- **教学锚点**：组合真实问题/小场景、同一代码执行轨迹、架构对照表、带教学假设的 KV cache 容量算例、代码片段与面试回答。公式移到机制和成本已说明之后。代码示意明确为静态、未运行。
- **章节契约**：第二十一册总纲将本册定位为架构信息流、计算/内存约束、替代路线和证据边界专题；总目录对第一章的摘要是“为什么能成为基础架构”。没有独立的第一章详细 02a 文件，本轮维持标题与 18 个现有内部编号小节，不拓展书册范围。
- **事实核验**：查阅 Transformer、GPT-3、Scaling Laws、Chinchilla、LLaMA、Mamba、Mamba-2/SSD、FlashAttention 原始论文及 Stanford CS224N、Jay Alammar 教学材料、NVIDIA 矩阵计算指南和 Python `datetime` 文档。来源事实与边界见 `research/book-21-transformer-architecture-evolution/transformer-foundation-practical-teaching-and-evidence-2026-12-07.md`。
- **本轮后续补充**：在首次出现处补充留出文本与 loss、encoder-decoder、上下文窗口、扩张卷积、FFN、KV head、hidden state、吞吐及首 token 延迟的短定义；保留术语深度，不另增章节层级。
- **校验**：`git diff --check` 通过；本章 18 个 Markdown 链接中的 2 个本地链接均存在；10 个代码/公式围栏成对，未发现行尾空格。逐式核对了公式源码、变量含义、上下标与上下文解释；尚未在 GitHub 或 PDF 目标平台实际确认渲染，因此公式渲染门禁未完成。教学代码与练习未运行，未运行测试或构建。
