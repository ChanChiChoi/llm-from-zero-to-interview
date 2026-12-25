# Attention kernel 与分页 KV 的实战证据（2026-12-07）

## 本轮核验的技术事实

- **FlashAttention**：原论文以 tile 处理 Q/K/V，在线更新行的 softmax 统计，避免物化完整 score/probability 矩阵；它保持原 attention 语义并减少 HBM 往返。反向可重算中间 tile，以额外计算换更少保存的中间数据；浮点运算次序可能带来舍入差异。
  - 来源：[Dao et al., FlashAttention](https://arxiv.org/html/2205.14135)
- **FlashAttention 版本路线**：FA2 重点调整 thread block/warp 的并行划分；FA3 面向 Hopper 的异步执行与低精度路径；FA4 研究报告针对 Blackwell 重新设计异步流水与 softmax 相关工作。FA4 arXiv 摘要给出 B200、BF16 下相对 cuDNN 9.13 最高 1.3x、相对 Triton 最高 2.7x；正文保留条件，不作通用加速承诺。
  - 来源：[FlashAttention-2](https://arxiv.org/html/2307.08691)、[FlashAttention-3](https://arxiv.org/html/2407.08608)、[FlashAttention-4](https://arxiv.org/abs/2603.05451)
- **Flash-Decoding**：团队文章说明，decode 的 query 行数少而历史 K/V 长时，可沿 K/V 序列分段并行；各分段输出 log-sum-exp 等统计，再缩放合并。其文章的“最高 8x”等数字只限特定硬件、模型、长度和基线，本章不沿用作通用效果。
  - 来源：[PyTorch team, Flash-Decoding for long-context inference](https://pytorch.org/blog/flash-decoding/)
- **PagedAttention**：论文将每个请求的 KV 切成固定 token 数的逻辑块，由 block table 映射到可以不连续的物理块；按需分配限制请求未用空间于尾块，也支持共享前缀。论文指出 block table 访问、额外分支和变长处理有成本；其 kernel microbenchmark 比 FasterTransformer 基线高 20%–26% 的延迟是特定历史实现比较。并发/系统吞吐必须另外测。
  - 来源：[Kwon et al., Efficient Memory Management for Large Language Model Serving with PagedAttention, §§4.1–4.4, 7.1](https://arxiv.org/html/2309.06180)
- **Prefix sharing**：PagedAttention 论文用引用计数和 block-level copy-on-write 处理共享前缀的分支写入；vLLM 文档的自动 prefix cache 说明当前引擎的具体功能和行为，不能当作分页算法的定义。
  - 来源：[PagedAttention 原论文](https://arxiv.org/html/2309.06180)、[vLLM Automatic Prefix Caching 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- **后端 dispatch**：PyTorch 2.15 SDPA 文档说明函数会在可用实现中按输入条件选取 backend，融合实现有限制；不能单凭调用 API 名称推断实际运行了哪个 kernel。
  - 来源：[PyTorch 2.15 scaled_dot_product_attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 教学来源

- [Berkeley Scalable AI, Lecture 6: Attention and MoE Kernels, Fall 2026](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture6.pdf)：用两个 KV 分块的未归一化权重和 scalar value 演示分块输出不能直接平均，并以 HBM 流量图引出 FlashAttention。正文借鉴此组可复算的小例子；公式和技术事实回到原论文。
- [PyTorch Flash-Decoding 说明](https://pytorch.org/blog/flash-decoding/)：把 decode 的 query 并行不足、K/V 分块并行和最终 reduction 拆成连续步骤，适合作为执行路线参考。
- [PagedAttention 原论文 §4.3–4.4](https://arxiv.org/html/2309.06180)：以 block size 4 的请求和共享 prompt 分支展示 block table、物理映射、引用计数和 copy-on-write，正文用同一运行轨迹解释机制。

## 工程结论边界

正文将一个服务请求分别映射到 prefill、decode、KV 分配和前缀分支。测试建议固定模型、设备、软件、shape、dtype、mask 和请求分布，分别测 kernel latency、KV 利用/可接纳请求数与端到端延迟、吞吐、失败率。这是工程验证建议；论文之间的不同模型、硬件和基线数字不能拼成统一排行榜。
