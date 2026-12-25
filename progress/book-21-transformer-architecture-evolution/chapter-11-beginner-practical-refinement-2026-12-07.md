# 第 21 册第 11 章精修记录

日期：2026-12-07

## 范围

- 直接修订原章节：book-21-transformer-architecture-evolution/chapters/11-kv-cache长上下文推理和显存增长问题.md
- 保留原有 11.1–11.7 章节边界。
- 从 16 个并发请求的 KV payload 预算切入，再用一次短对话解释 prefill、首 token 和 decode query 的顺序。
- 先按每请求每 token 手算缓存量，再归纳为层数、K/V heads、head dimension、dtype 和请求实际长度的通用式。
- 区分 cache 容量、decode 读取、PagedAttention 物理分配和长上下文任务质量。
- 增加面向工程容量评审的检查清单和面试回答示例。

## 内容调整

- 修正原章节 MHA 示例中的每 token 数值：32 层、32 个 K/V heads、head dimension 128、BF16 下应为 512 KiB；原文 128 KiB 对应 8 个 K/V heads。
- 统一第 10 章与本章对 decode query 行的计数口径，明确首个采样 token 通常由 prefill logits 给出。
- 用论文证据说明 MQA/GQA 的 K/V 共享、MLA latent、滑动窗口、KV 量化、offload 和 PagedAttention 的作用边界。
- 引入 PagedAttention 论文的 kernel 开销实测，并明确它是 2023 年特定 microbenchmark 结果。
- 长上下文能力拆分为输入配置、并发容量和位置敏感的任务效果。
- 新研究证据和边界记录在 research/book-21-transformer-architecture-evolution/kv-cache-capacity-serving-practical-evidence-2026-12-07.md。

## 验收状态

- 静态 Markdown 检查：通过。保留 11.1–11.7 共 7 节；11 个 Markdown 链接（3 个本地链接）均有目标；3 组 math fence 与 3 个闭合 fence 配对；行内数学分隔符配对；`git diff --check` 通过。K/V 每 token 及批请求 GiB 数值已复核。
- 公式 GitHub/PDF 渲染：未验证，需在目标渲染器中检查。
- 未运行测试或 PDF 构建。
