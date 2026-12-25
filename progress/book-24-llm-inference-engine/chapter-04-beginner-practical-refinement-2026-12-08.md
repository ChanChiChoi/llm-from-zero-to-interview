# 第二十四册第四章精修记录（2026-12-08）

## 范围与目标

- 章节：第 4 章《Prefill、Decode、KV Cache 和 Token Streaming》
- 正文：`book-24-llm-inference-engine/chapters/04-prefill-decode-kv-cache和token-streaming.md`
- 方式：主题思想不变重写，直接替换原章节正文；保留 02a 已确认的中心思想、知识范围和 4.0–4.18 小节标题。
- 读者目标：沿一条生成请求理解输入处理、逐 token 生成、KV 状态和输出交付，再能用有边界的估算及观测项讨论性能与容量。

## 本次改动

- 以请求时间线串起四个概念，不以公式开篇；先解释发生了什么，再逐步说明机制和资源影响。
- 区分 Prefill 与 Decode 的工作方式及常见资源倾向，同时明确 compute-bound / memory-bandwidth-bound 不是跨模型、硬件和并发条件都成立的定律。
- 用 KV head、K/V head dimension、层数、元素字节数和上下文 token 数推导基础 cache 估算，并用明确假设算出 512 MiB 示例；列出并行切分、量化、混合注意力、页对齐和临时工作区等偏差来源。
- 用请求状态表、短伪代码和调度决策表说明 cache 如何被使用、stream 如何输出、结束时怎样归还请求引用。
- 说明普通逐 token 路径与推测解码等多 token 方法的边界；说明网络输出事件不必对应一个 token，streaming 改变可见时机但不减少模型计算。
- 把常见性能现象改成排查表，补充容量和面试问题中的验证条件。

## 研究依据与边界

- 本轮查阅 Transformers v4.57.0 Cache 文档、vLLM stable KV cache interface 和 V1 architecture 文档，以及 TNG Technology Consulting 的并发 Prefill/Decode 工程记录。
- 事实来源、估算假设和未验证边界追加在 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md`。
- KV 示例按常规 dense attention 结构推算，不是特定部署的并发容量；资源倾向只作常见观察，不外推博客中的实测收益。
- 未运行模型代码、测试、构建或 GPU 性能实验；伪代码和数值仅作机制与算术示例。

## 验收与后续

- 正文标题与章节契约的 19 个小节标题一致。
- 静态格式检查：代码围栏成对；行内反引号成对；6 个外链；无尾随空格；`git diff --check` 通过。
- 本记录只标记第四章完成，不代表第二十四册或全书精修目标完成。
- 下一步：继续审阅第二十四册第五章正文与章节契约，按当前写作规范研究后直接改原章节文件。
