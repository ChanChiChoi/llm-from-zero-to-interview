# 第十五章面向小白的实战精修

## 目标与范围

- 依据用户设定的核心 goal：从第六册起继续逐册检查和精修；说明要让小白能沿实际请求路径理解概念，并能与企业资深项目工程师讨论测量定义、实验条件、故障归因和取舍，避免公式先行和偏学术讲法。
- 直接替换 `book-24-llm-inference-engine/chapters/15-压测ttft-tpot-吞吐和显存.md`，没有新建精修稿目录。
- 保持现行 02a 中心思想和 15.0—15.19 标题顺序：建立 serving benchmark 测量闭环，明确 TTFT/TPOT/吞吐/KV 观测、workload、分位数、队列、显存和报告边界。
- 完整读取本章旧正文及 02a 大纲；对齐第十二章 engine 时间戳、第十三章 streaming event 与第十四章 HTTP client 路径。未依据旧 progress 记录决定本章修改范围。

## 正文处理

- 从一个 HTTP 请求实际经过的时间线讲起，区分 engine TTFT、client TTFT、request-level TPOT、客户端 ITL/event gap 和 E2E latency。
- 延用第十二章 `RequestState` 时间字段，说明每 token 时间戳的插入点，以及 client 与 engine 各自使用本地单调时钟的边界。
- 将 request throughput、output token throughput、每请求生成速率分开，要求报告 benchmark duration、样本集合和错误/超时统计。
- 区分瞬时 queue gauge、每请求 queue wait、并发/到达模式；说明 p50/p95/p99 要连同样本数、量化方法和失败数报告。
- 解释 PyTorch allocated/reserved/peak 与 engine KV cache 指标的不同；给出标准稠密 K/V 的理想化显存估算和明确限制，不把估算当作实际 benchmark 或准入保证。
- 加入固定并发、固定请求率、Poisson、突发和阶梯 workload 的问题差异；以官方 benchmark/tool 定义作为实例，未把某一种压测方式当成行业默认。
- 把结果分析组织成“观测—候选原因—下一项验证”，指出 MiniEngine 限制是结构推断，不是本地实测结论。
- 研究证据、来源版本和未验证边界记录在 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“LLM serving 指标、workload 与显存观测”节。

## 校验与遗留项

- 静态检查通过：正文 20 个小节标题与现行 02a 逐项一致；28 个代码围栏标记配对；无失效相对路径链接；`git diff --check` 无空白错误。KV 算例整数乘积为 536,870,912 bytes，即 512 MiB。
- 代码状态：正文代码和算例静态编写，未运行 benchmark、MiniEngine、模型、PyTorch/CUDA、AIPerf 或代理；没有本地性能数据。
- 新增算术以普通文本/代码块展示，没有新增 TeX 数学定界符；仍需静态核对单位、KV 示例乘法和字段边界。
- 待目标环境验证：所用工具版本的指标口径、客户端 SDK 的事件粒度、tokenizer 计数、stream 代理 flush、GPU memory 外部申请和运行时 KV cache 布局。
- 本章完成后继续第十六章及后续章节，不能将整册精修标为完成。
