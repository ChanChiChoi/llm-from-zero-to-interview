# 第六册第六章复核记录（2026-11-26）

## 复核范围

- 正文：`book-06-llm-deployment/chapters/06-批处理与调度.md`，全文复核。
- 目标：新手先能读懂线上调度故障，再能向项目工程师说明队列、批次、token/KV 预算、公平性、抢占和回滚的取舍。
- 本轮没有用既有 progress 记录决定章节是否复核或是否修改。

## 复核结论

正文已从具体故障开始：交互请求 P99 变差而 output TPS 上升；随后用短聊、长 RAG 与离线任务的请求卡解释负载差异，再逐步引入 batching、请求状态、队列、P/D 分离、预算、公平性和抢占。静态/dynamic/continuous batching、等待窗口、token budget、KV 估算和 P/D state transfer 都先给了数字例子，再说明公式和不能外推的部分。末尾的 Python demo、重试正确性和多租户高峰案例也都落在可观测信号和实验设计上。

本轮对长 Python demo 增加了新手阅读路线：先看请求卡和资源限制，再沿每轮主循环追踪 short_a 与 tool_call；明确示例时间是 iteration 序号而非毫秒。由于其余正文的叙述已满足“先场景、再机制、再证据和边界”，没有重写清楚的章节段落。已复核 vLLM v0.32.0 参数语义、SGLang priority/抢占接口及 P-PAS、PPD、LAPS、FastServe 的一手来源；研究事实另存于 `research/book-06-llm-deployment/book06-batching-scheduling-evidence-2026-11-26.md`。

## 静态检查

- 标题层级：32 个标题，与当前 `HEAD` 标题序列一致。
- 代码围栏：60 个围栏标记，成对。
- Markdown 链接：31 个；无本地文件链接。
- `git diff --check`：通过。
- 未运行 demo、测试或构建。

## 后续

继续逐章复核第六册后续章节，并按当前写作目标向后推进书系；本记录不作为后续跳章依据。
