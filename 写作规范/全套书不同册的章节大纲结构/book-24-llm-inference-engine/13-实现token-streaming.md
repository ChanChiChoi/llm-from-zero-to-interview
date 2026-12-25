# 第 13 章：实现 token streaming 章节大纲

## 本章中心思想

在第十二章的 engine 里，请求生成期间，`RequestState.output_ids` 会逐步增长。但如果 API 只在请求全部结束后才读取它，用户看到的仍然是“先等一段时间，再一次拿到整段答案”。

## 小节中心思想与知识范围

## 13.0 本讲范围与资料

中心思想：本章实现 engine 内的最小 streaming 事件接口，覆盖 token 到可显示文本的边界、每请求事件队列、结束事件、停止字符串、取消反馈、慢客户端处理和指标计时。

## 13.1 为什么需要 streaming

中心思想：非流式请求会先运行完整个生成过程，再返回整段结果。Streaming 则在首段可显示文本准备好后就开始发送，后续内容生成多少、发送多少。用户可以更早知道系统已开始响应，也可以边读边决定是否继续等待。

## 13.2 Streaming 事件间隔与队列积压

中心思想：有三个容易混淆的时刻：模型采出 token 的时刻、streamer 形成文本事件的时刻、API 把事件写到连接的时刻。它们之间可能有解码、排队、序列化、调度和网络等待。

## 13.3 streaming 在 engine 中的位置

中心思想：事件发送发生在请求状态更新之后、请求结束之前。完整数据路径可以画成：

## 13.4 最小 Streamer 接口

中心思想：先约定 API 层要消费的事件。文本增量、正常完成、取消和错误都需要带请求 ID；有序号可以帮助检查丢失、重复或乱序。

## 13.5 为什么不能简单 decode 单个 token

中心思想：Token ID 是模型词表中的编号，不是一个必然对应完整字符的字符串。多个 token 可能共同构成一个单词；token 也可能包含前导空格、标点片段或特殊标记。

## 13.6 基于完整输出的增量差分

中心思想：初学者可以先采用容易核对的办法：每次用 tokenizer 解码请求当前全部输出，再与上次已经发出的文本比较，只发新增后缀。假设前一轮稳定文本是 `"The answer is"`，这一轮完整文本变为 `"The answer is 42"`，差分就是 `" 42"`。

## 13.7 StreamingEvent

中心思想：事件是 engine 与输出层之间的应用层契约，不是传输协议。一个 `delta` 可以包含多个 token 的文字；`finish` 说明请求为什么结束；`error` 表示生成失败。

## 13.8 每个请求一个输出队列

中心思想：Engine 与 API 输出循环运行在不同任务或线程时，可以给每个请求配一个 event queue。Engine 写入增量，API handler 持续取出并发送；一个客户端慢下来，不应直接卡住其他请求的 GPU 调度。

## 13.9 在 prefill 中推送首 token

中心思想：第十二章 `run_prefill` 已经把首 token 追加到每个请求。把 streamer 接进来时，要在追加之后调用 `push_tokens`；如果首 token 立即触发 EOS 或长度上限，则在处理完这次文本增量后发送 finish。

## 13.10 在 decode 中推送增量

中心思想：decode 每轮对活跃请求采样一个新 token。顺序仍是“更新请求状态、生成文本增量、再处理结束条件”：这样最后一个普通文本 token 不会因为请求马上结束而被漏发。

## 13.11 finish event

中心思想：完成事件是流协议的终止信号，至少要说明 request ID 和 finish reason。常见原因有正常停止、EOS、达到输出长度上限、用户取消和生成错误。

## 13.12 stop sequence 和 streaming

中心思想：Stop sequence 可能由多个 token 构成，也可能跨越两个文本增量。假设停止字符串是 `"</answer>"`：如果已经把 `"</ans"` 发给客户端，下一轮才发现它是停止标记，就无法撤回已显示的文本。

## 13.13 客户端取消

中心思想：客户端断开后，API 层能观察到写入失败或连接取消；它应向 engine 发送一个取消信号。API handler 不应直接修改模型 cache 或从 decode group 中删行，因为 cache、队列和 request 状态由 engine 拥有。

## 13.14 backpressure

中心思想：Backpressure 指生产者比消费者快，积压持续增长。这里 producer 是 engine 生成并推入事件的速度，consumer 是 API 和客户端把事件取走、写出并处理的速度。

## 13.15 SSE 的直觉

中心思想：SSE 是一种用 HTTP response 持续发送 UTF-8 文本事件的格式。API 层读取 `StreamingEvent` 后，可以编码为：

## 13.16 Streaming 和指标

中心思想：排查 streaming 卡顿时，把 token 采样、文本形成、队列入队、HTTP 写出和客户端收到分开打时间戳。首个模型 token 很早生成，不代表首个可见字符也已经发出；队列有积压，也不一定是模型 decode 慢。

## 13.17 最小代码骨架

中心思想：下面把事件、差分解码和非阻塞入队连起来。它假设第十二章已经把新 token 追加到 `request.output_ids`，以及请求通过 `attach_stream` 获得 bounded queue 和 cancellation event。

## 13.18 常见误区

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 13.19 面试追问

中心思想：**问：Token streaming 在 decode loop 的哪里发生？**

## 13.20 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 13.21 本章小结

中心思想：Streaming 把请求生成过程中的可见文本和终止状态逐步传给输出层。它不是“对每个 token 调一次 print”：需要 token-aware 增量解码、稳定的 event 契约、有界队列、明确的 stop sequence 处理，以及从 API 断连回传到 engine 的取消信号。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
