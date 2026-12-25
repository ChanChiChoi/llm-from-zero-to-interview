# 第 12 章：实现请求队列和简单 scheduler 章节大纲

## 本章中心思想

假设推理服务里现在有三条请求：A、B 已经开始生成，C 刚刚到达。A 每轮输入一个 token，B 也每轮输入一个 token；与此同时，C 还要先处理自己的整段 prompt。

## 小节中心思想与知识范围

## 12.0 本讲范围与资料

中心思想：本章实现一个同步、单设备的教学版队列和 scheduler，假设请求已经完成输入校验和 tokenization，prompt 是非空 token ID 列表。

## 12.1 为什么需要 scheduler

中心思想：如果 engine 一次取出几条请求，等其中最长的一条生成完才处理下一批，较早结束的请求会占着 batch 行，新到请求也只能排队。请求输出长度不同，这种“整批一起开始、整批一起结束”的做法会把短请求绑在长请求后面。

## 12.2 最小状态集合

中心思想：沿用 A、B、C 追踪状态时，先分清请求状态和 cache group：

## 12.3 调度指标公式

中心思想：在谈公式前，先约定计时点。对请求 $i$，`a_i` 是它进入本章 waiting queue 的时间，`p_i` 是模型开始处理它的 prompt 的时间，`f_i` 是 prefill 采样完成、首 token 在 engine 内可用的时间，`e_i` 是请求在 engine 内生成结束的时间。

## 12.4 RequestState 扩展

中心思想：第十一章的 `RequestState` 已经保存 prompt、输出 token、采样参数、随机数生成器和停止条件。本章再加入 scheduler 要用的状态与时间戳。

## 12.5 RequestQueue

中心思想：最小队列用 FIFO，也就是先进入的请求先被检查。Scheduler 需要先查看一段队首请求，再决定它们能否一起进本轮；所以队列提供 `peek_many`，预算通过后再一次性 `pop_many`。

## 12.6 Scheduler 的输入和输出

中心思想：Scheduler 不直接跑模型。它收到等待队列和已有 decode groups，返回本轮的 `decode_groups`、`prefill_requests` 以及预算估算。

## 12.7 为什么要同时限制 max running 和 token budget

中心思想：只限制同时运行的请求数不够。同样是两条请求，一条 prompt 可能只有几十个 token，另一条可能有几千个；请求数相同，prefill 输入形状和 cache 占用却可能差很多。

## 12.8 Decode 优先和 Prefill 优先

中心思想：当新 prompt 和正在生成的请求同时等待 GPU 时，调度顺序会直接影响用户看到的延迟。继续 decode 让已有用户更快拿到下一段输出；先做新请求 prefill，则新用户可能更快看到首 token。

## 12.9 Engine 主循环

中心思想：`step()` 表示一次调度迭代：scheduler 先选工作，engine 执行 decode，再执行新准入请求的 prefill，最后收集完成请求并清理已经全组结束的 cache group。

## 12.10 run_prefill

中心思想：本章只接收已经 tokenized 的 `prompt_ids`，所以 prefill 函数负责左 padding、建立 mask、调用第十章的 `batched_prefill`，再按行采样首 token。

## 12.11 decode group 的概念

中心思想：每次独立 prefill 会产生自己的 batch cache。为了不在教学版里实现 cache 合并，本章把这批请求和它们的 cache 一起保存为一个 `DecodeGroup`。

## 12.12 run_prefill with decode group

中心思想：下面的函数把 prefill 结果接成第十一章的 `BatchedDecodeState`。`first_token_ids[i]` 必须属于 `requests[i]`；`past_key_values` 与 `attention_mask` 属于整个有序 batch。

## 12.13 run_decode 和 cache 对齐

中心思想：decode 函数每次只推进一个 group 一步。模型输入的每一行是该请求上一轮新生成的 token；对应 cache 行保存它的历史上下文。finished 行仍留在固定 batch 中，但输入 pad 占位 token，并在 mask 新增位置上写 0。

## 12.14 固定 group 的 decode

中心思想：固定 group 的好处是 cache 行映射不变，容易检查；代价是短请求结束后，它的行还会随同组其他请求继续经过 forward。mask 可以让占位 token 不进入有效上下文，但不保证模型 kernel 跳过这一行计算。

## 12.15 cleanup_finished

中心思想：完成清理做两件事：每个完成请求只通知一次；所有请求都完成的 group 从 engine 的列表移除。某个请求即使已经从 `inflight` 中拿走，仍会留在部分活跃 group 的 `requests` 列表里，直到整组结束，以维持 cache 行映射。

## 12.16 最小调度循环示例

中心思想：用三个请求走完一轮。设 `max_batched_tokens=12`、`max_running_requests=3`，最大 prefill 请求数为 2。A 的 prompt 长 3，B 长 5，C 长 2。

## 12.17 简单 scheduler 的局限

中心思想：这个 scheduler 已经会在请求级别维护 waiting queue，并在迭代边界继续 decode 或准入新请求；它仍有明显限制：

## 12.18 从简单 scheduler 到 continuous batching

中心思想：本章把请求决定放在每轮执行之间，这和 continuous batching 的核心思路接近：完成的请求可以退出，等待请求可以在后续迭代准入，不必等整个老 batch 完成。

## 12.19 调度策略的 trade-off

中心思想：实际选择策略时，要同时观察用户延迟、队列和资源。下表不是排名，而是把策略改变会影响什么列清楚：

## 12.20 常见误区

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 12.21 面试追问

中心思想：**问：为什么 LLM 推理服务需要 scheduler？**

## 12.22 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 12.23 本章小结

中心思想：本章把推理请求放进一条能逐轮追踪的生命周期：请求入队，scheduler 选择已有 group 的 decode 和新请求的 prefill，engine 执行模型，RequestState 更新，完成请求被通知，全组结束后才丢弃固定 group 的 cache 引用。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
