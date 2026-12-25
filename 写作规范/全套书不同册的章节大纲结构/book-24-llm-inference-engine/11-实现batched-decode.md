# 第 11 章：实现 batched decode 章节大纲

## 本章中心思想

上一章把多条 prompt 一次送进模型，拿到了每条请求的首 token 和 batch cache。本章继续往前走：每轮把各请求刚生成的 token 送进模型，再为每条仍在生成的请求选一个新 token。

## 小节中心思想与知识范围

## 11.0 本讲范围与资料

中心思想：本章实现固定请求集合的 batched decode，不加入新请求，也不在本章实现生产 scheduler。代码沿用第九章和第十章的单设备、左 padding、Transformers v4.57.1 `DynamicCache` 教学接口。

## 11.1 从单请求 decode 到 batched decode

中心思想：单请求的一轮 decode 是：

## 11.2 固定 batch 的前提

中心思想：先限定问题，避免把 scheduler 和模型循环混成一团：

## 11.3 RequestState 需要哪些字段

中心思想：一个请求至少要知道自己的 ID、prompt 长度、已生成 token、下一个待送入模型的 token、停止条件和状态。不同请求的生成长度与采样参数都可能不同。

## 11.4 batched prefill 后的状态

中心思想：第十章的返回值使用 `first_token_ids`，不是旧稿里的 `next_token_ids`。把 batch 行与 request ID 对齐后，先把这些首 token 写入请求状态：

## 11.5 最小 batched_decode_step

中心思想：每轮输入 `token_ids` 是 `[batch, 1]`。`valid_rows` 表示这些 token 中哪些属于仍活跃的请求：活跃行为 1，finished 占位行为 0。

## 11.6 attention_mask 和 position_ids 如何增长

中心思想：cache 和位置编号容易混淆。它们描述的是两个不同的坐标：

## 11.7 固定 batch decode loop

中心思想：整轮循环可以按下面顺序阅读：准备上轮 token、forward 一步、只给活跃行采样、更新请求状态。若一行采到 EOS 或达到长度上限，下一轮就给它传占位 token，并把该行的新增 mask 设为 0。

## 11.8 finished mask

中心思想：如果一个 batch 有 4 条请求，最长请求还需 decode 8 轮，而其他三条很早就结束，固定 batch 仍然每轮发出 4 行输入。finished 行的 mask 为 0，能避免占位 token 被当作有效历史，但通常不能让模型自动跳过整行计算。

## 11.9 compact batch

中心思想：压缩 batch 意味着每轮只保留未完成请求，并按相同索引选择 cache 和 mask。Transformers v4.57.1 的 `Cache` 对象提供 `batch_select_indices(indices)`，可选择 cache 的 batch 行；普通 tensor 状态也要用同一组索引选择。

## 11.10 batch 顺序为什么重要

中心思想：在任何一次 forward 前，都要能从行号还原完整映射：

## 11.11 每个请求不同 max_new_tokens

中心思想：停止上限必须按每条请求的输出长度单独检查，而且包含 prefill 已生成的首 token。例如 A 的 `max_new_tokens=1`，它在 prefill 后已经达到上限；B 的上限为 5，则 B 还可以继续生成 4 个 token。

## 11.12 不同 sampling params

中心思想：固定 batch 中可能同时有 greedy 请求，也有 top-p 或 temperature 不同的请求。模型先给出每行 logits；之后要对每一行应用该 request 的参数，再采样。

## 11.13 固定 batch decode 的完整骨架

中心思想：下面把状态、占位输入和停止条件接起来。假设所有进入循环的请求已经由第十章完成 prefill，`RequestState` 已记录首 token；所有请求共用一个 sampler 设置。

## 11.14 更接近 engine 的循环

中心思想：生产引擎不会长期保留一组固定行。每轮 scheduler 会根据运行状态和可用 KV 空间，决定哪些请求继续执行、哪些请求结束、是否加入新请求。cache 的映射常由 block table 或类似结构维护，而不是 Python 里整块复制 `past_key_values`。

## 11.15 batched decode 和 continuous batching 的区别

中心思想：本章的固定 batched decode 是：一批请求已就位，按同一行顺序一起 decode；finished 行占位或在显式压缩时移除。

## 11.16 常见 bug

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 11.17 常见误区

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 11.18 面试追问

中心思想：面试官问“batched prefill 和 batched decode 的输入有什么不同”，先说 prefill 每行输入完整 prompt，decode 每行通常只输入上轮新生成的一个 token；两者都需要按行维护 request 与 KV cache 的对应关系。

## 11.19 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 11.20 本章小结

中心思想：Batched decode 每轮让多个请求各输入一个新 token，并从对应 logits 选出下一个 token。实现时要同时推进 request 状态、cache、mask、每行位置和输出；共享 cache 的 batch 行必须持续与 request ID 对齐。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
