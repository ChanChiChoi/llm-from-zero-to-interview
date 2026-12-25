# 第 10 章：实现 batched prefill 章节大纲

## 本章中心思想

上一章让一条请求先处理完整 prompt，再用 KV Cache 逐 token 生成。本章把入口扩展到多条请求：一次 forward 处理一批 prompt，为每行输入拿到首 token logits 和初始 cache。

## 小节中心思想与知识范围

## 10.0 本讲范围与资料

中心思想：本章从 Hugging Face Transformers v4.57.1 的 tokenizer、generation 与 cache 接口展开，限定为 decoder-only 模型、单设备、无截断的文本 prompt，以及一个静态 batch 的 prefill。

## 10.1 为什么需要 batched prefill

中心思想：如果 GPU 每次只处理一个 prompt，就要重复启动模型计算：

## 10.2 最小输入示例

中心思想：假设三条 prompt 经 tokenizer 后分别有 3、5、2 个 token：

## 10.3 padding_side：左 padding 还是右 padding

中心思想：右 padding 会把短 prompt 的空位放在末尾：

## 10.4 tokenizer 批量编码

中心思想：Hugging Face tokenizer 可以一次编码多条字符串、补齐到本批最长长度，并返回 PyTorch tensor：

## 10.5 Batched TokenizerWrapper

中心思想：下面的 wrapper 固定使用左 padding，并要求 tokenizer 有 pad token 或 EOS token。它返回 tokenizer 产生的真实 mask，不从 token ID 猜哪些位置是 padding。

## 10.6 修改 ModelWrapper 支持 attention_mask

中心思想：第九章的单请求 wrapper 处理一行输入。本章把 `input_ids` 和 mask 一起交给模型，并按 mask 计算每行的 `position_ids`。

## 10.7 实现 batched_prefill

中心思想：有了 tokenizer 和模型 wrapper 后，一次 prefill 的顺序是：批量编码、模型 forward、从每行拿到首 token logits、按行采样。

## 10.8 右 padding 下如何取最后真实位置

中心思想：如果改用右 padding，短序列的最后真实位置不一定在 `seq_len - 1`。对“只有左 padding 或只有右 padding、每行至少一个有效 token”的简单 batch，可以从 mask 找到每行最后一个 1 的位置：

## 10.9 Sampler 兼容 batch

中心思想：第八章的 sampler 输入是 `[batch, vocab]`，本章先通过最后位置选择把模型的 `[batch, seq_len, vocab]` logits 变成这个形状，所以不需要让 sampler 同时猜测两个接口：

## 10.10 生成每个请求的首 token

中心思想：`first_token_ids` 中每一行对应一个 prompt。假设 batch 行映射为 `[req-A, req-B, req-C]`，那返回的第 0 行 token 就只能追加到 `req-A`，不能因为请求完成顺序变化而按新的列表位置猜归属。

## 10.11 Request 对象如何保存 prefill 结果

中心思想：每个请求保存自身状态；整个 batch 的 cache 则由这批请求共同持有。教学对象可以这样分开：

## 10.12 past_key_values 的 batch 维度

中心思想：概念上，某一层的 cache 常可理解为：

## 10.13 padding 带来的浪费

中心思想：一批 prompt 的长度是 $L_1, L_2, \ldots, L_B$，补齐到最长长度 $L_{\max}$ 后，输入张量包含 $B L_{\max}$ 个位置；真实输入一共只有 $\sum_i L_i$ 个 token。

## 10.14 长 prompt、token budget 和 chunked prefill

中心思想：假设一轮计划最多处理 512 个真实 prompt token。队列里有长度 400 和 300 的请求时，二者不能同时完整放进这轮预算；scheduler 可以先选一个，或者根据系统策略将长 prompt 拆成多个 chunk。

## 10.15 最小完整代码骨架

中心思想：下面把前面讲过的入口串起来：保持请求顺序，获得一批输入，计算每行首 token logits，并让 sampler 返回同一顺序的首 token。它依赖本章前面定义的 wrapper 和第八章 sampler；不含请求队列、错误隔离或后续 decode。

## 10.16 和生产 engine 的差距

中心思想：这个版本回答的是“如何把一组 prompt 正确地放进一次 forward”。生产 engine 还要处理请求在计算过程中加入或结束、长度分桶、超长 prompt 切块、KV block 分配、请求取消、显存预算和不同请求的采样参数。

## 10.17 常见误区

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 10.18 面试追问

中心思想：面试官问“为什么要做 batched prefill”，先回答：把多条 prompt 组成 batch，一次 forward 得到每条请求的首 token logits 和初始 KV Cache，通常有机会提高整体吞吐；但要看排队、prompt 长度差异、显存与 TTFT。

## 10.19 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 10.20 本章小结

中心思想：Batched prefill 把多条 prompt 整理成一个 batch，一次 forward 得到每条请求的首 token logits 和初始 KV Cache。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
