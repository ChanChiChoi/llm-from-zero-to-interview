# 第 20 章：FlashAttention、PagedAttention 与 Attention Kernel 优化 章节大纲

## 本章中心思想

一家支持助手服务同时处理很多请求：有的用户提交 30K token 的长文档，有的只问一句短问题；请求会逐 token 生成，许多请求还共用同一段系统提示词。显存里既要保存模型计算过程，也要保存每条会话逐渐变长的 KV。

## 小节中心思想与知识范围

## 20.1 先按请求所处阶段判断瓶颈

中心思想：大模型服务可以先分成两个阶段：

## 20.2 FlashAttention：让中间结果少走一趟显存

中心思想：GPU 的高带宽显存（HBM）容量大，适合放模型和大量 token 状态；寄存器、shared memory 等片上空间更靠近计算单元、速度更快，但容量小。attention 的中间 score 矩阵和 softmax 后的权重矩阵可能很大。

## 20.3 从 FlashAttention 到 Flash-Decoding：让 GPU 有足够的工作可做

中心思想：FlashAttention 最初解决 HBM 中间结果的搬运问题。后来研究者继续看 GPU 的工作分配：如果一组 query 行太少，很多计算单元可能空着；warp 之间传数据也会占用资源。

## 20.4 PagedAttention：block table 把逻辑位置接到物理显存

中心思想：一条请求的 KV 会随着生成逐渐变长。若服务一开始就给请求预留它可能达到的最大长度，大量显存会长时间空着；不同请求长度不一，还会形成难以利用的碎片。

## 20.5 Prefix sharing：共享只读前缀，分支写入时复制

中心思想：许多请求会使用同一段 system prompt，或者一个用户请求会生成多个候选答案。若这些请求确实得到相同的前缀 token 和 KV 状态，就可以让它们的 block table 暂时指向同一批只读物理 block，而不是为每个分支复制整段前缀。

## 20.6 组合与验证：kernel 快不等于服务整体更好

中心思想：这几种方法可以作用在同一服务的不同阶段：prefill 可能用 FlashAttention 减少中间张量往返；长历史、小 batch 的 decode 可以用 Flash-Decoding 增加 K/V 维并行；会话 KV 用 PagedAttention 按 block 分配，重复 prompt 再尝试安全共享。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
