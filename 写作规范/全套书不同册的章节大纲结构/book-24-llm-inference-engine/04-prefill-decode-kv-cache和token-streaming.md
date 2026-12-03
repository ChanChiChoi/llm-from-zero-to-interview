# 第 4 章 Prefill、Decode、KV Cache 和 Token Streaming

## 中心思想与范围

所以，本章的目标是让你能用公式和最小代码解释：为什么长 prompt 拉高 TTFT，为什么 decode 影响 TPOT，为什么 KV cache 会卡住并发，以及为什么 streaming 必须和资源清理绑定。

## 结构与知识范围

### 4.0 本讲范围与资料

所以，本章的目标是让你能用公式和最小代码解释：为什么长 prompt 拉高 TTFT，为什么 decode 影响 TPOT，为什么 KV cache 会卡住并发，以及为什么 streaming 必须和资源清理绑定。

### 4.1 为什么这四个概念最重要

大模型推理看起来像一次 `generate()` 调用，但内部不是一次性计算完整答案。

### 4.2 Prefill 是什么

如果用户输入了 2000 个 token，模型需要先对这 2000 个 token 做一次前向计算，得到每一层的 KV Cache，并产生下一个 token 的 logits。

### 4.3 Prefill 的计算特点

从资源角度看，prefill 更偏 compute-bound，也就是更依赖 GPU 计算能力。当然这不是绝对的，长上下文、注意力实现和 cache 写入也会带来内存压力。

### 4.4 Decode 是什么

prefill 之后，模型已经有了 prompt 的 KV Cache。此后每一轮只输入上一个 token，并读取历史 KV Cache，生成下一个 token。

### 4.5 Decode 的资源特点

Decode 常被认为更偏 memory-bound，因为模型需要不断读取历史 KV Cache。上下文越长，KV Cache 越大，读取压力越明显。

### 4.6 Prefill 和 Decode 的差异

例如，一个长 prompt prefill 可能占用大量计算资源，导致正在 decode 的请求输出卡顿。反过来，如果系统一直优先 decode，新请求的 TTFT 又会变差。

### 4.7 KV Cache 是什么

Transformer 自注意力中，每个 token 会产生 key 和 value。生成下一个 token 时，模型需要关注历史 token。

### 4.8 KV Cache 为什么占显存

KV Cache 保存的是每层、每个历史 token、每个 attention head 的 key/value。

### 4.9 KV Cache 管理的难点

vLLM 的 PagedAttention 就是为了解决 KV Cache 连续分配和碎片问题。它把 KV Cache 分成块，类似操作系统里的分页内存，让请求的逻辑 token 序列可以映射到非连续物理块。

### 4.10 Token Streaming 是什么

对用户体验来说，streaming 非常重要。哪怕总耗时一样，如果用户能很快看到第一个 token，并持续看到内容增长，就会感觉系统更快。

### 4.11 Streaming 的工程细节

如果客户端中途断开，engine 必须把请求标记为 aborted，并释放 KV Cache。否则看起来用户已经走了，GPU 还在继续为这个请求生成。

### 4.12 四者如何串起来

可以看到，KV Cache 贯穿 prefill 和 decode，streaming 则把 decode 结果及时暴露给客户端。

### 4.13 对 Scheduler 的影响

Scheduler 必须理解这些阶段，否则无法做出合理决策。

### 4.14 常见性能现象解释

现象一：prompt 变长后，首 token 明显变慢。

### 4.15 常见误区

没有 KV Cache，自回归推理成本会非常高；KV Cache 管理不好，高并发 serving 会很快遇到显存瓶颈。

### 4.16 面试追问

本节集中追问“Prefill 和 Decode 的区别是什么”、“为什么 Prefill 主要影响 TTFT，Decode 主要影响 TPOT”、“KV Cache 为什么能加速自回归生成”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 4.17 小练习

本节围绕“Prefill、Decode、KV Cache 和 Token Streaming”安排请求流程图、场景推演、核心逻辑伪代码、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 4.18 本章小结

Prefill 处理输入 prompt，决定首 token 等待；Decode 逐 token 生成，决定持续输出速度；KV Cache 复用历史 key/value，决定显存和并发边界；Token Streaming 把生成结果增量返回给用户，决定感知体验和连接生命周期。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
