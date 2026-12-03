# 第 61 章 MTP：多 token 预测如何成为推测解码候选

## 中心思想与范围

本章区分三件事：训练时的未来 token 预测目标、模型中提供候选的预测头，以及 serving runtime 中的 draft/verify/commit 流程。MTP 可以是候选来源，但名称本身不说明头的结构、候选数、采样算法或缓存布局。

## 结构与知识范围

### 61.0 本章范围与证据

本章区分三件事：训练时的未来 token 预测目标、模型中提供候选的预测头，以及 serving runtime 中的 draft/verify/commit 流程。MTP 可以是候选来源，但名称本身不说明头的结构、候选数、采样算法或缓存布局。

### 61.1 自回归 decode 的串行依赖

decoder-only 模型在生成阶段通常根据当前上下文预测下一个 token，再把该 token 放入下一步上下文。输出越长，target model 就要重复执行越多轮；KV cache 能复用历史 K/V，但不会消除 token 间的因果依赖。

### 61.2 MTP 的训练目标

其中 K 是预测距离数，λ_k 是各位置的权重。具体实现可以改变 head 参数共享方式、hidden 变换、mask 和 loss normalization。

### 61.3 训练目标不等于 serving 算法

训练 loss 下降说明模型在训练目标上改善，不能单独证明服务时连续候选更容易被 target 接受。Serving 还需要定义候选从哪里生成、target 如何验证、拒绝时如何采样、临时状态如何回滚，以及输出事件何时对客户端可见。

### 61.4 一轮候选验证与提交

设候选为 A B C D，target 接受 A B，在 C 处拒绝。正式输出只包含已接受前缀和按该算法规则产生的后续 token。

### 61.5 Greedy 与随机采样的正确性

Greedy 路径可以按 target 在各验证位置的选择判断候选是否匹配。随机采样还要遵循相应 speculative sampling 的接受/拒绝规则；若拒绝时直接改用任意 token 或 target argmax，通常会改变目标分布。

### 61.6 KV、grammar、stream 和 usage 的提交边界

候选和正式输出要有不同的状态所有者。只有 committed prefix 可以推进正式 KV、grammar/parser 状态、usage、finish reason 和用户可见 stream。

### 61.7 接受长度与成本估算

令 A 表示一轮中被接受的 draft token 数。对于常见线性验证路径，一轮还可能由 target 产生一个后续 token，因此平均推进量可近似为 E[A]+1；不同算法对 bonus token 和接受长度的计数可能不同，报告必须写清定义。

### 61.8 Scheduler 与候选窗口

候选窗口越大，潜在推进量越高，临时 KV、验证工作区和调度成本也可能增加。scheduler 可以根据接受长度、队列等待、请求优先级和内存余量调整窗口或关闭候选路径；不要只按最近一次 acceptance 放大窗口，以免短期抖动造成资源振荡。

### 61.9 与模型、tokenizer 和模板的兼容

候选头需要与 base checkpoint 的 hidden 维度、层布局、position 语义、dtype/quantization 和并行配置匹配。tokenizer、特殊 token 与 chat template 也必须一致，否则候选 token id 可能对应不同语义。

### 61.10 Benchmark 应报告什么

在 target-only baseline 与 MTP 路径之间固定模型、模板、sampling、硬件、并发和请求分布。至少报告接受长度直方图、target calls、candidate/verify 时间、TTFT、TPOT/ITL 的定义、p50/p95/p99、峰值显存、fallback 比例和输出正确性。

### 61.11 失败处理与回退

需要覆盖候选全部被拒绝、target 超时、临时 KV 不足、grammar 不兼容、客户端取消和 artifact 不匹配。回退动作发生在提交或回滚边界：保留已提交 token，释放临时状态，后续请求走 target-only，并在 trace 中记录原因。

### 61.12 面试回答与练习

回答“MTP 是什么”时，先区分未来 token 的训练目标与服务端候选路径；再沿 propose、target verify、接受/拒绝、提交 KV/stream 和回退解释；最后说明接受长度、额外计算、显存和 workload 如何共同决定收益。

### 61.13 本章小结

MTP 为未来 token 提供预测信号，serving runtime 仍需由 target 验证候选并只提交确认前缀。训练目标、模型 artifact、采样正确性、状态事务和端到端性能是相关但不同的证据层；任何收益都要在固定版本和目标 workload 上测量。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-speculation-and-protocol-evidence-2026-12-02.md)。
