# 第 38 章：KV Cache 迁移、共享和路由 章节大纲

## 本章中心思想

上一章沿着一条请求走过了 Prefill、KV handoff 和 Decode。本章把镜头拉近到交接的对象：Prefill 刚算出的 KV Cache，怎样让 Decode 正确、安全、及时地使用？

## 小节中心思想与知识范围

## 38.0 本讲范围与资料

中心思想：本章讲 KV Cache 的表示、大小估算、交接、复用和路由。主题重点是把 KV 看成带有模型语义和内存布局的运行状态，而不是一团可以随便搬的 bytes。

## 38.1 本章目标

中心思想：读完后，你应该能完成下面这些工作：

## 38.2 先回忆 KV Cache 是什么

中心思想：Transformer 每层处理 token 时，会为 attention 计算 Key 和 Value。模型接着生成下一个 token 时，先前 token 的 K/V 可以复用，不必每一步都把整段历史重新算一遍。

## 38.3 为什么 KV Cache 不是普通数据

中心思想：先和普通 API 请求对比。Router 通常可以把 prompt 文本和采样参数序列化为 JSON，再发给 worker。KV Cache 则是模型每层的张量状态，往往已经分配在 GPU 内存中，而且会被 Decode 的 attention kernel 持续读取。

## 38.4 KV Cache 大小估算

中心思想：在估算网络和显存之前，先看每个 token 留下多少状态。对普通的全注意力 Transformer，一层要保存 K 和 V 两组向量；所有层加起来，单 token KV 大小可以粗略估算为：

## 38.5 KV Cache 迁移的基本问题

中心思想：Prefill 算完后，团队需要把下面的问题都说清楚：

## 38.6 一个最小 KV Transfer 流程

中心思想：把一次交接拆成下面的动作：

## 38.7 Push 模式

中心思想：**Push** 描述的是源侧主动发起交接的控制语义。简化流程：

## 38.8 Pull 模式

中心思想：**Pull** 描述的是目标侧主动请求源数据。流程可以是：

## 38.9 Push 和 Pull 的本质区别

中心思想：Push/Pull 首先描述谁发起交接或读取。它们不等于网络读写原语，也不直接回答 KV 最后留在何处。

## 38.10 共享模式

中心思想：**共享**不是一个固定协议，而是“多方能访问同一份 KV 或同一个 KV 对象”的设计。先区分几种情况：

## 38.11 迁移模式和共享模式的区别

中心思想：可以把选择拆成两个独立问题：

## 38.12 Paged KV Cache 对迁移的影响

中心思想：一些 serving engine 使用 paged KV cache：把请求的 KV 划成 token blocks，再由 cache manager 将逻辑 block 映射到 GPU 上的物理位置。

## 38.13 Layout 兼容性

中心思想：Decode 要能按正确方式读到 K 和 V。两侧至少要对齐或有明确转换规则：

## 38.14 Tensor Parallel 下的 KV 迁移

中心思想：TP 把部分模型计算分布到多个 rank。KV 也可能按 KV heads 或其他实现规则分布在这些 rank 上。因此，传输目标不是一句“P 发给 D”，而是要明确每个源 rank 的状态该由哪个目标 rank 接收。

## 38.15 Decode 为什么要先预留 KV Blocks

中心思想：常见做法是在传输前为 Decode 侧准备目标 block。这样有三个直接好处：

## 38.16 KV Transfer Backend 做什么

中心思想：Transfer backend 负责让两侧把控制描述转成真实的数据移动或远端访问。它通常要处理：

## 38.17 Router 在 KV 迁移中的职责

中心思想：Router 不一定直接搬数据，但它或同等的协调组件需要知道本次请求的交接关系：

## 38.18 KV-aware Routing

中心思想：只看“哪个 D worker running requests 少”不够。Decode 可能正在等待 KV，或目标 GPU 的 KV 空间已经接近上限。

## 38.19 Prefix-aware Routing

中心思想：如果多个请求使用相同的 system prompt、模板或长文档前缀，已有 prefix KV 可以省掉重复 Prefill。Router 把请求送到持有更长匹配前缀的 P worker，可能减少输入阶段计算。

## 38.20 Prefix Cache 和 PD 分离的关系

中心思想：Prefill 侧命中 prefix cache，和 Decode 侧已经持有这份 KV，是两回事。

## 38.21 Recompute、Migrate、Remote Read 的取舍

中心思想：KV 不在目标 D 上时，系统通常在三条路线间做选择：

## 38.22 KV Cache 的生命周期

中心思想：每一份 KV 都需要清楚的创建、交接、引用和释放规则。单请求从 source 到 destination 的简化生命周期：

## 38.23 Reference Count

中心思想：多个请求可以共享同一段 prefix KV。用引用计数理解它很直观：

## 38.24 KV Eviction 策略

中心思想：KV 存储空间有限，缓存满时需要决定哪些**可淘汰**的 blocks 先回收。活跃请求正在使用、或 transfer 尚未完成的块应先被保护，不能单纯按“最旧”删除。

## 38.25 多级 KV Cache

中心思想：KV 可以放在不同层级：

## 38.26 KV Transfer 的性能指标

中心思想：不要只统计总 QPS。至少记录每次 handoff 的 payload、排队、实际传输和失败结果，并用 request ID 对齐 P、D 两侧日志。

## 38.27 KV Transfer 的常见瓶颈

中心思想：遇到 TTFT 变长时，先把中间路径拆开：

## 38.28 故障一：Prefill 成功但 Transfer 失败

中心思想：状态可能是：P 已经完成，source KV 还在，D 已预约空间，但 transfer 超时或失败。

## 38.29 故障二：Decode Reserved 后 Worker 崩溃

中心思想：D 崩溃后，进程内的预约信息通常不能直接当作可恢复状态。系统要在确认 worker 已退出或租约过期后，回收旧 reservation，再选新 D。

## 38.30 故障三：Decode 中途失败

中心思想：D 开始向用户输出后再崩溃，比 P 失败难恢复。client 已经看到部分 token，旧 D 上还有已经生成的 KV、sampling 状态和请求进度。

## 38.31 KV Metadata 不一致

中心思想：KV 内容可能在物理上成功传完，但源和目标对其含义理解不同。例如 model config、adapter、tokenizer 生成的 token IDs、RoPE 设置、dtype、KV layout 或 TP rank mapping 不同。

## 38.32 安全和多租户隔离

中心思想：Prefix cache 可以省掉重复 Prefill，但跨租户共享也可能让请求耗时暴露缓存是否命中。NVIDIA 的工程说明和 vLLM 安全文档都描述了这种 timing side-channel 风险。

## 38.33 KV 路由策略示例

中心思想：先筛掉不可能接单的 worker，再比较缓存和负载。这个顺序比给所有字段拍一个固定分数更容易验证。

## 38.34 什么时候不应该迁移 KV

中心思想：有时最好的选择是在入口就不做跨 worker handoff：

## 38.35 和 Chunked Prefill 的关系

中心思想：Chunked Prefill 把长 prompt 的计算切成多个小段，便于控制 scheduler 每步处理的工作量。它本身不表示 P 和 D 位于不同 worker，也不自动解决 KV 如何跨进程或跨节点交接。

## 38.36 面试官会怎么问

中心思想：**问题一：Prefill 的 KV 怎么交给 Decode？**

## 38.37 标准回答模板

中心思想：如果面试官问“PD 分离里的 KV Cache 迁移怎么设计”，可以这样回答：

## 38.38 小练习

中心思想：自查时重点问：我是否把逻辑 token/block 对应和本地 block ID 区分开？是否能说清 D 在什么条件下才可以使用 KV？失败后有没有防止旧 session 污染新请求？

## 38.39 本章总结

中心思想：KV Cache 是模型执行产生的运行状态，大小随层数、KV heads、维度、数据类型和 token 数变化。标准注意力公式可以做早期估算，但 paged blocks、TP 切分、特殊 attention 和实际 buffer 会改变真实资源占用。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
