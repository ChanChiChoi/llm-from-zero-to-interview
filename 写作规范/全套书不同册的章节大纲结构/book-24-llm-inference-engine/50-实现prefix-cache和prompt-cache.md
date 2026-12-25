# 第 50 章：实现 prefix cache 和 prompt cache 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 50.0 本讲范围与资料

中心思想：上一章已经把 KV cache 放进了 block pool：请求不再要求一整段连续显存，而是通过 block table 找到自己使用的 KV blocks。

## 50.1 本章目标

中心思想：读完本章，你应该能做到这些事：

## 50.2 先划清边界：prompt cache vs prefix cache

中心思想：先看一个真实任务：一个问答服务每次都附带同一份产品手册，用户问题各不相同。模型此前已经读过手册的 token，但新请求仍要把整份手册重新 prefill。若引擎能复用这段手册对应的 KV，新请求只需处理新的问题部分。

## 50.3 为什么必须建立在 paged KV cache 上

中心思想：Paged KV cache 已经把每个请求使用的缓存拆成固定大小的物理 blocks，并用 block table 描述逻辑顺序。这个结构正好能表达“两个请求共用开头的几个 blocks，后面各用自己的 blocks”。

## 50.4 第一版范围

中心思想：为了先把主要机制讲明白，第一版做以下约束：

## 50.5 最小数据结构

中心思想：实现前先把“数据放在哪里、谁在引用、怎样找到”分清楚。

## 50.6 ref count 的含义

中心思想：加入 prefix cache 后，block 可能同时被活动请求使用，并被 cache 留作以后复用。教学版把这两种占用都算作 block 的引用：

## 50.7 block hash 包含什么

中心思想：不能只用“当前这一块里有哪些 token”作为 key。Transformer 中某个 token 的 KV 还受它之前上下文的影响。同样的 token block 放在不同前缀后面，计算出的 KV 可能不同。

## 50.8 只缓存 full blocks

中心思想：第一版只让已经填满的 block 进入 cache。假设 block size 是 4，当前前缀有 6 个 token：

## 50.9 把 prompt 切成 full blocks

中心思想：查找前，先把已经完成 tokenization 的 prompt token IDs 按 block size 切分。不要拿原始字符串切词，也不要拿字符长度估算 KV blocks。

## 50.10 查找最长命中 prefix

中心思想：新请求到达后，从 prompt 的第一个完整 block 开始，按顺序生成 key 并查询 cache index：

## 50.11 cache hit 后如何初始化 request

中心思想：继续使用“12-token 手册 + 一个问题 token”的例子。三个手册 blocks 已经缓存，请求 B 的问题是新内容：

## 50.12 只 prefill suffix

中心思想：Cache hit 省掉的是已命中前缀的重复前向计算，不是让后缀脱离前缀独立运行。

## 50.13 prefill suffix 前还要分配 blocks

中心思想：命中 12 个 token，并不表示剩余 5 个 token 不需要 KV 空间。继续执行前仍要为 suffix 和后续生成准备 block capacity。

## 50.14 什么时候把 block 加入 cache

中心思想：不能在“已经知道这块将来可能被复用”时提前登记。Cache entry 必须指向完整、已计算、可被后续请求安全读取的 KV block。

## 50.15 register_cached_block

中心思想：把登记过程理解成给一块已经算完的 KV 建立可查找的名字：

## 50.16 request 结束时如何释放

中心思想：请求正常结束、用户取消、超时或执行异常时，都要释放它在 request block table 上的活动引用。

## 50.17 cache eviction 第一版怎么做

中心思想：Cache 保留越多，未来命中的机会可能越高，但可用 block 也越少。第一版可以在空闲 blocks 低于水位时，从“只有 cache 引用、没有活动请求引用”的条目中按 LRU 淘汰：

## 50.18 prefix cache 对 scheduler 的影响

中心思想：Scheduler 要区分“这条请求有多长”和“这一步需要新计算多少 token”。

## 50.19 cache hit 后的状态机

中心思想：Cache hit 不会创建一条绕过正常生成流程的“捷径请求”。它只改变新请求从哪个 token position 开始 prefill，以及 request block table 的初始内容。

## 50.20 BatchBuilder 需要注意什么

中心思想：BatchBuilder 收到一个有 cache hit 的请求时，要同时处理“哪些 KV 已存在”和“哪些 token 本轮需要计算”。

## 50.21 OutputProcessor 需要注意什么

中心思想：Prefix cache 命中后，不会直接产生回答文本。命中项只有输入前缀对应的 KV，不包含某个请求的新问题答案，也不包含新请求应返回给客户端的 stream 事件。

## 50.22 全 prompt 命中怎么办

中心思想：如果 prompt 的所有 token 都能在 cache 中找到，容易产生一个问题：KV blocks 已有，为什么还要运行模型？

## 50.23 和 result cache 不一样

中心思想：两个系统的缓存命中，看起来都是“快了”，但命中后做的事情不同。

## 50.24 cache salt 和租户隔离

中心思想：共享 cache 可以让多个租户共用相同的公开 system prompt，但也会让缓存命中/未命中的执行时间有所差别。在允许用户构造探测请求并观察延迟的服务中，这种差异可能泄漏某条前缀是否刚被其他租户使用。

## 50.25 LoRA 和模型版本

中心思想：KV 是模型对具体上下文计算出的状态。相同 token IDs 换了权重或 LoRA adapter，得到的 KV 可能不同。因此，模型 revision 和 adapter identity 必须属于 cache namespace；模型热更新或 LoRA 版本切换时，应使用新命名空间或明确清理不兼容条目。

## 50.26 多模态输入

中心思想：多模态模型的文本中可能只有一个图片占位符，但真正进入模型的是图片处理后的一组视觉表示。两张不同图片可以对应同样的占位 token；如果 key 只包含文本 token IDs，就可能把图片 A 的 KV 错配给图片 B。

## 50.27 日志设计

中心思想：日志是用来回答“请求到底命中了多少、从哪里开始重算、为什么没有命中”，不是为了打印整个用户 prompt。可以记录：

## 50.28 指标设计

中心思想：只看“请求命中率”不够。一条请求命中一个 block 与另一条请求命中几百个 blocks，在请求命中率统计里可能都只算一次。

## 50.29 压测场景一：固定 system prompt

中心思想：先验证最简单的情况：每个请求都带相同的 system prompt，只改变最后的用户问题。

## 50.30 压测场景二：长文档多问题

中心思想：继续沿用本章开头的产品手册：多个请求读取同一份长文档，但问题不同。文档放在 prompt 前部，用户问题放在后部。这样每个请求的文档前缀可以命中，变化的提问部分仍由模型各自处理。

## 50.31 压测场景三：低复用随机 prompt

中心思想：再用随机生成、几乎没有共同前缀的 prompts 做对照。这个场景用来观察 cache lookup、hash、引用更新和淘汰管理的代价。

## 50.32 常见 bug

中心思想：排查 cache bug 时，先打印一条合成请求的 token IDs、block 边界、parent key 链和请求 block table。确认顺序和拥有关系后，再看性能数据。

## 50.33 面试高频问题

中心思想：**问：Prefix cache 到底缓存了什么？**

## 50.34 标准回答模板

中心思想：可以用“场景—身份—查找—状态—取舍”组织回答：

## 50.35 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 50.36 本章总结

中心思想：Prefix cache 是建在 KV cache 之上的精确状态复用：它让新请求共享已经算过的前缀 blocks，减少重复 prefill；它不理解语义，也不保存最终答案。

## 50.37 研究证据记录

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
