# 第 38 章：KV Cache 迁移、共享和路由

上一章沿着一条请求走过了 Prefill、KV handoff 和 Decode。本章把镜头拉近到交接的对象：Prefill 刚算出的 KV Cache，怎样让 Decode 正确、安全、及时地使用？

先记住一个具体场景：Prefill worker 已经算完一段长 prompt，KV 留在它自己的 GPU 上；Decode worker 想接着生成答案。现在要决定把数据复制过去、让 Decode 从源端读取，还是先放进共享的 KV 服务。每种选择都会改变网络流量、显存占用、请求状态和失败后的清理方式。

读完本章，你不只要会说“用 RDMA 传 KV”，还要能估算数据量、判断两侧能否解释同一份 KV、选择交接路径，并设计失败恢复和观测。

## 38.0 本讲范围与资料

本章讲 KV Cache 的表示、大小估算、交接、复用和路由。主题重点是把 KV 看成带有模型语义和内存布局的运行状态，而不是一团可以随便搬的 bytes。

资料核验日期：2026-12-09。正文引用的官方文档包含滚动分支和特定 release，实际部署要按选定版本复核。

- [PagedAttention 论文](https://arxiv.org/abs/2309.06180)解释 KV block、非连续内存和跨请求复用的设计。
- [TensorRT-LLM KV Cache 文档](https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html#kv-cache)对比连续与分页 KV cache，并说明窗口缓存等实现边界。
- [TensorRT-LLM KV 传输实现说明](https://nvidia.github.io/TensorRT-LLM/1.4.0rc2/developer-guide/kv-transfer.html)展示一个版本中的控制面、数据面、page table、rank mapping 和限制。
- [vLLM prefix caching 设计文档](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md)解释 block hash、引用计数及缓存隔离。
- [vLLM NIXL connector 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md)提供一个具体 connector 的布局、失败策略和传输指标示例。
- [SGLang Router 文档](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md)说明当前版本中 cache-aware 和负载感知路由的实现边界。
- [Mooncake 论文](https://www.usenix.org/conference/fast25/presentation/qin)和[工程文档](https://github.com/kvcache-ai/Mooncake)展示 KV 中心化缓存与传输系统的一个实际设计。

这些资料能支持各自明确写出的设计或实现事实，不能证明某一种架构对所有模型和集群都更快。本章的算例是教学估算，未在本项目硬件上测量。

## 38.1 本章目标

读完后，你应该能完成下面这些工作：

1. 解释 KV Cache 存了什么，为什么不能只把它当成普通 RPC 消息。
2. 对标准 Transformer 全注意力模型做一个粗略的 KV 大小估算，并指出它何时会失准。
3. 区分数据复制、源端读取和缓存复用这些不同设计。
4. 说明分页 block、KV layout 和 TP rank mapping 会怎样影响交接。
5. 设计一个从预约、传输确认到失败清理的最小流程。
6. 根据 prefix 命中、队列和传输成本判断如何路由。
7. 面试中讲清“怎样把 Prefill 的 KV 交给 Decode，以及这件事有什么代价”。

## 38.2 先回忆 KV Cache 是什么

Transformer 每层处理 token 时，会为 attention 计算 Key 和 Value。模型接着生成下一个 token 时，先前 token 的 K/V 可以复用，不必每一步都把整段历史重新算一遍。

简化地看：

~~~text
prompt tokens
  -> 每层计算 K 和 V
  -> 暂存这些中间结果
  -> 后续 decode 反复读取已有 K/V
  -> 新 token 到来后继续追加状态
~~~

这份按层保存的中间状态就是 KV Cache。在统一 serving engine 中，Prefill 写入它，Decode 通常由同一个 engine 读取和追加。

PD 分离后，Prefill 和 Decode 在不同 worker 上工作：

~~~text
Prefill worker: 生成 prompt 对应的 KV
Decode worker: 需要这些 KV 才能继续生成
~~~

于是系统要在两侧之间建立数据交接，或让 Decode 能访问另一处保存的 KV。

## 38.3 为什么 KV Cache 不是普通数据

先和普通 API 请求对比。Router 通常可以把 prompt 文本和采样参数序列化为 JSON，再发给 worker。KV Cache 则是模型每层的张量状态，往往已经分配在 GPU 内存中，而且会被 Decode 的 attention kernel 持续读取。

这会带来几类约束：

- **数据量**：长 prompt 会产生大量 K/V，搬运本身需要时间。
- **含义**：KV 来自具体的模型执行，模型、adapter、输入 token 和位置配置都会影响它。
- **布局**：dtype、维度顺序、block 分配和并行切分决定接收方怎样读它。
- **所有权**：传输完成前源端不能过早释放；接收方也不能把未完成的数据当作可用 KV。
- **生命周期**：请求结束、取消、重试和缓存淘汰都要回收引用和内存。

所以不能只问“数据传到了吗”，还要问“Decode 能按同一种约定解释它吗”“现在由谁持有”“失败后谁释放”。

## 38.4 KV Cache 大小估算

在估算网络和显存之前，先看每个 token 留下多少状态。对普通的全注意力 Transformer，一层要保存 K 和 V 两组向量；所有层加起来，单 token KV 大小可以粗略估算为：

~~~math
\mathrm{KV\ bytes\ per\ token}
\approx
2 \times L \times H_{\mathrm{KV}} \times D_{\mathrm{head}} \times B_{\mathrm{dtype}}
~~~

其中，$L$ 是层数，$H_{\mathrm{KV}}$ 是 KV heads 数，$D_{\mathrm{head}}$ 是每个 head 的维度，$B_{\mathrm{dtype}}$ 是每个元素占用的字节数，前面的 $2$ 对应 K 和 V。这个估算连接到每层 KV 张量的形状；具体实现可能按 block、rank 或特殊 attention 形式组织。

看一个教学算例：假设有 32 层、32 个 KV heads、每个 head 维度 128，KV 用 FP16（每个数 2 bytes）。

~~~math
2 \times 32 \times 32 \times 128 \times 2
= 524{,}288\ \mathrm{bytes}
= 512\ \mathrm{KiB/token}
~~~

如果 prompt 是 4,000 tokens，粗略状态量约为：

~~~math
512\ \mathrm{KiB} \times 4{,}000
\approx 2.0\ \mathrm{GB}
\approx 1.95\ \mathrm{GiB}
~~~

这只是便于估算的模型，不是启动参数或实测占用。MHA、GQA 和 MQA 的 KV heads 数不同；TP 可能在 rank 间切分或复制 KV heads；KV 量化会改变字节数；滑动窗口、MLA、混合 attention 或非 Transformer 状态不能直接照套这条式子。分页、对齐、传输描述符和临时 buffer 也会增加实际占用。TensorRT-LLM 文档明确区分连续与 paged cache，并描述 cyclic/window cache；计算容量前要核对模型架构和目标引擎的实现。[TensorRT-LLM KV Cache 文档](https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html#kv-cache)

工程估算至少分成三步：

1. 用模型配置、上下文长度和 KV dtype 得到单请求的原始状态量。
2. 根据并行切分、分页、临时副本和保留策略估算单 GPU 或单节点要占多少。
3. 用真实 transfer 指标核对 payload、排队、布局转换和网络成本。

算出来的 payload 除以链路标称带宽，只是理想下限，不是请求的实际迁移时间。

## 38.5 KV Cache 迁移的基本问题

Prefill 算完后，团队需要把下面的问题都说清楚：

1. 源 KV 仍由哪个 worker 持有？
2. 目标 Decode worker 是否存在、是否兼容、是否有容量？
3. 源 KV 的逻辑 token 范围怎样对应目标侧的存储位置？
4. 两侧的模型状态和内存布局是否可以直接交接，还是要转换？
5. 谁发起数据移动，谁确认全部数据已经可读？
6. 传输部分失败或超时后，旧会话如何作废？
7. 什么时候可以释放源 KV、目标 reservation 和传输资源？
8. 如果同一 prefix 被多个请求使用，谁负责保留和淘汰？

这些问题分别涉及控制面、数据面、内存管理、路由和故障恢复。一个 transfer API 只解决其中一部分。

## 38.6 一个最小 KV Transfer 流程

把一次交接拆成下面的动作：

~~~text
Prefill 完成 prompt 计算
  -> 系统定位可用的 Decode worker
  -> 目标侧确认可接收容量并准备目标 KV 空间
  -> 双方交换或查询本次 handoff metadata
  -> transfer backend 搬运/映射 KV
  -> Decode 确认所有必要 KV 已经 ready
  -> Decode 开始生成
  -> 各组件按所有权约定释放旧资源
~~~

不少实现会在数据传输前为 Decode 准备目标 block：这样可以在搬运前确认容量，并知道目的位置。但“必须在 Prefill 开始前预留”不是普遍规则。有的系统更早预留，有的先算完 Prefill 再尝试分配；前者会让长 Prefill 占住 D 容量，后者可能让 P 算完后等 D。SGLang 当前文档就提供不同的 Decode allocation policy，vLLM connector 也有自己的 admission 和 load 约定。[SGLang PD 文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx#decode-allocation-policy)

最重要的安全条件是：只有在 handoff 已完成并且目标状态可读后，D 才能把请求放进生成循环。预约时机可以不同，“未确认的部分 KV 不能当作完整 KV 使用”不应含糊。

## 38.7 Push 模式

**Push** 描述的是源侧主动发起交接的控制语义。简化流程：

~~~text
系统选定 P 和 D
  -> D 提供或登记可接收位置
  -> P 算出 KV 并启动发送
  -> D 收到完成通知并确认可读
~~~

Push 的好处是 P 算完后可以主动推进流程；系统也容易把“谁把数据交给谁”画进时序图。代价是 P 必须能定位目标、拿到必要描述信息，并处理目标失效或重试。

这里的 push 不代表底层一定是源 GPU 执行 write。目标端可以提供内存描述符，源端调用传输引擎；具体由哪个 CPU 或设备发出 DMA 操作，要看 connector。TensorRT-LLM 的一个 NIXL 实现就是控制消息和数据写入分开，并由 context 侧提交传输；这是特定版本的实现示例，不应当成 push 的唯一定义。[TensorRT-LLM KV 传输实现说明](https://nvidia.github.io/TensorRT-LLM/1.4.0rc2/developer-guide/kv-transfer.html#workflow)

## 38.8 Pull 模式

**Pull** 描述的是目标侧主动请求源数据。流程可以是：

~~~text
P 算出 KV 并发布本次源数据的可发现信息
  -> D 确认本地容量和目标位置
  -> D 或其 connector 请求读取指定源 KV
  -> 传输完成后 D 校验并标记 ready
~~~

Pull 让 D 可以结合自己的容量安排读取时机。代价是 P 必须把源 KV 保留到所有必要读取完成；系统还要管理源端过期、目标重试以及读取权限。

不要把 pull 简化成“D 一定把所有数据复制过来”。D 可能从源端读取后落到本地，也可能按块从远端读取，或者通过远端 KV 服务读取后再提升到本地。实际使用哪种，要看数据面和 KV 生命周期。

## 38.9 Push 和 Pull 的本质区别

Push/Pull 首先描述谁发起交接或读取。它们不等于网络读写原语，也不直接回答 KV 最后留在何处。

| 维度 | Push 语义 | Pull 语义 |
| --- | --- | --- |
| 控制动作由谁启动 | 源侧或协调层推进发送 | 目标侧请求源数据 |
| 目标信息何时要准备 | 传输前须有可识别的目的地 | 读取前须有可识别的源和目标范围 |
| 源数据保留压力 | 传输完成确认前需保留 | 可能要等目标读取完再释放 |
| 主要排错方向 | 目标失效、发送状态、完成通知 | 源数据过期、读取权限、目标读取进度 |

同一种 pull 控制流程可以由 RDMA write、RDMA read、GPU copy 或其他 backend 组合实现。反过来，控制面表现为 push，也可能由接收侧操作底层内存。面试回答先讲谁触发、状态由谁持有，再讲具体传输 API。

## 38.10 共享模式

**共享**不是一个固定协议，而是“多方能访问同一份 KV 或同一个 KV 对象”的设计。先区分几种情况：

| 方式 | 实际发生的事 | 典型代价 |
| --- | --- | --- |
| 同机设备访问 | 一个 GPU 上的数据由另一个设备/进程访问 | 受设备拓扑、注册和框架能力限制 |
| 远端按需读取 | KV 留在源端或远端内存，D 在需要时读取 | 每步 attention 可能持续付网络延迟 |
| 共享 KV 服务 | KV 存在独立的缓存/存储服务，P 和 D 通过接口读写 | 多一层调度、生命周期和故障管理 |
| 缓存复用 | 多个请求引用匹配的 prefix blocks | 要处理引用、隔离和淘汰 |

“少复制”不等于“零成本”。如果 Decode 每个 token 都要访问远端 KV，网络路径可能影响 TPOT；如果先把一份副本迁进本地 GPU，开始时多花传输时间，但后续读取更稳定。

## 38.11 迁移模式和共享模式的区别

可以把选择拆成两个独立问题：

1. **数据在哪里保存？** 源端、D 本地、共享服务，还是多级存储。
2. **数据如何到达使用点？** 提前复制、按需读取、引用共享，或命中已有缓存。

例如，远端 KV 服务可以先被 D pull 并复制到本地；同机共享内存也可能随后被复制。把所有实现硬分为“迁移”或“共享”会遮住这些组合。

工程比较看的是访问路径：

- Prefill 结束后是否先搬完整 prompt KV？
- Decode 的每个步骤读本地 GPU 还是远端？
- 如果重用 prefix，哪些 blocks 可以直接引用，哪些需要新传？
- 远端副本或本地副本由谁淘汰？

《PagedAttention》描述了 block-level KV 分配与复用；Mooncake 则展示 KV cache pool、远端读取/加载、复制和调度如何组合。这些是不同系统方案，不是同一个 API 的两个开关。[PagedAttention 论文](https://arxiv.org/abs/2309.06180) [Mooncake 论文](https://www.usenix.org/conference/fast25/presentation/qin)

## 38.12 Paged KV Cache 对迁移的影响

一些 serving engine 使用 paged KV cache：把请求的 KV 划成 token blocks，再由 cache manager 将逻辑 block 映射到 GPU 上的物理位置。这样可以按需分配和复用，不必为每个最大长度请求提前留一段连续内存。[PagedAttention 论文](https://arxiv.org/abs/2309.06180)

迁移时要注意一个关键事实：**block ID 通常只在本地 allocator 中有意义**。源 worker 上的 block 17，不会自动等于目标 worker 的 block 17。

交接至少要把逻辑 token 范围对应起来：

~~~text
prompt tokens 0..N
  source logical block 0 -> source local block 41
  source logical block 1 -> source local block 12
  target logical block 0 -> target local block 88
  target logical block 1 -> target local block 90
~~~

因此需要传递或计算的不是裸 source block ID，而是经验证的映射、页表/描述符或 connector 能解释的 opaque handle。目标侧的分配方式、block size 或 layout 不同，可能要求重排或转换。

## 38.13 Layout 兼容性

Decode 要能按正确方式读到 K 和 V。两侧至少要对齐或有明确转换规则：

- 模型结构和 attention 类型。
- KV dtype 与量化 scale。
- KV heads、head dimension 和 rank 切分。
- 内存维度顺序、block size 和对齐方式。
- 位置编码及 prompt token 序列。
- adapter 或其他会改变模型执行的配置。
- connector 和 KV descriptor 的协议版本。

例如，一个 worker 以 head-major layout 保存，另一个 worker 的 kernel 期待 token-major layout。shape 可能看起来相近，但每个数对应的 token、head 或层不同。把 bytes 复制到位并不能保证解释正确。

系统可以选择同 layout 直接传，也可以支持经过验证的 layout mapper。vLLM NIXL 当前文档把部分异构 KV layout 能力标为 experimental；TensorRT-LLM 的公开实现则通过 page table 和 layout mapper 处理具体转换。具体兼容范围要按框架版本查，不能只比较 TP 数量。[vLLM NIXL 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md#experimental-feature) [TensorRT-LLM KV 传输说明](https://nvidia.github.io/TensorRT-LLM/1.4.0rc2/developer-guide/kv-transfer.html#supporting-a-new-cache-layout)

## 38.14 Tensor Parallel 下的 KV 迁移

TP 把部分模型计算分布到多个 rank。KV 也可能按 KV heads 或其他实现规则分布在这些 rank 上。因此，传输目标不是一句“P 发给 D”，而是要明确每个源 rank 的状态该由哪个目标 rank 接收。

若 P、D 的模型配置、并行拓扑和布局完全匹配，rank 对应可能比较直接；仍应由 connector 的映射规则确认。若 P 和 D 的 TP/PP/DP 结构不同，就可能需要：

- 一个源 rank 对多个目标 rank 分发。
- 多个源 rank 合并后写入一个目标 rank。
- 先 gather，再重排或 scatter。
- 不同 attention 模块采用不同映射。

这会增加额外的计算、复制和控制消息。某些框架支持特定异构组合，另一些组合会拒绝启动。面试时不要说“TP 一样就一定对”或“TP 不一样就一定不支持”，要说需核对 head/rank mapping 与 connector 支持范围。

## 38.15 Decode 为什么要先预留 KV Blocks

常见做法是在传输前为 Decode 侧准备目标 block。这样有三个直接好处：

1. **先做容量检查**：确认目标有能力接下这段 KV，避免传到一半才发现空间不足。
2. **准备目标位置**：传输引擎需要能识别数据写入或落入的位置。
3. **避免并发过量接纳**：多个请求同时到达时，预约让资源占用可计数。

不过，预留时机有权衡。提前预约会让 D 的容量被还在算 prompt 的请求占住；晚预约能少占资源，但 P 可能算完后等 D。也有引擎在 decode 时逐步追加新 token 的 KV，不会一开始就为最大输出长度锁死所有空间。

因此实际问题不是“为什么每个系统都必须先预留”，而是“系统在哪个阶段做 admission，预约多大，预约失败时怎样避免浪费 P 和网络资源”。SGLang 当前 PD allocation 文档和 vLLM connector 的具体 admission 机制都应按版本核对。

## 38.16 KV Transfer Backend 做什么

Transfer backend 负责让两侧把控制描述转成真实的数据移动或远端访问。它通常要处理：

1. 注册或发现内存区域。
2. 建立源/目标之间的连接或 session。
3. 根据 block/page 描述定位源数据和目标位置。
4. 提交数据传输，并处理异步 completion。
5. 报告成功、超时和失败。
6. 控制并发、队列和临时 buffer。
7. 在取消、超时、worker 退出后释放资源或等到安全回收。

它可能是一组 worker 内部库和通信线程，也可能组合一个远端 KV 服务。不要因为有 “backend” 这个名字就假设它是独立微服务。

TensorRT-LLM 的一个实现把 discovery、request metadata 和完成通知放在 control plane，把 NIXL 数据写入放在 data plane，并要求两侧对 page table 和 transfer outcome 达成一致。这是很好的读代码路线：分别追控制消息、内存映射、数据提交和完成确认。[TensorRT-LLM KV 传输实现说明](https://nvidia.github.io/TensorRT-LLM/1.4.0rc2/developer-guide/kv-transfer.html#workflow)

## 38.17 Router 在 KV 迁移中的职责

Router 不一定直接搬数据，但它或同等的协调组件需要知道本次请求的交接关系：

- 请求 ID 与 deadline。
- Prefill 和 Decode worker 身份。
- model/config/layout 是否兼容。
- 当前 transfer session 和阶段。
- 目标侧容量是否通过 admission。
- 取消、重试和清理状态。

高频的源地址计算、GPU descriptor 操作往往不应由普通 HTTP Router 直接处理。更常见的是 Router 做请求和 worker 层面的选择，connector 通过经过验证的 metadata/handle 执行数据面操作。TensorRT-LLM 的实现把地址运算留在 context 侧，展示了一种控制面与数据面分工；不要把具体类名外推到别的框架。

## 38.18 KV-aware Routing

只看“哪个 D worker running requests 少”不够。Decode 可能正在等待 KV，或目标 GPU 的 KV 空间已经接近上限。

实际路由可以先做硬性筛选，再做偏好排序：

**硬性筛选**

- 模型与 KV 表示兼容。
- worker 健康且可接单。
- 目标 capacity 能满足当前 reservation 策略。
- 传输通道和拓扑可用。
- 请求 deadline 仍有余量。

**候选偏好**

- D 当前排队和 KV 使用量。
- P 到 D 的预计传输成本。
- 等待中的 transfers。
- worker 的 p95/p99 token 延迟。
- 是否能复用目标或附近已缓存的状态。

SGLang 当前 Router 文档将 cache-aware 路由用于 plain/prefill 组，并让 decode 组按其负载和 KV 使用信息做选择。这说明 P 与 D 的路由信号不应混成一个“全局最空 worker”指标；具体策略仍随版本变化。[SGLang Router routing policies](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md#routing-policies)

## 38.19 Prefix-aware Routing

如果多个请求使用相同的 system prompt、模板或长文档前缀，已有 prefix KV 可以省掉重复 Prefill。Router 把请求送到持有更长匹配前缀的 P worker，可能减少输入阶段计算。

但 cache key 不能简单等同于“用户文本看起来相同”。要考虑：

- 实际 tokenization 和 chat template 的结果。
- model 与 adapter。
- 多模态输入的内容标识。
- 前缀顺序、block 边界及已有前缀链。
- 租户隔离用的 cache salt 或 namespace。

vLLM 当前 prefix-cache 文档描述按 block token 和前缀链生成 hash，并把 adapter、多模态 hash 与 cache salt 列为额外区分因素。也就是说，路由器和 engine 必须对“这是同一份可复用 KV”的定义一致。[vLLM prefix caching 设计文档](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md)

Cache hit 也不能直接压过负载。命中省下的 P 计算，可能抵不过目标 worker 的排队、传输或热点拥塞。先记录 cache 命中 token 数、队列和端到端时间，再调 affinity 策略。

## 38.20 Prefix Cache 和 PD 分离的关系

Prefill 侧命中 prefix cache，和 Decode 侧已经持有这份 KV，是两回事。

一个可复用 prefix 可能在 P 的 GPU、另一个 worker、Decode GPU 或远端 KV 服务。路由和执行要先确认缓存在哪一层，再决定是：

- 在 P 侧直接命中，随后仍将本次所需 KV 交给 D。
- 从远端 cache 取回，再由 P 继续计算或交给 D。
- 选择更接近已有 KV 的 worker。
- 如果命中收益太小，直接重新计算。

一个重要检查点：prefix hash 匹配并不自动表示 D 可以读取那块物理内存。前缀复用解决“是否有已计算状态”；handoff 解决“当前执行者怎样合法、正确地使用状态”。两者相关，但不能混为一个缓存命中计数。

## 38.21 Recompute、Migrate、Remote Read 的取舍

KV 不在目标 D 上时，系统通常在三条路线间做选择：

| 路线 | 怎样做 | 主要成本 |
| --- | --- | --- |
| Recompute | 在可用的 P/engine 上重新计算输入 | 多做模型计算，可能延长 TTFT |
| Migrate | 把需要的 KV 复制到 D 的本地 cache | 一次性传输时间、临时内存和网络流量 |
| Remote read | 保留源或远端副本，由 D 按需访问 | 远端访问延迟、连接与共享容量 |

可按以下问题判断：

1. 这段 KV 有多长，重新计算大约要多少时间？
2. 当前网络拥塞吗，能否在 deadline 内传完？
3. Decode 会读多长时间，远端读取会不会影响每个 token 的延迟？
4. KV 是否会被多个请求复用，复用能否覆盖远端存储成本？
5. 目标 D 是否有容量，迁移会不会挤掉更重要的请求？

简短 prompt、空闲算力和拥塞网络可能让重算更合适；长 prompt、连续长输出通常更重视把活跃 KV 放在 D 本地；多个请求共享长 prefix 时，远端缓存或预热可能值得评估。这些只是用于比较的假设，最终要测真实请求分布。

## 38.22 KV Cache 的生命周期

每一份 KV 都需要清楚的创建、交接、引用和释放规则。单请求从 source 到 destination 的简化生命周期：

~~~text
P 分配源 blocks
  -> Prefill 写入 KV
  -> 建立 handoff 描述
  -> transfer/remote access 准备
  -> D 确认所需 KV 可读
  -> D 生成并追加新 KV
  -> 请求结束/取消
  -> 清理请求引用和不再复用的 blocks
~~~

如果这些 blocks 同时被 prefix cache 使用，请求结束时不能直接释放缓存本体。系统必须知道还有没有其他请求引用、有没有进行中的 transfer、缓存策略是否决定保留。

调试时逐项检查：source KV 是否还被使用、D 是否已完成读取、transfer session 是否终止、request 侧引用是否归零。只看 client 已收到结束响应，不能证明所有 worker 都释放了显存。

## 38.23 Reference Count

多个请求可以共享同一段 prefix KV。用引用计数理解它很直观：

~~~text
shared prefix block X
  request A refers to X
  request B refers to X
  request C refers to X

A ends -> X still referenced by B and C
B ends -> X still referenced by C
C ends -> X becomes eligible for eviction
~~~

真实实现可能使用引用计数、lease、状态位或其他所有权方案。关键要求相同：有活动请求或 transfer 使用的块不能被提前回收；异常退出后，过期引用最终也要能被发现和清理。

vLLM v1 的 prefix-cache 设计文档展示了 block reference count 与可淘汰队列的实现方式。这只是具体实现例子，不代表共享缓存只能用一个整数计数器管理。[vLLM prefix caching design](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md#data-structure)

## 38.24 KV Eviction 策略

KV 存储空间有限，缓存满时需要决定哪些**可淘汰**的 blocks 先回收。活跃请求正在使用、或 transfer 尚未完成的块应先被保护，不能单纯按“最旧”删除。

常见基线是 LRU：优先回收最近较少访问的内容。更复杂的策略可以结合重算成本、预计复用、占用大小和租户预算。例如，一段很长的固定 system prompt 重算代价高，可能值得多留一会；某个很冷的长文档块可能占用大，却不再复用。

策略是否有效取决于真实 workload。一个有用的评估表应记录：

| 观察项 | 要回答的问题 |
| --- | --- |
| hit rate / reused tokens | 缓存实际省掉了多少 Prefill？ |
| resident bytes / eviction count | 空间花在哪些前缀上？ |
| reuse gap | 两次命中相隔多久？ |
| transfer/read cost | 复用收益有没有被取回成本抵消？ |
| tenant distribution | 某一类请求是否长期挤掉其他租户缓存？ |

vLLM v1 的文档描述其 block pool、引用数和 LRU 队列。Mooncake 论文则讨论了热 KV 复制、冷 KV 下沉到更合适层级的做法。它们都说明 eviction 是系统策略，不是适用于所有流量的固定公式。[vLLM prefix caching](https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md) [Mooncake 论文](https://www.usenix.org/conference/fast25/presentation/qin)

## 38.25 多级 KV Cache

KV 可以放在不同层级：

~~~text
GPU memory
  -> host DRAM
  -> local NVMe / SSD
  -> remote KV service or storage
~~~

| 层级 | 读取延迟与容量 | 常见用途 |
| --- | --- | --- |
| GPU memory | 读取最快，容量较小 | 当前正在生成的活跃请求 |
| Host DRAM | 容量更大，访问需跨设备/内存层 | 暂时不活跃但可能很快复用的 KV |
| NVMe/SSD | 容量较大，访问慢于内存 | 较冷、可重新加载的 KV |
| Remote KV service | 受网络和服务负载影响，可横向扩展 | 跨 worker 复用或独立管理的缓存 |

多级缓存要定义 promotion、demotion、预取、淘汰、容量保护和超时。如果每一步 decode 都直接从很远的存储读取，成本可能出现在 token 延迟上；常见设计会把将要使用的 KV 提升到更快层级。

Mooncake Store 的官方资料描述 DRAM/SSD 多级缓存和独立 KV 管理，这是一个具体系统路线；当前产品和 connector 的支持范围应看所选版本。[Mooncake Store 文档](https://github.com/kvcache-ai/Mooncake)

本章只建立层级概念。容量规划和不同介质的访问路径放在第 40 章。

## 38.26 KV Transfer 的性能指标

不要只统计总 QPS。至少记录每次 handoff 的 payload、排队、实际传输和失败结果，并用 request ID 对齐 P、D 两侧日志。

建议分成四组：

- **数据量**：每次传输 bytes、传输 token 数、source 与 destination block 数。
- **耗时**：排队时间、提交/注册时间、数据移动时间、确认完成时间及 p50/p90/p99。
- **负载**：并发 transfer、pending count、网络利用率、source KV retention、D 侧 reservation 和 KV 占用。
- **结果**：成功/失败/超时、过期 KV、重试次数、layout conversion 次数、prefix reused tokens。

vLLM 的 NIXL connector 文档示例分别记录传输时间、提交时间、payload bytes、scatter-gather descriptors、失败 transfer 和过期请求。它说明“数据移动时间”和“提交传输任务的开销”可以分开观察；具体指标名只适用于对应版本与 connector。[vLLM NIXL metrics](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md#metrics-reference)

## 38.27 KV Transfer 的常见瓶颈

遇到 TTFT 变长时，先把中间路径拆开：

~~~text
decode admission
  -> metadata/bootstrap
  -> transfer submission
  -> data movement
  -> completion notification
  -> decode starts
~~~

可能的症状和排查方向：

| 症状 | 先检查 |
| --- | --- |
| transfer 尚未开始就等待很久 | D 容量、metadata、连接建立和 admission |
| 提交耗时高但 data movement 不慢 | 描述符数量、注册开销、提交队列 |
| 平均快但 p90/p99 高 | 大 prompt、网络拥塞、拓扑差异、少数慢 rank |
| P 端 memory 长时间不释放 | D 迟迟未读、完成通知丢失、引用或 lease 泄漏 |
| Decode 期间 TPOT 变差 | 是否持续远端读 KV、是否有 decode/网络竞争 |
| 带宽不高但仍慢 | 小块太多、布局转换、排队或同步点 |

vLLM NIXL 指标文档把 transfer posting 与 end-to-end transfer time 分开，并指出 descriptor 数量和过期 KV 可用于定位不同问题。排查时先看阶段时间，再决定是调网络、batching、并发，还是缓存与路由策略。

## 38.28 故障一：Prefill 成功但 Transfer 失败

状态可能是：P 已经完成，source KV 还在，D 已预约空间，但 transfer 超时或失败。

收尾顺序：

1. 把本次 request/session 标记为失败，停止继续使用它。
2. 不把部分到达的 KV 标为 ready。
3. 释放 D 侧 reservation 和旧 transfer handle。
4. 确认源 KV 是否仍然完整且可读。
5. 若源数据可靠，可换兼容 D 用新 session 重试；若源数据已释放或失效，就重新 prefill 或返回错误。
6. 对旧 session 的迟到完成通知做隔离，不能让它改变新 session 的状态。

重试前必须确认旧目标不再写入，或能凭 session/epoch 拒绝旧写入。否则旧传输可能污染新 reservation。重试次数和总 deadline 要有限制。

## 38.29 故障二：Decode Reserved 后 Worker 崩溃

D 崩溃后，进程内的预约信息通常不能直接当作可恢复状态。系统要在确认 worker 已退出或租约过期后，回收旧 reservation，再选新 D。

~~~text
D1 reservation created
  -> D1 crashes
  -> mark D1 unavailable
  -> expire/clean D1 reservation and session
  -> choose compatible D2
  -> create new destination mapping
  -> re-transfer from retained source KV
~~~

不要把 D1 的本地 block ID 复用到 D2；目的地址重新分配。源 KV 要保留到重试决定完成，不能因为旧 D 挂掉就立刻释放。

若旧传输可能仍在底层执行，用 session ID、generation 或 lease 区分新旧操作；旧 completion 只能结束旧 session，不能把 D2 的请求误标为 ready。

## 38.30 故障三：Decode 中途失败

D 开始向用户输出后再崩溃，比 P 失败难恢复。client 已经看到部分 token，旧 D 上还有已经生成的 KV、sampling 状态和请求进度。

无 checkpoint 时，一种恢复方式是用原 prompt 加已经输出的 token 重跑状态；但这会增加计算，也不一定恢复出完全相同的采样过程。若需要确定性续跑，还要保存随机数状态、生成参数和其他会影响结果的状态。

因此系统应明确对外契约：可能返回流错误并由 client 重试，也可能在满足 checkpoint/状态迁移条件时尝试恢复。不能只凭“token 文本还在”就保证无缝续写。

## 38.31 KV Metadata 不一致

KV 内容可能在物理上成功传完，但源和目标对其含义理解不同。例如 model config、adapter、tokenizer 生成的 token IDs、RoPE 设置、dtype、KV layout 或 TP rank mapping 不同。

传输前要做兼容校验。对关键配置无法确认时，安全做法是拒绝 handoff，并返回内部可排查的错误码，而不是尝试读这段 KV。

还要注意协议和请求一致性：

- source metadata 属于当前 request/session，不是旧请求的残留。
- 长度、block mapping 与本次 prompt 一致。
- 两端完成确认涉及同一批 rank 和同一 transfer session。
- 重试不会把旧的完成通知误认成新传输成功。

metadata 不能只是“字段都不为空”。工程测试应覆盖错版本、错 layout、错 rank、重复完成通知和超时后的迟到消息。

## 38.32 安全和多租户隔离

Prefix cache 可以省掉重复 Prefill，但跨租户共享也可能让请求耗时暴露缓存是否命中。NVIDIA 的工程说明和 vLLM 安全文档都描述了这种 timing side-channel 风险。vLLM 支持用 request cache salt 隔离部分 prefix-cache 复用，但官方安全文档明确指出，salt 本身不是完整的 tenant isolation boundary。[NVIDIA KV cache security blog](https://developer.nvidia.com/blog/structuring-applications-to-secure-the-kv-cache/) [vLLM security guidance](https://github.com/vllm-project/vllm/blob/main/docs/usage/security.md#prefix-cache-timing-side-channel-mitigation-cache-salting)

实际部署先确定“哪些用户允许复用彼此缓存”，再选择隔离方式：

1. 由可信 gateway 为租户或信任组设置缓存 namespace/salt。
2. 对有更强隔离要求的租户使用独立 serving instance 或 cache partition。
3. 校验 model、adapter、多模态内容和租户身份进入 cache key 的方式。
4. 不把可访问的内存 handle、KV dump 或内部 cache metadata 暴露给客户端。
5. 设定 request metadata 与 salt 的大小、格式和来源验证。

Cache salt 能缩小共享范围、降低特定风险；它不能代替身份认证、授权、进程隔离和服务级安全设计。

## 38.33 KV 路由策略示例

先筛掉不可能接单的 worker，再比较缓存和负载。这个顺序比给所有字段拍一个固定分数更容易验证。

~~~text
1. 找出 model、KV layout 和传输能力兼容的 P/D worker。
2. 去掉不健康、draining 或无法满足容量策略的候选。
3. P 侧比较 prefix 命中和输入队列；必要时接受较小命中以避开严重拥塞。
4. D 侧比较可用 KV 容量、等待 transfer、decode load 和 token 延迟。
5. 在 P-D 配对之间估计 transfer/topology 成本。
6. 找不到可行配对时，按服务策略排队、降级到统一池或拒绝。
7. 记录选中结果及输入信号，回看真实 TTFT、TPOT 和 cache reuse。
~~~

例如，P1 有更长的缓存前缀，但队列拥挤；P2 缓存较少但空闲。Router 不应只看命中 token 数。它要把预计省下的 Prefill 和排队、后续 handoff 成本一起比较。

SGLang 当前 Router 的 cache-aware policy 会在满足命中门槛和 admission 的前提下偏好前缀持有者，也能按负载回退；它目前规定的适用阶段和参数属于具体版本。学习它可以看真实策略如何兼顾 locality 与 admission，不要照搬阈值当成通用常数。[SGLang Router routing policies](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md#routing-policies)

## 38.34 什么时候不应该迁移 KV

有时最好的选择是在入口就不做跨 worker handoff：

- prompt 很短，统一 worker 处理可能比建 transfer session 更简单。
- 传输网络拥塞，预计等待已超过业务 deadline。
- 当前没有可兼容且有容量的 D。
- layout 转换成本高，或目标 connector 不支持该组合。
- 远端缓存预计会让后续 Decode 每步都变慢。
- prefix 命中很小，不足以抵消缓存定位和读取成本。

可选处理包括在统一池完成请求、路由到更近的 P/D 配对、等待容量恢复、重算 prefix，或受控拒绝。选择时要看完整目标：省计算、缩短 TTFT、稳定 TPOT、减少成本，哪一项是本服务优先级。

## 38.35 和 Chunked Prefill 的关系

Chunked Prefill 把长 prompt 的计算切成多个小段，便于控制 scheduler 每步处理的工作量。它本身不表示 P 和 D 位于不同 worker，也不自动解决 KV 如何跨进程或跨节点交接。

PD 分离定义的是阶段和资源池边界；KV transfer 定义跨边界的状态交接。某些系统支持边计算 Prefill chunks、边向 Decode 传输 KV；也有实现等整个 prompt 结束后再做一次交接。Mooncake 论文描述了分块/分层完成 Prefill、持续输出 KV 到 Decode 的一种架构。该能力取决于具体实现和版本，不是 Chunked Prefill 的必然行为。[Mooncake FAST 2025 论文](https://www.usenix.org/conference/fast25/presentation/qin)及其后续系统论文中的架构描述了这种做法，后者是一个具体系统实例：[Mooncake 系统论文 PDF](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf)

## 38.36 面试官会怎么问

**问题一：Prefill 的 KV 怎么交给 Decode？**

说完整流程：定位源和目标、检查兼容与容量、准备 handoff 描述、执行传输或共享、确认数据 ready、开始 decode，最后清理源和目标状态。

**问题二：目标 KV blocks 一定要在 Prefill 前预留吗？**

不要回答“一定”。解释提前预留可以先验证 D 容量和目标位置，但会占住资源；晚些分配减少占用，却可能让 Prefill 完成后等待。策略由实现和 workload 决定。

**问题三：P、D 的 TP 不一样还能传吗？**

回答“取决于 connector 是否支持相应 KV head/rank mapping 和 layout 转换”。TP 数字不同不是唯一判断依据，TP 数字相同也不能替代版本与布局校验。

**问题四：prefix cache 命中了，D 就能直接开始 decode 吗？**

通常不能据此直接下结论。先确认命中的 KV 位于哪一侧、D 能否访问、是否需要迁移，以及 request/cache key 是否兼容。

**问题五：怎么知道传输慢在哪里？**

看 admission/bootstrap、传输提交、数据移动、完成确认和 D 启动的分阶段时间；再用 payload、队列、p90/p99、descriptor 和失败率定位。

**问题六：多租户可以共享 prefix KV 吗？**

先说隐私和隔离边界。cache salt 可限制特定缓存复用，但不等于进程或服务隔离；由可信 gateway 管理租户范围，安全要求高时做独立实例或分区。

## 38.37 标准回答模板

如果面试官问“PD 分离里的 KV Cache 迁移怎么设计”，可以这样回答：

~~~text
我会把 KV 看成模型运行状态，而不是普通请求文本。Prefill 完成后，协调层先找到兼容且有容量的 Decode worker，再为这次请求建立源和目标的 KV 描述。目标空间何时准备，要看系统的 admission 策略；提前准备能先确认容量，但会占住 Decode 资源。

随后由 connector 或 transfer backend 按双方约定的 layout 和 rank mapping 搬运或提供 KV 访问。Decode 只有在本次 session 的数据完整可读后，才能把请求加入生成调度。失败时要作废旧 session、释放目标 reservation，并根据 source KV 是否还可靠决定重试还是重新 Prefill。

我会重点验证模型和 layout 兼容、paged block mapping、交接尾延迟、KV 保留时间和取消清理。若 prefix cache 跨租户共享，还要把 cache key 和隔离边界一起设计。最后用分阶段 transfer 指标以及 TTFT、TPOT/ITL 判断这条路线是否符合目标 workload。
~~~

这段回答先交代机制，再谈决策和失败。实际面试时，按追问展开一个细节即可，不需要一次背完整章。

## 38.38 小练习

1. 用本章的参数算一遍 4,000-token prompt 的 KV 粗略大小。再说明 GQA、TP 或 KV 量化会影响哪一项。
2. 画出一次 push handoff：标注 control message、KV 数据和完成确认。
3. 画出 pull handoff，并指出 source KV 必须保留到哪个时点。
4. 一个 prefix 在 P1 上命中，但 P1 很忙；比较继续路由 P1 和选空闲 P2 的代价。
5. 设计 transfer 失败后的清理清单，至少覆盖源 KV、目标 reservation、session 和迟到通知。
6. 选一个公开 serving engine，查当前版本的 KV layout、transfer backend、异构 TP 限制和 transfer metrics。
7. 给共享 prefix cache 设计租户边界，并说明 cache salt 不能替代什么。
8. 用 60 秒回答“为什么 P/D 迁移 KV 不是简单复制一个 tensor”。

自查时重点问：我是否把逻辑 token/block 对应和本地 block ID 区分开？是否能说清 D 在什么条件下才可以使用 KV？失败后有没有防止旧 session 污染新请求？如果这三点都能讲清，回答已经有工程深度。

## 38.39 本章总结

KV Cache 是模型执行产生的运行状态，大小随层数、KV heads、维度、数据类型和 token 数变化。标准注意力公式可以做早期估算，但 paged blocks、TP 切分、特殊 attention 和实际 buffer 会改变真实资源占用。

交接要同时处理源/目标位置、兼容布局、容量预约、传输完成、请求生命周期和故障清理。Push/Pull 是控制语义；迁移、远端读取和共享缓存是不同的数据访问选择，工程里可能组合使用。

Prefix-aware routing 可以减少重复 Prefill，但命中不等于 Decode 已拿到 KV；还要衡量负载、传输和多租户隔离。最终要用分阶段数据验证：KV 是否搬得动、目标是否接得住、请求是否稳定完成。

下一章继续看 Chunked Prefill 与 Disaggregated Prefill，区分计算切块和 P/D 阶段解耦。

## 本章面试题

**Q1：PD 分离中 KV Cache 迁移/共享/路由分别解决什么？**
回答要点：迁移：P 完成 KV 送到 D 供 decode；共享：多请求/前缀/多 D/多轮/模型共享 KV/块/前缀树；路由：按前缀缓存/模型/租户/负载/亲和选择 P/D/实例/共享池；分别改数据移动/复用/请求分配，涉及带宽/延迟/一致/安全/成本。

**Q2：KV 迁移的数据量/带宽/延迟怎样估算？**
回答要点：KV 字节≈层/头/维度/序列/精度/块×请求/输出/缓存；传输时间≈字节/有效带宽+延迟+协议/拷贝/并行/拥塞；长输入/高并发/跨节点/压缩/量化影响；网络拓扑/带宽/KV 读/写/计算重叠；KV 传输可能成为 PD 瓶颈，需公式/实测。

**Q3：KV 迁移有哪些传输方式/路径？**
回答要点：同机 GPU-GPU/NVLink/PCIe/共享内存/进程；同节点 CPU/GPU/DMA；跨节点 IB/RoCE/RDMA/TCP/以太/NVLink 域/存储/远端缓存；统一内存/内存池/块/序列化；路径带宽/延迟/拷贝/CPU/内核/安全/兼容不同；需选型/测/回退。

**Q4：KV 共享怎样实现，与 Prefix/Radix 缓存有什么关系？**
回答要点：块/前缀树/内容 hash/块表/引用/COW/共享池/多请求/多 D/多轮/多候选；相同模型/版本/位置/精度/权限才能共享；共享节省存储/传输/prefill/decode 读取；需容量/一致/失效/隔离/淘汰/锁/并发/审计。

**Q5：KV 路由如何利用缓存亲和/负载/租户？**
回答要点：Router 看请求前缀/模型/版本/租户/缓存命中/块位置/实例负载/KV 容量/网络距离/队列/SLO/优先级；命中实例/复用 VS 负载均衡/隔离/公平/迁移成本；热点/缓存失效/冷启动/扩缩/故障/回滚；需指标/策略/压测。

**Q6：KV 迁移/共享中的一致性与版本怎样保证？**
回答要点：模型/权重/tokenizer/位置/精度/块/块表/请求 ID/长度/状态/版本一致；传输中/完成/失败/重复/部分/乱序/校验；P/D 端块映射/偏移/布局/对齐；不同版本/量化/窗口/压缩/前缀不可混用；版本键/校验/隔离/回滚/监控。

**Q7：KV 传输失败/超时/取消/重复怎样处理？**
回答要点：区分连接/发送/接收/校验/映射/状态错误；超时可能部分/已传输/已执行；重试需幂等/请求 ID/块/去重/校验/不重复/decode 只一次；取消/断连停止/释放块/缓冲/连接；失败降级重算/回混/拒绝/告警/审计/用户错误；保留状态/证据。

**Q8：KV 迁移/共享的隐私/安全/租户边界？**
回答要点：KV 可能蕴含用户提示/数据/上下文；跨节点/池/远程缓存/共享块需权限/租户/加密/隔离/认证/传输安全/访问审计/删除/保留；前缀命中不能跨未授权/模型/版本；共享/侧信道/缓存污染/残留；租户隔离与命中率权衡。

**Q9：怎样评估 KV 迁移/共享/路由的收益？**
回答要点：固定模型/负载/长度/前缀/多轮/并发/网络/拓扑，测 KV 字节/传输时延/带宽/排队/命中/共享/失效/TTFT/TPOT/端到端/吞吐/失败/成本；比较无共享/无迁移/路由策略/压缩/量化/网络；消融/故障/峰值/公平/安全；记录版本/边界。

**Q10：面试中怎样回答“KV 怎么跨 P/D 传/共享”？**
回答要点：先估 KV 大小/带宽/时延与传输路径/拓扑；再说共享/缓存/路由/一致性/权限；故障/取消/背压/重试/幂等/监控；收益/成本/瓶颈（网络/KV/调度/存储）；给场景/数字/假设/验证/回滚，不把“用 RDMA/共享内存”当完整方案。
