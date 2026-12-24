# 第 3 章：KV Cache 与内存管理：把每个 token 的状态放在哪里

继续跟踪上一章的企业内部知识助手。一个批次里同时来了三个请求：普通报销问答有 680 个输入 token，带长制度文档的 RAG 请求有 3,360 个，带工具步骤的 Agent 请求有 1,420 个。

## 3.1 KV Cache 为什么存在

### 3.1.1 Self-Attention 中的 K、V
回到刚才的报销问题。输入处理完后，模型已经为“出差”“住宿”“报销”等 token 在每一层算出了两类信息：一类供后续 token 判断“该看哪些历史位置”，另一类供它从这些位置取回内容。

### 3.1.2 Cache 保存的不是 logits
员工的问题处理完后，模型会给词表中的候选 token 打分；这些分数叫 logits。

### 3.1.3 从空状态到释放
继续跟踪一个请求，从进入模型到客户端取消：

## 3.2 Cache 的形状和单位 token 账本
先不急着看张量形状，用一个能复算的容量例子认识这笔账。假设模型有 32 层、每层 8 个 K/V heads、每个 head 128 个数，cache 用 BF16（每个数 2 bytes）。

### 3.2.1 标准 MHA 的形状
设模型有 L 层，第 l 层有 $H{\mathrm{kv}}$ 个 K/V head，每个 head 的维度为 $D{h}$，当前有 B 个请求，每条序列长度为 $T{\mathrm{ctx}}$。

### 3.2.2 变长请求必须按总长度相加
线上 batch 很少是每条请求恰好同样长。第 i 条请求的上下文长度为 $T{\mathrm{ctx},i}$ 时，所有活跃请求的状态大小应写成：

### 3.2.3 一个可复算的 8k 例子
假设 $L=32$、$H{\mathrm{kv}}=8$、$D{h}=128$、$T{\mathrm{ctx}}=8192$、$b=2$，则一个请求的 cache 约为：

### 3.2.4 不能从参数量反推 cache
参数量主要决定权重规模和部分计算量，KV Cache 还取决于：

## 3.3 Prefill、decode 与位置状态

### 3.3.1 Prefill 如何写入 cache
仍以一个有 500 个输入 token 的报销问题为例。Prefill 不是只为最后一个 token 留状态，而是把整段输入各位置的 K/V 都算出来：每层从位置 0 写到位置 499。

### 3.3.2 Decode 如何追加
如果输入 token 数是 $T{\mathrm{in}}$，已经生成了 $t$ 个 token，下一次 decode 产生的新 K/V 对应位置 $T{\mathrm{in}}+t$。

## 3.4 KV Cache 为什么加速，又为什么仍会变慢

### 3.4.1 被省掉的重复投影
假设一条 RAG 请求输入了 3,000 个 token，随后连续生成 4 个 token。

### 3.4.2 没有被省掉的历史读取
cache 让模型不必重算旧 K/V，但每生成一个新 token，模型仍要拿新 query 与当前上下文里的历史 key 比较，再按注意力权重读取对应 value。

### 3.4.3 没有 cache 的复杂度直觉要谨慎
如果生成 N 个 token，没有 cache 时，历史 K/V 投影会反复覆盖从 $T{\mathrm{in}}$ 到 $T{\mathrm{in}}$+N 的长度，累计工作大致呈二次增长；

## 3.5 MHA、MQA、GQA：K/V head 数的取舍
这三种结构的直观差别，是多少个 query head 共用一份历史 K/V。

### 3.5.1 MHA 保存什么
Multi-Head Attention（MHA）中，query、key、value 通常都有同样数量的 head：

### 3.5.2 MQA 如何缩小 cache
Multi-Query Attention（MQA）让多个 query head 共享同一组 K/V：

### 3.5.3 GQA 是按组共享
Grouped-Query Attention（GQA）把 query head 分成若干组，每组共享一个 K/V head。

### 3.5.4 质量、带宽和并行之间的取舍
减少 K/V head 数通常带来三项收益：cache 变小、decode 读取字节减少、相同显存能容纳更多活跃上下文。

## 3.6 MLA、滑动窗口与递归 state：不都是同一种 cache
读模型配置时，不能看到 numattentionheads 就假设每层都保存同一种完整历史。

### 3.6.1 MLA 不能套用 $H_{\mathrm{kv}}$ 公式
Multi-head Latent Attention（MLA）类架构的思路不是简单减少 K/V head，而是把历史信息压缩到低维 latent，并可能额外保存与位置编码相关的解耦 key。

### 3.6.2 滑动窗口让部分 cache 随窗口而不是随全历史增长
如果某一 attention 层只允许查看最近 W 个 token，它的有效历史长度是：

### 3.6.3 递归或线性 attention 的 state
状态空间模型、线性 attention 或 gated delta rule 一类结构，可能用每个序列一个递归 state 汇总历史，而不是保存每个历史 token 的 full K/V。

## 3.7 显存账本：cache 只是其中一项
继续用前面的三条请求。刚完成输入处理时，它们合计有 5,460 个 token；

### 3.7.1 总显存组成
对一张 GPU，可以把推理显存写成一个证据账本：

### 3.7.2 统一最大长度为什么会浪费
假设三个请求的当前长度是 680、3360 和 1420，若 allocator 为它们分别预留 1024、4096 和 2048 个 token 槽位，则实际预留 token 数是 7168；

### 3.7.3 每个 rank 的账不能重复计算
在 tensor parallel 服务中，权重、K/V head 和通信 buffer 可能按 rank 分片，也可能为了 kernel 或通信效率复制一部分。

## 3.8 PagedAttention：逻辑连续，物理分散

### 3.8.1 连续分配的困难
把前面的三个请求想成三段会不断变长的 cache。短请求可能从 680 个输入 token 继续长到 800；

### 3.8.2 Block table
PagedAttention 把逻辑序列切成固定大小的 token block，由 block table 把逻辑 block 映射到物理 block：

### 3.8.3 地址换算与 copy-on-write 轨迹
block table 不是抽象的“页号列表”，attention kernel 必须用它把逻辑 token 位置换成物理槽位。

### 3.8.4 前缀共享与 copy-on-write
若多条请求的前缀 token 完全一致，物理 block 可以由多个逻辑序列共享。

### 3.8.5 PagedAttention 不解决哪些问题
分页管理不能做到：

### 3.8.6 PagedAttention 与 vAttention：分页由谁来做
这两条路线都希望让变长请求按需占用物理显存，分歧在于“地址映射放在哪一层”。

## 3.9 KV Cache 量化：减少字节不等于没有代价

### 3.9.1 理想空间收益
如果前面三条请求的 BF16 cache 载荷约 0.667 GiB，而 GPU 留给 KV pool 的预算只有 0.4 GiB，单纯改变分配方式仍然放不下这些数值本身。

### 3.9.2 量化和反量化
把一组浮点 K/V 写进低位宽格式，可以按四步理解：先看这组数的范围，确定 scale；

### 3.9.3 KIVI：K 与 V 为什么沿不同维度量化
“把所有 cache 元素都转成 2 bit”会忽略 K、V 在 attention 中的作用不同。

### 3.9.4 量化评估不能只看显存
至少要在以下维度比较 FP16/BF16 cache 与量化 cache：

## 3.10 Prefix Cache：复用什么，隔离什么

### 3.10.1 哪些前缀适合复用
回到企业知识助手：每条请求都可能带相同的企业回答规则和工具字段，但员工提交的制度文档、检索结果和个人历史各不相同。

### 3.10.2 Cache key 的组成
一个可复用 prefix 至少要验证：

### 3.10.3 从首个请求到缓存淘汰的状态轨迹
继续用 block size 为 4 的教学例子，假设请求 A 的 prompt token 序列是 [a,b,c,d,e,f,g,h]，请求 B 是 [a,b,c,d,e,f,g,h,x,y]，且它们属于同一模型、模板、位置配置和信任域：

### 3.10.4 失效和回收
权重、模板或安全策略变更后，旧 prefix cache 不能继续作为新 revision 的状态。

### 3.10.5 vLLM 与 TensorRT-LLM 的复用管理差异
相同的“复用 prefix”能力可以落成不同的数据结构和淘汰策略。

## 3.11 长上下文与 cache 淘汰策略

### 3.11.1 窗口、摘要和截断不是同一件事
当上下文超过预算时，系统可能采用不同策略：

### 3.11.2 Active cache 与 reusable cache
活跃请求 cache 是当前生成正确性所需的运行状态；可复用 prefix cache 是未来请求可能使用的性能优化。

### 3.11.3 H₂O 与 StreamingLLM：有限预算保留哪些 token
当系统必须让 attention 只看有限数量的历史 token 时，“保留最近窗口”并不是唯一选择。

### 3.11.4 1M context 的现实边界
接口接受 1M token、模型训练过长上下文、runtime 能分配 1M cache、模型能在中间位置找回证据，是四个不同命题。

## 3.12 OOM 排查：从数字到账本
常见故障是“模型启动成功，短问题能答，长文档或并发上来后在 decode 中报 CUDA out of memory”。

### 3.12.1 先确认 OOM 发生在哪个阶段
prefill OOM、decode 过程中 OOM 和模型加载 OOM 的原因不同：

### 3.12.2 一套可复现的检查顺序
先保存发生问题时的 workload 和 revision，再按以下顺序计算：

### 3.12.3 诊断数字的三个分母
cache 排查中常见三种分母：

## 3.13 一个零依赖的 KV Cache 内存审计 demo
下面用一小段核心代码回答容量评审里的三个问题：活跃请求的理论 cache 有多大？

## 3.14 常见误解与边界
本节是速查卡，各答案的完整机制与推演见链接的主讲段落。

### 3.14.1 KV Cache 让 attention 变成常数时间
不成立。KV Cache 省掉的是历史 token 的 K/V 投影重算，但每个新 token 的 query 仍要与全部历史 K/V 计算 attention；

### 3.14.2 剩余显存都可以给 KV Cache
不成立。KV Cache 只是显存账本中的一项，运行时还必须为模型权重、prefill/decode 激活、attention workspace、CUDA graph、通信 buffer、量化 scale 与 allocator 元数据留空间。

### 3.14.3 PagedAttention 消除了碎片和浪费
只对了一部分。PagedAttention 把逻辑上连续的 KV 映射到固定大小的物理 block，减少了为最大长度预留连续空间造成的外部碎片，也让请求可以按 token 增长分配；

### 3.14.4 GQA 可以在部署配置里打开
通常不行。GQA 是模型架构和训练权重的一部分，runtime 可以识别已有的 numkeyvalueheads，但不能无损地把一个 MHA checkpoint 改成 GQA。

### 3.14.5 MLA 只是 $H_{\mathrm{kv}}$ 更小的 GQA
不是。MLA 通过 latent 和位置相关状态改变 cache 表示方式；

### 3.14.6 INT8 KV Cache 一定省一半显存且没有质量代价
不成立。INT8 数据本身理想上把 KV payload 降到原来的一半，但 scale、metadata、对齐、临时反量化 buffer 和 page 结构会吃掉一部分收益，实际容量比通常小于 2 倍。

### 3.14.7 Prefix cache 命中就能跨用户共享
不是。共享必须服从模型版本、模板、位置配置和租户权限。可复用的公共规则与含有用户私密历史的 prefix 不是同一类 cache；

## 3.15 一个长上下文多租户服务的 cache 设计
把本章最后一节当成一次系统设计面试题：如何部署一个支持长文档、多并发的企业知识助手，同时避免租户之间复用私有历史？

## 3.16 资料与证据边界
以下资料按“原始研究、官方实现文档、当前项目测量”分层使用。论文给出方法和实验条件，官方文档描述接口与实现，当前集群压测才决定实际收益。

## 3.17 小结
KV Cache 保存的是每层历史 attention 的 K/V 状态。

## 本章面试题
Q1：KV Cache 保存什么？每 token 的理论字节数怎样计算？
