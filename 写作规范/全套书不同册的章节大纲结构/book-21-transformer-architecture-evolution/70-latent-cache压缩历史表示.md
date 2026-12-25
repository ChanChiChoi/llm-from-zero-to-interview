# 第 70 章：Latent Cache：压缩历史表示 章节大纲

## 本章中心思想

上一章说明，混合架构可以在不同层保存普通 K/V、窗口内 K/V、逐 token latent 或递归状态。本章把镜头收窄到 latent cache：每个历史位置仍保留一个能被当前 query 寻址的表示，但该表示不再直接保存完整的多头 key 与 value。

## 小节中心思想与知识范围

## 70.1 从显式 K/V 到逐 token latent

中心思想：在常规自回归 Transformer 中，每层为历史位置保留 key 和 value，后续生成可以直接复用。若每层有 $H_{\mathrm{kv}}$ 个独立 KV head/group、每个向量宽度为 $d_h$、每个元素占 $b$ 字节，则一个 token 在一层的逻辑 payload 为：

### 70.1.1 显式 K/V cache 的逐 token 账本

中心思想：在常规自回归 Transformer 中，每层为历史位置保留 key 和 value，后续生成可以直接复用。若每层有 $H_{\mathrm{kv}}$ 个独立 KV head/group、每个向量宽度为 $d_h$、每个元素占 $b$ 字节，则一个 token 在一层的逻辑 payload 为：

### 70.1.2 一个共享 latent 联合承载 key 与 value 信息

中心思想：Multi-Head Latent Attention（MLA）让模型先把当前位置的 hidden state 投影到较窄的共同表示，再由这个表示生成 key 与 value：

### 70.1.3 每个位置仍可寻址，缓存仍随长度增长

中心思想：Latent cache 不是把前文汇总成一份固定大小的摘要。位置 $s$ 有自己的 $c_s^{KV}$，当前 query 仍可以对各个历史位置计算 attention 权重；压缩的是每个位置的表示宽度，而不是历史位置的数量。

## 70.2 Attention 怎样直接读取 latent

中心思想：如果先从缓存 latent 重建每个历史 key，再与 query 做点积，仍能得到标准 attention 的分数，但会重新付出构造整段 K 的计算和数据搬运。

### 70.2.1 把 key 上投影折入 query 路径

中心思想：如果先从缓存 latent 重建每个历史 key，再与 query 做点积，仍能得到标准 attention 的分数，但会重新付出构造整段 K 的计算和数据搬运。

### 70.2.2 把 value 上投影与输出投影合并

中心思想：注意力权重确定后，每个 head 要对历史 value 做加权求和。由于 value 是 latent 的线性上投影，可以先对 latent 按该 head 的权重求和，再把结果映射回 value 空间：

### 70.2.3 RoPE 位置路径影响 latent 定义与字节数

中心思想：RoPE 会按 token 位置旋转 query/key 的通道。旋转与低秩投影通常不能随意交换，因此“缓存 latent”还要说明位置如何进入 key。DeepSeek-V2 将内容相关的 K/V latent 与共享的 RoPE key 分开；推理缓存包含这两类逐位置信息，不能只把 $d_c$ 当作它的完整 cache 宽度。

### 70.2.4 预训练联合学习与 checkpoint 缩维是两种路径

中心思想：DeepSeek-V2 式 MLA 把 latent 投影和模型其他参数一起训练，让网络学习哪些维度适合未来的 attention 读写。KV-Latent 则从已有 LLaMA checkpoint 出发，缩减 Q/K 与 V/O 的 head 维度，再用两阶段训练恢复能力。

## 70.3 不同压缩方法改变不同的轴

中心思想：“压缩 KV cache”可能表示改变每个数的位宽、每个位置的表示维度、保留的 token 集合，也可能表示不再保存逐 token 历史。它们可以组合，但应按改变对象分别记账：

### 70.3.1 MQA/GQA 共享 head 与 latent 压缩维度

中心思想：MQA/GQA 减少独立 key/value 表示的组数；latent cache 则把 K/V 的信息投到较窄的坐标空间。前者改变的是 head/group 轴，后者改变的是每个位置的表示方式和宽度。

### 70.3.2 量化减少每个数值的位宽

中心思想：量化通常保留相同的向量维度和 token 位置，只用较少 bit 表示每个数值；由此引入的误差与 latent 降维导致的信息容量限制不是一回事。量化还可能需要 scale、反量化和适配 kernel，这些都会影响实际字节数或推理代价。

### 70.3.3 Token selection 与 eviction 改变位置集合

中心思想：稀疏读取让 query 只计算部分历史位置的 attention；淘汰则实际不再保留某些历史表示。前者可能减少计算，却不必然减少已分配的 cache；后者减少存储，但会让被删除的位置无法直接回读。

### 70.3.4 递归状态把逐 token 历史改成时间更新

中心思想：递归状态随着新 token 到来而更新，空间通常由模型状态维度决定；它不保留可直接索引的每个历史位置。Latent cache 则仍保留位置集合，只把每个位置的 K/V 表示变窄。

## 70.4 表示容量的瓶颈必须用任务保真来判断

中心思想：较窄的 latent 给每个位置设置了表示预算：经由这个 code，后续 query 能使用的信息受投影结构和维度约束。从这个角度说它形成了“瓶颈”，但这只是描述容量受限的直观说法。

### 70.4.1 信息瓶颈是容量直觉，不是 MLA 的通用训练目标

中心思想：较窄的 latent 给每个位置设置了表示预算：经由这个 code，后续 query 能使用的信息受投影结构和维度约束。从这个角度说它形成了“瓶颈”，但这只是描述容量受限的直观说法。

### 70.4.2 Key 与 Value 可以采用不同的维度预算

中心思想：Key 参与 query-key 匹配，影响哪些历史位置获得较大权重；Value 提供按这些权重汇总的内容。改变二者维度的直接后果不同，因此某个模型可以分别分配 key 和 value 的预算。

### 70.4.3 按信息类型、距离和干扰测量保真

中心思想：单一的长上下文平均分容易掩盖 cache 压缩对不同信息的影响。一个面向长文本问答的评测可以分别检查精确实体、数字、日期、版本、否定词、相互冲突的事实、跨段组合与同义改写；再改变事实的位置、距 query 的 token 数、干扰内容和上下文长度。

## 70.5 Cache 字节数、读取成本与任务质量需要一起比较

中心思想：若每个历史 token 缓存 $d_c$ 个 latent 元素，以及 $d_{\mathrm{pos}}$ 个位置相关元素，分别以 $b_c$ 与 $b_{\mathrm{pos}}$ 字节存储，则一层每 token 的 latent payload 为：

### 70.5.1 以 latent 和附加位置项计算逻辑 payload

中心思想：若每个历史 token 缓存 $d_c$ 个 latent 元素，以及 $d_{\mathrm{pos}}$ 个位置相关元素，分别以 $b_c$ 与 $b_{\mathrm{pos}}$ 字节存储，则一层每 token 的 latent payload 为：

### 70.5.2 分开节省的带宽与新增的投影计算

中心思想：Decode 时每产生一个 token，都要读取历史表示并计算可见位置的 attention。latent 更窄可以降低每步读取的数据量，但每个位置的 latent 还要参与 key 打分和值汇总；如果实现先完整重建所有 K/V，重建本身可能增加计算和内存流量。

### 70.5.3 固定预算消融才能解释表示方案的收益

中心思想：有意义的压缩比较需要固定或明确报告 checkpoint、训练数据与 token 数、上下文范围、精度、batch、硬件、baseline 和测量 harness。

## 70.6 公开结果能证明什么

中心思想：DeepSeek-V2 的架构章节支持 MLA 的 joint latent、key/value 上投影吸收和 decoupled RoPE cache 账本。

### 70.6.1 DeepSeek-V2 的整模型数字不等于 MLA 单因素吞吐

中心思想：DeepSeek-V2 的架构章节支持 MLA 的 joint latent、key/value 上投影吸收和 decoupled RoPE cache 账本。

### 70.6.2 KV-Latent 显示维度与任务、训练预算相关

中心思想：ACL 2025 的 KV-Latent 在 LLaMA-3-8B GQA 配置中，将 $d_{qk}$ 与 $d_{vo}$ 从 128 降到 64，并按作者方案继续训练。

### 70.6.3 SALS 的结果属于低秩、选择与量化的组合

中心思想：NeurIPS 2025 的 SALS 将低秩 key latent、token selection、入选 key reconstruction 和 value quantization 组合起来，并在 LLaMA2-7B-Chat、Mistral-7B-v0.2 及特定长上下文评测设置中报告质量与吞吐。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
