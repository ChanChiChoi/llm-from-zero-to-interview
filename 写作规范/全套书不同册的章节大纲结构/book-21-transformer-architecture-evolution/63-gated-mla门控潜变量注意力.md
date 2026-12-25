# 第 63 章：Gated MLA：潜变量缓存与通道输出门 章节大纲

## 本章中心思想

本章解释 Kimi K3 报告中的 Gated MLA。它包含三步：为每个历史 token 保存一个低维 KV latent；用全局 attention 从这些 token 位置读取信息；再用当前输入生成的逐通道 gate 调制 attention 输出。

## 小节中心思想与知识范围

## 63.1 Gated MLA 改变历史表示和输出调制

中心思想：显式 attention cache 为每个历史 token 保留 key 和 value。即使采用 GQA 减少 KV head 数，cache 仍随历史长度增长。

## 63.2 MLA 将每个 token 的 key/value 联合压到 latent

中心思想：设 attention 输入为 $x_t\in\mathbb{R}^{d}$。MLA 先用下投影得到该 token 的 KV latent，再分别映射为供各 head 使用的 key 与 value：

### 63.2.1 共享 latent 与低秩 key/value 投影

中心思想：MLA 的压缩发生在 head-specific key/value 展开之前。所有 query head 通过各自的 key/value 投影使用同一个 token latent，因此 cache 的理想 payload 主要取决于 $d_c$，而不是显式存储的 head 数乘 head 维度。

### 63.2.2 Decode 时吸收投影的代数视图

中心思想：对某个 head，key 上投影参与 query-key 内积：

## 63.3 位置路径按模型版本区分

中心思想：低秩压缩会改变 key/value 的表示方式，但模型仍须处理 token 位置。位置编码与 latent 投影怎样组合，不能只由 MLA 这个名称推断。

### 63.3.1 DeepSeek-V2 的 decoupled RoPE 分支

中心思想：DeepSeek-V2 把内容 key 与位置 key 分开：内容 key 从 KV latent 投影得到，另有按位置旋转的共享 RoPE key；query 也分成内容与 RoPE 部分。

### 63.3.2 Kimi K3 Gated MLA 的 NoPE 配置

中心思想：Kimi K3 v2 报告说明其 MLA 层使用 No Position Encoding（NoPE），不对这些层的 query/key 施加显式位置变换；报告把位置敏感、近期性建模主要放在交错的 KDA 层，并将 MLA 层用于全局内容交互。

## 63.4 Gated MLA 在 attention 输出后施加通道门

中心思想：令 $\tilde{o}_t$ 为当前 token 对历史 latent 完成全局 attention 后、尚未施加输出 gate 的结果。Kimi K3 报告给出的计算为：

### 63.4.1 输入依赖的逐通道输出公式

中心思想：这个 gate 作用于已经聚合好的 attention 输出。不同输出通道可以根据当前位置的输入得到不同缩放，因此 gate 能控制哪些全局 attention 通道更强地传给后续计算。

### 63.4.2 输出门不是 latent/explicit 路由

中心思想：公式中的 gate 并未在“latent 输出”与“显式 KV 输出”之间做加权混合。Kimi K3 的 Gated MLA 路径本身对 latent cache 做 attention，再调制 attention result。

## 63.5 K3 配置中的 cache 账本与代价边界

中心思想：按每个 attention layer、每个请求计算，令历史长度为 $T$，元素字节数为 $b$，显式 KV 有 $H_{kv}$ 个 KV head、每 head 维度为 $d_h$。

### 63.5.1 位置分支如何进入 per-token payload

中心思想：DeepSeek-V2 风格的 decoupled RoPE MLA 每个位置还保存共享位置 key，理想元素量约为 $T(d_c+d_R)$；使用 NoPE 且无显式位置分支时约为 $Td_c$。

### 63.5.2 Kimi K3 公布 rank 的理想估算

中心思想：Moonshot 的固定 Kimi K3 config 披露 24 个 Gated MLA 层和 $d_c=512$ 的 KV latent rank。跨 MLA 层，每个历史位置需要保留的理想 latent 元素数为：

## 63.6 Token 级 latent cache 与递归状态

中心思想：MLA 将每个位置压成一个 latent，仍保留按 token 位置参与全局注意力的路径；历史长度增加时，latent cache 也随之增长。KDA 则把历史写入递归状态，不再为每个历史 token 留一个独立 latent 槽位。

## 63.7 Kimi K3 证据能支持到哪里

中心思想：Kimi K3 v2 报告定义了 Gated MLA 的 NoPE global-attention 路径和 Eq. 7 输出门；Moonshot 的固定模型 config revision f831ab66814297da540d832a5235f8e904f29d06 列出 kv_lora_rank=512、mla_use_nope=true、mla_use_output_…

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
