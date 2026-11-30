# 第 94 章 Kimi K2.7 Code：稀疏 MoE、MLA、INT4 与长程编码证据

本章以固定 revision 的 Kimi K2.7 Code 模型卡和配置为对象，重建其 MoE/MLA 主干与 native INT4 权重表示，并判断“coding-focused”“长程编码”和思考 token 减少等发布主张能支持到哪里。章内结构沿模型身份与证据层级、稀疏专家计算、latent attention、权重格式、编码评测以及合成 token 路径展开。K2.6 模型卡明确其自身与 K2.5 架构相同，K2.7 Code 模型卡称其 built upon K2.6，固定 revision 部署指南进一步声称 K2.7 与 K2.5/K2.6 同架构；这些声明不等于权重、训练配方、推理实现或结果完全相同。通用 MoE 与 MLA 教学回链本册既有章节和第 90 章；完整 Agent/harness 及 serving 细节分别交由第十七/二十册和第六/二十四册。事实及来源边界见[Kimi K2.7 Code 架构与量化证据记录](../../../research/model-update-2026-09/kimi-k2.7-code-architecture-evidence-2026-11-26.md)。

## 94.1 固定模型对象，先分开四类证据

本节确定 K2.7 Code 的模型对象与固定仓库 revision，并分别标注架构配置、权重表示、后训练/任务主张和系统评测。模型卡和配置直接提供其结构字段，发布方称模型建立在 K2.6 之上且架构相同；这些内容不能自动回答权重是否相同、哪些训练环节改变或一次具体请求的资源表现。

### 94.1.1 固定 revision 的 K2.7 Code 模型对象

本节以 Moonshot AI 在 Hugging Face 发布的 Kimi-K2.7-Code 模型卡和配置 revision 74797c9c62378b951a1f6fcf5c4631024e9b8bef 为稳定对象。明确模型卡、配置和仓库页面分别支持哪些信息，并避免把它与 Kimi Code 客户端中的动态 model ID、HighSpeed 服务路由或 API 行为混成同一对象。

### 94.1.2 “Built upon K2.6”与“same architecture”各说到哪里

K2.7 Code 模型卡称其 built upon Kimi K2.6；固定部署指南称 K2.7 Code 与 K2.5/K2.6 同架构；K2.6 固定模型卡本身又称其与 K2.5 架构相同。各句均按发布方声明引用。它们和 K2.7 固定配置中相符的字段共同支持家族结构延续，但不证明权重相同、训练数据/后训练流程相同，或运行时执行路径完全一致。

### 94.1.3 架构字段、权重格式、后训练主张与评测结果

将 MoE/MLA/上下文参数归为架构字段，将 pack-quantized INT4 schema 归为权重表示，将约 30% 思考 token 用量下降归为模型卡的训练/行为主张，将 benchmark 分数归为某次工具与参数组合的评测。API 合同、Agent harness 和 serving kernel 不属于架构证据。本轮检索未找到 K2.7 Code 专属技术报告或完整训练配方，相关具体变化保留为未知。

## 94.2 从公开字段还原稀疏 MoE 主干

本节用模型卡和固定配置中的总/激活参数、层数、专家数量与 top-k 字段建立稀疏计算的结构图景，并借助通用 MoE 机制说明一个 token 如何经过路由和专家。只解释公开字段和通用方法，不替 K2.7 补造实际 router 分数、专家语义、负载平衡策略或设备分布。

### 94.2.1 总参数、激活参数与主干层字段

K2.7 Code 模型卡报告约 1T total、32B activated parameters、61 层和 1 个 dense layer；配置给出 384 个 routed experts、每 token 8 个 routed selections、1 个 shared expert、每专家 MoE hidden size 2048、hidden size 7168。读者需要把每项数字连回其对象，不能把不同统计口径合成一个“模型大小”值。

### 94.2.2 一个代码 token 的 top-k 路由过程

从一段合成的代码输入取一个隐藏表示作为教学对象：router 对候选专家计算分数，top-k 规则选出本 token 要走的 routed 路径，选中专家变换该层隐藏表示，再按对应权重合并结果并继续主干。K2.7 配置公开 top-8 和专家池规模，但没有公开这个合成 token 的真实得分或实际专家编号；示意路径应标清为教学设定。

### 94.2.3 Routed experts 与 shared expert 的计数关系

区分配置里的 8 个 routed selection 与单独列出的 1 个 shared expert。借助一般 MoE 教学资料说明 routed bank 与共享路径的概念位置，同时保留 K2.7 未公开的组合公式、归一化细节和 shared path 的确切运行实现，不把通用架构细节冒充该固定模型 revision 的完整 forward trace。

### 94.2.4 Active 参数不等于驻留权重、FLOPs 或延迟

解释每 token 只激活一部分专家会限制专家分支的计算量，但总专家权重仍需由部署管理；真实执行还有 attention、router、shared path、dispatch/combine 和通信成本。模型卡的 32B active 不能推出模型文件只含 32B 权重、某个设备能完整驻留它们，或目标并发下的延迟和显存。

## 94.3 MLA 与长上下文配置

本节将 K2.7 配置中的低秩查询/KV 参数与 MLA 通用机制联系起来，并区分上下文上限字段、理论缓存表示与具体推理后端布局。DeepSeek-V2 原始论文支持 MLA 的通用低秩 KV 联合压缩和解耦 RoPE 解释；K2.7 的配置值不单独揭示其实际服务端缓存格式或目标硬件内存。

### 94.3.1 q 与 KV 低秩维度分别描述什么

配置给出 q_lora_rank 1536、kv_lora_rank 512、qk_nope_head_dim 128、qk_rope_head_dim 64、v_head_dim 128。解释 query compression 与 KV compression 的对象不同，并区分无旋转内容维度和携带位置线索的 RoPE 维度；数字应读作配置结构，不是运行时已测大小。

### 94.3.2 低秩 KV 表示如何改变历史状态路径

借助 DeepSeek-V2 §2.1，将传统每头分别缓存 key/value 的做法与低秩 joint latent 表示对照：较小 latent 供多个注意力头读取，位置信息采用解耦 RoPE 路径。说明这个机制为何能改变缓存表示；K2.7 的具体融合算子、缓存张量命名和 kernel 仍按其固定实现核验，不能从通用论文直接推定。

### 94.3.3 256K 和 YaRN 是上下文配置，不是质量承诺

模型卡列出 256K context，配置将 max_position_embeddings 设为 262144，rope_scaling 标注 YaRN、factor 64 和 original_max_position_embeddings 4096。它们说明公开位置扩展配置；不保证每种长代码任务都能有效检索全窗口，也不说明请求服务限额、长上下文精度或具体显存预算。

### 94.3.4 从维度字段到实际 cache 账本还缺什么

实际缓存字节数还依赖后端保留哪些张量、dtype、分页与对齐、层数实现、并发、其他 activation 与工作区。配置只提供注意力参数，无法替代目标 runtime profile；具体 serving/cache 工程回链第二十四册和第六册。

## 94.4 Native INT4：从名称读到配置

本节并列读取模型卡的 native INT4 声明和配置中可直接审计的压缩 schema，解释 group、对称量化、目标层和 ignore 模式各自能说明什么。核心结论是该 checkpoint 存在被忽略的参数模式和额外量化元数据，不能笼统描述为全模型权重全部恰好 4 bit。

### 94.4.1 模型卡的 native INT4 声明

K2.7 Code 模型卡称其采用与 K2-Thinking 相同的 native INT4 方法。该名称支持发布方对量化路线的描述，但不能单独说明每个张量的比特宽度、量化误差、恢复/反量化时的计算 dtype 或不同 runtime 的兼容情况。

### 94.4.2 group_size、symmetric 与 pack-quantized 配置

固定配置的 quantization_config 指向 compressed-tensors，以 Linear 为目标，使用 4-bit、group_size 32、symmetric group strategy 并标记 pack-quantized。解释这些字段描述的是量化粒度、数值模式和存储表示；它们不包含准确的模型文件总字节数，也不是目标 GPU 的运行内存报告。

### 94.4.3 ignore 列表与 bfloat16 dtype 字段

逐类说明 ignore 正则匹配 self_attn、shared_experts、若干 MLP projection、lm_head、vision_tower 与 mm_projector 的名称模式；另有 bfloat16 dtype 元数据。读者应将显式量化 schema、排除规则和默认 dtype 一起看，不能把任一字段孤立解释为“所有参数都是 INT4”或“所有计算都以 BF16 完成”。

### 94.4.4 总参数量不直接给出 checkpoint 和显存大小

说明 1T total 与 4-bit 字段不能直接相乘当作实际文件大小：量化规则没有覆盖所有名称模式，还会有 scale、packing、对齐及其他格式元数据；加载驻留、KV cache、临时 buffer 与设备并发另属运行实现。若给数量级演算，须明确全量打包假设与其不等于实际 artifact 的边界。

## 94.5 “Code”与长程编码结果的证据边界

本节保留少量与 K2.7 Code 命名相关的发布方任务证据，目的是区分能力声明、训练/行为变化与架构结构。coding benchmark、思考 token 统计和 Agent 系统成绩都不能证明某个 MoE/MLA/量化组件造成了改进。

### 94.5.1 Coding-focused 与 built upon K2.6 不是架构变更说明

解释模型卡把 K2.7 Code 定位为 coding-focused，并称其建立于 K2.6 之上；固定模型卡还报告更少的 thinking token 和长程任务改善。仅凭产品名或任务类别不能推断新增架构模块、训练数据类型或具体后训练目标。

### 94.5.2 Coding benchmark 数值必须带上运行条件

选取模型卡中的 Kimi Code Bench v2、Program Bench 和 MLS Bench Lite K2.6/K2.7 对照值，随表说明 Kimi Code CLI、thinking、temperature/top-p、262,144-token context 与三次运行平均。对内测 benchmark 和公开 benchmark 区分其可复核程度；这些结果仍是发布方报告的 Agent/任务系统表现。

### 94.5.3 约 30% 思考 token 下降不能归因于架构

模型卡对约 30% thinking-token 减少的总结没有在本章所查材料中给出足够定义来复算全量任务口径，也没有隔离架构、后训练、提示或 harness 的影响。正文只保留为有来源的发布方主张，不写成延迟、准确率或单位成功成本同幅改善。

## 94.6 沿一个代码 token 复走结构路径

本节将 MoE、MLA、INT4 与上下文配置放到同一条合成 token 路径中，以落实模型结构理解。轨迹解释对象如何进入层、怎样读取历史表示及经过专家分支，同时标明它不是实际权重运行、路由日志或生产缓存测量。

### 94.6.1 当前 token 的表示与历史注意力信息

取一个明确标为教学例子的代码 token 表示，说明它在注意力层生成 query，并通过 MLA 读取已有历史 KV latent 与位置线索；配置提供 q/KV rank 和 rotary/non-rotary 维度。将一般 MLA 机制与 K2.7 的具体维度分开讲，避免据此声称已观测其真实 cache tensor。

### 94.6.2 从 hidden state 经过 top-8 与 shared expert

沿同一个 token 的注意力输出继续到 MoE 层：路由分数面对 384 个 routed expert 候选，配置 top-8 选择与单独的 shared expert 计数，再由专家变换结果返回主干。专家 ID、路由权重和最终数值全是示意，不假扮 K2.7 实际激活记录。

### 94.6.3 把主干结构、权重表示和 Agent 执行收在不同层

总结 MoE 决定稀疏 FFN 的计算路径、MLA 改变历史键值表示、INT4 schema 约束部分权重存储，而长程编码任务成功还涉及未公开训练细节、运行系统与 verifier。读者应能给每项结论归属相应层级，并将通用 MoE/MLA 回链本册前文，将 Agent 与 serving 机制转交相应书册。
