# 第 89 章 GLM-5：MoE、MLA 与 DSA 的长上下文架构

本章围绕 GLM-5 如何把稀疏专家容量、MLA 历史表示与 DSA 的内容寻址组合为长上下文主干展开。读者需要能沿 token 的前馈路径说明 MoE 专家选择，沿历史读取路径说明 MLA latent cache 与 DSA indexer/主 attention 的分工，并判断相关计算、缓存与召回代价。章内以 GLM-5 v2 技术报告和固定配置为模型证据，以 DeepSeek-V3.2 报告解释 DSA 通用机制；层数口径冲突、报告自述与实现边界都要明确保留。GLM-5.2 的 IndexShare/MTP 与 GLM-5.3-Flash 的混合架构交由第 86、84 章承接。

## 89.1 GLM-5 的模型身份与结构账本

本节固定讨论对象和配置口径，再把 MoE 总容量、每 token 激活路径、层类型与上下文位置字段放在同一结构账本中。技术报告正文的 80 层陈述与附录表中 3 个 dense、75 个 MoE 主干层以及配置的 78 个 hidden layers 不一致；本章须并列呈现证据，不推测计数定义。模型总参数、激活参数和配置位置上限各自说明不同问题，不能替代 resident weight、cache、通信、任务质量或端到端延迟测量。

### 89.1.1 报告层数与固定配置的冲突

核对 arXiv v2 §2.1 prose、附录表 10 的 dense/MoE/MTP 计数、参数统计脚注以及固定 `config.json` 的 `num_hidden_layers`。写明可确认的各项数值，指出来源没有解释 80 与 78 的关系；避免把 MTP 层、主干层和模型执行层次擅自相加或调和。

### 89.1.2 Total、active 与最大位置数各自回答什么

围绕 744B total、40B active、28.5T training tokens 和配置的 202,752 最大位置字段，区分参数容量、每 token 激活口径、训练 token 规模和位置范围。说明这些量不能单独导出模型驻留显存、真实批次延迟、长程证据找回能力或所有任务都能有效使用的上下文长度。

### 89.1.3 Dense 与 MoE 层及路由字段

结合报告的 3 dense +75 MoE 表项和配置的前三层 dense/每层 MoE 频率、256 routed experts、top-8 与 1 shared expert，说明每个 token 的稀疏路径如何经过路由专家并与 shared 分支共同参与。配置中的 `scoring_func`、`topk_method` 与缩放字段只能作为固定 revision 的实现线索；除非来源明确，不能据字段名称补写完整负载均衡算法。

## 89.2 MLA-256：用 latent KV 表示历史

本节解释 MLA 把每个历史位置需要保留的键值信息映射到较紧凑的潜在表示，DSA 之后再对其中筛出的条目做内容读取。应区分 query 低秩路径、KV latent、旋转位置子空间和每头 QK/V 维度；用报告与配置对照 GLM-5 的 576 维 cache、512 维 KV latent、64 维 RoPE 部分及 256 维 QK 结构。报告关于 MLA-256 与 Muon Split 的设计理由属于发布方实验结论，不是通用硬件性能保证。

### 89.2.1 Query latent 与 KV latent 分别保留什么

说明 `q_lora_rank` 与 `kv_lora_rank` 对应不同投影路径；MLA 的缓存对象是低秩键值潜表示及其位置相关部分，不是把完整 token 文本压成摘要。交代压缩历史表示减少了什么存储对象，也指出读取时仍需投影/点积，不能把 latent 维度直接等同为真实服务 cache 字节数。

### 89.2.2 576 维缓存与 QK 位置子空间

依据固定配置列出 512 维 KV latent 与 64 维 RoPE 子空间，并区分 192 维 NoPE QK 部分、256 维合计 QK head dimension 和 256 维 value head dimension。说明这些数字描述不同向量与配置字段；只有在声明 dtype、层数及其他索引状态后，才能估计缓存账本，不能只拿 576 推断完整显存。

### 89.2.3 MLA-256 与 Muon Split 的训练/解码取舍

概括 GLM-5 报告的设计：按 head 分块对 Q/K/V 上投影使用 Muon 正交化，使各头更新尺度可分；报告比较 576 维 latent KV 与 GQA-8，并把 query-key head 维度从 192 调到 256、减少三分之一 heads 作为 MLA-256 路线，以维持训练计算/参数口径并降低报告所述 decode 计算。表格数据绑定报告的 GLM-9B/模型对照实验，不能外推为任意任务的质量或硬件速度。

## 89.3 DSA：从相关性评分到稀疏主注意力

本节解释 DSA 的访问决策分成候选选择与内容读取两部分：轻量 indexer 对当前 query 的可见历史位置打分，Top-k 留下候选 latent KV 条目，主 attention 再在这些条目上计算自己的注意力权重与输出。要区分 indexer 分数、候选集合和最终 attention 权重，并对照固定窗口模式说明 DSA 的 query-conditioned 选择。DeepSeek-V3.2 报告支撑一般机制；GLM-5 的配置和报告确认其采用 DSA，但没有完整披露 GLM-5 专属训练损失和生产实现。

### 89.3.1 Indexer 为当前位置筛选历史位置

说明对当前位置 `t`，indexer 使用查询侧表示与历史位置键产生逐位置分数；位置不在因果可见范围内时不可被选择。分数是“是否让主 attention 有机会读取”的筛选信号，不是主 attention 的 softmax 权重，也不是位置本身的语义摘要。

### 89.3.2 Top-k 候选与 MLA 主 attention 的衔接

用 DeepSeek-V3.2 报告的 DSA 形式说明跨 indexer heads 汇总 ReLU 激活分数，再对 key/value latent 条目做 top-k 选择，随后以当前层 query 在这些候选上计算 attention。将通用公式明确标为 DSA 原始报告形式，不声称 GLM-5 的全部 scorer/kernel 与此逐项相同；配置 `index_topk=2048` 也只表示公开候选字段。

### 89.3.3 内容选择与固定稀疏模式的区别

比较固定滑窗或预设连接图与由当前 query 内容决定的 DSA 候选集合，说明选择灵活性、历史扫描成本和候选漏检风险各自来自哪一环。关联第 19 章稀疏注意力概念入口，避免把 DSA 解释成传统 softmax 后截断，也不将模型配置的 top-k 等同于所有请求下最终被读取的 token 数。

## 89.4 跟踪一次 DSA 读取并拆开成本

本节把 indexer 与主 attention 连成可复述的具体执行，并让读者沿同一 query 区分“评分—筛选—读取—聚合”。之后将长序列主 attention 的 $O(Lk)$ 项与 indexer 对历史打分的 $O(L^2)$ 量级分开，补上 top-k、索引存储、gather、带宽和召回代价。NVIDIA 工程文章可用于呈现实现协同问题，但其中 DeepSeek/NVIDIA 测量不可写成 GLM-5 结果。

### 89.4.1 从历史候选到 attention 输出的执行轨迹

以合成历史位置、明确标记的教学分数和少量向量，跟踪当前位置如何产生 indexer 分数、应用因果约束并选出 top-k；再使用同一候选集合展示主 attention 如何重新计算内容权重并合成输出。让读者看到 indexer 排名与主 attention 权重是两个计算结果，所有示例数字均标为教学设定。

### 89.4.2 主 attention 与 indexer 的序列复杂度

依据 DSA 原报告区分选出 k 个条目后的主 attention $O(Lk)$ 与仍扫描前缀的 indexer $O(L^2)$ 量级，解释较小维度和 kernel 融合会改变常数但不会自动消除扫描。区分整段 prefill 的总量级与单个 decode query 随前缀增长的工作，不把稀疏主 attention 写成整套机制线性复杂度。

### 89.4.3 召回、缓存和硬件实现三本账

分别检查候选是否保留关键历史证据、MLA latent 与 indexer 状态各占哪些 cache、top-k 与 gather 是否抵消理论计算节省。说明 index recall、evidence recall、任务成功率、prefill/decode latency 和吞吐是不同指标；无 GLM-5 专属实测时给出待测项，而非编造加速比。

## 89.5 从 dense 基座迁移到 DSA 的训练证据

本节说明为何 DSA 不仅是推理时的稀疏开关：候选选择改变了模型能读取的信息集合，模型需在 sparse pattern 下继续适配。区分 DeepSeek-V3.2 论文公开的通用 indexer warm-up/稀疏训练目标与 GLM-5 报告提供的自家流程字段，避免把前者的 1000 steps、token 数或学习率搬到 GLM-5。报告长上下文结果只支持其所列任务与设置，不等于普遍质量无损。

### 89.5.1 Dense warm-up 如何为 indexer 建立监督

依据 DeepSeek-V3.2 报告说明一种公开 DSA 训练路径：先保持 dense attention、仅更新 indexer，使其位置分布对齐聚合后的主 attention 分布；进入 sparse stage 后再在 top-k 集合上适配。明确这是 DeepSeek-V3.2 的通用方法证据，用来解释训练问题，不是 GLM-5 专属配方。

### 89.5.2 GLM-5 报告披露的迁移阶段

记录 GLM-5 从 mid-training 末尾的基座继续训练，先进行 1000-step dense warm-up（每步 14 条 202,752-token 序列、报告所述最高学习率 5e-3），再进行 20B-token sparse adaptation；附录另给该阶段的固定学习率。报告未提供足以恢复完整 GLM-5 indexer loss、实现、训练数据逐项配比或本地复现的全部信息，需把公开阶段描述与未知内容分开。

### 89.5.3 MLA/DSA 长上下文表格的证据边界

按原报告列出 128K 的 MQ-NIAH、MV-NIAH、SQuAD 与 HotpotQA 对照结果，保留 DSA 在 HotpotQA 较低的结果。说明样本、评估任务、作者训练和来源限定，不把四项任务概括成普遍等价或质量完全不变；报告自述的 attention-compute 降幅不能替代端到端独立测量。

## 89.6 GLM-5 系列边界与架构结论

本节把 GLM-5 主干与后续版本的变化分开，避免以相同系列名称混并配置。GLM-5.2 的跨层 IndexShare/MTP 由第 86 章展开；GLM-5.3-Flash 的 KDA 与稀疏注意力混合由第 84 章展开。本章最后归纳从配置、结构、候选召回到实测性能需要的证据层级，并指出报告中 slime、异步 RL 与 Agentic Engineering 属于训练系统和 Agent 工作流，不是 DSA/MoE/MLA 主干的组成部分。

### 89.6.1 GLM-5.2 的 IndexShare 与 MTP 属于增量专题

说明 GLM-5.2 的跨层共享 indexer 改变的是候选选择的重复计算，MTP 则关联未来 token 预测与推测生成；二者不能倒写成 GLM-5 本章配置。指向第 86 章及第 24 册 MTP 章节，完整机制分别在那里承担。

### 89.6.2 GLM-5.3-Flash 是独立混合架构案例

以第 84 章承接 GLM-5.3-Flash 的 KDA/稀疏注意力、mHC 与视觉路径；说明不得将其递归 state、层布局、视觉模块或效率数字迁移为 GLM-5 主干的事实。

### 89.6.3 配置、报告、实现与实测分别支持什么

总结固定配置字段、技术报告自述、通用 DSA 原始论文、固定版本框架源码和目标硬件测量的不同证据作用。围绕 80/78 层差异、`index_topk=2048`、MLA cache payload 和报告 attention-compute 主张，明确哪些已公开、哪些仍待 index/evidence recall、完整 kernel、目标硬件和独立任务评估。

## 89.7 检查架构理解与面试讨论

用面试讨论和练习确认读者可以沿具体 token 路径解释 MoE、MLA 与 DSA，而不是只背参数表。题目应要求区分总参数与激活参数、latent cache 与索引状态、indexer 候选与主 attention 权重、稀疏主 attention 与整层复杂度，并能识别来源矛盾和不支持的性能推断；练习结果使用教学设定，不能冒充 GLM-5 复现。

### 89.7.1 面试追问：从路由、缓存与候选访问解释设计

围绕 GLM-5 的 total/active 参数、MoE dispatch、576 维 latent KV、DSA top-k、indexer 复杂度和 80/78 层冲突设计问答焦点。答题要求从执行对象与证据来源解释，不以单个数字直接推导显存、速度或召回保证。

### 89.7.2 练习：账本计算与候选漏检分析

安排配置核对、synthetic DSA top-k 与 attention 权重追踪、dense 与 sparse 的复杂度拆分、MoE 专家负载与 MLA latent cache 字节估算。所有 dtype、向量、scores 和执行数据均显式声明为教学假设；练习不运行 GLM-5 权重、不复现报告或生产 runtime。
