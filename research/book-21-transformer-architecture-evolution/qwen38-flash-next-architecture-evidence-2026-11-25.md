# Qwen3.8-Flash-Next 架构证据记录

检索日期：2026-11-25。研究对象是 Qwen3.8-Flash-Next 的公开架构、训练阶段与作者报告证据；不把同名托管产品、Qwen3.8-Max 或相邻 Qwen3.5/3.6/3.7 型号混作同一权重。此记录只存新知识与来源证据；章节取舍和正文精修状态另记在 `progress/`。

## 来源与版本

| 来源 | 版本和阅读位置 | 可支持的内容 | 不能据此推出 |
| --- | --- | --- | --- |
| [Qwen Team, *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*](https://arxiv.org/abs/2608.30320v1) | arXiv v1，2026-08-31；重点阅读 §2.1–2.3、§3.1–3.3 与 §4；QSA 方程 (12)–(20)、GR 方程 (29)–(34)、表 1/5/7–11、图 4–13 | 报告作者对模型结构、消融设置、训练配方、作者自报 benchmark、效率和稳定性结果 | 未公开配置、第三方实现的运行行为、独立复现或任意模型/硬件上的普遍速度收益 |
| [QwenLM 官方仓库 README](https://github.com/QwenLM/Qwen3.8-Flash-Next) | `main`，2026-11-25 检索；Introduction、模型身份及四项架构概述。仓库的技术报告 PDF 与 arXiv v1 一致 | Flash-Next 是开放权重的多模态 MoE checkpoint，也是 Qwen4 架构的早期预览；官方对 GDN+QSA、4 路 GR、N-gram 和 Muon 的摘要说明 | `main` 的永久固定行为；摘要不能代替报告推导 |
| [Qwen/Qwen3.8-Flash-Next 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md) | 固定 revision `812d96e10a0dd82b69d749e68693698cf6c36daa`，API 元数据报告最后修改于 2026-11-07；Model Overview 和 Highlights | 官方模型卡给出的当前规格：48 层、3 个 GDN/linear-attention 层后接一个 QSA/full-attention 槽、125B 主模型、额外 51B N-gram 表和 4B MTP、约 6B 激活参数、QSA 预算 2048 tokens、4 个 indexer query heads 等 | 由单个规格字段推断端到端延迟、显存或 benchmark；参数统计口径不能混成一个“总参数”数字 |
| [Qwen/Qwen3.8-Flash-Next `config.json`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) | 同一固定 revision；`text_config` 与 `vision_config` | 结构实现配置：`full_attention_interval=4`、`hc_count=4`、`hc_lowrank=320`、`indexer_budget=2048`、压缩率 4、indexer 4Q/1K、N-gram size 3、20M slots、PLE layer ID 2、48 层等 | `layer_types: full_attention` 本身不能反驳模型卡中的 QSA 设计；配置名不能单独说明该层的稀疏索引执行细节 |
| [Qwen/Qwen3.5-397B-A17B 固定 revision 模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/7f74e137107f2d2e056d995ef37f898a1f270d8d/README.md) | 固定 revision 7f74e137107f2d2e056d995ef37f898a1f270d8d；Model Overview / Hidden Layout | 支持本章将 Qwen3.5 简述为每三层 Gated DeltaNet 后接一层 Gated Attention 的混合路线背景 | 不支持将其层布局、产品/API 行为或 thinking 协议迁移为 Flash-Next 事实；Flash-Next 结构仍以其自身固定配置和报告为准 |
| [Keller Jordan, *Muon: An optimizer for hidden layers in neural networks*](https://kellerjordan.github.io/posts/muon/) | 作者博客，2024-12-08；Muon 定义、Newton–Schulz 近似正交化和参数类别边界 | 用于理解 Muon 对二维隐藏层权重的更新直觉，以及标量/向量、输入/输出层通常分给标准优化器的动机 | Qwen3.8-Flash-Next 实际使用的参数分组、超参数或训练稳定性；这些以 Qwen 报告为准 |
| [Stanford CS336, Spring 2026 课程主页](https://cs336.stanford.edu/) 与 [Lecture 4: Attention alternatives and mixture of experts](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf) | 2026 春季课程材料；Lecture 3 architecture/hyperparameters、Lecture 4 attention alternatives/MoE，2026-11-25 检索 | 教学组织参考：先区分历史如何存储、每 token 哪些参数参与计算，再讨论注意力替代与 MoE 如何改动成本和表达路径 | 该课程材料不报告 Qwen3.8 的事实，也不证明某种教学顺序对所有读者有效 |
| [N-Grammer: Augmenting Transformers with latent n-grams](https://arxiv.org/abs/2207.06366)；[Conditional Memory via Scalable Lookup / Engram](https://arxiv.org/abs/2601.07372) | 两项相关工作；后者另见 ACL 2026 long paper | 用作“局部 n-gram 地址可查表，形成条件记忆”这一一般思路的前例与比较入口 | 两者与 Qwen3.8 的 hash 方案、门控、词表、插入层、参数分配或硬件实现完全相同；Qwen 专属事实仍以 Qwen 报告/模型卡为准 |
| [Gemma 3n model overview](https://gemma.ai/models/gemma-3n/) | 官方模型文档；PLE 段落，2026-11-25 检索 | 提供另一个将部分 embedding 参数与主运行内存分离的架构案例，便于比较“表外置”这一设计方向 | Qwen3.8 采用 Gemma PLE 的同一机制或运行时实现 |

## 本轮核验的架构事实

### 模型身份与结构路线

- Qwen 官方仓库把 Flash-Next 标为开放权重多模态 MoE 模型及 Qwen4 架构的早期预览；它不是托管 Qwen3.8-Max 的另一个名字。模型卡另将 Qwen3.8-Flash 描述为基于 Flash-Next 并带有生产特性的托管版本，二者必须作为不同证据对象。
- 固定模型卡将主模型列为 125B、约 6B activated per token，并另列 51B N-gram embedding 与 4B MTP。该 revision 的 safetensors 元数据统计约 180B 参数。正文应保留分项口径，不能将 125B 主模型误写成 checkpoint 中的全部参数，也不能把激活参数当作驻留权重、缓存或服务容量。
- 模型卡描述 48 层，每四层为三层 GDN/linear-attention 与一层 QSA；每层均接 MoE。其模型卡摘要给出 512 个专家、每 token 10 个 routed 加 1 个 shared expert。技术报告还区分初始全注意力结构和继续预训练期间把全注意力层替换为 QSA 的阶段，正文需标清这是训练阶段转换，不把两种叙述拼成矛盾的静态规格。

### GDN 与 QSA

- 技术报告将 GDN 与全序列 attention 描述为互补路径：GDN 用固定大小递归状态压缩前缀，周期性全局 attention 保留对原始历史 token 的直接读取。Qwen3.8-Flash-Next 的初始 hybrid 为每四层一个 full-attention 槽；CPT 的 QSA 稀疏训练将这些槽转换为 QSA。
- QSA indexer 使用 MQA：每个 query token 形成轻量 query；key 按不重叠的 $r=4$ token micro-block 平均池化，再做 partial RoPE。先池化再做位置变换避免把不同 rotary phase 的 key 直接平均。block 的位置取其起始 token 位置。
- 查询只给完整可见 block 打分：对各 indexer query head 的 query/key 相似度做 ReLU 后求和；取 top blocks，展开成 token indices，并将未完成的末尾 block 加入当前 token 可见的 tail。Qwen 模型卡报告最多 2048-token 预算，对应 512 个四-token blocks；应说这是索引选择预算，而非保证所有请求最终保留的 KV 大小。
- QSA 训练先以 dense attention 的头部注意力概率作 teacher，把每个 block 内概率做 max-pooling 并归一化，训练 indexer；再以 sparse mask 训练主干和 indexer，使主干适应被选上下文。报告记录前置 warm-up 1000 steps、每步 8 条 256K 序列（约 2B tokens），随后 8000 steps、每步 96 条 256K 序列（约 200B tokens），以及 dense 与 sparse 阶段 loss 曲线约 $10^{-4}$ 量级的差距。数字属于作者披露的训练配置，不是所有模型可移植的 recipe。
- QSA 的 RULER/indexer 消融与不少架构消融在 35B-A3B 或 25B-A3B proxy 上进行；不能把 proxy 结果说成单独测得的 Flash-Next 模型因果效果。报告的 1M-context kernel-level attention 对照把 prefill 设为 16K chunk、batch size 1，decode 设为 batch size 4 且加入 3 个 MTP steps；其 7.6× prefill、4.9× decode 数字是这一 attention-module 条件下相对 paged GQA baseline 的作者测量，不是端到端服务收益。

### Gated Residual

- GR 将每个 token 的 residual state 扩为 4 个分支。每个分支先独立 RMSNorm；低秩模块读取所有分支产生每个分支、每个通道的 sigmoid gate，逐元素调制后取均值成为 block 输入；block 输出再通过每分支一个数据依赖 scalar 写回各分支。
- GR 去掉 HC/mHC 中用于分支之间传播的 $H_{\mathrm{res}}$ 矩阵。报告的理由包括避免每块额外读取整个分支状态、减少 widened residual 的内存 traffic，以及不引入需额外约束的 mixing operator。报告把 GR 与 mHC 的模型结果限定在自己的 28-layer 训练配置，并分析另一个 20-layer probe 的 branch paths。
- 作者研究过只读两个 gate 最大分支的稀疏化：pretraining loss/benchmark 变化很小，但 post-training quality 明显下降，因此未采用。FP8 residual storage 与融合 read/write 是报告中的实现/效率观察；若写入正文，需限于作者实验，不外推成任何 serving runtime 的保证。

### N-gram embedding 与参数/带宽账本

- 报告把短 n-gram（终止于当前 token 的局部 token 串）用作 embedding table 的确定性查找键，使用 multi-head hashing；retrieved embedding 通过 contextual gate 融入指定层 residual。固定模型卡列 N-gram size 3、20M slots 和第 2 层注入；模型卡列 51B N-gram embedding 参数。
- 该结构增加存储容量，但只按输入触发稀疏 lookup，不等价于每个 token 激活同等大小的 dense FFN。host-memory prefetch 可以与前层计算重叠是作者报告的架构/训练工程设计；需分别考虑表容量、数据传输、查找延迟和 lookup 稀疏性。它不是外部文档检索（RAG），也不是随 token 序列增长的 attention KV cache。
- 在报告固定参数预算实验中，扩大 n-gram vocabulary 对 loss 与各 benchmark 不是同向单调收益；加入额外参数时 loss 随词表扩大而降低，但多个下游 benchmark 饱和或波动。这是作者训练设置下的消融，不证明固定架构上更大表总是更优。

### Muon、AdamW 与训练稳定性

- Muon 将 momentum 更新矩阵经 Newton–Schulz 迭代近似正交化，针对二维矩阵权重；Qwen 报告将注意力/GDN/专家及部分 n-gram 投影矩阵交给 Muon，embedding、LM head、router、GR 低秩投影、门控/向量参数交给 AdamW 或 Adam。精确分组与 Qwen 报告为准。
- 报告指出 fused QKV、GDN input 和 SwiGLU fc1 在正交化前要按语义子矩阵拆分，否则会将独立投影混成一个矩阵；Muon 带来的矩阵形状相关算力和小 kernel 调度成本需要单独处理。Megatron/TP/DP 中 Canzona 与 CUDA graph 是报告的实现方案，若提及须明确归属训练系统，不将其写成 Muon 数学定义。
- 作者报告的架构+优化器组合改变学习率/批量 scaling law，并在特定 stress test 下比旧 Qwen3.5+AdamW 配置更稳定。测试模型、token budget、4× learning-rate 条件和 spike 定义须绑定；不得将因果收益独立归给 Muon、GR 或 QSA，除非是单变量消融。

## 教学组织线索

- Stanford CS336 Spring 2026 将 resource accounting、architecture/hyperparameters、attention alternatives/MoE 分在连续课程单元。阅读顺序启发：先建立参数、历史状态和每 token 计算的不同账本，再解释 recurrent/global-sparse 路径，随后讲 MoE、residual 与 optimizer 的不同作用。
- CS336 Lecture 4 的公开课堂笔记将多个 attention alternatives、recurrent state 和 MoE 关联到“每个 token 必须做什么计算、哪些信息必须保留”的统一问题；采用这个提问作为讲解入口，不沿用其课堂段落或结论。
- Keller Jordan 的 Muon 作者博文先给更新的直觉定义，再说明 Newton–Schulz 为什么近似正交化、哪些参数应留给 AdamW，适合作为把矩阵更新和优化器适用对象连起来的教学入口。Qwen 具体设定仍回到报告核验。
- N-Grammer 与 Engram 论文可帮助把“token 单元词表 embedding”扩展为“由短局部上下文寻址的条件记忆”。两者属于方法背景，不用于替代 Qwen 报告对其 hash、gate 与层位置的披露。

## 证据边界与章内去向

- 纳入第 83 章：Qwen3.8-Flash-Next 的模型身份、GDN/QSA 混合路径、micro-block indexer、QSA 两阶段训练及作者报告证据、GR、N-gram memory、Muon/AdamW 分工、整体参数/状态/资源账本和性能主张边界。
- 只作为短版本背景：Qwen3.5 的 GDN+Gated Attention 路线及其与 QSA 的关系；Qwen3.8-Flash-Next 不是 Qwen3.5/3.6 的 API revision，也不能把后者的 Agent 评测、thinking protocol 或 MTP runtime 的材料移入本章。
- 移出第 83 章：Qwen3.8-Max 0902 的 API revision/cache/tool contract、hosted benchmark/harness、vLLM/SGLang 部署手册、与本章无直接架构关系的 Qwen3.5/3.6 独立深读、可执行服务审计脚本。它们归各自 serving、Agent、评测或其他模型案例的研究/书稿职责，不在本章创建缺失的研究笔记来维持旧段落。
- 模型卡有一层 MTP，技术报告讨论 MTP 使用 QSA index reuse 以及特定 speculative decode setting。章节只保留这一架构连接作为边界提示；完整推测解码协议、请求预算、工具运行和 runtime acceptance 另册处理。

检索结束时的待核边界：Qwen 官方发布博客使用动态页面，本轮以官方仓库、固定模型卡/config 和 arXiv v1 作为可复核事实来源；未本地下载权重、运行模型、复现 kernel、训练或 benchmark。正文的报告实验数字均按作者报告表述。
