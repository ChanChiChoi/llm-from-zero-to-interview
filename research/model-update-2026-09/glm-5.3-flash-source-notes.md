# GLM-5.3-Flash 架构与视觉闭环证据记录

研究日期：2026-11-25  
研究范围：核验 GLM-5.3-Flash 的公开模型身份、固定配置、混合注意力、IndexPool、mHC、视觉输入/闭环描述及发布方效率主张，为第二十一册第 84 章提供来源证据。  
证据状态：结构字段与发布声明为 source-backed；未运行 checkpoint、API、serving runtime 或 benchmark，也未独立测量任何速度或质量指标。

## 检索过程

- 平台：Z.ai 官方博客与开发文档、Hugging Face 模型仓库、Transformers 文档、SGLang 官方 cookbook、arXiv、研究者技术博客。
- 检索词：GLM-5.3-Flash config.json layer_types kda_layers；GLM-5.3-Flash IndexPool weighted pooling；GLM-5.3-Flash mHC Sinkhorn；GLM-5.3-Flash visual coding loop；GLM-5.3-Flash architecture notes KDA sparse attention。
- 先读发布方模型卡/产品资料和固定配置，再读官方框架文档确认配置字段语义；用 mHC 原论文核验 Sinkhorn 次序，并用研究者架构笔记比较怎样展示层表。
- 检索重点：标准 GLM-5.3 与 Flash 的模型身份；attention/MLP 两种层排布；稀疏检索候选与历史表示的对象边界；视觉功能声明与外部执行器边界；发布方效率数字的分母及不能外推范围。

## 核验后的模型身份和配置字段

### 模型身份

- [GLM-5.3-Flash 模型卡](https://huggingface.co/zai-org/GLM-5.3-Flash)称其从 newly trained base model 开始，并重新设计架构和训练 recipe；卡片报告 320B total、18B active，并称其为 GLM-5 系列首个原生多模态模型。
- [标准 GLM-5.3 官方文档](https://docs.z.ai/guides/llm/glm-5.3)称其沿用 GLM-5.2 基座，主要更新来自 post-training。两者是不同证据对象；不能把 GLM-5.3 的层表、训练报告或 benchmark 结论迁移给 Flash。
- [GLM-5 技术报告](https://arxiv.org/abs/2602.15763)不是 GLM-5.3-Flash 专属完整训练报告。模型卡链接到该报告不构成 Flash 全 recipe 披露。

### 固定配置 revision

- 固定配置：[config.json，revision `b98f72538870b0dbf6b796581c19b99527eb6089`](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/b98f72538870b0dbf6b796581c19b99527eb6089/config.json)，2026-11-25 访问。
- 配置架构名为 `Glm5NextForConditionalGeneration`，文本主干为 45 层、hidden size 4096；`layer_types` 包含 34 个 `linear_attention` 与 11 个 `deepseek_sparse_attention`。按索引还原为 11 组 KDA、KDA、KDA、稀疏层，再追加末尾 KDA。
- 官方 [Transformers GLM5-Next 文档](https://huggingface.co/docs/transformers/main/en/model_doc/glm5_next)把线性层解释为 KDA，把 MLA/DSA 路径描述为 indexed/sparse attention；[SGLang cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)也写作 34 KDA + 11 NoPE sparse MLA。
- 配置把前三个 MLP layer 标为 dense，之后的 MLP 为 sparse；MoE 字段为 288 routed experts、8 experts/token、1 shared expert。attention 层类型和 MLP 类型是两套不同字段，不能混作一种稀疏化。
- 配置含 `max_position_embeddings=1048576`、`index_topk=2048`、`index_kpool=4`、`index_kpool_compress=true`、`index_kpool_always_select_tail=true`、`kv_lora_rank=512`、`mla_use_nope=true`。
- mHC 字段为 `mhc=true`、`hc_mult=4`、`hc_sinkhorn_iters=20`。这些配置字段能确认 checkpoint 声明，不证明 Flash 独立的训练收益或完整生产 kernel。
- 配置还列出 `index_share_for_mtp_iteration=true`。此字段与 MTP serving 的运行策略相关；第 84 章不展开 speculative decoding/runtime，以免将 architecture case 写成 serving manual。

## 关键机制与证据边界

### KDA 与稀疏 MLA/DSA 混合

- KDA 层使用递归状态；它不同于为每个历史 token 保留可独立寻址 K/V 的显式 attention cache。通用状态更新机制由本书第 61 章及其 KDA 研究资料主讲，本轮对 GLM 的事实限定为固定配置层类型和官方框架文档映射。
- 稀疏层先经 indexer 选择候选位置，再对候选执行 sparse MLA/DSA 内容读取。indexer key、主 attention 历史表示与最终 attention 权重是不同对象；单靠 layer type/config 不能恢复所有 runtime tensor layout。
- `index_topk=2048` 的语义由 Transformers GLM5-Next 配置文档解释为 sparse-attention positions selected by the DSA indexer。固定配置还有四合一 key pooling与 tail 保留字段；不得把单一 top-k 数字直接写成所有请求模式下恰好参加 attention 的原始 token 总数。
- [Z.ai 官方博客](https://z.ai/blog/glm-5.3-flash)称 IndexPool 将 4 个 indexer key vectors 经 weighted pooling 压成 1 个，用于降低 1M context 下 indexer 的延迟与内存开销。公开资料没有给出足以重建完整权重生成函数的细节，不能虚构 pooling 公式。
- 本轮未找到 Flash 专属的公开候选 recall、long-context needle 测试或模块级 ablation。候选漏检与下游质量关系应写作机制风险和待测指标，而非已报告失败率。

### mHC 次序

- [mHC 原论文 arXiv HTML v2](https://arxiv.org/html/2512.24880v2)定义 residual mixing 的非负、行/列和约束。Sinkhorn 从指数化 logits 开始；论文 Eq. 9 写作先列归一化、再行归一化，采用 20 轮作为实验实践值。有限迭代不能称为严格双随机约束。
- Flash 的配置列 `mhc=true`、`hc_mult=4`、`hc_sinkhorn_iters=20`，但没有因此公开 Flash 对 mHC 的独立 ablation 或因果提升。矩阵级保证、残差项与整层边界详见[第 78 章 mHC 研究记录](../book-21-transformer-architecture-evolution/mhc-manifold-constrained-hyper-connections-2026-11-25.md)。

### 多模态与视觉闭环

- [Z.ai GLM-5.3-Flash 文档](https://docs.z.ai/guides/vlm/glm-5.3-flash)列出 video/image/text/file 输入与 text 输出，并给出截图/网页、Office、视频、Blender、游戏和 computer-use 工作流示例。它支持产品文档公开的模态/工作流描述，不支持未披露的 encoder 训练 recipe、视觉 token 成本或独立成功率。
- 官方 visual coding workflow 可概括为模型观察输入、提出代码/工具动作、外部环境执行、返回新的截图/行为观察、模型再迭代。执行器、权限、沙箱和最终 verifier 属于宿主系统；“self-judgment”是发布方能力描述，不是完备独立验收。
- SGLang main cookbook 提到 24-layer vision encoder，但这属于 serving/implementation 文档的实现说明。本章未将它提升为独立官方训练披露，也未扩写视觉 encoder 内部机制。

### 官方效率主张

- Z.ai 文档称 Flash 相对标准 GLM-5.3 的 attention computation 减少约 3.01×、KV cache 减少约 4.44×。官方博客描述的结构比较口径是 per-token/per-head/per-layer attention compute 与 BF16 average KV cache per layer；这两项是发布方结构比较，不是本地 serving profile。
- 官方博客另一处把 320B/18B 与 45/92 层同 GLM-4.5 系列作比较。该 baseline 与开发文档的 3.01×/4.44×标准 GLM-5.3 比较是不同陈述，不应拼成一个统一对照表。
- 没有据此推断任意硬件、dtype、batch、上下文或请求负载下的端到端 speedup；也没有把 1M position limit 写成 1M 任务质量保证。

## 教学来源与结构用途

1. Sebastian Raschka, [GLM-5.3-Flash Architecture Notes](https://sebastianraschka.com/blog/2026/glm-5-3-flash-architecture-notes.html), 2026-08-26。文章用 34 KDA/11 MLA-DSA、四流 mHC 与 45 层图示形成架构地图；用于教学组织和术语对照，参数以固定配置复核。
2. Hugging Face [Transformers GLM5-Next docs](https://huggingface.co/docs/transformers/main/en/model_doc/glm5_next)。适合核对字段的抽象含义和视觉 config 类型；页面为滚动文档，默认值与当前 checkpoint 有差异。
3. SGLang [GLM-5.3-Flash cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx)。适合观察实现层如何把 KDA recurrent state 与稀疏 MLA/KV 分开；mutable main 不能证明某个 release、目标硬件或生产 SLO 已通过。
4. DeepSeek V3.2 [模型与技术资料入口](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/assets/paper.pdf)提供 DSA indexer 一般机制背景，不替代 GLM-5.3-Flash 的固定配置与 IndexPool 发布方描述。
5. 本书第 61 章 KDA、第 64 章 NoPE、第 78 章 mHC、第 83 章 QSA/GR 是面向读者的相邻机制入口；这些章节能帮助安排前置，但不替代本轮对 Flash artifact 的查阅。

## 版本差异和未核验项

- 本次读取的固定 config 使用 `index_kpool=4`，而滚动 Transformers 文档的配置类默认值写作 `index_kpool=16`；固定 config 的 `layer_types` 使用 `deepseek_sparse_attention`，文档类型定义则出现 `indexed_attention` 名称。模型实例数值和枚举名称应以 pinned artifact 为准，文档只用于解释字段意图。
- `index_topk=2048`、pool/tail 规则的最终可见 token 展开语义仍依赖指定实现；没有跨 SGLang/vLLM revision 做逐文件或运行时验证。
- 未运行代码、模型、API、kernel、benchmark 或服务进程；未复现官方 3.01×/4.44×、视觉任务成功率或 serving speedup。
- 未确认视觉编码器所有层、patch/merge 与时间编码字段在固定模型仓库文件中的完整声明；本章只引用官方公开输入模态与工作流，不外推视觉主干结构。
