# GLM-5 架构来源记录

核验日期：2026-11-26。研究问题是 GLM-5 的公开 MoE、MLA 与 DSA 结构，DSA 从 dense 基座迁移的报告证据，以及不同来源之间的参数口径。检索词包括 `GLM-5 DSA MLA architecture`、`GLM-5 config num_hidden_layers index_topk`、`DeepSeek Sparse Attention indexer complexity`、`GLM-5 DSA tutorial notes`。优先读取 GLM-5 v2 技术报告、固定模型配置、DeepSeek-V3.2 DSA 原报告，并并行查阅课程笔记和工程解释。本文只记录外部知识及来源证据；章节取舍和重写决定见 `progress/book-21-transformer-architecture-evolution/chapter-89-audit.md`。

## GLM-5 模型身份与结构字段

1. [GLM-5: from Vibe Coding to Agentic Engineering，arXiv:2602.15763v2](https://arxiv.org/html/2602.15763v2)，GLM-5 Team，2026-02-24 修订。阅读 §2.1、§2.1.1、附录 A 表 10。报告披露 744B total/40B active、256 个专家、28.5T 训练 token、MLA/DSA 及 DSA continued-training 路线。§2.1 正文写 layer count 为 80；附录表 10 列 3 个 dense layers、75 个 MoE layers（主干合计 78）及单独的 1 个 MTP layer。表注说参数口径包含 MTP 参数，不含 embeddings 与输出层，但报告没有解释“80”与表格计数间的差异。报告是发布方自述，不是本项目独立复现。
2. [固定 GLM-5 `config.json`](https://huggingface.co/zai-org/GLM-5/blob/c35b39f62af17ae76fd6dc5e95a7824d8c01a207/config.json)，revision `c35b39f62af17ae76fd6dc5e95a7824d8c01a207`。访问于 2026-11-26。公开字段包括 `architectures=GlmMoeDsaForCausalLM`、`model_type=glm_moe_dsa`、`num_hidden_layers=78`、`first_k_dense_replace=3`、`moe_layer_freq=1`、`n_routed_experts=256`、`num_experts_per_tok=8`、`n_shared_experts=1`、`index_topk=2048`、`index_n_heads=32`、`index_head_dim=128`、`q_lora_rank=2048`、`kv_lora_rank=512`、`qk_nope_head_dim=192`、`qk_rope_head_dim=64`、`qk_head_dim=256`、`v_head_dim=256` 和 `max_position_embeddings=202752`。这些字段描述固定配置，不给出完整训练 recipe、全部 cache 布局、生产 kernel、hardware profile 或任务级有效上下文质量。`index_topk` 是候选参数，不足以证明每种执行路径最终只读取恰好 2048 个 token。
3. [Transformers v5.12.0 GLM-MoE-DSA 文档](https://huggingface.co/docs/transformers/v5.12.0/model_doc/glm_moe_dsa)及[同一版本的固定实现文件](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py)，访问于 2026-11-26。文档说明该实现的 DSA indexer 使用 MLA query latent 路径，`q_lora_rank` 必须存在，并记录发布配置为 2048；固定源码支持阅读指定 Transformers 版本的实现路径。它们不证明 Z.ai 私有或其他 serving runtime 的 kernel 与性能。

## DSA 原始机制及成本边界

4. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models，arXiv:2512.02556v1](https://arxiv.org/html/2512.02556v1)，DeepSeek-AI，2025-12。阅读 §2.1 与 §2.1.1。报告将 DSA 分为 lightning indexer 与 token selection：indexer 对 query 与历史位置产生分数，ReLU 与跨 head 加权汇总得到一个位置分数；Top-k 选出 latent KV entries 后，主 attention 才在该候选集合上计算。它说明主 attention 的核心项按 $O(Lk)$ 计，而 indexer 仍扫描历史、保有 $O(L^2)$ 的序列级打分量级，尽管每个分数的成本更低。报告描述了 DeepSeek-V3.2 自己的 dense warm-up 与 sparse-training recipe；这些数字和流程不能改写为 GLM-5 的配方。
5. [NVIDIA Technical Blog: Co-Designing Sparse Attention for Efficient Long-Context Inference](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/)，Timmy Liu 与 Nidhi Bhatia，2026-11-17，访问于 2026-11-26。文章用 indexer → Top-k → core attention 三步解释稀疏注意力，并强调选择器仍访问整个上下文；还讨论 Top-k、索引压缩、共享、块级选择与 GPU kernel 的协同。文章中的时间比例和 kernel 测量属于其 DeepSeek-V3.2/NVIDIA 条件，不是 GLM-5 数字或跨硬件保证。

## 教学解释材料

6. [Evan Feng, GLM-5 Notes](https://fyf-spec.github.io/blogs/GLM-5-notes/GLM_Notes.html)，访问于 2026-11-26。CS336/算法笔记站上的模型专题笔记，用于观察作者怎样连接 GLM-5 的 DSA、MLA、Muon Split 与 MTP。其内容是解释性笔记而非 GLM-5 的独立技术规格；参数、结构和训练数字均回到报告与固定配置核验。
7. [Sebastian Raschka, GLM-5.3-Flash Architecture Notes](https://sebastianraschka.com/blog/2026/glm-5-3-flash-architecture-notes.html)，2026-08-26。该文用于理解 GLM-5.3-Flash 的混合注意力教学图示和与 GLM-5 系列案例的边界；其 Flash 专属结构不回填到 GLM-5 主干。本章正文只将其作为跨版本组织参考，Flash 架构以 GLM-5.3-Flash 固定资料及第 84 章为准。

## 证据分层与待核项

- **报告 vs. 配置：** 报告 prose 的 80 层与表 10 的 3+75 主干层、单列 MTP 层及固定配置的 78 层存在计数口径冲突；没有来源说明能对齐这些数字，保留为未解决差异。
- **MLA 字段：** 报告给出 576-dimension latent KV-cache；固定配置给出 `kv_lora_rank=512` 与 `qk_rope_head_dim=64`，两者可以作为字段账本理解，但不由此推出实际每请求 cache bytes、数据类型或运行时布局。
- **DSA 通用机制 vs. GLM-5：** DeepSeek-V3.2 报告可支持 DSA 的一般评分、候选选择与主 attention 分工；GLM-5 报告说明使用 DSA、两阶段迁移和自家实验结果，但没有完整发布 GLM-5 专属 scorer loss、索引召回曲线、最终候选处理边界或生产 kernel。
- **效果范围：** GLM-5 技术报告的 128K MLA/DSA 表格只支持该报告模型、任务与评估设置下的比较；作者的 1.5–2×长序列 attention-compute 主张及 GPU cost 描述不是本项目测量，也不等于端到端 latency、吞吐、质量无损或生产成本保证。
- **模型家族：** GLM-5.2 的 IndexShare/MTP 由第 86 章承接，GLM-5.3-Flash 的 KDA/稀疏注意力混合由第 84 章承接。不能因为名字同属 GLM-5 系列就迁移配置、训练结果、runtime 路径或性能数字。
