# GLM-5.2 IndexShare 与 MTP 来源记录

检索日期：2026-11-25

## 研究问题

核对 GLM-5.2 的跨层 index 复用如何改变 DSA 的信息访问路径，MTP 与 IndexShare/KVShare 如何关联，以及公开配置和消融分别能证明什么。检索入口为 Hugging Face 模型团队博客/固定配置、arXiv 论文、Stanford MS&E 319 课程讲义和 Hugging Face 固定版本文档；以英文术语检索，并阅读直接支持结构与教学机制的页面原文。检索组合包括 `GLM-5.2 IndexShare DSA`、`GLM-5.2 MTP KVShare training inference`、`IndexCache DSA cross-layer index reuse`、`MTP speculative decoding lecture notes` 和 `rejection sampling end-to-end TV loss`。版本范围固定为 GLM-5.2 配置 revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`、IndexCache v1、MTP rejection-sampling v1、Transformers v5.20.0 和 Stanford Autumn 2026 讲义；未将滚动文档或异版本模型结果并入 GLM-5.2 事实。

## 来源与支持范围

1. [GLM-5.2: Built for Long-Horizon Tasks](https://huggingface.co/blog/zai-org/glm-52-blog)，Z.AI 团队文章，2026-06-17。文章的 Architecture for 1M Context 部分称 GLM-5.2 每四个 Transformer 层共用一个轻量 indexer：首层产生 top-k indices，四层使用同一组 indices，因此后三层省去 indexer dot product 与 top-k；IndexShare 从 128K 序列长度的 mid-training 开始使用。文章也公开 MTP 的设计目标、训练/推理 KV 不一致说明及消融。文中 1M context、2.9× per-token FLOPs 与最高 20% acceptance length 都是发布方报告，不是本项目独立测量。
2. [GLM-5.2 固定 revision 配置](https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/config.json)，revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`。可复核字段包括 `architectures=GlmMoeDsaForCausalLM`、`model_type=glm_moe_dsa`、`num_hidden_layers=78`、`max_position_embeddings=1048576`、`index_topk=2048`、`index_topk_freq=4`、`index_share_for_mtp_iteration=true`、`indexer_types`、`num_nextn_predict_layers=1`。这些是该 revision 的配置事实；配置位置上限不是所有任务都有效使用 1M token 的证据。`num_nextn_predict_layers=1` 不能直接解释为只做一个推测步，也不能与七步消融相混。
3. [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/html/2603.12201)，arXiv:2603.12201v1，2026-03-12，作者来自 Z.ai 与清华大学。论文将 DSA 描述为“轻量 indexer 先选 top-k，主 attention 再读取候选”：主 attention 只处理选定位置，但每层 indexer 仍需扫描历史并为 query 打分，整段 prefill 的 indexer 工作量随序列长度呈平方级增长；跨层复用可减少这部分计算。IndexCache 另有 training-free greedy layer selection 与 training-aware multi-layer distillation 两条方案。30B DSA 的 1/4 retention 在 200K 条件下报告最高 1.82× prefill 和 1.48× 单请求 decode；这些数字只属于论文中的特定模型、硬件和服务设置。论文对 GLM-5 的数字存在表述差异：摘要称至少 1.3×，Figure 1 caption 称约 1.2×，正文实验段另称至少 1.3×。GLM-5 实验是 GLM-5 基座的相关研究，不是 GLM-5.2 官方博客所述四层 IndexShare 配方的逐项复现。
4. [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/html/2602.15763)，arXiv:2602.15763，GLM-5 基座技术报告。§2.1 描述前代 MTP 参数共享如何回应训练—推理差异，并介绍 DSA；只作为 GLM-5 系列背景，不将它当作 GLM-5.2 专属实现说明。
5. [Breaking Entropy Bounds: Accelerating RL Training via MTP with Rejection Sampling](https://arxiv.org/html/2606.12370)，arXiv:2606.12370v1，Qwen 团队，2026-06-10。论文研究 MTP、rejection sampling 和 end-to-end TV loss 对 RL rollout 接受率的作用。Z.AI 博客将 rejection sampling 标为受该工作启发；论文中的 Qwen 实验和吞吐结果不能迁移为 GLM-5.2 结果。
6. [Speculative Decoding and Efficient Inference, Lecture 10](https://web.stanford.edu/class/msande319/lectures/lecture-10-slides-animated.pdf)，Stanford MS&E 319，Autumn 2026。课程讲义将 draft、target 一次验证、接受规则与 rejection residual 的目标分布关系逐步展开，并以 DeepSeek-V3 MTP 说明训练模块可在推理时充当 drafter。用于选择通用讲解路径，不是 GLM-5.2 实现证据。
7. [Assisted decoding](https://huggingface.co/docs/transformers/v5.20.0/assisted_decoding)，Transformers v5.20.0 固定版本文档。说明通用 assisted/speculative decoding 的候选生成与 target verification；页面提示已有更新版本，故只作该版本的教学/接口说明，不推断 GLM-5.2 runtime 支持情况。

## 机制综合与边界

- DSA 的 top-k 集合决定主 attention 读取哪些历史位置。IndexShare 复用的是候选位置索引；它不等于复用各层 hidden state、attention 输出或模型参数。层间 query 不同意味着候选覆盖和质量需要独立评估。
- GLM-5.2 发布博客给出每四层复用及 3/4 层省去 indexer dot product/top-k 的结构描述；公开配置的 `index_topk_freq=4` 与此一致。不能把它改写为总 attention FLOPs、总模型 FLOPs或端到端延迟都下降 75%。
- 发布方所称 2.9× per-token FLOPs 是 1M context 条件下的架构 FLOPs 声明；来源没有给出足以让本项目独立复算该总量的完整层级分解、硬件 profile 或 workload 测量。
- MTP 同时关联训练期未来 token 预测目标与推理期 draft 模块。GLM-5.2 博客称 MTP 参数跨步骤共享；七步是博客所述消融训练和推理设置，不是固定配置中显式 MTP 层数的同义表达。
- 博客给出的 MTP 机制问题是后续步骤的 hidden state 来源不同：推理第二步中前缀隐藏状态来自 target，下一位置可能来自 MTP；若据此生成混合来源 KV，训练与推理输入就不一致。其公开方案复用 IndexShare，并在训练中复用首个 MTP step 的 KV cache 与 top-k indices，使相应 cache 只含 target 来源的 KV。这里仅复述发布方解释，不推断未披露的 kernel/cache 生命周期实现。
- acceptance length 消融为 coding 场景，采用 GLM-5.1 backbone 与训练数据，训练/推理均设 7 个 MTP steps：4.56 → 5.10（IndexShare+KVShare）→ 5.29（加 rejection sampling）→ 5.47（加 end-to-end TV loss）。它报告接受长度，不直接证明 GLM-5.2 线上生成速度提高 20%。
- IndexCache 与 IndexShare 有共同的跨层 index reuse 原理，但 IndexCache 的 layer selection、蒸馏目标、保留比例和实验基座有额外定义；未发现来源说明 GLM-5.2 使用了 IndexCache 的 greedy search 或 multi-layer distillation 训练法。

## 未核实事项

来源没有提供 GLM-5.2 对不同任务与层的 index recall、长程证据召回、候选漏失后的质量变化、完整 MTP kernel/profile、目标硬件端到端速度、各运行时的 cache 行为或本项目独立复现。因此相关性能结论保留为发布方声明，架构配置不外推为质量和延迟结论。
