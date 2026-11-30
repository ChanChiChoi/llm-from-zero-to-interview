# Kimi K2.7 Code 架构与量化证据记录（2026-11-26）

## 研究问题与范围

核对 Kimi K2.7 Code 的模型身份、MoE/MLA 架构字段、上下文配置和 native INT4 权重表示；确认发布方所称“长程编码改进”与公开架构证据的关系。研究重点是可从固定 revision 的模型卡与配置重建哪些内部结构，以及哪些信息仍须由部署实现或测量才能确定。本轮不研究 API 请求合同、coding Agent harness、推理服务调优或生产性能。

## 检索记录

检索日期：2026-11-26。入口包括 Hugging Face 官方模型仓库、Moonshot 官方 Kimi Code 发布与帮助文档、arXiv 原始论文、课程讲义和公开技术教程。检索词包括 Kimi K2.7 Code architecture/config/native INT4、Kimi K2.7 Code same architecture K2.6、Kimi K2.7 Code model card、MoE top-k shared expert lecture notes、MLA KV cache tutorial、DeepSeek-V2 MLA paper。

## 主要来源与支持范围

### Kimi K2.7 Code 固定 revision

- Moonshot AI，[Kimi K2.7 Code 模型卡](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/README.md)，revision 74797c9c62378b951a1f6fcf5c4631024e9b8bef，阅读章节 1–5。
  - 模型卡称该模型 built upon Kimi K2.6，定位为 coding-focused agentic model，并报告思考 token 用量约减少 30%。
  - 模型卡列出约 1T 总参数、32B 激活参数、61 层、1 个 dense layer、384 个 routed experts、每 token 选择 8 个、1 个 shared expert、MLA、256K 上下文、MoonViT 约 400M 等字段。
  - Coding 表列出 Kimi Code Bench v2、Program Bench 和 MLS Bench Lite 的 K2.6/K2.7 对照分数。脚注称 K2.6/K2.7 均通过 Kimi Code CLI、开启 thinking、temperature 1.0、top-p 0.95、262,144-token context 测试；分数按 3 次运行平均。它们是发布方任务评测报告，不隔离某个架构组件的因果贡献。
  - 模型卡称采用与 Kimi K2-Thinking 相同的 native INT4 量化方法，并称其与 K2.5/K2.6 架构相同。这是发布方陈述；权重是否相同、具体后训练变化及训练配方并未由此披露。

- Moonshot AI，[Kimi K2.7 Code 配置](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/config.json)，同一固定 revision。配置给出 hidden_size 7168、num_hidden_layers 61、n_routed_experts 384、num_experts_per_tok 8、n_shared_experts 1、moe_intermediate_size 2048、kv_lora_rank 512、q_lora_rank 1536、qk_nope_head_dim 128、qk_rope_head_dim 64、v_head_dim 128。位置字段包括 max_position_embeddings 262144 与 YaRN rope_scaling；original_max_position_embeddings 为 4096、factor 为 64。
  - quantization_config 标记 compressed-tensors、pack-quantized、Linear targets、4-bit symmetric group quantization、group_size 32。
  - ignore 列表包含匹配 self_attn、shared_experts、若干 mlp projection 名称、lm_head、vision_tower 和 mm_projector 的正则表达式。它说明该配置不能概括为所有 checkpoint 权重都按同一种 INT4 规则存储。
  - 配置中的 dtype 为 bfloat16；它与独立量化配置并列存在。仅凭该字段或“INT4”名称都不能确定特定 loader、算子计算精度、完整文件大小或运行时驻留内存。
  - 配置能支持字段和值的核对，不单独证明实际模型执行路径、服务端 cache layout、吞吐或有效上下文质量。

- Moonshot AI，[Kimi K2.7 Code 部署指南](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/docs/deploy_guidance.md)，同一固定 revision，第 255–259 行称 K2.7 Code 与 K2.5/K2.6 architecture 相同。它支持“发布方声明同架构”的表述，不提供训练等同、权重相同或跨实现性能等同的证明；部署命令与系统调参不纳入本章正文。

- Moonshot AI，[Kimi K2.6 模型卡](https://huggingface.co/moonshotai/Kimi-K2.6/blob/81bcaaa7947338ce2641983d98947bca0cc1a4d4/README.md)，固定 revision 81bcaaa7947338ce2641983d98947bca0cc1a4d4，第 295–310、397 行。其架构字段与 K2.7 Code 的主要 MoE/MLA 参数相符，并称 K2.6 与 K2.5 架构相同；该对照加强家族延续背景，不替代 K2.7 自身配置，也不证明训练或权重同一。

### 方法定义与教学组织

- DeepSeek AI，[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/html/2405.04434v5)，v5，§2.1–2.2。原始方法论文解释 MLA 的低秩 KV 联合压缩、查询与键的解耦 RoPE，以及 MoE 结构。它支持通用机制的说明，不支持 Kimi K2.7 的未公开 loader/cache 实现或性能数字。
- Anay Mehrotra，[MS&E 319: Efficient Generative Language Models, Lecture 4: Mixtures of Experts](https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf)，2026-10-01，§1–§4。用于设计从 token/router/top-k/expert/output 到 active/total 参数、shared expert 和通信成本的教学展开；不是 Kimi 模型证据。
- M. Seyfi，[LLM & VLM Course, Session 26: Attention variants—MHA, MQA, GQA, MLA and the KV cache](https://mseyfi.github.io/llm-vlm/transformers/attention-variants-1-mha-mqa-gqa-mla.html)，访问日期 2026-11-26。用于检查先建立 cache 问题、再解释 latent 与 RoPE side key 的讲解台阶及前置；其 Kimi 专属事实不作证据。

## 结论与未知边界

K2.7 Code 的 MoE/MLA 主干可由官方模型卡和固定配置直接描述；“沿用 K2.6 架构”同时是发布方声明和配置相符的版本事实。不能据此把它称作相同 checkpoint、相同训练、相同路由行为或完全相同部署。

active 参数不是模型文件驻留量、完整 FLOPs、通信成本或延迟。MoE 的实际负载、专家位置与跨设备通信，以及 MLA 的运行时缓存格式、dtype、分页、并发占用和可测性能，均需对应实现与目标硬件资料。配置字段只给出结构参数和量化 schema。

native INT4 的自然语言说明需与配置一起解读：量化规则限定到被匹配的 Linear targets，且 ignore 列表明确排除了若干组件或参数名模式。因此不能声称全模型的全部权重都恰为 4 bit，也不能用总参数量直接推出实际 checkpoint 大小或显存。

K2.7 Code 的长程编码定位、约 30% 思考 token 用量下降和 coding benchmark 得分均是发布方报告。benchmark 的工具、thinking 设置和三次运行平均需随数值一同保留；现有材料不能识别变化由架构、后训练、提示/harness、采样或任务组成中的哪项造成。当前检索未找到 K2.7 Code 专属技术报告或完整训练/后训练配方。

## 书系落点

第二十一册第 94 章聚焦 K2.7 的 MoE/MLA 配置证据、INT4 表示边界和 coding 结果的因果边界。通用 MoE 与 MLA 原理回链本册前文及第 90 章；API、多轮工具状态与 Agent harness 回链第十七/二十册；serving、cache implementation 与目标硬件实测回链第六/二十四册。
