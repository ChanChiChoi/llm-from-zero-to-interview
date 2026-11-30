# Gemini 4 Argon 架构与多模态披露证据（2026-11-26）

## 研究范围与检索

- 目标：为第二十一册第 95 章核实 Google DeepMind 对 Gemini 4 Argon 的公开架构、输入模态、上下文窗口、训练与实现信息；区分架构披露、接口规则、评测结果和未公开实现。
- 阅读日期：2026-11-26。模型卡页面注明发布于 2026-10-13，并声明模型卡可能随模型改进或修订更新；本记录固定本次访问页面内容，不代表未来版本。
- 检索词：Gemini 4 Argon model card sparse MoE architecture; Gemini 4 Argon multimodal inputs context window 1M; Gemini 4 Argon GraphWalks BFS F1 methodology; Gemini 4 Argon unified input output token limit long decodes; Switch Transformer sparse MoE token routing; Stanford CS336 mixture of experts lecture notes.
- 资料选择：优先读取 Google DeepMind 模型卡及其评测方法 PDF；用 Google Cloud 当前模型文档区分窗口规格与 API 长解码规则；用 Switch Transformer 原始论文和 Stanford CS336 MoE 课程材料补充通用机制与教学顺序。通用材料不用于推断 Argon 的未公开配置。

## 证据与边界

### Google DeepMind：Gemini 4 Argon 模型卡

- 来源：[Gemini 4 Argon Model Card](https://deepmind.google/models/model-cards/gemini-4-argon/)，Google DeepMind，页面显示发布于 2026-10-13；阅读位置：Model Information / Model dependencies、Inputs、Outputs、Architecture；Model Data / Training Dataset；Implementation and Sustainability / Hardware、Software；Evaluation。
- 直接支持：模型卡称 Argon 是 large-scale sparse mixture-of-experts transformer-based model；架构描述称其原生支持 text、vision、audio 输入。输入字段列出 text strings、images、audio、video files；输出字段列出 text，且将窗口描述为最高 1M input + output token。模型卡称 Argon 不是对先前模型的修改或微调。训练披露包含公开网页文档、文本、代码、图像、音频、视频和多种数据来源类别；后训练包括 instruction tuning、reinforcement learning 与 human-preference data；RL 可利用 multi-step reasoning、problem-solving 和 theorem-proving 数据。硬件/软件披露为 TPU、JAX、ML Pathways。
- 页面内未披露：参数规模、激活参数量、层数、dense/MoE 层排列、专家数量、top-k、路由函数、负载均衡、专家并行拓扑、视觉/音频/视频 encoder 与 merger、token 组织、完整训练配方和具体推理 kernel。对页面内结构关键词的检索未发现这些配置；这表示该模型卡未披露，不等于所有公开来源都永远不会披露。
- 证据等级：发布方模型卡直接披露；不等于模型权重、配置、源码或独立复现。

### Google Cloud：Argon API 与长解码合同

- 来源：[Gemini 4 Argon — Google Cloud documentation](https://docs.cloud.google.cn/gemini-enterprise-agent-platform/models/gemini/4-argon?hl=en)，Google Cloud，2026-11-26 访问；阅读位置：Gemini 4 Argon / unified input and output token limit and long decodes、token limits。
- 直接支持：文档称统一 input+output 上限为 1,048,576 token；对列出的 API，流式单个前台片段最高输出 65,536 token，非流式片段最高 32,768 token；GenerateContent 与 Interactions 的 v1beta1 可用 continuation/long decode 在多个片段间延续输出，累计输出最多到总窗口减去输入占用。文档将该项描述为 API 能力。
- 边界：这些是当前文档所列 API 表面的接口规则，会随服务版本变化；不能据此推断 Transformer 层结构、内部缓存表示或模型在 1M 长度下的通用任务质量。不能把“单段输出上限”“累计长解码输出额度”和“输入输出合计窗口”混为一项规格。

### Google DeepMind：评测方法 PDF

- 来源：[Gemini 4 Argon Model evaluation](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_argon_model_evaluation.pdf)，Google DeepMind，结果注明截至 2026-10；阅读位置：Approach / Methodology、Long Context / GraphWalks。
- 直接支持：方法文件称 GraphWalks 的 “Up to 128k” 子集包含 650 个、上下文长度不超过 128K token 的问题；“256 to 1M” 子集包含 200 个、上下文长度在 256K 至 1M 的问题。所有 Argon 分数通常为 pass@1，除非特别注明；GraphWalks 表列的是 BFS F1。模型卡表列对应 Argon 数值分别为 99.7% 和 84.2%。
- 边界：结果由发布方自算，是特定 BFS 任务、样本和长度分桶下的评测；它不是所有长上下文任务的召回率，也不隔离架构、训练数据、推理配置或评测实现的因果作用。

### Switch Transformer：通用稀疏 MoE 原始论文

- 来源：[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)，William Fedus、Barret Zoph、Noam Shazeer，2021-01-11 预印本；最终版本发表于 JMLR 23 (2022)；阅读位置：摘要与 §2 Switch Transformer。
- 用途：核对稀疏 MoE 作为条件参数选择/稀疏激活的一般定义，并提醒通信成本、训练稳定性是方法/系统关注点。模型卡自身引用此类 MoE 文献，但通用论文不说明 Argon 使用 Switch 的 top-1 路由。
- 边界：只支撑 Switch Transformer 自身定义、方法与实验；不支持 Argon 的专家数量、top-k、层布局、路由算法或性能。

### Stanford CS336：MoE 课程材料与讲解笔记

- 来源：[Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)，Spring 2026 课程页，Lecture 4 标为“Attention alternatives and mixture of experts”；[CS336 Lecture 04: Mixture of Experts notes](https://qihongruan.github.io/cs336/lec04.html)，Spring 2025 公开课程笔记。
- 用途：检查 MoE 主题适合置于架构讲解之后、GPU/并行主题之前，并观察课程如何将 FFN 替换、稀疏路由与系统成本分开组织。正文仍以本册第 21 章已建立的术语和机制为主。
- 边界：课程页支持课程单元的主题顺序；公开笔记用于发现教学组织和解释路径，不作为 Argon 事实或普遍学习效果证据。笔记中的跨模型比较及性能概括未用于本章事实主张。

## 书系映射与采用边界

- 纳入第二十一册第 95 章：稀疏 MoE Transformer 类别、模型卡输入/输出声明、合计上下文窗口、GraphWalks 特定评测、训练数据类型和 TPU/JAX/ML Pathways 元数据。
- 不纳入为 Argon 结构事实：专家数、top-k、参数总量/激活量、各模态 encoder/fusion、层数、训练 recipe、设备拓扑、kernel、生产吞吐；无直接来源时保持未知。
- 第 21 章已通讲一般 MoE router/expert 路径；第 90—93 章提供更具体的公开视觉/音频结构案例。第 95 章说明 Argon 的公开模型卡为何不足以复原同等级的内部路径，不重复既有机制教程。
- 旧章关于 AA 榜单锚点、DataCurve 缺失行、长程 coding/enterprise/cyber 工作流和安全控制面的产品/评测内容不再作为本章主线；必要的评测归因只保留 GraphWalks 这一直接关联长上下文证据，并限定其方法。
