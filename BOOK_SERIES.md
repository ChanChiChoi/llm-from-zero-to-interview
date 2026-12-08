# OpenAI 大模型算法岗系统面试二十五部曲

这个目录下规划二十五本书，并配套学习路线、知识图谱、项目路线、论文路线、面试题库、练习验收、术语表、英文面试模板和分层进度记录。

目标是系统辅导算法工程师从大模型初学者成长到能面试 OpenAI 等顶级机构大模型算法岗的候选人。

## 二十五本书定位

当前状态：前 24 本主书正文第一版已完成，`book-llm-engineer/` 补充篇第一版已完成。第二十五册围绕多轮客服流程建议项目组织，从数据与任务合同开始，按基线、难例及服务证据滚动修订目录；ABCD 提供可复现起点，企业式复杂度通过有来源标记的样本与版本化知识逐步模拟。其他书册继续按常态化精修与知识更新计划维护；其中第二十四册 `book-24-llm-inference-engine/` 当前落盘第 1-60 章已完成阶段性精修与纵向同步。

1. `book-01-core-30/`：第一册，大模型工程入门与面试主线；面向刚进入大模型领域的读者，以文本模型从输入、训练、生成到验证的工作链路建立共同基础，着重机制解释、项目决策和故障诊断，不替代专题深挖或完整项目实战。
2. `book-02-advanced-100/`：第二册，进阶 124 讲，沿建模、架构、数据、训练、对齐、Serving、应用和研究判断形成连续主线；多模态部分拆分为理解与对齐、图像/视频生成、语音交互、评估与研究四个单元。第二部分覆盖现代 Transformer 变体、SSM/S4/Mamba 与混合架构。
3. `book-03-practical-handbook/`：第三册，18 章实战项目教材，沿实现基础、训练适配、推理、RAG 证据回答、Agent 受控动作、离线评估、轨迹与线上验证、多模态选读、作品集、项目答辩、系统设计和论文复现形成可复核交付闭环；RAG 与 Agent 分章讲解并在项目接口处衔接。
4. `book-04-llm-encyclopedia/`：第四册，大模型百科全书，用于概念速查。
5. `book-05-llm-training/`：第五册，大模型训练全流程。
6. `book-06-llm-deployment/`：第六册，大模型部署与推理工程。
7. `book-07-evaluation-experiments/`：第七册，大模型评估、实验与科学方法。
8. `book-08-ai-safety-alignment/`：第八册，AI Safety、Alignment 与模型行为。
9. `book-09-data-engineering/`：第九册，大模型数据工程与数据智能。
10. `book-10-paper-reproduction-research/`：第十册，论文精读、复现与研究方法。
11. `book-11-system-design-interview/`：第十一册，大模型系统设计面试。
12. `book-12-career-interview-playbook/`：第十二册，OpenAI 大模型算法岗求职与面试作战手册。
13. `book-13-math-foundations/`：第十三册，大模型数学基础。
14. `book-14-pytorch-deep-learning-engineering/`：第十四册，PyTorch 与深度学习工程。
15. `book-15-multimodal-generative-models/`：第十五册，多模态与生成模型专题。
16. `book-16-reasoning-models/`：第十六册，Reasoning Model 专题。
17. `book-17-agent-tool-use/`：第十七册，Agent 与工具调用专题。
18. `book-18-product-business-commercialization/`：第十八册，大模型产品化、商业化与落地。
19. `book-19-practitioner-playbook/`：第十九册，资深大模型工程师实战宝典。
20. `book-20-agent-harness-runtime/`：第二十册，Agent Harness、Coding Agent Runtime 与智能体工程框架。
21. `book-21-transformer-architecture-evolution/`：第二十一册，Transformer 架构详解、升级变种、替代路线与未来架构演进，重点覆盖 Mamba、SSM、RWKV、RetNet、Hyena、Linear Attention、MoE 和混合架构。
22. `book-22-tool-protocol-ecosystem/`：第二十二册，工具协议与能力生态，覆盖模型到工具的调用合同、能力注册与发现、MCP、A2A、Skill/Plugin/Connector 形态及跨层治理、评测和平台设计；Runtime 执行与统计评估分别与第二十册、第七册分工。
23. `book-23-ai-infra/`：第二十三册，AI Infra、大模型基础设施与平台工程，重点覆盖 GPU 集群、网络、存储、调度、训练平台、推理平台、数据与实验平台、可观测性、成本治理、安全治理和系统设计面试。
24. `book-24-llm-inference-engine/`：第二十四册，大模型推理框架与 Serving Engine 实战，重点覆盖从 0 实现推理框架、vLLM、SGLang、PagedAttention、continuous batching、KV Cache 管理、PD 分离和教学项目源码升级；当前现有 60 章已完成阶段性公式、demo、资料校准和纵向文件同步。
25. `book-25-vertical-post-training/`：第二十五册，从零构建垂直客服流程模型系统——多轮客服策略执行实战。围绕人工确认的多轮流程建议项目，从数据与任务合同开始，按实际审计和基线错误决定规则、检索、模型或训练路线。ABCD 是可复现起点；后续以标明来源的难例和版本化知识模拟更复杂的企业条件，并据证据持续修订目录。

## 纵向训练系统文件

1. `ROADMAP.md`：3 个月、6 个月、12 个月学习路线。
2. `KNOWLEDGE_GRAPH.md`：核心知识依赖图谱。
3. `PROJECTS.md`：项目路线和简历产出。
4. `PAPERS.md`：论文阅读路线。
5. `INTERVIEW_BANK.md`：集中面试题库。
6. `EXERCISES.md`：练习与阶段验收体系。
7. `GLOSSARY_EN_ZH.md`：中英文术语表。
8. `ENGLISH_INTERVIEW_TEMPLATES.md`：英文面试表达模板。
9. [`progress/`](progress/)：书册架构审视、逐章精修、配套修改、验收状态、遗留问题和交接记录；联网新知识与来源证据保存在 `research/`。

第二十册第 24 章以 Claude Sonnet 5.5 Messages API 为例，说明工具回合中的 typed-block 回放、model/prefix/account 绑定、强制 tool choice 限制、拒答分类与实际 fallback 模型追踪。动态接口事实按官方文档查阅日期标注；System Card 和 benchmark 结论仅代表发布方的特定评估，不推断参数、内部架构、完整训练 recipe 或生产 SLO。详见 [Sonnet 5.5 研究记录](research/model-update-2026-09/claude-sonnet-5.5-source-notes.md)。

## 推荐学习顺序

1. 先学第一册，建立完整主线。
2. 同步查第四册，用作概念词典。
3. 用第十三册补数学短板。
4. 用第十四册补 PyTorch 和工程实现短板。
5. 学第三册，把理论转成代码和项目。
6. 学第五册，补齐训练全流程和训练 debug 能力。
7. 学第六册，补齐部署、推理服务和生产系统能力。
8. 学第七册，建立评估和实验方法能力。
9. 学第九册，深入理解数据工程和数据智能。
10. 学第八册，补齐 safety、alignment 和模型行为控制。
11. 学第十五册、第十六册、第十七册，深入多模态、reasoning 和 Agent 专题。
12. 学第二十一册，系统补齐 Transformer 深度、Mamba/SSM 等后 Transformer 架构和未来架构判断能力。
13. 学第十册，训练论文精读、复现和研究能力。
14. 学第十一册，集中训练系统设计面试。
15. 学第十二册，打磨简历、项目表达和完整面试策略。
16. 用第十八册理解大模型产品化和真实落地。
17. 用第十九册补齐真实工作中的坑、事故、排查路径和资深表达。
18. 用第二十册补齐 harness、coding agent runtime、Claude Code/OpenCode/Codex 架构分析和 evaluation harness 工程能力。
19. 用第二十二册补齐 function calling、MCP、A2A、Skill、插件系统和工具协议生态能力。
20. 用第二十三册补齐 AI Infra、GPU 集群、训练平台、推理平台、可观测性和成本治理能力。
21. 用第二十四册补齐推理框架、serving engine、vLLM/SGLang 架构和 PD 分离能力。
22. 最后回到第二册，补齐研究深度和前沿视野。

## 文件维护原则

1. 第一版已完成的书籍后续以精修、校验、补充和同步为主，不再按“先大纲后扩写”的第一轮节奏推进。
2. 每章应尽量包含目标、直觉、公式、代码或例子、面试题、误区和练习，但不机械套模板。
3. 所有内容面向面试能力、工程能力和研究判断，而不是单纯知识罗列。
4. 后续每次精修章节时，优先保证可理解、可复述、可实战、可被专家追问。
5. 纵向训练系统文件用于组织学习，并需要随常态化全书精修和新模型知识更新同步维护。

## 2026-09 架构专题增补

第二十一册新增 Frontier Model 架构章节：AttnRes、KDA、CSA/HCA、mHC、Mistral Small 4 和 Step 3.5 Flash。它们分别覆盖深度方向残差选择、线性递归状态、长上下文压缩注意力、双随机残差流约束、统一推理模式、EAGLE/NVFP4、MTP-3、滑动窗口注意力和稀疏 MoE，并与第二十四册 serving engine、第五册训练、第二十三册 AI Infra 形成交叉阅读路径。

## 2026-09 新模型专题增补

Gemini Interactions 的跨轮状态专题落点为第二十册第 23 章：以 Gemini Developer API 的公开 Interaction 合同为范围，说明 `previous_interaction_id`、function `id`/`call_id`、SSE `event_id` 与 `continuation_token` 各自恢复什么，并区分服务端对话历史、逐轮配置、thought signature、宿主工具副作用和 Interaction 保留期限。Thinking guide 与 API v1 reference 对 thought signature 必需性的标记粒度不同；正文保留该证据边界，不推断真实 endpoint 对缺省字段的行为，也不推断 Gemini 内部架构或训练方法。来源与版本范围见 [Gemini Interactions 状态证据记录](research/gemini-interactions-state-evidence-2026-11-19.md)。

Claude Opus 5.5 的 compaction 增补接入第二十册第 7.25 节：对照 on-demand 与 threshold 两种 beta 状态机、平台兼容差异、threshold thinking 丢弃规则，以及 preserved-thinking 的 model/prefix/account binding。当前 Platform 指南与官方 Cookbook 对 prefix mismatch 默认值的描述粒度不同；正文不将账号创建日期推广为通用阈值，并保留各目标平台查阅当前合同的要求。它们是 Anthropic 文档合同，不是本项目对 Messages API 的实测，也不构成参数、架构或训练 recipe 证据。

Kimi K2.7 Code 接入第二十一册第 94 章：依据固定 revision 的模型卡和配置，拆解 1T/32B active、61 层、384 routed experts/top-8/1 shared、MLA、256K context 与按组 pack-quantized INT4 schema。模型卡称其 built upon K2.6，部署指南称 K2.7 与 K2.5/K2.6 同架构；这支持家族结构延续，不证明权重、训练配方或运行实现相同。编码 benchmark 和约 30% thinking-token 下降保留为带 CLI、thinking、采样、context 与三次运行平均条件的发布方结果，不归因于单个架构组件。API 与 Agent/harness 机制分别由第十七、二十册承接，serving 与资源实测由第六、二十四册承接。证据见 [Kimi K2.7 Code 架构与量化记录](research/model-update-2026-09/kimi-k2.7-code-architecture-evidence-2026-11-26.md)。

第六册新增 GPT-6 Astra 长上下文、reasoning effort、工具宿主、阈值计费、异步工具、WebSocket steering、canonical compaction 和技能/`AGENTS.md` 上下文治理章节；第十六册新增 GLM-5.3 长任务环境、验证器、奖励捷径和协议迁移章节；第十七册第 15 章串联 Kimi K3 与 K3.1 Pro 的架构版本、API 消息合同和 Harness 评测证据；第二十一册新增 Mistral Small 4、Step 3.5 Flash、DeepSeek V4.1-Flash、K2 Horizon、Qwen3.8、GLM-5.3-Flash、GLM-5.2 IndexShare/MTP 架构，以及 DeepSeek V4 Flash Vision Exp 模型身份与架构证据案例。相关章节均以官方模型页、发布文档、模型卡和论文为事实边界，并将参数规模、训练架构、完整配置、alias 路由与未公开缩写保留为待核验或带日期字段。

第二十一册第 88 章负责 Kimi K3 的混合注意力、Block AttnRes、Stable LatentMoE 与原生视觉架构；第十七册承接发布证据、协议与长任务 harness，第二十四册承接推测解码和 serving runtime。

Anthropic 官方模型目录核验新增 Claude Opus 5：第四册记录 1M context、adaptive thinking、平台和宿主边界；第六册、第七册、第十七册和第二十册分别承接长上下文成本、固定 effort 评测、Agent 工具和状态审计。参数规模、内部架构和训练方法不从模型目录字段反推。

Anthropic 专属模型页进一步核验 Claude Fable 5.1：第四册记录 adaptive always-on、preserved thinking、beta 状态协议和长任务产品定位；第六册、第七册、第十七册和第二十册承接上下文成本、公平评测、工具进度与状态恢复。Fable 5.1 的参数规模和训练/推理内部机制仍待核验。

Anthropic 官方模型目录继续核验 Claude Sonnet 5：第四册记录 `claude-sonnet-5`、1M context、128K/300K 输出边界、Adaptive thinking、默认 high effort、Fast latency 字段、平台和成本；第六册与第二十四册承接缓存、延迟、并发和成本账本，第七册承接与 Opus/Fable 的固定条件对照。参数规模、内部架构、训练方法和独立 benchmark 复现仍待核验。

同一官方目录快照补充 Claude Haiku 4.5：第四册记录 `claude-haiku-4-5-20251001`、200K context、64K 输出、extended thinking、`fastest` 延迟字段、平台和低价位；第六册/第二十四册承接延迟、缓存与单位成功成本，第七册承接与 Sonnet/Opus/Fable 的固定 harness 对照。参数规模、内部架构、训练方法和独立 benchmark 复现仍待核验。

DeepSWE v1.1 快照作为评测方法专题接入第七册、第十七册和第二十册：第七册拆解 Pass@1、区间、成本和 Agent steps 的统计口径，第十七册审计工具回执、权限、上下文与恢复，第二十册固定 `mini-swe-agent`、verifier、重试和环境版本。排行榜行记录的是完整 Agent 系统组合，不能把分数直接归因于基础模型；原始快照与待核验字段见 [`research/model-update-2026-09/deepswe-snapshot-notes.md`](research/model-update-2026-09/deepswe-snapshot-notes.md)。

DeepSeek V4.1-Flash 接入第二十一册第 81 章：先固定 1017 checkpoint 与 0909 技术报告的证据对象，再讲 CED、CSA2/HSI、SWA Bounded Replay、FP4 global KV、MoE/Engram、Single-Pass mHC、DSpark 和视觉输入路径。第六册与第二十四册承接 cache、serving 与测量，第十五册承接多模态，第五册与第十六册承接训练和后训练，第十七册与第二十册承接 Agent runtime/评估；第 81 章不重复 API、Harness 或引擎协议。
vLLM v0.30.0 registry/PyPI 与 SGLang release/PR 均作为固定版本的系统集成材料保留在 PAPERS.md 的跨册 runtime 来源栏，不再作为第二十一册第 81 章的架构内容。第二十四册第 32.43 节承接 V4.1 的 EPD、分层 cache 与 reference runtime；这些资料不证明本机权重加载、目标硬件性能或生产 SLO。

SGLang DeepSeek-V4 AMD/HIP 的 DSpark graph replay、unified-KV/SWA ring、FP4 indexer PR 和 MegaMoE shared-expert fusion 仍绑定各自固定版本、实现与负载；其中吞吐实验对象是 DeepSeek-V4-Flash-0731，不迁移为 V4.1-Flash-1017 的架构或性能证据，详见 PAPERS.md 跨册 runtime 来源栏。

K2-Horizon 接入第二十一册第 82 章：先区分 3.7B dense sibling 与 36B-A4B 的双路稀疏结构，理解 total/backbone/active 参数口径、MoVA value routing、FFN MoE、Grouped RMSNorm、softplus attention gate 和 512K KV 账本。报告中的主要 dense 对照是 32B，不能将 3.7B 当成 matched baseline。Uno 部分限定于 IFM 报告覆盖的 0.9B/7B adapters，说明 diffusion draft 与 Ψ-Spec 拒绝采样的分布保证；不将其写成 3.7B 或 36B 的结构，也不外推普遍吞吐。

第二十一册第 83 章聚焦 Qwen3.8-Flash-Next 的内部架构：GDN/QSA 混合 token mixing、QSA micro-block indexer 与两阶段稀疏训练、四分支 Gated Residual、N-gram 条件查表、Muon/AdamW 参数分工及相应实验边界。Qwen3.5 只作 GDN + Gated Attention 的短背景；27B/A95B、Max 托管能力、thinking/tool 协议和 serving runtime 不由本章展开。第四册承接术语，第五册承接优化器与训练，第六册承接状态/带宽/成本账本，第七册承接报告数字的独立评测边界；工具和 harness 仍由第十六/十七/二十册分工。

Qwen3.6-27B 官方发布博客的 SWE-bench/Terminal-Bench/SkillsBench 分数与任务修订、harness 和运行预算绑定，不作为独立复现；`preserve_thinking` 是 transcript 接口，OpenClaw 的 128K context/16K output 是客户端预算。此类模型发布与运行接口材料不属于第二十一册第 83 章的 Flash-Next 架构正文；第二十四册第 61 章承接 recurrent-hybrid MTP 的 accepted-state 提交与模型原生窗口/客户端预算分账。官方博客未披露新的内部架构或完整训练 recipe，百炼可用性也未由真实 endpoint 验证。

Qwen3.6-35B-A3B 的官方博客报告与评测条件保留在对应研究记录、面试题和练习索引中；SWE-Pro 任务修订、Terminal-Bench 资源与 run 数、SkillsBench 子集、TAU3/VITA 模拟器或 judge、MCP 工具版本与截断均须随分数说明。它们不属于第二十一册第 83 章的 Flash-Next 架构正文。第十七/二十册承接 Agent runtime 和状态协议，第二十四册第 61 章承接 `qwen3.6-flash` hosted alias 与客户端/模型窗口分层。所有 GPT/Claude/Gemini 只作为 Qwen 评测设置依赖，不作为本项目新增锚点；没有从这些发布材料推导新的内部架构或训练 recipe。

Kimi K2.6 接入第二十一册第 90 章：主线是 MoE/MLA 文本主干与 MoonViT-3D 图像、视频路径，并把 K2.5 报告迁移到 K2.6 的部分标作官方架构继承声明下的重建。第十五册负责通用视觉编码器、VLM 与媒体 token 预算；第十七册负责 Agent Swarm 任务图、权限和 artifact gate；第二十四册负责 `preserve_thinking`、工具解析、KV/cache 和 Kimi Vendor Verifier 的部署验收。本章保留模型卡的 coordinated steps 与帮助页的 tool calls/steps 原词，不假定计数定义相同，并区分 K2.5 首发、K2.6 升级和当前 K3-powered 产品状态；不展开通用 Agent/serving 教程，也不把 K3 的 KDA/AttnRes 或 第 94 章的 coding benchmark/INT4 证据回写给 K2.6。

Qwen3-Omni（2025-09 技术报告 v1）接入第二十一册第 91 章：区分 Instruct、Thinking、Captioner artifact，追踪 AuT 与视觉 encoder 怎样将媒体表示送入 Thinker，再说明 TM-RoPE 的三轴位置、Talker 的逐帧多码本生成、MTP 残差预测和 Code2Wav。章节明确 12.5 Hz/约 80 ms 是表示时间粒度，不是首包延迟；技术报告对高层文本表示、文本 token 与当前流式文本的连接描述不完全一致，正文保留这一证据边界。第十五册主讲通用媒体和 RVQ/codec，第九十二章主讲 Qwen3-VL 视觉细节，第九十三章主讲 Qwen3.5-Omni；第十七、二十册主讲宿主 Agent/运行时，第二十四册主讲异步调度与 serving。2026 年 Qwen3.8-Omni-Flash 是独立模型报告，不回填成 Qwen3-Omni v1。

K2-Horizon-3.7B 接入第二十一册第 82 章，作为同家族 dense decoder 案例：36 层、32Q/8KV GQA、Grouped RMSNorm、dense FFN 与 524K 位置配置。它不是 36B-A4B 的 matched dense baseline；IFM 报告中的主要 dense 对照是 32B。第 82 章将 3.7B/36B 的参数口径、层排布和 KV 结构推算分开说明；Uno 仅按 0.9B/7B adapter 范围讨论，不把历史 serving/migration 材料并入架构结论。

Qwen3-VL 技术报告 v2 接入第二十一册第 92 章：沿 SigLIP2 视觉编码器、两层 MLP 2×2 merger 和 Qwen3 decoder 说明图像/视频帧怎样形成视觉 token；再讲 MRoPE 的 t/h/w 三轴、Interleaved-MRoPE 的频率分配、DeepStack 从三个视觉中间层经专用 merger 注入 LLM 最初三层，以及加在 temporal patch 前的显式时间字符串。只引用 15B-A2B、预训练 200B tokens 且未做 post-training 的 DeepStack 消融，不将视频整体结果归给单个组件，也不从报告未披露的层索引补写实现细节。第十五册承接通用媒体输入和 token 预算，第九十三章承接 Qwen3.5-Omni；训练、Agent/宿主与 serving 分别转第五、十七/二十、第六/二十四册。

Qwen3.7 Plus 暂不新增第二十一册 Transformer 架构章节：Artificial Analysis 有精确榜单条目，但 DataCurve 没有精确 Agent 行，Alibaba Cloud 公开的是托管模型合同而非参数/架构/训练报告。第十五册补充图像/视频和 GUI evidence budget；第十七册补充 action proposal、权限、执行器、观察回灌、幂等和 verifier；第二十册补充 region/scope capability manifest、alias/snapshot 和状态回放；第二十四册补充 prefix/cache、长输入分档、视觉 prefill 和 tool serving gate。完整证据见 [`qwen3.7-plus-source-notes.md`](research/model-update-2026-09/qwen3.7-plus-source-notes.md)。

Qwen3.7 Max 也不新增第二十一册 Transformer 架构章节：官方博客补充的是 Agent rollout 环境与训练/评测方法，而不是模型结构。第十七册用陌生 M890 PPU 上的长程 kernel 优化拆解“假设—编译/测试—性能反馈—重构”的代码 Agent 闭环；第二十册补充 Task/Harness/Verifier 正交组合、跨 harness/verifier RL 与 reward-hacking 监控规则的证据审计。AA 有精确模型条目，DataCurve 无精确 Agent 行；官方 10x/kernel 与 13 rules/1,618 cases 均保留发布方条件，完整边界见 [`qwen3.7-max-source-notes.md`](research/model-update-2026-09/qwen3.7-max-source-notes.md)。

Qwen3.6-35B-A3B 的新 arXiv “Qwen Technical Report”《Verifiable Hidden Dynamics Play》纳入第二十册第 19.41 节：重点是“先求解机制、再生成 stateful tools”的环境构造顺序、由 solver 固定 optimum/default 的归一化终局 reward、admission replay，以及 Qwen3.6-35B-A3B 的 34-step GRPO 实验。第二十一册第 83 章仍承接模型架构；论文不是 Qwen3.7-Max 的内部 recipe，Max 只作为对照。作者报告的单 run、8/11 family replay coverage 与未独立复现边界写入面试题、练习和图谱，详见 [`qwen3.6-35b-a3b-source-notes.md`](research/model-update-2026-09/qwen3.6-35b-a3b-source-notes.md)。

Qwen3.5-Omni 技术报告 v2 接入第二十一册第 93 章：沿 Hybrid MoE Thinker/Talker 的信息交接、AuT 的四个 Conv2D 块与 16 倍下采样、6.25 Hz/约 160 ms 音频表示、TM-RoPE 与秒数文本 timestamp、ARIA 前缀 speech:text 比例约束，以及 RVQ/MTP/Code2Wav 的输出路径走查一段合成音视频。章节把时间表示粒度与端到端延迟分开，不补造 timestamp-to-ID 取整公式，也不把合成序列当成实际模型输出。第五册承接训练课程，第十五册承接通用媒体与 RVQ/codec，第十七/二十册承接 Agent 宿主，第六/二十四册承接 serving 和计时。主报告未披露的层/路由细节、ratio 学习完整定义及 ARIA 独立消融保留为未知；来源与证据边界见 [Qwen3.5-Omni 架构来源记录](research/model-update-2026-09/qwen3.5-omni-source-notes.md)。

Claude Opus 5.5 接入既有 Anthropic/Agent 路线：第十六册承接 always-on adaptive thinking、effort、thinking block binding、token efficiency 与质量-成本曲线，第七册区分 AA `max with fallback`、Anthropic 发布方 benchmark 与 DataCurve 精确行缺失，第八册第 11 章审计 System Card 的 snapshot、safeguards、fallback、成功定义/分母与 derived latency，第八册第 16 章承接 Cyber/Life Sciences/Distillation safeguard 与透明 fallback，第十七册和第二十册承接长任务 coding、工具/computer-use migration、compaction、inline tools、权限、实际执行模型和 artifact verifier，第二十四册承接 cache、fast mode、工具轮次、成本、`usage.speed` 和 serving trace。由于参数、架构、训练 recipe 和独立 DataCurve Agent 行未确认，不新增第二十一册 Transformer 架构章节。完整证据见 [`claude-opus-5.5-source-notes.md`](research/model-update-2026-09/claude-opus-5.5-source-notes.md)。

OpenAI GPT-6 Sol 接入既有 GPT-6/Agent 路线：第六册补充 1.05M context、922K maximum input、128K output、272K whole-request pricing threshold 和 serving cost ledger；第十六册承接 `standard/pro` mode、`none`--`max` effort、reasoning token、`configuration_update` 和 incomplete budget；第十七册承接复杂 coding、Responses function calling、tool search、permission、executor 和 verifier；第二十册承接 Agents API/SDK/Responses 的状态所有权与 opaque compaction replay；第二十四册承接 cache、tool schema、compaction、TTFT/TPOT、Batch/Flex、Fast mode 和单位成功成本。DataCurve 当前没有精确 `mini_swe_agent_gpt_6_sol_*` 行，不迁移其他 GPT 的 Agent 结果；参数、架构、完整训练 recipe 和生产 acceptance 未确认，不新增第二十一册 Transformer 架构章节。完整证据见 [`gpt-6-sol-source-notes.md`](research/model-update-2026-09/gpt-6-sol-source-notes.md)。

OpenAI GPT-6 Luna 接入同一 GPT-6/Agent 路线，但保留独立模型合同：第六册记录 focused/high-volume 定位、1.05M/922K/128K、2026-05-18 knowledge cutoff、272K whole-request threshold、`$0.10/$0.50` token 价格和 serving cost ledger；第十六册承接 `standard/pro` mode、`none`--`max` effort、reasoning token、`configuration_update` 和 incomplete budget；第十七册承接 Responses function calling、工具 capability surface、permission、executor 和 verifier；第二十册承接 Agents API/SDK/Responses 的所有权与 opaque compaction replay；第二十四册承接 cache、tool schema、TTFT/TPOT、Batch/Flex、Fast mode 和单位成功成本。DataCurve 当前没有精确 `mini_swe_agent_gpt_6_luna_*` 行，不迁移 Sol、Astra、GPT-5.6 或其他 GPT 的 Agent 结果；参数、架构、完整训练 recipe 和生产 acceptance 未确认，不新增第二十一册 Transformer 架构章节。完整证据见 [`gpt-6-luna-source-notes.md`](research/model-update-2026-09/gpt-6-luna-source-notes.md)。

GPT-6 Sol/Luna 的新增数据驻留知识点并入第二十四册第 32.55.3 节：区分 `Standard processing` 与 `reasoning.mode=standard`，并把 regional storage/processing、endpoint、region、retention controls、system data、Remote MCP 和地域溢价拆成可审计 capability tuple；该服务合同不构成模型架构或合规证明。

围绕 Claude Opus 4.8 历史锚点补入 Anthropic 的 Dynamic Workflows 产品资料与 System Card 多 Agent 评测，接入第十七册第九章既有 Multi-Agent 专题：学习对话外动态编排、subagent 独立复核/反驳、长任务 checkpoint-resume、预算与审批门禁，并按 total tokens、score、任务难度及 latency 定义解读 BrowseComp/ProgramBench 曲线；System Card harness 与产品 Dynamic Workflows 分开记账，且 Dynamic Workflows 并非 Opus 4.8 独有能力。其历史榜单条目已 deprecated，不新增 Opus 4.8 架构专章；完整快照、评测口径和勘误见 [`claude-opus-4.8-source-notes.md`](research/model-update-2026-09/claude-opus-4.8-source-notes.md)。
Gemini 4 Argon 已作为第二十一册第 95 章的模型卡架构案例收录：Google DeepMind 模型卡将其描述为大规模稀疏 MoE Transformer，列出文本、图像、音频、视频输入及最高约 1M 的输入输出合计窗口。章节按稀疏 MoE、媒体输入、上下文规格、评测与训练元数据分层读取证据；专家配置、多模态编码/融合路径和完整训练 recipe 未披露。Google Cloud 的分段长解码属于 API 合同，不能当作架构说明。记录见[研究证据](research/model-update-2026-09/gemini-4-argon-architecture-evidence-2026-11-26.md)。
