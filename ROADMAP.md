# 学习路线图

## 定位

本文件用于把二十五本书组织成可执行学习路径，并根据当前正文进度动态调整。

书籍审阅、正文与配套修改、验收状态和交接统一记录在 [`progress/`](progress/)；联网发现的新知识点及其来源证据进入 `research/`。

## 当前可优先阅读内容

1. 第一册 `book-01-core-30/`：正文第一版已完成，共 38 讲，适合建立核心主线。
2. 第二册 `book-02-advanced-100/`：正文第一版已完成，共 124 讲，适合进阶拔高和开放研究题训练；按研发主线组织，并将多模态理解、生成、语音交互和评估拆为四个阅读单元。
3. 第三册 `book-03-practical-handbook/`：18 章实战教材；主线从模型实现、训练适配、推理、RAG 和 Agent 走到离线评估、轨迹回放与线上发布验证，多模态四章可选读，最后整理作品集、练习项目答辩与系统设计，并评议和复现论文。
4. 第四册到第十九册：正文第一版已完成，适合系统补齐百科索引、训练、部署、评估、安全、数据、论文、系统设计、求职、数学、PyTorch、多模态、Reasoning、Agent、产品落地和实战坑。
5. 第二十册到第二十四册：正文第一版已完成，适合补齐 Agent Harness、Transformer 架构演进、工具协议生态、AI Infra 和推理框架专题；其中第二十四册现有 60 章已完成阶段性精修，可优先作为推理框架专题阅读版本。
6. 第二十五册 `book-25-vertical-post-training/`：围绕多轮客服流程建议项目，以 ABCD 作为可复现起点；根据数据审计、基线错误、难例对照和服务演练修订后续章节，训练是否必要由项目证据决定。
7. [第十二册](book-12-career-interview-playbook/目录.md)准备求职与面试，[第十九册](book-19-practitioner-playbook/目录.md)练习入职交接与技术决策。

## 3 个月冲刺路线

1. 第 1-2 周：学习第一册第 1-18 讲，完成语言模型、Transformer 和 miniGPT 主线。
2. 第 3-4 周：学习第三册第 1—3 章，完成 PyTorch、Transformer 组件和小 GPT 实战。
3. 第 5-6 周：学习第一册训练、对齐、推理部分，并配合第三册第 4—5 章完成 SFT、LoRA 和 DPO 实验。
4. 第 7-8 周：学习第三册第 6—10 章，完成推理优化、RAG、Agent、离线评估和线上验证主线。
5. 第 9-10 周：学习第三册第 15—18 章作品集、项目答辩、系统设计和论文复现实战，整理 miniGPT、SFT、DPO、RAG、Agent 和推理服务项目证据。
6. 第 11-12 周：按需学习第三册第 11—14 章多模态实战，配合第二册开放题和论文讨论，完成 mock interview 和错题复盘。

## 6 个月系统路线

1. 第 1 月：第一册 + 第十三册数学基础 + 第十四册 PyTorch 工程。
2. 第 2 月：第三册第 1—3 章，完成 Transformer 组件和 miniGPT。
3. 第 3 月：第三册第 4—10 章，完成 SFT、LoRA、DPO、推理优化、RAG、Agent 和评估实战。
4. 第 4 月：第二册架构、训练、对齐、部署和长上下文部分。
5. 第 5 月：第三册项目作品集、面试实战、多模态实战，以及第十五册、第十六册、第十七册相关专题。
6. 第 6 月：系统设计、论文讨论、英文面试、简历项目打磨和完整 mock interview。

## 12 个月研究路线

1. 前 3 个月：完成第一册、第三册核心实战和至少 3 个可展示项目。
2. 第 4-6 个月：完成第二册进阶内容，重点突破训练、对齐、推理、评估、RAG、Agent 和 reasoning。
3. 第 7-8 个月：系统学习第五册到第九册，补齐训练、部署、评估、安全和数据工程专题。
4. 第 9-10 个月：学习第十册、第十一册、第二十一册、第二十三册、第二十四册，完成论文复现、系统设计、架构演进、AI Infra 和推理框架专题。
5. 第 11 个月：学习第十五册到第十七册、第二十二册，深入多模态、reasoning、Agent 和工具协议生态。
6. 第 12 个月：学习第十二册、第十八册、第十九册、第二十册，完成求职材料、项目复盘、系统设计和 mock interview。

## 当前维护路线

排行榜候选资料登记已完成一轮；Gemini 4 Argon 第 95 章现按 Google DeepMind 模型卡收录稀疏 MoE Transformer 与多模态架构披露，并将 API 长解码、长上下文评测和模型结构分层记录。榜单只用于发现候选，不能代替架构证据；后续仅在出现新的权威资料或重要模型时增量更新。执行状态见[第九十五章审计](progress/book-21-transformer-architecture-evolution/chapter-95-audit.md)，Argon 来源见[研究记录](research/model-update-2026-09/gemini-4-argon-architecture-evidence-2026-11-26.md)。

1. 第一优先级：继续推进尚未收口章节的常态化全书精修；第二十四册现有第 1-60 章已完成阶段性精修，可进入总体验收和目录/索引一致性检查；第二十五册按项目主线继续写作并落地可运行项目。
2. 第二优先级：补充 demo 级 Python 代码，优先覆盖 cross entropy、attention、sampling、KV Cache、RAG、Agent 工具调用和推理调度等高频知识点。
3. 第三优先级：联网校验高时效主题，重点包括优化器、后训练算法、推理框架、Agent 协议、多模态、Reasoning、AI Infra 和架构演进。
4. 第四优先级：同步更新第四册百科、`配套资料/INTERVIEW_BANK.md`、`配套资料/EXERCISES.md`、`配套资料/PROJECTS.md`、`配套资料/PAPERS.md`、`配套资料/GLOSSARY_EN_ZH.md`、`配套资料/KNOWLEDGE_GRAPH.md`；编辑决定和执行状态记入 [`progress/`](progress/)，新知识点及来源证据记入 `research/`。

## 新模型专题插入路线

完成第一册 Transformer 和 KV Cache 基础后，可阅读第二十一册第 75-78 章：先学 AttnRes 与残差流，再学 KDA 递归状态，随后学 CSA/HCA 压缩注意力和 mHC 稳定化。配合 `配套资料/PAPERS.md`、`配套资料/INTERVIEW_BANK.md`、`配套资料/EXERCISES.md` 与 `配套资料/PROJECTS.md` 完成论文、代码、面试和实验闭环。

接着阅读第二十一册第 79-80 章、第六册第 18 章、第十六册第 20 章和第十七册第 15 章：前两章训练 Mistral Small 4 的统一推理模式、MoE、EAGLE/NVFP4，以及 Step 3.5 Flash 的 MTP-3、滑动窗口/全注意力和 Context Manager；第六册训练长上下文、reasoning effort、工具宿主和单位成功成本的预算意识；第十六册训练可执行长任务、verifier 门禁、奖励捷径和 `thinking.type` 协议迁移；第十七册训练 Kimi K3 的发布证据分层、思考状态 manifest、harness-aware evaluation 和 fallback 审计。对这些模型的参数量、训练架构、完整配置及未公开机制，始终回到 `research/model-update-2026-09/` 的证据等级记录。

Claude Opus 5 作为接口核验专题接在上述路线之后：先读第四册的 1M context 与 adaptive thinking 边界，再用第六册做 KV/cache、TTFT/TPOT 与成本账本，用第七册固定平台、快照、effort 和 harness 做公平评测，最后用第十七册/第二十册审计工具宿主、压缩和状态恢复。

随后阅读 Claude Fable 5.1 专题：先区分 adaptive always-on、preserved thinking 和 beta 状态协议，再用第七册验证其长任务产品定位，最后用第十七册/第二十册检查跨轮模型切换、工具进度、上下文压缩、恢复和回滚。

最后接入 Claude Sonnet 5 接口对照：先在第四册确认 1M context、128K 普通输出、300K batch 输出、Adaptive 和 Fast latency 字段，再用第六册/第二十四册建立 KV/cache、TTFT/TPOT、并发与单位成本账本，用第七册固定 Sonnet/Opus/Fable 的 revision、平台、effort、工具和 harness，最后在第十七册/第二十册审计工具宿主与状态恢复。目录字段不用于推断 Sonnet 5 的参数量、架构或训练方法。

补充 Claude Haiku 4.5 路线：先在第四册核对 200K/64K 接口边界、extended thinking 和 `fastest` 目录字段，再用第六册/第二十四册测低成本模型的 TTFT、TPOT、缓存和单位成功成本，用第七册固定 Haiku/Sonnet/Opus/Fable 的任务、平台和 harness。官方目录字段不替代实测，也不用于推断 Haiku 4.5 的参数量或训练架构。

DeepSWE v1.1 评测专题贯穿第七册、第十七册和第二十册：先读 [`deepswe-snapshot-notes.md`](research/model-update-2026-09/deepswe-snapshot-notes.md) 的任务范围与 21 个配置，再用固定模型 revision、effort、工具、verifier、超时、重试和上下文策略复现实验。报告 Pass@1 区间、成本、输出 token、Agent steps、失败类型和最终 artifact，禁止将 `mini-swe-agent` 组合结果写成基础模型能力或与其他 harness 分数直接合并。

DeepSeek V4.1-Flash 路线接在第二十一册第 80 章之后：阅读第 81 章的模型身份、CED、CSA2/HSI、Bounded Replay、FP4 global KV、MoE/Engram、mHC、DSpark、视觉路径与证据边界；再用第六册和第二十四册学习 cache、serving 与测量，用第五册/第十六册学习训练和后训练，用第十五册学习多模态模型，用第十七册/第二十册学习 Agent harness、verifier、工具权限和恢复评估。固定 revision 和 1017 benchmark 均按来源版本与评测条件解读，不把整体分数归因于单一架构组件。
当前 serving 顺序补充为：固定 HF reference -> vLLM main -> vLLM `v0.30.0` stable release/source -> SGLang main/stable 对照 -> 完整权重 -> 数值/召回/DSpark acceptance -> 目标硬件与 tool/verifier/SLO。v0.30.0 registry、wheel 和 release notes 只能通过 release-surface gate，不能跳过 full-weight、FP4、EPD、rollback 与生产门禁。

K2-Horizon 路线接在第二十一册第 81 章之后：第 82 章先区分 3.7B dense sibling、36B-A4B 的前三层 dense/后 45 层 MoVA 与 FFN MoE，再追踪 Grouped RMSNorm、selection-only router bias、softplus gate 和 GQA KV 账本。模型级对照以报告中的 32B dense 为准，不能把 3.7B 当作 matched baseline。随后学习 512K 分阶段训练证据及其任务质量边界；Uno 部分只覆盖报告中 0.9B/7B adapter 的并行 draft、Ψ-Spec 拒绝采样与分布保证，不扩展为 serving 手册或普遍速度承诺。

新模型发现规则：后续只从 Artificial Analysis 与 DataCurve DeepSWE 两个排行榜发现候选；沿已选锚点追踪到的官方 adapter、论文、训练方法、推理内核和部署工具可以作为周边技术，但必须单独标注，不得绕过两个排行榜新增独立模型。

Qwen3.8-Flash-Next 专题路线：在第二十一册第 82 章之后阅读第 83 章，从 GDN 与周期性显式检索的分工进入，再追踪 QSA block 选择、dense distillation 与 sparse training，连接四分支 Gated Residual、N-gram 条件查表和 Muon/AdamW 参数分组。用第四册查术语，用第五册复盘优化器与训练稳定性，用第六册复算状态、带宽和资源账本，用第七册区分作者报告与独立评测。27B/A95B、Max 托管产品、thinking/tool 协议和 serving runtime 另按各册职责阅读，不并入第 83 章。

DeepSeek V4 Flash Vision Exp 专题路线：在第二十一册第 85 章按日期重建 2026-08 实验发布、`deepseek-v4-flash-vision-exp` 请求 alias、V4.1-Flash 兼容路由和当前 1017 服务版本；区分发布名称、请求值、served model 与固定 checkpoint/config。历史每图 384 token 与当前最多 1024 tokens 的图像处理规则只作为 API 计费/预处理证据，不据此推导视觉架构；V4.1-Flash 的结构细节见第 81 章。图像部署、VLM 架构、Agent 评估和兼容 API 合同分别转第六册第 10 章、第十五册第 3—4 章、第十七册第 10 章和第二十册第 22 章。

Kimi K2.6 专题路线：在第二十一册第 90 章读取 MoE/MLA 主干和 MoonViT-3D 视觉路径，按模型卡与 K2.5 技术报告分别标注直接披露和沿架构继承关系重建的细节。接着用第十五册补视觉编码、VLM 连接器和媒体 token 预算，用第十七册学习 Agent Swarm 的任务协作，用第二十四册学习 multi-turn/tool serving 和 KVV 验收。练习重点是区分 384/top-8 模型专家与产品 sub-agent、模型卡 coordinated steps 与帮助页 tool calls/steps 的原词边界、K2.5 首发/K2.6 升级/当前 K3-powered 产品状态，以及 KVV 检查与模型架构证据。

Kimi K2.7 Code 专题路线：在第二十一册第 94 章从固定模型卡/config 读出 MoE、MLA、上下文与 INT4 schema，再用一个合成 token 追踪公开结构字段。对照 K2.6 的架构继承声明与 K2.7 配置，区分家族结构延续、训练/权重未知项和发布方 coding benchmark 条件；不要将分数归因于某个模块。第六、二十四册承接 cache/runtime 与资源测量，第七册承接 benchmark 可比性，第十七、二十册承接 coding Agent 的宿主、工具和 verifier。

Qwen3-Omni 专题路线：在第二十一册第 91 章以 2025 年技术报告 v1 为固定对象，辨认 Instruct、Thinking、Captioner artifact，沿 AuT/视觉 encoder、TM-RoPE、Thinker、Talker、MTP 和 Code2Wav 走查一个合成音视频问题。重点区分表示时间粒度与首包延迟，并审慎处理报告对 Thinker 高层文本表示、离散文本 token 和当前流式文本的不同表述。第十五册承接通用媒体与 RVQ/codec，第九十二章承接 Qwen3-VL，第九十三章比较 Qwen3.5-Omni；可选宿主检索/工具责任由第十七、二十册承接，服务并发与异步调度由第二十四册承接。2026 年 Qwen3.8-Omni-Flash 属于另一份模型报告，应独立审视，不把它的架构、上下文长度或 Agent 能力倒灌进第 91 章。

K2-Horizon-3.7B 专题路线：用第二十一册第 82 章复原 36 层 dense decoder、32Q/8KV GQA、Grouped RMSNorm 与 512K 位置配置，并明确它是家族 dense sibling，不是 36B-A4B 的 matched dense baseline；报告中的主要 dense 对照是 32B。再与 36B-A4B 的前三层 dense、后 45 层 MoVA/FFN 双路由对比，计算 KV 静态账本并分清结构推算与实测。Uno 作为 0.9B/7B 的关联 adapter 机制阅读；不把旧迁移、serving 配方或 0.9B 训练分支并入第 82 章架构结论。

Qwen3-VL 专题路线：读第二十一册第 92 章，沿视觉编码器、2×2 merger 与 decoder 追踪图像输入，再分别说明 MRoPE 三轴、Interleaved-MRoPE、DeepStack 和显式时间文本承担的线索。用一段合成的三帧视频复走视觉 token、坐标、残差特征和时间戳四条信息路径；核对报告中 DeepStack 消融的模型规模、预训练量和是否 post-training，并说明报告没有给出 Interleaved-MRoPE 的单组件消融。第十五册补通用媒体输入和 token 预算，第九十三章承接 Qwen3.5-Omni 的 AuT、TM-RoPE/timestamp、ARIA 与 RVQ/MTP/Code2Wav；训练课程、Agent 宿主与 serving 部署分别由第五、十七/二十、第六/二十四册承接。

Qwen3.5-Omni 专题路线：在第二十一册第 93 章固定阅读技术报告 v2，先画出音频/视觉 encoder 到 Thinker、再到 Talker/RVQ/MTP/Code2Wav 的模型内信息路径。用 2.4 秒合成音轨和三个取样画面追踪 6.25 Hz/约 160 ms AuT 表示、秒数文本 timestamp、视频动态 temporal ID 和 h/w 位置；不要捏造 timestamp 到 ID 的取整式。再用每 text token 最多两个 speech token 的教学上限逐前缀核对 ARIA；该数值是教学设定，不是报告 ratio。与第 91 章 Qwen3-Omni v1 的 12.5 Hz/80 ms 比较时只谈表示粒度，不推首包延迟。第五册承接训练，第十五册承接媒体与 codec，第十七/二十册承接宿主 Agent，第六/二十四册承接 serving 与计时。

Qwen3.7 Plus 专题路线：先读 [`qwen3.7-plus-source-notes.md`](research/model-update-2026-09/qwen3.7-plus-source-notes.md)，确认它是 Artificial Analysis 的 AA 单榜锚点和 Alibaba Cloud 托管 snapshot，不把 DataCurve 相邻 Qwen 行迁移过来。再用第十五册拆 text/image/video 的有效预算和媒体 revision，用第十七册练 `proposal -> permission -> executor -> observation -> verifier` 的 GUI/mobile action replay，用第二十册记录 region/scope、alias、snapshot、tool schema 和状态恢复，用第二十四册比较 prefix completion、Context Caching、GPU KV cache、长输入价格和视觉 prefill。最后用本地 toy harness 测截图 revision、坐标失效、Structured Outputs/Web Search capability 差异、缓存失效和单位成功成本；不新增重复 Transformer 章节，也不把官方产品定位写成未公开内部架构。

Claude Opus 5.5 专题路线：先读 [`claude-opus-5.5-source-notes.md`](research/model-update-2026-09/claude-opus-5.5-source-notes.md)，固定 AA canonical slug、`max with fallback` 和 DataCurve 精确行缺失；再用第十六册画 always-on thinking、effort、token、tool-call、thinking binding、fallback 和 task budget 账本。用第七册把 Anthropic 发布方 Terminal/Frontier/Cursor/OSWorld/WANDR 结果与 AA provider 结果分栏，用第八册第 11 章审计 snapshot、safeguards、fallback、分母和计时定义，并在第 16 章承接 cyber/biology safeguard、同权限 fallback、人工升级和副作用审计；用第十七/二十册做长任务 coding 的 context snapshot、patch、test receipt、tool/computer-use migration、compaction、权限和 artifact verifier 回放，用第二十四册计算 cache read、工具轮次、重试、fast mode 和单位成功成本。7890 已取得真实平台 Markdown；1234/8098 的区域重定向只作为线路边界记录，不覆盖已核验 API contract。

GPT-6 Sol 专题路线：先读 [`gpt-6-sol-source-notes.md`](research/model-update-2026-09/gpt-6-sol-source-notes.md)，固定 AA canonical slug、`max` 配置和 DataCurve 精确行缺失；再用第六册计算 1.05M/922K/128K 的长上下文、272K whole-request threshold、cache read/write、Batch/Flex、Fast mode 和工具成本。用第十六册比较 `standard/pro` mode 与 `none`--`max` effort，练习 `configuration_update`、reasoning token、incomplete response 和任务预算；用第十七/二十册建立 Responses typed items、Agents API/SDK/Responses 所有权、tool search、permission、executor、verifier 和 opaque compaction replay；用第二十四册记录 schema token、prefix/cache、compaction、TTFT/TPOT、重试和单位成功成本。模型页与通用 runtime 文档不证明参数、架构或训练 recipe，因此不新增重复 Transformer 章节，也不迁移其他 GPT 的 Agent 成绩。

GPT-6 Luna 专题路线：先读 [`gpt-6-luna-source-notes.md`](research/model-update-2026-09/gpt-6-luna-source-notes.md)，固定 AA canonical slug、`max` 配置、2026-09-22 release 和 DataCurve 精确行缺失；再用第六册比较 Luna/Sol 的 1.05M/922K/128K、2026-05-18 cutoff、272K whole-request threshold、`$0.10/$0.50` 价格、Batch/Flex、Fast mode 和工具成本。用第十六册比较 GPT-6 family 的 `standard/pro` mode、`none`--`max` effort、`configuration_update`、reasoning token 和 incomplete response；用第十七/二十册建立 tool capability、permission、executor、verifier、Agents API/SDK/Responses 所有权和 opaque compaction replay；用第二十四册记录 schema token、prefix/cache、TTFT/TPOT、重试和单位成功成本。Luna 没有公开独立架构/训练 recipe，且 DataCurve 无精确 Agent 行，因此不新增重复 Transformer 章节，也不迁移 Sol/Astra/GPT-5.6 的成绩。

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
