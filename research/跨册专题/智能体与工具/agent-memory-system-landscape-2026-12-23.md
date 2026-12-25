# Agent 长期记忆系统调研（第 26 册候选）

调研日期：2026-12-23

## 调研范围与证据等级

本轮围绕“接收 message 流、内部自动完成记忆写入/更新/巩固、查询时按 message 返回记忆”的独立长期记忆系统，核对代表性系统、论文、官方文档、许可和评测基准。只做网页、论文摘要与官方文档核阅，未运行任何系统、未复现基准，也未逐一检查仓库提交；所有分数均按作者或厂商自报记录，不作为跨系统排名。

## 核心结论

1. **LangGraph Store 确实只是存储原语**：官方文档中它是跨 thread 的键值存储，提供 `put`、`get`、`search`、`delete` 和 namespace，可选 embedding 语义检索；没有内建的抽取、冲突处理或背景巩固。但 LangMem 在同一生态中补了记忆管理器和后台记忆管理器，因此“框架只有向量库”只适用于 Store 本身，不适用于整个生态。
2. **自动抽取和巩固并非空白**：Mem0、Letta、MemoryOS、MemOS、A-MEM、Zep/Graphiti、EverMemOS/EverOS 都已有写入策略、更新或巩固机制。第 26 册不能用“首个自动记忆系统”作为卖点，差异化应放在统一的 message 接口契约、快慢路径、可观测生命周期、可复现对照实验和插件化接入。
3. **写入策略没有共识，正好是书的对照主轴**：Mem0 2026 年 README 转向单次 ADD-only 累积；Zep/Graphiti 用双时间事实失效而非删除；Letta 用后台 dreaming 和 git 版本化 Markdown；MemoryOS 用短期到中期 FIFO、中期到长期分页；EverMemOS 用 MemCell 到 MemScene 的语义巩固；A-MEM 用动态链接和旧笔记演化。书里必须把这些作为互斥或可组合的设计轴，用同一任务做实验，不能默认串成一条万能流水线。
4. **人脑隐喻已有大量先例**：MemGPT/Letta、MemoryOS、MemOS 借用操作系统分层或内存管理；HippoRAG 2 借用海马索引与图检索；EverMemOS 使用 engram 生命周期；Letta 的 dreaming、sleep-time compute 和参数级 Sleep 范式分别覆盖背景巩固、离线预计算和模型内部持续学习。需要精确说明借的是哪一层机制，不能写成营销比喻。
5. **评测碎片化且分数不可直接横比**：不同系统的回答模型、judge、检索预算、提示词、数据版本不同。LoCoMo、LongMemEval、MemoryAgentBench、HaluMem、BEAM 各测不同能力；LoCoMo-Refined 进一步指出宽松 judge 和脏题会抬分。书里应把“操作级评测 + 端到端评测 + 成本/安全/删除”分开，并做巩固消融。
6. **安全、删除和多租户是独立验收项**：跨会话记忆会放大提示注入和记忆投毒，过度个性化、过期记忆复用、未授权读取都需要单独测试；基准中的“选择性遗忘”不等于产品删除、备份清理和合规承诺。

## 代表性系统核对

| 系统 | 定位与接口 | 写入、更新与巩固 | 检索与上下文 | 许可与版本 | 证据边界 |
|---|---|---|---|---|---|
| [LangGraph Store](https://docs.langchain.com/oss/python/langgraph/stores) | 跨 thread 长期记忆存储；namespace 元组，`put/get/search/delete/list_namespaces`，可选 embedding 语义检索 | 没有内建抽取、更新或巩固；由调用方决定写什么、何时写、何时删 | 键值精确取回或语义检索；生产建议 Postgres/Mongo/Redis/Upstash 等 | 官方动态文档，2026-12-23 访问 | 只是存储接口行为，不代表 Agent 记忆策略；文档会更新 |
| [LangMem](https://github.com/langchain-ai/langmem) | 记忆管理 API 与工具，配合任意 BaseStore | 核心模式是把对话和当前记忆状态交给 LLM 决定扩展或巩固；区分对话热路径工具与后台记忆管理器 | LangMem 概念文档列出 semantic/episodic/procedural，并强调召回不只看相似度，还看重要性和记忆强度 | MIT；仓库与文档动态 | 库而非独立服务；文档站部分镜像访问，具体版本和接口需锁定 |
| [Mem0](https://arxiv.org/abs/2504.19413) | 记忆层 SDK/平台；接收消息并召回记忆 | 论文描述动态抽取、巩固、检索，并有图记忆变体；2026-04 README 改用单次 ADD-only 抽取、agent 生成事实、实体链接、多信号检索和时间推理 | 语义、BM25、实体匹配并行融合，时间感知排序；平台侧有托管优化 | Apache-2.0；论文 v1 2025-04-28；README 2026 版 | 论文与当前实现已不同；README 明确托管平台含开源 SDK 没有的优化，分数为厂商自报 |
| [Zep / Graphiti](https://arxiv.org/abs/2501.13956) | Zep 的图记忆引擎；Graphiti 为开源时序知识图谱框架 | 实体、关系、事实带有效期；episode 保留原始来源；新信息矛盾时使旧事实失效而非删除，支持双时间查询和增量写入 | 按语义、关键词和图上距离检索后装配上下文 | Graphiti Apache-2.0；论文 v1 2025-01-20 | 论文和厂商页面自报 DMR、LongMemEval 结果；Graphiti 是构建框架，Zep 是完整商用层；Zep Agent Skills（2026-11 研究页）待单独核验 |
| [Letta / MemGPT](https://arxiv.org/abs/2310.08560) | 有状态 Agent 运行时；memory blocks、文件工具、MemFS | 论文提出虚拟上下文和分层记忆；当前文档中 memory blocks 常驻上下文，MemFS 为 git 版本化 Markdown；dreaming 由后台子 Agent 审查近期对话并整合经验 | root 记忆每轮进系统提示，子目录按需读取；MemFS 默认无向量索引，需插件；另有消息搜索 | Apache-2.0；论文 v2 2024-02-12；文档 2026-12-23 访问 | 论文架构与 2026 文档形态已有差异；本地与云行为需区分；dreaming 不承诺人工审批 |
| [MemoryOS](https://arxiv.org/abs/2506.06326) | 借鉴操作系统内存管理；Storage、Updating、Retrieval、Generation 四模块 | 短期、中期、长期个人记忆三级；短期到中期按对话链 FIFO，中期到长期用分页组织；自动更新用户画像和知识 | 分层检索后生成；提供 MCP 接入 | Apache-2.0；论文 v1 2025-05-30；EMNLP 2025 Oral | 作者自报 LoCoMo F1 +49.11%、BLEU-1 +46.18%（相对基线，GPT-4o-mini 设置），绑定论文配置 |
| [MemOS](https://arxiv.org/abs/2507.03724) | 记忆操作系统；统一 add/retrieve/edit/delete API，MemCube 管理明文、激活和参数记忆 | 记忆调度与下一场景预测；README 称支持异步写入、多模态、反馈纠正、多知识库隔离 | 混合检索；可接入 Agent 框架 | Apache-2.0；论文 v1 2025-07-04、v4 2025-12-03；README 2026 版 | 版本迭代快；README 自报 LoCoMo/LongMemEval 和自建 OmniMemEval 横评，属于自报排名 |
| [A-MEM](https://arxiv.org/abs/2502.12110) | 研究型 agentic memory；Zettelkasten 卡片网络 | 新记忆生成结构化属性、关键词和标签，与历史笔记动态建链；新记忆可回写更新旧笔记属性和上下文 | 基于链接与向量检索 | MIT；论文 v11，NeurIPS 2025 | 研究框架，不等于生产服务；每写入一条都做 LLM 组织和链接，成本需实测 |
| [EverMemOS / EverOS](https://arxiv.org/abs/2601.02163) | 自组织记忆操作系统；仓库现名 EverOS，定位本地优先 Markdown 记忆 | 论文分 Episodic Trace Formation（MemCell：情景轨迹、原子事实、Foresight）、Semantic Consolidation（MemScene 主题结构与画像更新）、Reconstructive Recollection | MemScene 引导的 agentic 检索；当前仓库为 Markdown + SQLite + LanceDB，后台反思更新 | Apache-2.0；论文 v2 2026-01-09；仓库与命名在持续演进 | 论文自报 LoCoMo/LongMemEval 结果；EverMemOS 论文、EverOS 仓库和托管平台的算法与版本需分开核对 |
| [HippoRAG 2](https://arxiv.org/abs/2502.14802) | 非参数持续学习式图检索架构 | 把文档图索引、Personalized PageRank、段落整合和在线 LLM 结合；不是完整记忆服务 | 面向事实、sense-making 和联想记忆的图检索 | MIT；论文 v2 2025-06-19，ICML 2025 | 自报联想任务较当时 embedding SOTA 高约 7%；只适用于论文任务与配置 |
| [TencentDB Agent Memory](https://github.com/TencentCloud/TencentDB-Agent-Memory) | 团队级记忆中心；Chat Memory、LLM-Wiki、Code Graph、Skill 四类资产 | 异步提炼管线；资产目录记录 scope、trust、lifecycle、governance；权限过滤、预算控制、审计 | Proxy 按团队、Agent、任务装配上下文 | MIT；2026-07 公开 2.0.0 beta | 目前主要依据仓库与官方传播文章；PersonaMem 提升数字来自传播材料，待查文档和独立评测 |

## 相关论文与概念边界

- **Sleep-time Compute**（[arXiv:2504.13171](https://arxiv.org/abs/2504.13171)，v1 2025-04-17）：在用户提问前离线预想问题并重写上下文；论文报告同等准确率下测试时计算约降至 1/5，扩展睡眠计算在 Stateful GSM-Symbolic 和 Stateful AIME 上最多提升 13% 和 18%，多查询场景单查询成本均摊后可降约 2.5 倍，效果与查询可预测性相关。它是离线预计算和上下文改写，不等于长期事实记忆的自动巩固。
- **Language Models Need Sleep**（[arXiv:2606.03979](https://arxiv.org/abs/2606.03979)，v2 2026-07-10）：参数级 Sleep 范式，包含把短期记忆蒸馏到低频扩展模块的 Knowledge Seeding，以及用 RL 生成合成课程自我改进的 Dreaming。它属于持续学习/训练路线，不是外部记忆服务，更适合第 29 册候选，但可用来区分“外部记忆巩固”和“参数记忆巩固”。
- **Memory in the Age of AI Agents**（[arXiv:2512.13564](https://arxiv.org/abs/2512.13564)，v2 2026-01-13）：按 forms（token/参数/潜在态）、functions（事实/经验/工作记忆）、dynamics（形成、演化、检索）组织，明确把 Agent Memory 与 LLM 内部记忆、RAG、上下文工程区分开。可作为第 26 册概念边界的总框架，避免只按短期/长期二分。

## 评测基准核对

| 基准 | 版本与日期 | 测什么 | 规模与设置 | 证据边界 |
|---|---|---|---|---|
| [LoCoMo](https://arxiv.org/abs/2402.17753) | v1 2024-02-27，ACL 2024 | 长程对话记忆的问答、事件摘要、多模态对话生成 | 平均约 300 轮、9K tokens、最多 35 个 session；对话由 LLM 生成并经人工编辑 | 合成对话、领域和任务有限；LLM judge 与提示敏感，不同系统分数不可直接横比 |
| [LoCoMo-Refined](https://github.com/mem-eval-suite/LoCoMo_refined) | 仓库 2026-04-14；技术报告未发布 | 收紧 judge 并清洗题目的 LoCoMo 修订版 | 1,382 题，修订 337 题；默认 judge 为 Qwen3-14B；仓库称旧 judge 与人工一致率 43.67%，新 judge 86.33% | 目前只有仓库与传播报道，技术报告 coming soon；引用其结论需标为未独立核验 |
| [LongMemEval](https://arxiv.org/abs/2410.10813) | v2 2025-03-04，ICLR 2025 | 信息抽取、多 session 推理、时间推理、知识更新、拒答 | 500 道题，嵌入可扩展的用户-Agent 历史；拆为 indexing、retrieval、reading 三阶段 | 题目和设置绑定论文；非生产成功率；侧重长记忆问答，不覆盖删除执行和越权 |
| [MemoryAgentBench](https://arxiv.org/abs/2507.05257) | v4 2026-06-28 | 准确检索、test-time learning、长程理解、选择性遗忘 | 把长上下文数据改造成增量多轮格式，并构造新数据 | 选择性遗忘指矛盾出现时更新或覆盖旧信息，不等同产品删除权限、备份清理和审计 |
| [HaluMem](https://arxiv.org/abs/2511.03506) | v3 2026-01-05 | 记忆抽取、记忆更新、记忆问答三个操作阶段的幻觉 | HaluMem-Medium/Long 约 1.5 万记忆点、3.5 千问题；平均 1.5K/2.6K 轮、上下文超 1M tokens | 作者报告现有系统在抽取和更新阶段积累幻觉并传播到问答；具体数字与系统配置绑定 |
| [BEAM](https://arxiv.org/abs/2510.27246) | v2 2026-02-21 | 最长 10M tokens 的长程对话记忆与多类记忆能力 | 100 段对话、2,000 道验证题；论文同时提出 LIGHT 三层记忆框架 | 自动生成对话，领域代表性和 judge 设置需核对；Mem0 等厂商报告的 1M/10M 子集结果属于自报 |
| [EverMemBench](https://arxiv.org/abs/2602.01313) | v3 2026-03-11 | 多项目协作对话的长记忆问答 | 5 项目/15 子项目、170 员工、51,023 轮、约 422 万 tokens、2,400 组问答 | 详见 `research/book-17-agent-tool-use/book17-ch05-memory-evidence-2026-12-03.md`；预印本报告内部存在 oracle 设置差异 |
| 其他直接相关基准 | 2026 年版本 | 过期记忆、写入策略、行动调用、过度个性化、安全退化 | Memora、AdaMem、Mem2ActBench、OP-Bench、PS-Bench、MemoryCD | 见 `research/book-17-agent-tool-use/book17-ch05-memory-evidence-2026-12-03.md` 与 `research/跨册专题/智能体与工具/long-context-harness-and-agent-memory-2026.md`；本轮未重新核验 |

## 对第 26 册候选的影响

- **主问题改为工程闭环而非“有没有人做过”**：同一条任务下比较“存储原语（LangGraph Store）/自动记忆库（LangMem、Mem0）/时序图（Zep、Graphiti）/Agent 运行时记忆（Letta）/分层记忆 OS（MemoryOS、MemOS、EverMemOS）”，再决定主线实现。
- **必做的受控实验**：写入策略（仅追加、LLM 抽取更新、失效保留、后台巩固）、记忆组织（向量、混合检索、时序图、分层摘要、Markdown+检索）、巩固触发（每轮同步、步数/压缩触发、定时批处理）、遗忘策略（TTL、衰减、显式删除、失效墓碑）。
- **主线接口**：只定义 message 契约（role、modality、时间、session/tenant、来源、附件），对外提供 ingest 与 query/ask；内部保留 raw episode、抽取记忆、画像/摘要、索引和巩固任务。assistant 消息默认不作为事实真源，必须打来源和推断标记。
- **验收分层**：操作级（抽取准确率、更新/冲突处理、幻觉率）、端到端（召回、时间推理、跨会话、拒答）、资源（写入放大、token、延迟、存储增长）、安全治理（注入/投毒、越权、过度个性化、删除与审计）、运维（备份恢复、回滚、多租户隔离）。
- **首版边界**：只做文字 message，多模态只定义 schema 扩展点；不把睡眠巩固写成已证明有效的普遍结论，必须在同一评测集上做开关消融。

## 未验证边界

- 未运行或复现任何记忆系统与基准，所有性能、分数和对比均来自论文、官方文档或厂商自报。
- 许可已核对仓库 LICENSE 文件（Apache-2.0、MIT）；但仓库名称、目录和托管/开源自研边界可能变化，写作前需固定 commit 和日期。
- LoCoMo-Refined、TencentDB Agent Memory、Zep Agent Skills、OmniMemEval 等未读到同行评审论文或完整技术报告，只作为线索，不能写成已独立验证的事实。
- 未核验所有系统在删除、租户隔离、备份清理、注入防护上的实际实现，也未做跨系统安全测试。
