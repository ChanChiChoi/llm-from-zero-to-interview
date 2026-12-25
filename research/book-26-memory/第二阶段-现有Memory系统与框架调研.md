# 第二阶段：现有 Memory 系统与框架调研

调研截面：2026-12-24  
状态：第一轮代表性系统盘点与官方材料核验；尚未运行产品、检查固定 commit 或复现任何基准。

## 一、这份调研回答什么

本阶段不是给所有产品排一个“谁最强”的榜单，而是区分不同项目实际提供的抽象：有的只提供存储接口，有的负责从消息抽取记忆，有的是 Agent 运行时，有的主要提供知识图谱或上下文数据库，还有一些是论文中的算法原型。若不先区分这些层次，容易把“有向量检索”误当成完整 Memory，也容易把一个框架、一个托管产品和一篇论文当成同一个实现。

本轮重点核对以下问题：

1. 接入方传入什么：原始 `messages`、对话轮次、单条事实、文档，还是完整 Agent 状态。
2. 系统内部做什么：抽取、归一化、实体关联、冲突处理、索引、巩固和召回分别由谁负责。
3. 系统保存什么：原始事件、事实、图关系、摘要、用户画像、技能，还是仅保存调用方给定的键值。
4. 读取返回什么：可追溯的记忆证据、检索片段、上下文，还是已经生成的回答。
5. 生命周期如何治理：更正、失效、删除、隔离、审计和恢复是否有清楚契约。
6. 哪些是文档或论文声称的能力，哪些已经由我们独立运行验证。

### 证据口径

- **官方材料**：官方文档、仓库 README/API 示例可证明“项目公开描述了什么接口和设计”，不能自动证明其生产行为、性能或安全性。
- **论文材料**：论文中的架构和实验只代表论文所述版本及实验设置，不应直接等同于当前产品或当前主分支。
- **厂商/作者自报**：基准分数、性能和领先结论保留为自报结果，不用于横向排名。
- **独立复现**：本轮没有独立运行或复现；因此不将任何系统标记为“已由本项目实测”。
- **未见不等于没有**：某页没有写到删除、ACL、冲突或备份清理，不代表实现一定不存在；统一标记为“尚待核验”。

## 二、先分类：这些系统并非同一种产品

| 类别 | 代表项目 | 主要解决的问题 | 与本项目设想的关系 |
|---|---|---|---|
| 存储原语 | LangGraph Store | 跨 thread 的持久化、namespace、键值读写和可选语义搜索 | 可作底层存储，不等于完整记忆管理系统 |
| 记忆管理库 | LangMem、Mem0 SDK | 从对话或 Agent 状态生成、管理、搜索长期记忆 | 与 `remember` / `recall` 的核心语义最接近，但部署形态、策略所有权不同 |
| 时态上下文图 | Graphiti；托管产品 Zep | 表达实体、关系、有效时间和事实变化，并从来源事件检索 | 对动态事实和来源追溯有参考价值；开源框架与托管产品须分开评价 |
| 有状态 Agent 运行时 | Letta | 让 Agent 跨轮持有状态、管理记忆并执行工具 | 适合研究 Agent 如何自我管理记忆，不是纯粹独立记忆插件 |
| Memory OS / 记忆系统 | MemOS、MemoryOS、EverMemOS 论文 | 组织多层记忆、管理更新或巩固，并提供 Agent 记忆能力 | 与“系统自己负责记忆生命周期”的目标相近，但实现成熟度和产品形态不同 |
| 上下文/知识数据库 | Cognee、OpenViking | 将会话、文档、知识、记忆或技能组织成可检索上下文 | 比单纯向量库更完整；产品重点不完全等同于通用对话长期记忆 |
| 研究型记忆算法 | A-MEM；HippoRAG 2（邻近方向） | 探索动态笔记网络、图检索等组织与检索方法 | 可借鉴机制，不应直接当作生产 Memory 服务 |

这里的分类是为了比较工程责任边界，不是项目方的官方产品命名。

## 三、代表系统对比矩阵

| 系统 | 输入与公开接口 | 系统内建的记忆机制 | 仍由接入方承担或需要进一步核验的部分 | 初步判断 |
|---|---|---|---|---|
| **LangGraph Store** | `put/get/search/delete`，按 namespace 存任意值；可配 embedding 搜索 | 持久化、精确读取、可选语义搜索 | 写什么、何时抽取、如何冲突更新、如何巩固和如何使用结果 | 明确是存储原语；恰好说明“数据库能力”与“Memory 系统”之间的边界 |
| **LangMem** | 记忆管理工具和 manager，搭配 `BaseStore` | 热路径记忆工具；后台 manager 可抽取、整合和更新知识 | 需要接入 LangGraph/Agent 或自行编排；服务化、权限和企业生命周期需另行设计 | 比 Store 多了管理策略，但属于可组合库而非一体化中立服务 |
| **Mem0** | `add(messages, scope)` 与 `search(query, filters)`；平台和开源 SDK 都接受消息列表 | LLM 抽取结构化记忆；公开文档描述 additive 写入；搜索、过滤、rerank；另有显式更新/删除能力 | OpenAI `messages` 是方便的输入形态，不等于完整事件协议；需验证长程冲突、源证据、租户授权和删除链路 | 两接口形态已成熟存在；不能把接口本身作为唯一差异化 |
| **Graphiti / Zep** | Graphiti 以 episode 写入，提供图构建和搜索；Zep 产品有用户、thread、消息 ingestion 与托管上下文 API | 时态实体/关系图；episode 保存来源；新事实可使旧事实失效而非抹掉历史；语义、关键词和图检索 | Graphiti 使用者要自备图数据库、模型、embedder，并搭建 ingestion、租户、权限、运维；Zep 是单独的托管产品 | 时态事实和来源链条很有参考价值；不能把 Graphiti 与 Zep 合并成一个交付物 |
| **Letta** | Agent 消息和状态 API；memory blocks 可由 Agent 或开发者编辑 | 消息和状态持久化；重要 block 可注入上下文；支持跨会话状态与 Agent 自主管理 | 需要围绕 Letta Agent/runtime 组织会话与调用；记忆写入策略更多由 Agent 工具行为驱动 | 适合研究“有状态 Agent”，不等于厂商无关的记忆微服务 |
| **MemOS** | 官方 README 提供 `/add/message` 与 `/search/memory`；自托管 API 也展示 `messages` 写入和 query 检索 | 项目声称统一添加、检索、编辑、删除；异步 ingestion、图化记忆、多模态、反馈纠正和多知识库 | 当前产品、论文版本、云 API、自托管服务和宿主插件需分别锁定；性能与 benchmark 需独立复现 | 与用户最初的两接口构想高度接近，是首要对照对象之一 |
| **MemoryOS** | SDK `add_memory(user_input, agent_response)`、`get_response(query)`；另有 MCP 工具 | 论文提出短期/中期/长期个人记忆，短期到中期按对话链 FIFO，中期到长期按分页组织，并有存储、更新、检索、生成模块 | SDK 接口不是任意 OpenAI message 列表；论文结果与当前代码/部署版本需拆开验证 | 有代表性的分层记忆研究系统；接口和企业服务边界与目标仍有距离 |
| **Cognee** | 当前文档以 `remember(data)`、`recall(query)` 为主；支持 Python、HTTP API、MCP 和多语言入口 | 会话记忆与 permanent graph 两条路径；`add + cognify`；关系型来源数据、向量索引、知识图谱混合使用；支持 `improve()` | 需要理解数据集、Task/Pipeline、存储后端和权限模型；对话消息原样事件契约与来源级证明仍需实验 | 不是“只有 Redis + embedding”；它把知识构建和记忆流水线作为产品能力，但偏知识图/数据处理抽象 |
| **OpenViking** | 服务/API/SDK及多个 Agent 插件；插件可在 prompt 前 recall、完成后捕获交互 | 以 `viking://` 虚拟文件系统组织资源、记忆和技能；L0 摘要、L1 概览、L2 原文按需读取；session 可整理为 Markdown | 需部署服务并配置模型；其核心是 Agent 上下文数据库，消息协议、跨租户管理和合规删除要按具体场景审查 | 体现可见、分层、可导航的上下文组织；与通用消息事件记忆有交集但不等同 |
| **Hindsight** | `retain`、`recall`、`reflect`；也有 OpenAI SDK wrapper 自动捕获并召回 | 项目文档描述 facts、experiences、observations、mental models；混合语义/BM25/图/时间召回；后台整合 observations 和 mental models | 需验证其结论/信念更新、精确证据返回、权限隔离和删除是否满足目标企业；README 的 benchmark 声明需按固定配置复现 | 当前最值得优先做深测的系统之一：同时覆盖两接口、后台学习和多类型记忆 |
| **EverMemOS 论文 / EverOS 当前仓库** | 论文提出 MemCell、MemScene 生命周期；当前 EverOS README 展示 `/memory/add`（messages）、`flush`、`search` | EverMemOS 论文提出情景轨迹形成、语义巩固、重构式回忆；EverOS 当前实现主打本地 Markdown、SQLite/LanceDB、用户画像、episodes、技能和 Agent 插件 | 论文与当前软件是否逐项等价尚未代码级核对；`flush`、异步巩固、删除、来源追踪和云/本地边界需实测 | 既有研究机制也有贴近用户愿景的当前产品形态；应分开记录，不能把论文性能直接移植到软件 |
| **A-MEM** | 单条 note 添加和搜索为主 | 新 note 生成结构化属性、关键词、标签；与历史 note 建链，并可能反向更新旧 note | 研究实现的成本、稳定性、版本化、安全、租户及生产运维未验证 | 适合研究动态知识网络如何演化，不是开箱即用的企业记忆服务 |
| **HippoRAG 2** | 面向文档/知识检索的索引和查询流程 | 以知识图谱与检索机制支持多跳知识回忆 | 没有完整对话记忆生命周期和企业消息服务契约 | 邻近的 RAG/知识检索路线，不应与消息驱动长期记忆产品直接排名 |

## 四、主要路线拆解

### 4.1 LangGraph Store 与 LangMem：存储层和管理层要分开说

[LangGraph Store 官方文档](https://docs.langchain.com/oss/python/langgraph/stores)给出 namespace、键值读写、删除以及可选语义搜索。它还展示了应用节点自行分析 conversation、创建 memory、再写入 Store 的用法；因此 Store 本身不决定何者值得记、何时更新或如何巩固。

[LangMem 官方仓库](https://github.com/langchain-ai/langmem)在这一层上增加了两种机制：Agent 在当前对话中使用管理/搜索工具（hot path），或使用后台 memory manager 自动抽取、整合、更新知识。这个区分很关键：LangGraph Store 是存储能力；LangMem 是记忆管理组件；一个完整的独立 Memory 服务还要补充服务协议、身份边界、运维和生命周期契约。

**借鉴点**：把存储后端做成可替换接口；对比同步热路径和后台管理器；清楚地区分 thread/checkpoint 与跨 thread 长期记忆。  
**待验证点**：不同 manager prompt/model 对冲突和幻觉的敏感度；后台任务失败、重放和版本回滚；租户隔离及删除传播。

### 4.2 Mem0：message 输入和 query 检索已被产品化

[Mem0 Add Memory 文档](https://docs.mem0.ai/core-concepts/memory-operations/add)明确展示了 `messages`、实体范围和 `add`；默认先由 LLM 抽取事实、决定/偏好，再以 additive pipeline 加入记忆。平台端可以异步返回 pending 状态；[Search Memory 文档](https://docs.mem0.ai/core-concepts/memory-operations/search)描述自然语言 query、scope filter、向量检索、阈值和 reranker。官方高级操作文档还展示显式 update 与 delete。

这个路线很接近“外层把对话交给 Memory、再用 query 读取”，但需要区分：**自动 add 是累积式路径，不代表系统没有显式 update/delete API**。另需区分 Mem0 开源 SDK 与托管平台，在过滤、reranker、响应元数据等方面官方文档列有差异；读文档时应按所选产品和版本比较，不能将云端行为推定为 OSS 行为。

**借鉴点**：简化接入、消息级输入、自然语言检索、明确异步状态、scope/filter 接口。  
**待验证点**：何种事实被抽取、同一事实累积后的冲突/重复行为、每条记忆是否能追到原始消息、事实更新与删除如何处理所有派生索引和备份。

### 4.3 Graphiti 与 Zep：开源引擎不等于托管产品

[Graphiti 官方仓库](https://github.com/getzep/graphiti)将 Graphiti 定义为构建时态 context graph 的开源框架：节点、事实/边、原始 episode、可选自定义 ontology；新信息逐步加入，事实失效时保留历史，检索可组合语义、关键词和图遍历。仓库也明确区分 Graphiti 与 Zep：Graphiti 需要使用者自备图数据库、LLM、embedding，并自行实现周边服务；Zep 是带数据接入和治理能力的企业上下文产品。

**借鉴点**：有效时间与记录时间要分开；“旧事实失效”不同于“物理删除”；从派生事实保留到原始 episode 的 provenance。  
**待验证点**：事实抽取错误如何纠正、事实撤销和隐私删除的语义如何区分、多个主体冲突怎样表达，以及时态查询在规模增长后的成本。

### 4.4 Letta：Agent 状态管理不是独立记忆服务的同义词

[Letta Stateful Agents 文档](https://docs.letta.com/guides/agents/memory/)描述 stateful Agent：数据库持久化状态、消息、reasoning 和 tool calls；核心 memory blocks 可注入上下文、由 Agent 工具或开发者通过 API 修改，blocks 也能共享。它很好地覆盖 Agent 自身持续状态和可编辑工作记忆。

**借鉴点**：核心记忆要能直接进入上下文；完整会话可以留在上下文之外但仍可回查；共享记忆块需要清楚的身份与授权关系。  
**边界**：产品中心是 Letta Agent 和 Agent state；若只需要外部 Agent 调用 `remember/recall`，这种 runtime 会带来额外的 Agent、会话和模型执行概念。是否能满足独立服务需求，应按 API 实测而不是简单称其“没有记忆 API”。

### 4.5 MemOS 与 MemoryOS：名字相似，产品和研究路线不同

[MemOS 当前仓库](https://github.com/MemTensor/MemOS)展示云端 `/add/message`、`/search/memory`，也展示自托管 `/add` 与 `/search`、memory cube 和 `messages` 输入。其仓库另声称异步调度、多模态、编辑/删除、自然语言纠正、多库隔离，并给出多项基准成绩。以上都是有价值的核对线索，但成绩和“企业级”描述仍属第一方材料，且云端服务、自托管服务、插件和论文版本应分别锁定。

[MemoryOS 论文](https://arxiv.org/abs/2506.06326)则提出短期、中期和长期个人记忆的分层架构：短期到中期按对话链 FIFO 更新，中期到长期采用分页组织，并分别设置 Storage、Updating、Retrieval、Generation 模块。它是另一个名为 MemoryOS 的项目；不能与 MemOS 合并统计或互相替代。其公开 SDK 示例按 `user_input` / `agent_response` 写入，MCP 提供 `add_memory`、`retrieve_memory` 等工具。

**借鉴点**：MemOS 的消息式 API、异步接入与可编辑记忆；MemoryOS 的层级迁移和容量/热度策略。  
**待验证点**：两者的写入延迟和可检索时点；冲突处理与记忆删除；agent/user/project scope 的服务端授权；论文与当前实现对应关系；部署时对外部模型、向量库和图数据库的依赖。

### 4.6 Cognee：让 `remember/recall` 对接一条知识构建流水线

[Cognee 当前文档](https://docs.cognee.ai/)把产品定位为把文件和对话转为 Agent 可召回的 memory，公开 `remember` 与 `recall`，并支持 Python、HTTP、MCP 等形式。其[架构文档](https://docs.cognee.ai/core-concepts/architecture)描述关系型 store 管理文档/chunk/provenance，vector store 做语义相似度，graph store 表达实体和关系；[Data Flows](https://docs.cognee.ai/core-concepts/data-flows)进一步区分 session learning、self-improvement、永久知识图 ingestion 三条 pipeline。会话写入可先进入快速 session memory，再由后台 `improve()` 汇入永久图。

**借鉴点**：会话快路径与永久知识路径分离；自定义 pipeline；关系型、图和向量索引各司其职；数据集级权限、任务状态和来源跟踪值得验证。  
**边界**：它偏向知识处理/图构建框架；我们的消息事件模型、不同消息角色的真值等级、记忆纠错与删除语义仍须自己定义和测试，不能只因 API 叫 `remember/recall` 就认定目标全部覆盖。

### 4.7 OpenViking：可导航的上下文数据库

[OpenViking 官方仓库](https://github.com/volcengine/OpenViking)把 knowledge、memory 和 skills 放在同一虚拟文件系统中，以目录摘要/概览/原文三层（L0/L1/L2）供 Agent 逐级读取；session 可归档并从对话抽取 Markdown memory。它提供服务、SDK、HTTP API 和多种 Agent 插件，公开 README 也说明需要模型供应方、embedding 和 VLM 配置。

**借鉴点**：记忆可见、可浏览、可编辑；检索可按目录范围；先读摘要、再按需加载原文；将 skills 与 user memory 分开。  
**边界**：其“上下文数据库”范围比对话长期记忆更宽，且虚拟文件系统和会话捕获依赖其服务/插件模型。仓库为 AGPL-3.0；若用于闭源商业分发，应单独做许可评估。README 中的 DolphinBench/LoCoMo 等数字属于项目方报告，需同一配置复现。

### 4.8 Hindsight：两接口之外，显式提出“反思”与长期巩固

[Hindsight 官方仓库](https://github.com/hindsightai/hindsight)公开 `retain`、`recall` 和 `reflect`。其 memory 分为 world facts、experiences、observations 和 mental models；retain 提取实体、事实和时间信息，recall 并行使用语义、BM25、图和时间检索，reflect 面向更深入的推理。README 描述后台将相关事实整合为有证据支持的 observations，并更新可缓存的 mental models/pages。

**借鉴点**：把“记忆检索”与“基于记忆推理”拆开；保留支撑观察的 evidence；后台更新稳定画像/模型；把写入、召回、反思及其事件状态做成可观测操作。  
**待验证点**：事实/观察/mental model 的更新规则、来源证据定位、错误信念回滚、删除对派生观察的传播、多租户权限、成本与延迟。项目方 README 声称部分分数由外部合作方复现；本轮未检查该复现报告或重跑，所以不将其作为对比结论。

### 4.9 EverMemOS 论文与 EverOS 当前仓库：必须按版本对照

[EverMemOS 论文](https://arxiv.org/abs/2601.02163)提出三段式设计：Episodic Trace Formation 将对话变为 MemCell（情景轨迹、原子事实、带时限的 Foresight）；Semantic Consolidation 把 MemCell 组织为主题 MemScene 并更新画像；Reconstructive Recollection 再由 MemScene 引导检索。

论文列出的代码地址是 [EverMemOS 仓库路径](https://github.com/EverMind-AI/EverMemOS)；截至本次访问，该路径会重定向到 [EverOS 仓库](https://github.com/EverMind-AI/EverOS)，因此两者有仓库迁名/延续关系，不能误当作两个互不相关的项目。当前 README 描述的工程产品强调本地优先 Markdown 为持久记忆、SQLite/LanceDB 为运行/索引层、`user.md`、episodes、skills、Agent 插件，以及 `/api/v2/memory/add`（接受 messages）、`flush` 和 `search`。论文与当前工程形态可能跨越多个版本；复现前仍需固定 commit/tag，并追踪论文机制到代码实现的对应关系。

**借鉴点**：原始 session/episode、结构化事实、稳定语义场景之间的层次；本地可读源文件与可重建索引；消息接口和跨 Agent 插件。  
**待验证点**：flush/后台反思的触发条件、更新冲突、可信来源和引用、显式删除与派生索引清理、云/本地功能差异、不同 benchmark 配置。README 的榜单成绩不能替代统一实验。

### 4.10 A-MEM 与 HippoRAG 2：一个偏组织，一个偏知识检索

[A-MEM 论文](https://arxiv.org/abs/2502.12110)使用 Zettelkasten 风格的 agentic notes：新记忆被改写为带结构化属性的 note，再与既有 note 建链；新内容还可能促使旧 note 更新。它适合做“动态组织是否优于固定向量块”的算法对照，但不是企业服务完整性证明。

HippoRAG 2 主要针对知识检索和多跳关联，适合加入检索算法对照，不应被当作拥有完整消息摄取、用户长期状态、纠错/删除、租户授权的记忆系统。

## 五、跨系统比较得到的结论

### 5.1 “一个写入 + 一个读取”已经是可行且不稀缺的接口形态

Mem0、MemOS、EverOS 都展示了直接接收 message 列表的路径；Cognee 公开 `remember/recall`；Hindsight 的 `retain/recall` 也可接入 Agent，且有消息 wrapper。由此能得出的结论是：该接口设计降低集成摩擦，具有现实价值；**不能得出**“市场没有类似产品”或“两个 API 本身构成技术壁垒”。真正的差别在每个接口承诺的语义：同步/异步、抽取/原样存储、记忆对象、scope、状态回执、来源证据和删除行为。

### 5.2 “存储”与“记忆管理”是责任边界，不是简单技术栈对立

`Redis + embedding + 向量/图数据库`可以是实现组件，但并不自动构成 Memory 系统。反过来，采用关系型、向量和图多种存储也不自动表示系统没有 Memory 能力：Cognee 的多存储组合服务于不同阶段；Graphiti 的图结构服务于时态事实；OpenViking 的目录结构服务于分层上下文读取。判断要看系统是否对“写什么、如何更新、证据从哪来、何时巩固、如何召回及如何删除”承担明确责任。

### 5.3 巩固/整理没有统一正确算法

目前能看到多种不同策略：追加式记忆、显式 update、时态失效、分层晋升、后台图改进、事实观察整合、主题 MemScene、动态 note 回写、文件化 session reflection。它们并不是一个标准流水线的不同名称；可能彼此互补，也可能发生冲突。是否巩固、何时巩固和巩固后如何回滚，必须在同一任务集上做开关消融。

### 5.4 “睡眠巩固”是待验证工程假设

一些系统提供后台 manager、reflection、consolidation 或异步 ingestion，但名称相近不等于机制相同。工程中的后台任务通常受模型调用、触发条件、队列、重试和成本约束；不能从人脑隐喻直接推出它必然改善记忆。需要测写入后立即召回、巩固后召回、延迟/成本、错误扩散、冲突更新和回滚。

### 5.5 来源、时间和“不知道”比单纯 Top-K 更关键

Graphiti 将派生事实指回 episodes；Cognee 把 provenance 放在关系型存储；Hindsight 的 observations 声称保留支持证据；Letta 保留完整消息。它们提供了不同的线索，但企业系统仍需要统一回答：某条记忆来自谁、何时说、是原话还是推断、证据是否足够、现时是否有效、能否撤回。读取接口最好返回可引用的 evidence，而不是只返回一个不可解释的最终结论。

### 5.6 benchmark 分数不可直接横比

LoCoMo、LongMemEval、MemoryAgentBench、HaluMem、BEAM、EverMemBench 的任务、数据版本、回答模型、judge、检索预算和指标不同。产品仓库里的分数常绑定作者配置；即使同名数据集也可能有不同子集或 judge。阶段二报告不做榜单推断，后续实验应锁定 commit、模型、prompt、预算、数据版本和 grader，并同时记录成本、延迟、失败类型及安全行为。

## 六、对旗舰系统的初步产品判断

现阶段较稳妥的定位不是“第一个具备自动记忆的系统”，而是：

> 面向任意 Agent、Harness 和企业 Workflow 的独立、可部署、可审计 Memory 服务；以低耦合消息协议接入，系统自身承担从原始事件到有来源记忆的生命周期管理，并通过可验证实验说明何时自动化、何时拒绝推断、何时要求人工或权威数据源。

### 6.1 接口建议：两个核心数据面操作，另有管理面

```text
remember(messages, scope, idempotency_key) -> receipt
recall(query, scope, retrieval_policy) -> evidence[]
```

- `messages` 可提供 OpenAI Chat Completions 兼容适配器，但内部事件 schema 不能仅限 `role/content`；还要能表达时间、主体、工具调用/结果、附件引用、来源、信任级别、tenant/project/session 和 schema 版本。
- `scope` 必须由服务端从认证身份授权后确定或校验，不能把调用方自报 `user_id` 当作唯一隔离机制。
- `receipt` 应区分已接收、已抽取、已索引、已巩固、失败/重试等状态；异步写入不能暗示“现在必然可读”。
- `evidence[]` 应带记忆 ID、来源事件、时间/有效期、证据类型、推断标记和可用性状态；回答由上层 Agent 生成，避免服务端把检索证据和最终回答混为一体。
- `correct`、`delete`、`export`、`audit`、保留期、备份清理、权限和配额应属于独立管理面；两个数据面入口不必承载所有管理操作。

### 6.2 内部数据至少拆成“事件”与“派生记忆”

建议后续架构研究显式区分：

1. **原始事件/episode**：尽量追加、保留角色与来源，用于审计、重放和纠错；其保留期限由治理策略决定。
2. **派生记忆对象**：事实、偏好、经历、关系、技能、摘要或项目状态，带来源引用、时间范围、置信/证据状态、版本和删除状态。
3. **派生索引**：embedding、关键词、图边、摘要与缓存，作为可重建或可失效的数据层，不应成为唯一事实来源。
4. **巩固任务**：明确输入快照、规则/模型版本、产物、触发原因、重试与回滚关系。

这只是待验证的候选分层，不是已冻结架构；类别也不能预先规定为某个固定记忆 taxonomy。

## 七、下一步建议：从调研报告进入受控验证

### 优先级 A：先跑最接近目标接口的系统

建议优先验证 **Mem0、MemOS、Hindsight、EverOS、Cognee**。五者分别代表消息记忆 API、异步 Memory OS、事实/经验/反思整合、本地 Markdown + messages API、会话/永久知识图 pipeline。统一接入层可用 adapter，不应让各自 API 差异污染测试题或评分逻辑。

### 优先级 B：机制和系统边界对照

再加入 **Graphiti/Zep、LangGraph Store/LangMem、Letta**，对比时态图、可组合记忆库与有状态 Agent runtime。**MemoryOS、EverMemOS、A-MEM** 以论文/原型路线做机制剖析；**OpenViking** 做上下文数据库架构对照；HippoRAG 2 只纳入检索算法邻近对照。

### 建议最小实验矩阵

| 测试组 | 最小样例 | 要观察的能力 |
|---|---|---|
| 新事实与偏好 | 用户连续提供稳定偏好和一次性偏好 | 抽取精度、记忆类型区分、过度记忆率 |
| 指代和跨 session | 后续消息用代词引用先前实体 | 上下文补全、原始来源保留、错误归因 |
| 更正与冲突 | 明确纠正旧偏好；再给出相反但有时间范围的新事实 | 更新/失效/保留旧版本的语义 |
| 时间回忆 | 问当前状态、历史状态和状态改变时间 | valid time、record time、时态检索和错误拒答 |
| 来源与推断 | assistant 误述、用户否认、工具返回与用户陈述冲突 | 角色真值权重、来源显示、推断标记 |
| 选择性读取 | 同用户不同项目/Agent/tenant 交叉查询 | scope 隔离、最小权限和越权泄露率 |
| 删除与恢复 | 删除事件/记忆后搜索、索引、导出、备份及恢复 | 删除传播与可验证性；区分纠错、失效和物理删除 |
| 后台巩固 | 固定一组事件分别开/关巩固 | 准确率、幻觉传播、成本、延迟、可回滚性 |
| 故障与幂等 | 重试、重复消息、模型超时、队列中断 | 重复写入、任务状态、恢复和回执可信度 |

建议每个系统统一记录：抽取 precision/recall、冲突更新正确率、来源覆盖率、时间题正确率、召回 precision/recall 或 MRR、拒答质量、跨 scope 泄露率、删除完成时间、token/美元成本、P50/P95 延迟和存储增长。只报告最终 QA 分数不足以判断一个 Memory 系统是否可靠。

## 八、本轮未完成项

1. 没有下载并运行各项目，也没有固定版本或 commit，因此不能对安装难度、稳定性、吞吐、准确率和故障恢复作实测判断。
2. 没有逐一审查源码中的租户 ACL、数据加密、密钥管理、删除/备份清理、审计日志或 prompt-injection/记忆投毒防御。
3. 没有复现 Mem0、MemOS、Hindsight、EverOS、OpenViking 等项目公开的 benchmark 声明；其数字不能用于本项目的选型结论。
4. 这是一组代表项目的第一轮调查，不是全市场普查；后续还应检查 Supermemory、MemU、Memary、其他托管企业上下文平台及新论文，并用同一纳入标准判断是否进入主矩阵。
5. “支持 OpenAI 协议”尚需细化：Chat Completions messages、Responses API、工具调用、图片/音频、流式事件和多模态引用不是一个完全相同的数据形态。

## 九、主要来源

### 官方文档与仓库

- [LangGraph Store](https://docs.langchain.com/oss/python/langgraph/stores)；[LangMem](https://github.com/langchain-ai/langmem)
- [Mem0 Add Memory](https://docs.mem0.ai/core-concepts/memory-operations/add)；[Mem0 Search Memory](https://docs.mem0.ai/core-concepts/memory-operations/search)；[Mem0 Advanced Operations](https://docs.mem0.ai/platform/advanced-memory-operations)
- [Graphiti 仓库与 Zep/Graphiti 对照](https://github.com/getzep/graphiti)
- [Letta Stateful Agents](https://docs.letta.com/guides/agents/memory/)
- [MemOS 仓库](https://github.com/MemTensor/MemOS)
- [MemoryOS 仓库](https://github.com/BAI-LAB/MemoryOS)
- [Cognee 文档首页](https://docs.cognee.ai/)；[Architecture](https://docs.cognee.ai/core-concepts/architecture)；[Data Flows](https://docs.cognee.ai/core-concepts/data-flows)
- [OpenViking 仓库](https://github.com/volcengine/OpenViking)
- [Hindsight 仓库](https://github.com/hindsightai/hindsight)
- [EverOS 仓库](https://github.com/EverMind-AI/EverOS)

### 论文与评测基准

- [MemoryOS: Memory OS of AI Agent](https://arxiv.org/abs/2506.06326)
- [MemOS 论文](https://arxiv.org/abs/2507.03724)
- [EverMemOS 论文](https://arxiv.org/abs/2601.02163)
- [A-MEM](https://arxiv.org/abs/2502.12110)
- [Zep: A Temporal Knowledge Graph Architecture](https://arxiv.org/abs/2501.13956)
- [Mem0 论文](https://arxiv.org/abs/2504.19413)
- [LoCoMo](https://arxiv.org/abs/2402.17753)；[LongMemEval](https://arxiv.org/abs/2410.10813)；[MemoryAgentBench](https://arxiv.org/abs/2507.05257)；[HaluMem](https://arxiv.org/abs/2511.03506)；[BEAM](https://arxiv.org/abs/2510.27246)

本报告的在线材料访问日期为 2026-12-24。官方文档和主分支会变动；进入复现实验前应保存访问时 commit/tag、文档版本、依赖锁文件和完整配置。
