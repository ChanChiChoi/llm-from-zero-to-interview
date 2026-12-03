# 第十一册第六章：Agent 平台结构研究与证据

研究日期：2026-12-01

## 研究问题与范围

围绕企业级 Agent 平台的系统设计，梳理 Agent/工作流/运行时/平台的职责层次；任务状态、模型上下文与外部副作用如何分别持有；权限、审批、工具执行和恢复如何形成控制边界；何时使用开放式 Agent 循环、确定性工作流或两者组合；以及多 Agent 协作应如何评估失败与任务完成。研究重点是系统职责和工程边界，不试图定义行业统一的 Agent 术语，也不把单一厂商的参考架构当成通用标准。

## 检索记录

- 时间：2026-12-01；语言：英文为主。
- 检索平台：网页搜索、NeurIPS 官方论文库、Microsoft Learn、Microsoft Community Hub、Microsoft GitHub 仓库、AWS Architecture Blog、LangChain GitHub 文档、Temporal 官方文档、KAUST CS394E 课程站点、MongoDB Developer Blog。
- 首轮主题词：`agent platform architecture production durable execution state persistence human approval security isolation official documentation 2026`；`agent runtime durable execution checkpoint retries idempotency official documentation LangGraph Temporal 2026`；`agent system design course lecture notes agent infrastructure memory observability multi-agent platform 2026`；`agent platform architecture system design blog tool execution authorization tracing workflow durable agents 2025 2026`。
- 主题/作者限定补查：`"Why Do Multi-Agent LLM Systems Fail?" NeurIPS 2025 proceedings`；`site:learn.microsoft.com agent workflows deterministic order checkpoint human approval agent framework 2026`；`site:techcommunity.microsoft.com "Stop Letting Agents Run the Workflow"`；`"Designing an Agentic Platform" infrastructure harness runtime platform MongoDB`；并直接打开下列官方文档、论文、课程和文章核对正文相关段落。
- 筛选重点：优先检查论文和官方文档中的方法、版本及行为主张；并行阅读工程博客与课程材料以了解系统分层、实践边界和教学组织。产品文档按其具体实现使用；观点文章和课程安排不作为普遍有效性证据。

## 外部知识发现

### 1. Agent 与工作流的控制边界是连续谱

Microsoft Agent Framework 的工作流文档把模式放在“模型决定后续步骤”到“代码决定后续步骤”的连续谱上：开放任务可由 Agent 动态选择工具、委托和停止；当顺序、分支、审批和恢复点事先已知时，开发者可以显式定义工作流图，再把需要语言推理的步骤交给 Agent executor。文档建议使用满足需求的最简单模式，并不主张所有 Agent 都必须嵌入工作流。该区分是当前框架中的设计建议，不是跨任务的性能定理。

Microsoft Foundry 工程博客提出“确定性主干、Agent 叶节点”模式：状态机拥有业务状态迁移、审批门、重试、幂等、超时、审计和最终动作权限，Agent 在受限步骤中分类、提取或建议。它强调模型输出不能充当审批记录或动作权限。文章通过企业权限申请场景阐明模式，属于厂商工程观点和示例，不是跨行业对照实验；适用范围应结合任务是否需要固定顺序、可审计转换或不可逆副作用判断。

### 2. Runtime 内执行成功、checkpoint 与外部副作用不是同一件事

LangGraph 当前公开的 fault-tolerance 文档说明：节点重试会从节点函数开头重跑，checkpoint 记在 super-step 边界；因此节点内已发生的支付、邮件或外部写入不因本地重试/恢复而自动变成 exactly-once。安全重试依赖在副作用前已持久化且跨重试稳定的幂等键，并依赖目标服务实际执行去重。若服务提交成功而确认响应丢失，本地结果应视为未知，查询外部服务状态后再决定继续或补偿。这里描述的是 LangGraph 当前实现语义及其工程建议，不能直接推广到所有编排引擎。

Temporal 活动文档同样建议 Activity 具备幂等性，以便重试不重复副作用，并明确 Activity 是执行单个动作的任务单元。该文档支持 Temporal 产品的机制与建议，不证明所有活动系统采用相同调度语义。两种实现资料共同指向一个稳定的分布式系统边界：工作流持久化和步骤重放不能替外部业务系统提供事务、幂等或结果查询能力。

### 3. 任务状态、记忆/上下文、授权、审计和计量需要明确各自所有者

Microsoft Kognition 的企业多 Agent 参考架构将平台管理、持久任务执行、受治理的能力访问、数据和保障职责分开，并把下列事项列为架构不变量：认证范围随任务传递；所有执行入口（含批任务、评估、其他 Agent 和重试）受一致授权；生成计划本身不授予权限；执行定义可固定版本而授权在运行时重查；外部效果有持久身份，丢失响应意味着结果未知；任务状态、敏感 checkpoint、记忆、知识、telemetry、审计与计量拥有不同的一致性和保留期要求；隔离由独立边界执行。该页面自述为架构参考、不是获批部署设计，审阅日期为 2026-10-08。它是经过整理的架构要求清单，不代表部署验证或行业标准。

MongoDB 工程系列区分 Agent、harness/runtime 与平台：harness 管单次 Agent 系统的循环、工具、状态、记忆、安全、观测和评估；平台为多个 harness、团队和时间跨度提供持久执行、跨 harness 治理、身份和生命周期管理。文章同时指出领域词汇尚未统一。此分类来自厂商作者的概念框架，适合作为分析层次的候选，不是已标准化的通用定义；不同框架可能将这些责任合并或拆分。

### 4. 多 Agent 的新增复杂度包含协调和验证

NeurIPS 2025 Datasets and Benchmarks Track 论文《Why Do Multi-Agent LLM Systems Fail?》建立 MAST 失败分类和 MAST-Data：作者报告分析 1,642 条 trace、覆盖 7 个开源多 Agent 框架及 coding、math、general-agent 任务；分类由 150 余条 trace 的定性分析发展，并以人类标注一致性验证。14 种 failure modes 被分为 system design issues、inter-agent misalignment、task verification 三类，涵盖任务规格遵循、重复步骤、上下文丢失、Agent 之间不传递/忽略信息、过早终止和缺少/错误验证等。

该研究提供了可用于失败分析的分类维度与公开 trace 数据。它的框架、任务和模型样本限定了观察范围；文中观测到的失败率不能解释为生产多 Agent 系统的普遍发生率，MAST 也明确不声称穷尽所有失败模式。论文中的成功率改进案例仅支持相应系统和干预条件下的结果。

### 5. 课程组织把 Agent 基础与平台可靠性分层

KAUST CS394E《Contemporary Topics in LLMs》Fall 2026/2027 的公开课表将 ReAct/工具使用放在第 4 周，将评估放在可靠性与评估单元，将 RAG/多 Agent 框架放在第 7 周，并在第 9 周设置“Agent Infrastructure, Memory, and Observability”。第 9 周主题包括 Agent 架构、记忆与上下文、MCP/A2A、工作流编排和状态管理、trace、human-in-the-loop、可靠性恢复与部署监控；课表列出 MAST 论文作为必读材料。第 10 周另行讨论推理服务与容量。

课表能证明这一门 2026 年研究生课程的主题分组、前后承接和阅读选择，不能证明这种分组适用于所有读者或提高学习效果。它也说明 Agent 基础、RAG、多 Agent 与基础设施/可观测性可以作为相关但不同的学习主题组织。

### 6. 厂商参考架构展示平台横切职责，但不能当作中立设计标准

AWS Architecture Blog 的 2026-11 企业 Agent 参考架构分为身份与策略入口、五阶段 Agent runtime、知识与状态、模型/工具平台服务，以及跨层信任控制；其建议包括让身份上下文贯穿执行过程并默认可观测。该文把每层映射到 AWS 托管服务，适合识别常见责任簇和横切控制；服务映射、经验判断及任何客户案例都不能外推为所有云或规模下的最佳方案。

Microsoft、AWS 与 Kognition 参考材料在不同粒度上反复出现一些责任：租户/身份和策略、可治理能力访问、持久任务状态、外部副作用保护、人类控制、运行 trace、评估、成本和生命周期。它们的表述并不完全相同，且都不能替代针对实际工作负载和威胁模型的设计。

## 来源及证据边界

| 来源 | 类型、版本和阅读范围 | 可支持的主张 | 不支持的主张与限制 |
| --- | --- | --- | --- |
| [Why Do Multi-Agent LLM Systems Fail?](https://papers.nips.cc/paper_files/paper/2025/hash/b1041e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html)；[论文 PDF](https://papers.nips.cc/paper_files/paper/2025/file/b1041e52d3be19f0a9bc491657488e4a-Paper-Datasets_and_Benchmarks_Track.pdf) | Mert Cemri 等；NeurIPS 2025 Datasets and Benchmarks Track；官方摘要及论文 PDF 的摘要、引言、数据集方法、分类和局限部分 | MAST 的分类、MAST-Data 的样本和作者报告的标注方法/结果 | 不代表全部 Agent 或生产工作负载；失败率受所选框架、任务、模型和 harness 限制；taxonomy 不穷尽所有失败 |
| [Workflows — Microsoft Agent Framework](https://learn.microsoft.com/en-us/agent-framework/journey/workflows) | Microsoft Learn 官方框架文档；页面标注 2026-08-25 更新；读取模式比较、选择建议、pattern 表和检查点条目 | 该框架关于动态 Agent 与显式 workflow、checkpoint、人类 gate、组合模式的产品设计说明 | 不证明任一模式普遍更快、更准或更安全；API/功能会随框架版本变化 |
| [Stop Letting Agents Run the Workflow](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/stop-letting-agents-run-the-workflow/4550068/) | Kalaivanan，Microsoft Foundry Blog，2026-09-01；读取开篇失效案例、模式定义、工具约束和实现清单 | 作者提出的“Deterministic Spine, Agentic Leaves”模式、严格工具合同和流程状态机建议 | 厂商作者观点和说明性场景，不是行业普遍故障统计或对照研究 |
| [Fault tolerance — LangGraph](https://github.com/langchain-ai/docs/blob/main/src/oss/langgraph/fault-tolerance.mdx) | LangChain 官方文档仓库 `main`；2026-12-01 查阅；读取 retry、checkpoint、幂等键及 unknown acknowledgment 相关段落 | 该文档所述节点重跑、super-step checkpoint 边界、外部副作用、稳定幂等键及未知结果处理 | `main` 未固定 commit，页面会变；语义是 LangGraph 产品文档，不自动代表其他 runtime |
| [What is a Temporal Activity?](https://docs.temporal.io/activities) | Temporal 官方在线文档；2026-12-01 查阅 Activity 定义及重试建议 | Temporal 将 Activity 作为独立动作任务，并推荐幂等以处理重试 | 不证明所有 durable execution 系统有相同调度语义；文档随产品迭代 |
| [Enterprise multi-agent reference architecture](https://github.com/microsoft/kognition/blob/main/docs/architecture/reference/README.md) | Microsoft `kognition` 仓库 `main`；页面自述 reviewed 2026-10-08；读取职责分层、架构不变量与 adoption checklist | 该参考架构提出的状态/权力分离、当前授权复查、外部效果身份、隔离与生命周期要求 | 明确是 architecture reference、不是批准的部署设计；不是 Microsoft 产品合规认证或已验证的部署案例；`main` 可能变化 |
| [Inside an enterprise AI agent: A governed, observable loop architecture](https://aws.amazon.com/blogs/architecture/inside-an-enterprise-ai-agent-a-governed-observable-loop-architecture/) | AWS Architecture Blog，2026-11-12；读取架构概览及分层说明 | AWS 对入口、runtime、知识/状态、平台服务和横切信任控制的参考分层 | AWS 产品绑定的参考架构；不支持中立产品比较或普遍最优结论 |
| [Designing an Agentic Platform: The Infrastructure That Makes Agents Work](https://www.mongodb.com/company/blog/technical/designing-an-agentic-platform-infrastructure-that-makes-agents-work) | MongoDB Developer Blog，2026-04-23；读取术语区分、harness 责任和平台层 | MongoDB 作者提出的 Agent/harness/platform 分析词汇及其平台责任例子 | 厂商概念框架；文章承认行业术语尚未统一，不作为标准定义或普遍成熟度调查 |
| [CS 394E Schedule — Contemporary Topics in LLMs](https://sands.kaust.edu.sa/classes/CS394E/F26/schedule/) | KAUST Fall 2026/2027 课程官网；2026-12-01 查阅；读取第 4、7、9、10 周单元及阅读资料 | 该课程当学期的主题安排、依赖次序和 MAST 阅读选择 | 单一课程组织样本，不证明普遍教学有效性，也不代表所有课程前置 |

## 尚待核验边界

- Agent、agent system、harness、runtime、platform 等术语没有被上述材料共同标准化；讨论设计时应先声明具体指代层次。
- Durable workflow 能保存和重放编排状态，但外部系统的事务、去重、查询、补偿和权限撤销能力仍取决于目标服务合同。
- 多 Agent 是否优于单 Agent/工作流取决于任务拆分、独立性、通信成本、验证能力和故障传播；本次材料没有提供跨任务统一比较结论。
- 当前框架与产品页面可能变更；后续正文引用具体 API、配置或版本行为前，应再查固定版本资料。

## 本次正文写作补充核对

访问日期：2026-12-01。检索词：site:learn.microsoft.com Agent Framework workflow deterministic execution checkpoint agent executor human approval；site:docs.temporal.io Activities idempotent retries external side effects；OWASP Top 10 Agentic Applications 2026 tool misuse identity privilege abuse；MCP authorization boundary Agent tool security。

- **Microsoft Agent Framework Workflows**：[工作流文档](https://learn.microsoft.com/en-us/agent-framework/journey/workflows)。官方文档区分动态 Agent 决策与显式 workflow 结构，并介绍 workflow 的确定性执行和 checkpoint 边界。可支持按流程是否预先确定来选择编排形态的例子；属于框架说明和建议，不是适用于所有工作负载的性能或安全证明。
- **Microsoft Agent Executor**：[执行器文档](https://learn.microsoft.com/en-us/agent-framework/concepts/workflows/advanced/agent-executor)。当前文档说明 Agent executor 可承载 session 状态及工作流消息，checkpoint 恢复可保存 session 和待处理审批/函数请求状态。用于展示一个框架的恢复边界；不代表业务权限、外部副作用和审批范围已由 checkpoint 自动解决。
- **Temporal Activities**：[官方文档](https://docs.temporal.io/activities)。文档将 Activity 描述为执行单个有界动作的任务单元，并建议保持幂等以便重试不造成重复副作用。该行为和建议绑定 Temporal 的产品语义；它不替外部 API 提供幂等键或结果查询。
- **OWASP Top 10 for Agentic Applications 2026**：[风险分类](https://genai.owasp.org/top-10-for-agentic-applications-2026/)。当前分类包含 tool misuse and exploitation、identity and privilege abuse 等条目，并讨论工具误用、过度权限、委托和输入转发风险。用于威胁建模与检查清单，不是认证标准、事故发生率或完整防护保证。

本轮将这些资料用于正文的 workflow/Agent 选择、checkpoint 恢复、幂等重试和 Agent 工具/身份风险说明。外部调用的事务边界、授权策略、审批门槛与恢复能力仍需针对实际下游合同和业务要求验证。
