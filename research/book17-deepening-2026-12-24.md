# 第17册深入精修研究笔记（2026-12-24）

## 用途

记录本轮（用户反馈“当前改写人机友好但仍缺干货、小节课太短、面试题太少”）联网收集的可迁移工程知识、数字、案例、失败模式和来源边界。来源均为 2026-12-24 通过 WebSearch/WebFetch 查阅的公开材料；数字只在来源条件内引用。

## 一、上下文工程、长任务与工具设计

- Anthropic《Effective context engineering for AI agents》(2025-09-29)
  - 核心：上下文是有限 attention budget，目标是找到“最小的高信号 token 集”；避免把 prompt 写死成脆弱的 if-else，也避免抽象到没有具体信号。系统提示应结构化分区（背景、指令、工具指导、输出说明）。
  - 工具：工具定义是 agent 与信息/行动空间的契约；常见失败是工具集臃肿、功能重叠、决策点含糊；工具应自包含、错误健壮、用途清晰。
- Anthropic《Effective harnesses for long-running agents》(2025-11-26)
  - 现象：长任务被拆成多个离散 session；每个新 session 没有上一次记忆。即使有 compaction，前沿模型也可能一次做太多、留下半成品，或看到已有进展就误判“完成”。
  - 方案：initializer agent 首次建立环境/功能清单/基线；coding agent 每个 session 做增量进展，结束时留下 clean state、文档和供下一 session 使用的 artifact/进度。compaction 不是唯一答案，必须配合外部状态/文件化进度与验证。
- Anthropic《Writing effective tools for agents – with agents》
  - 具体做法：工具原型先小范围测试；构建 prompt-response 评测集并保留 held-out；分析原始 transcript 与指标；让 agent 读失败轨迹改进工具；不要过度规定工具顺序；采集准确率、运行时间、工具调用数、token、错误数。
  - 细节：Claude Code 默认将工具响应限制在 25,000 tokens；详细响应 206 tokens vs 简洁 72 tokens 的示例；UUID、不透明错误码会误导，语义名称更好；建议 0-indexed ID。
  - 设计原则：少量高影响复合工具（如 schedule_event 替代 list_users/list_events/create_event）；命名加服务前缀；返回高信号字段；支持 concise/detailed response_format；分页/范围/过滤/截断与引导性错误；工具描述像给新同事的文档；schema 严格约束。
  - 失败模式：API 端点简单包装、重复/重叠工具、输出占满上下文、技术性标识、矛盾描述、验证器过严或过松、任务环境过度简化。
- Claude Code 官方文档（how it works / context management）
  - Agentic loop：gather context → take action → verify results；harness 包在模型外，管理上下文与工具。
  - 会话：/compact 可指定焦点；上下文压缩会丢早期细节；规则应写进 CLAUDE.md；自动 compaction 抖动/连续失败会停止报错；subagents 拥有独立上下文，只向主上下文返回摘要；skills 按需加载；MCP 工具可延迟加载/按需发现。
  - 安全边界：checkpoints 只覆盖文件改动，不等于覆盖数据库/API/部署副作用；新会话不继承历史；/resume 与 worktree 可并行。
- Anthropic《Context editing and the memory tool》
  - Context editing：在长对话中有选择地清除旧工具结果/旧思考块；官方建议长任务常优先用 server-side compaction。
  - Memory tool：客户端侧 /memories 目录文件；模型请求文件操作，应用在受控存储上执行，属于 just-in-time 上下文召回。它是工具/协议层，不自动等于完整记忆权限、删除和冲突方案。
- Anthropic multi-agent research system（详见多智能体）
- Anthropic building effective agents
  - 模式：prompt chaining、routing、parallelization（分区/投票）、orchestrator-workers、evaluator-optimizer、autonomous agent。
  - 先简单后复杂；框架抽象可能遮蔽 prompt/响应，生产可降低抽象；工具说明像 junior developer 的 docstring 并配示例；poka-yoke（强制绝对路径修复 SWE-bench 相对路径错误）；工具设计投入可与提示词同等甚至更高。
- Anthropic 多智能体研究系统（2025-06-13）
  - orchestrator-worker：Lead 规划、派生 subagent、CitationAgent；
  - 内部研究评测：Opus 4 lead + Sonnet 4 subagents 比单 Opus 4 高 90.2%；
  - BrowseComp 方差约 80% 由 token 用量解释，token/工具调用数/模型选择合计约 95%；
  - token 成本约为 chat 的 15 倍；普通 agent 约 4 倍；
  - 适合高度并行、超上下文、多工具的开放式研究；不适合共享上下文强、步骤强顺序（多数编码任务）或依赖长交互；
  - 失败：简单查询派生 50 个子代理、无限搜索、模糊分派、同步阻塞、错误传播、评估偏差、SEO 来源偏差；
  - 改进：子代理写 Memory 防上下文溢出（200k token）、checkpoint、rainbow deployment、工具描述优化可让完成时间减少约 40%；不同复杂度适配 1 个子代理 / 2-4 个 / >10 个。
- 其他工具可靠性观察
  - 异步工具模式：立即返回 202/Job ID，提供状态、结果、取消端点，并支持 Idempotency-Key；模型侧需要能接收后续结果与同一调用关联（来自次级资料，正文只作为设计模式示例，不断言为官方标准）。
  - 一些工程文章总结常见工具故障分层：网络/限流、输出 schema 异常、MCP 连接故障、插件级联、幂等性/重试；以及 at-least-once 语义下活动需幂等（Temporal/LangGraph 等文档的常见原则；正文谨慎表述为工程模式）。

## 二、规划

- ReAct (arXiv:2210.03629)：推理与行动交替；依赖外部观察，步数/延迟高。
- Plan-and-Solve Prompting (arXiv:2305.04091)：先规划再逐项求解；适合多步问题分解。
- ReWOO (arXiv:2305.04532?)：分离计划与观察，计划中携带变量供 worker 填充；减少每步都调用 planner，但静态计划对变化适应性弱（具体 arXiv 编号编写前需核对，若未核实不写编号）。
- LLM Compiler (arXiv:2312.04511?)：将任务分解为 DAG 以并行工具调用；工程复杂度高。
- Tree of Thoughts (arXiv:2305.10601)：推理时搜索分支。
- Reflexion (arXiv:2303.11366)：基于任务反馈的语言化反思。
- 工程要点：静态规划省 token、便于预算，但需要重规划和失败恢复；动态 ReAct 每步重新决策，灵活但成本高；混合式（粗计划+局部重规划）常见。
- Anthropic building effective agents 的 evaluator-optimizer、orchestrator-workers 可与规划模式对照。

## 三、记忆

- MemGPT (arXiv:2310.08560)：借鉴 OS 分层内存/虚拟上下文管理；主上下文/外部存储/按需召回；模型通过工具管理记忆。
- LongMemEval (arXiv:2410.10813)：长期对话记忆拆成索引、检索、阅读三阶段，测试信息提取、多会话推理、时间推理、知识更新、未知问题拒答。
- MemoryAgentBench (arXiv:2507.05257)：准确检索、新知识学习、长程理解、选择性遗忘。
- Mem0 (arXiv:2504.19413)：生产向长期记忆；提取、更新（ADD/UPDATE/DELETE/NOOP 等）与检索；作者报告在 LoCoMo 等基准上的表现与上下文 token 节省；结果限于其设置，不能当通用结论。
- Generative Agents (arXiv:2304.03442)：观察到反思、记忆流；Smallville 模拟实验，不代表真实业务记忆可靠性。
- Anthropic context editing/memory tool：工具结果清除、思考块清除；外部文件记忆；server-side compaction 常作首选。
- 评估边界：LoCoMo 最多约 35 个会话；BEAM 可到百万/千万 token；LongMemEval/MemoryAgentBench 各自数据与实现限制；数字不可直接横比。
- 失败模式：写入错误归因（模型推断当用户事实）、旧值冒充现状、权限/租户过滤缺失、删除传播不全、摘要丢限定词、过度个性化、记忆驱动动作错误。

## 四、Agentic RAG / GraphRAG

- Agentic RAG survey (arXiv:2501.09136) 对 Agentic RAG 做了系统综述（计划、检索、评估等）。
- RAG vs. GraphRAG: A systematic evaluation and key insights (arXiv:2502.11371) 指出需要系统评估两者在不同任务/成本下的差异；正文引用其结论时只作方向性表述，不扩大。
- GraphRAG (arXiv:2404.16130)：实体/关系图、社区摘要、local-to-global query-focused summarization；构图与增量更新成本高。
- Self-RAG (2310.11511)、FLARE (2305.06983)、IRCoT (2212.10509)：主动检索触发与多跳交错检索。
- 工程模式：混合检索（BM25+向量+RRF/rerank）、查询分解/改写、来源版本与权限过滤、claim-evidence 绑定、停止条件与预算、缓存、离线评估（context precision/recall、citation accuracy、faithfulness）。
- 失败：检索漂移、重复检索、回答对了但引用不支持、把相关性写成因果、忽略文档版本、检索到注入内容。

## 五、Code Agent / Benchmark

- SWE-bench (arXiv:2310.06770)：2,294 个真实 GitHub issue-PR 对，来自 12 个 Python 仓库；评估测试补丁。
- SWE-bench Verified：OpenAI 2024-08 发布的 500 个人工验证子集；2026 年 OpenAI 称污染/测试缺陷问题使其不再适合作为主要评测，推荐 SWE-bench Pro（1,865 题；注意这是来源条件与版本，正文需标注日期/边界）。
- SWE-agent (arXiv:2405.15793)：Agent-Computer Interface (ACI) 设计（文件查看器、搜索、编辑命令、guardrails 等）显著影响表现；工具接口不是简单 API 包装。
- Terminal-Bench v4.1.0：2026-11 发布，未增删任务但更新 66 个任务的 verifier 等；说明同任务集版本变化会改变可比性。
- SWE-Proof（预印本）：在特定 issue 集和形式化设置中发现测试通过的补丁仍可能存在反例；不可外推普遍缺陷率。
- Anthropic 工具设计案例：SWE-bench 相对路径错误经强制绝对路径（poka-yoke）修复；工具设计投入超提示词。
- 工程重点：workspace 基线/用户已有改动保护；isolated worktree；测试选择（fail-to-pass / pass-to-pass）；失败归因；命令沙箱；依赖/锁文件变更；成本与轨迹长度。

## 六、Browser / Computer Use

- WebArena (arXiv:2307.13854 / project)：真实自托管网站上的网页任务；基准约 812 个任务（不同版本/来源数字需写“约”或核对）；初始基线 GPT-4 仅约 10.6% 成功率（来源：公开页面/百科，正文可改为“早期基线成功率很低”避免依赖二手数字，或标注来源）。
- OSWorld (arXiv:2404.07972)：真实 Ubuntu/Windows/macOS 环境，369 个开放任务；基于执行结果的评估；环境/VM/应用版本影响大。
- OSWorld 2.0 论文：108 个长流程 computer-use 工作流；release osworld-v2.1 需要匹配任务资产/镜像版本。
- BrowserGym (arXiv:2407.06903)：浏览器 Agent 环境框架；用于统一环境、动作和评测协议。
- OpenAI Computer-Using Agent (CUA) 发布：OSWorld 38.1%、WebArena 58.1%、WebVoyager 87%（2025 早期产品/研究预览数字，上下文与版本有关，正文只作“早期 CUA 基准表现”的边界例，或引其官方发布）。
- 工程重点：WebArena/OSWorld 分数绑定网站/应用版本、账号、网络、观察通道（截图 vs a11y tree）、step budget、verifier；UI 动作幂等性/两阶段确认；页面注入与 lethal trifecta。

## 七、多 Agent 与失败分类

- MAST (Why Do Multi-Agent LLM Systems Fail?, arXiv:2503.13657)：分析 7 个流行 MAS 框架、200+ 任务、6 名标注者，识别 14 种故障模式，分三大类：规格/规范问题、智能体间不匹配、任务验证问题；标注者间 Cohen's kappa=0.88。常见故障率数字因来源/二次报道而异，正文只引用“故障并不罕见，部分设置下显著”并说明条件。
- Anthropic multi-agent research：见上（90.2% 内部评测提升、约 15x token、BrowseComp token 解释约 80% 方差、子代理规模建议、失败模式、非适用场景）。
- Anthropic building effective agents：workflow patterns（prompt chaining、routing、parallelization、orchestrator-workers、evaluator-optimizer）；先简单后复杂。
- Worse Together (Anthropic/论文 2026)：共享资源下多用户多 Agent 协作；单一协调者在四类环境测试结果优于逐用户团队；团队可能在没读完同伴消息时就提交（既有研究记录，保留旧章节引用）。
- 设计：orchestrator-worker、blackboard、artifact、owner、隔离 workspace、受控 executor、幂等/租约、共享预算；投票≠独立证据。

## 八、评估与可靠性

- τ-bench (arXiv:2406.12045)：模拟用户（LLM）+ agent + 领域 API/policy（retail 115 任务、airline 50 任务）；最终数据库状态与目标状态比对；提出 pass^k 衡量多轮试验一致性；gpt-4o 在 <50% 任务成功，retail pass^8 <25%（论文原始结果，条件限于其设置）。
- AgentBench (arXiv:2308.03688)：8 类交互环境；评估多轮决策与工具交互。
- Agent evaluation survey (arXiv:2503.16416 / 2507.21504)：四维（基础能力、应用基准、通用基准、框架）。
- GAIA (arXiv:2311.12983)：通用助手复杂多步/工具/多模态任务。
- 工程：pass^k 与 pass@1 的差异；任务级 vs 步骤级；外部状态验收 vs 文本验收；verifier 也要校准（误接收/误拒绝/弃权/覆盖率）；LLM Judge 偏差（位置、长度、同源）；成本/延迟/P95；污染与数据切分；harness-aware reporting；模型/环境/工具归因。
- Anthropic multi-agent与工具设计：评测要贴近真实任务，避免过度指定工具序列；保留 held-out；同一任务多条正确路径。

## 九、安全

- Prompt injection 基本问题：同一 token 流里无法天然区分可信指令与不可信数据（Simon Willison）；“lethal trifecta”：访问不可信内容 + 能接触敏感数据 + 能对外通信/行动，同时出现时风险剧增。设计优先打破三要素之一（隔离不可信内容、最小化敏感权限、阻断对外通信）。
- CaMeL (arXiv:2503.18813)：在 LLM 外构保护层，从可信用户查询提取控制流/数据流，使用 capability 限制数据流；不可信数据不能改变程序控制流；在 AgentDojo 上以可证明安全性完成约 67% 任务（不同版本摘要/二手报道有 67% 与 77% 差异，引用需以论文摘要原文/版本为准；正文可写“约三分之二”并注版本差异）。
- Dual-LLM pattern (Simon Willison, 2023)：特权 LLM 只接收可信输入并持有工具；隔离 LLM 处理不可信内容，二者通过结构化输出沟通；避免不可信内容直接进入特权决策。
- AgentDojo (arXiv:2406.13352)：动态工具环境，论文版约 97 项任务与 629 个安全测试用例；环境含提示注入攻击/防御评估。
- OWASP LLM Top 10 2025 / OWASP Top 10 for Agentic Applications 2026：风险分类入口，不是效果测量。
- OpenAI Model Spec、OpenAI Agents SDK Guardrails/Tools：模型规范/框架接口不等于所有工具路径都接受 guardrail；SDK approval 不等于 sandbox。
- 工程措施：最小权限、短时令牌、按对象/动作/版本绑定、读写分离、外部数据隔离、沙箱与网络出口控制、人工确认绑定具体参数/版本、幂等/未知状态、审计脱敏、供应链锁定、memory 删除传播、多 Agent 权限不传播。

## 十、模型发布与长任务证据

- Kimi K3/K3.1 Pro（既有章节保留，2026-12-04 快照）：API/Kimi Code 模型 ID/默认 effort 不同；K3.1 Pro 固定 config 69 KDA + 24 Gated DSA、K3 93层等；benchmark 发布方自报、harness 混合与 fallback 边界；KDA/AttnRes 机制边界。
- 可迁移方法：读模型发布做“字段—证据表”；区分模型/产品接口/权重 revision/harness/环境/verifier；绝对 vs 相对提升；report token、工具调用、成本、fallback、失败原因；避免把混合 harness/硬件的分数混成排行榜。

## 十一、对第17册深化设计的直接启示

1. 每章现有小节必须扩展到包含“机制细节 + 一个具体工程场景/数据 + 失败边界 + 取舍”的层次；不能只留概念句。
2. 新增/强化“上下文与长任务”线索：Ch3（循环内上下文管理）、Ch5（context editing/memory tool/compaction）、Ch13（环境与长任务）、Ch15（Kimi 长任务）。
3. 新增/强化“评估可靠性”线索：pass^k、重复试验、verifier 校准、成本/单位成功成本、harness-aware、数据污染（Ch10、Ch3、Ch7）。
4. 新增/强化“安全架构”线索：lethal trifecta、CaMeL/dual-LLM、能力令牌、工具结果隔离（Ch11、Ch2、Ch8）。
5. 多 Agent 章节引入 MAST 14 类故障与 Anthropic orchestrator-worker 数据，避免“角色数量”叙事。
6. 工具调用章节引入 Anthropic 工具设计最佳实践、poka-yoke、响应预算、异步/长任务工具模式。
7. 每章面试题扩至约 15-20 题，并增加“追问链”；题目覆盖概念、机制、故障诊断、设计取舍、成本/评测与反问。

## 十二、来源边界

- 上述数字均绑定其论文/官方文章的任务、模型、harness、预算和发布时间；正文引用时必须保留条件，不写“普遍结论”。Anthropic 数据主要来自厂商/官方工程复述或内部评测，需标注“发布方/内部 eval”。
- 未在本轮完整阅读全文的论文（如 ReWOO/LLM Compiler 编号）不在正文中引用具体编号或未经核实数字；只引用已确认标题或避免数字。
- 截至 2026-12-24 的动态产品/benchmark 状态需在正文标明日期。

## 复核补充（同日，2026-12-24）

- **AP2（Agent Payments Protocol）**：官方介绍页（agentpaymentsprotocol.info，2026-12-24 访问）称 2025-09 由 Google 发布，2026-04 起由 FIDO Alliance 持有推进；用可验证 Mandate 凭证绑定用户授权与各方责任，建立在 A2A 之上；核对三份证据：用户授权（允许收款方/范围）、商户实际提交（订单号、收款主体、币种、金额）、支付服务结果；凭据有效但结果未知时不能当成功。正文在 11.6 作为授权凭证边界示例，协议细节仍归第 22 册。
- **OpenTelemetry GenAI 语义约定**：原 opentelemetry.io 的 semconv/gen-ai 页面已迁移到独立仓库 open-telemetry/semantic-conventions-genai（2026-12-24 访问）；覆盖 GenAI clients、MCP 与 provider 约定、spans/metrics/events。状态与字段仍在演进，正文不写死具体稳定版号/字段清单，要求按使用版本核对。
- **LiveBench 2.0**：livebench.ai 页面显示 2026-12-16 发布 2.0（长任务/交付物类任务，页面为实时更新）；作为评测快速变化示例提及，不引用具体排名。
