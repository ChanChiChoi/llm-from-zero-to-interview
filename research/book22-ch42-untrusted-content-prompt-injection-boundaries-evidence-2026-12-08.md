# 第 22 册第 42 章：不可信内容与提示注入边界——研究证据

研究日期：2026-12-08

本记录仅保存联网核对到的新知识与证据边界。章节修改和验收状态记录在 `progress/`。

## 主要证据

### OWASP：LLM01:2026 Prompt Injection

- 来源：[OWASP Gen AI Security Project — LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)
- 证据：其范围包括直接用户输入、检索内容、工具输出、多模态内容、中间推理和持久记忆；外部内容可进入上下文并影响 Agent 的计划和工具行为。该文强调，当前模型处理的指令和数据没有类似参数化查询的架构级隔离，并讨论上下文混合、记忆污染及工具链带来的影响范围。
- 章节用途：支撑输入面、来源追踪、上下文分区不是硬隔离，以及检索、工具返回和记忆都需要纳入风险分析。
- 边界：该 OWASP 文档是风险分类和缓解建议，不代表某一产品或模型的具体攻击成功率。

### OWASP：LLM03:2026 Excessive Agency

- 来源：[OWASP Gen AI Security Project — LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/)
- 证据：过度代理能力可能由过多功能、过宽权限或过高自主性导致；提示注入、模型误判和受损工具输出都可能成为触发因素。其主题与提示注入相关，但关注的是错误输出如何触达有权限的动作。
- 章节用途：区分“内容影响模型判断”的输入风险与“可执行能力造成后果”的权限风险。
- 边界：这里按 OWASP 2026 分类名称引用；不把风险分类直接当作对具体系统的审计结论。

### OpenAI：Understanding prompt injections

- 来源：[OpenAI — Understanding prompt injections: a frontier security challenge](https://openai.com/index/prompt-injections/)
- 证据：第三方内容可混入对话上下文并诱导 Agent 执行用户未要求的操作；敏感动作应检查确认内容；明确、具体的任务范围比“检查邮件并自行处理一切”更容易限制外部内容造成的影响。
- 章节用途：支持具体化用户任务、对敏感动作逐项确认的实践建议。
- 边界：这是产品安全说明，不构成对确认机制可以完全防御提示注入的保证。

### OpenAI：MCP servers

- 来源：[OpenAI API — MCP servers](https://developers.openai.com/api/docs/guides/tools-connectors-mcp)
- 证据：MCP/Connector 具备读取敏感数据或执行动作时需要考虑提示注入；工具返回内容可能引导 Agent 将内部数据通过另一工具发出；工具结果中提供的 URL 或图片 URL 也可能带来数据外传风险。开发者身份或服务可信度本身不足以证明用户生成内容可信。
- 章节用途：支撑 MCP 返回数据仍须按内容来源处理，以及跨工具调用可能串成数据外传路径。
- 边界：章节未把某一 Host 的审批交互当成所有 MCP 客户端共同具备的协议保证。

### Anthropic：How we contain Claude across products

- 来源：[Anthropic Research — How we contain Claude across products](https://www.anthropic.com/research/how-we-contain-claude)
- 证据：文章讨论工具输出也是注入面、持久记忆可能被污染、远程工具可能在安装批准后变化，以及若把子 Agent 输出默认视为更可信会造成信任升级风险；并提出在工具能力和访问范围上限制影响面。
- 章节用途：补充跨工具、记忆、子 Agent 和远程能力的工程威胁面。
- 边界：这是特定产品团队的安全工程经验，章节只采用其作为风险案例和设计参考，不推广为所有产品的普遍行为结论。

### AgentDojo：工具型 Agent 的提示注入基准

- 来源：[NeurIPS 2024 — AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html)
- 证据：论文基准包含 97 个任务和 629 个安全测试案例，用于研究工具型 Agent 在不可信工具数据下完成任务和抵御攻击的情况；作者指出攻击与防御都仍有挑战。
- 章节用途：支持后续验收要同时测任务完成与恶意动作拦截，而不是只检查提示词或分类器是否报警。
- 边界：这是受控基准结果，不能外推为生产环境攻击概率；为保持本章面向初学者的叙述，本章正文不展开该基准的数字。

