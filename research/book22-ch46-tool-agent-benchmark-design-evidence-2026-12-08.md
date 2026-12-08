# 第 22 册第 46 章：工具与 Agent 基准设计——研究证据

研究日期：2026-12-08

本记录只保存本章正文修订所用的来源和证据边界。书籍修改与验收状态放在 `progress/`。

## 主要证据

### Anthropic：Agent 评测设计

- 来源：[Anthropic — Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)
- 证据：文章区分任务、试验、评分器、交互轨迹、环境最终状态、评测 harness 和 Agent harness，并指出测量一个 Agent 时模型和使其运行的 harness 一起构成对象。多轮试验可通过轨迹与环境状态分别检查。
- 章节用途：支撑先定义测量对象、记录任务全过程并检查最终业务状态，以及用明确 grader 处理评测。
- 边界：这是 Anthropic 的工程评测指南，不是形式化的唯一 benchmark 标准；其具体 Agent 和 API 例子不外推为所有产品实现。

### BFCL V4：函数调用与 Agentic 子集

- 来源：[Berkeley Function Calling Leaderboard — 官方排行榜与方法说明](https://gorilla.cs.berkeley.edu/leaderboard.html)；[BFCL V4：Memory](https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html)；[BFCL V4：Web Search](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html)；[BFCL V4：Format Sensitivity](https://gorilla.cs.berkeley.edu/blogs/17_bfcl_v4_prompt_variation.html)
- 证据：V4 页面呈现函数调用准确度及单轮、多轮、Agentic Web Search、Memory、格式敏感性等维度；多轮任务可使用状态结果评估，不一定要求唯一工具序列。2026-12-08 检查时，官方排行榜页自报最后更新时间为 2026-04-12，并将 Overall Accuracy 描述为各子类别目的非加权平均。
- 章节用途：示范一个真实公开基准由多个子任务构成，读榜时应查看子类别、评分定义、数据/代码版本及页面日期。
- 边界：官方页面描述的是其公开 benchmark 任务和配置；模型分数不是任何特定企业应用的上线可靠性结论。页面会变化，引用时应存档快照。

### ToolSandbox：状态化多轮工具评测

- 来源：[Lu et al. — ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities, NAACL Findings 2025](https://aclanthology.org/2025.naacl-findings.65/)
- 证据：论文摘要说明 ToolSandbox 包含状态化工具执行、工具间隐式状态依赖、用户模拟，以及对任意交互轨迹中的中间与最终里程碑进行动态评估。
- 章节用途：说明为什么评测多步 Agent 需要环境状态和过程检查，不能只匹配最后一句回复或固定工具序列。
- 边界：结果适用于论文实现的模拟环境和任务；不证明未模拟的生产服务行为。

### MCPAgentBench：ACL REALM 2026 论文

- 来源：[Liu et al. — MCPAgentBench: A Real-world Task Benchmark for Evaluating LLM Agent MCP Tool Use, ACL Anthology / REALM 2026](https://aclanthology.org/2026.realm-1.51/)
- 证据：ACL 页面记载论文发表于 2026 REALM workshop；摘要说明数据由真实任务与模拟 MCP 工具构成，在动态沙箱中提供带干扰项的候选工具列表，并评测工具选择/区分、任务完成和执行效率。
- 章节用途：与 BFCL 和 ToolSandbox 对照其 MCP 定义、干扰工具和任务效率的覆盖重点。
- 边界：这里特指 ACL REALM 2026 同名论文，不能与 AAAI 2026 的 `MCP-AgentBench` 混为一谈；沙箱评测也不等于真实远程 MCP server、企业权限策略或生产安全测试。

### Benchmark 数据污染研究

- 来源：[Sun et al. — The Emperor’s New Clothes in Benchmarking? A Rigorous Examination of Mitigation Strategies for LLM Benchmark Data Contamination, ICML 2025 / PMLR](https://proceedings.mlr.press/v267/sun25t.html)
- 证据：论文系统比较测试集污染缓解方案，报告不存在对所有评测都同时保持任务忠实度与抗污染性的简单更新办法；语义改写可能提高抗污染性但损失忠实度。
- 章节用途：支持公开题目、提示泄漏与任务复用风险，以及更新测试集后应重新标注版本，不能把改写后的分数默认当成原基准连续数据。
- 边界：论文的实验对象是其选用的语言模型基准和污染设置，不能给某个工具使用 benchmark 直接提供污染率估计。

