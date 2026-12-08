# 第二十册第三章：Coding Agent 工作流证据

检索日期：2026-12-07。记录用于支撑仓库探索、小步修改、验证、任务约束和工作流评估的来源。产品文档与预印本的结论均保留各自范围。

## 公开产品工作流建议

- Anthropic Claude Code 当前公开的 Common Workflows 页面包含代码库探索、沿调用过程理解代码、用错误信息复现 bug、按小步重构并运行测试、按现有测试模式补充边界测试等工作流示例。
- 来源：[Claude Code — Common workflows](https://code.claude.com/docs/en/common-workflows)（官方产品文档，检索于 2026-12-07）。
- 边界：页面描述 Claude Code 的公开操作建议；本章只借作实践例子，不据此推断所有 Agent 的默认行为。

## 计划文档的教程范例

- OpenAI Cookbook 中的 `Using PLANS.md for multi-hour problem solving` 页面标注为归档并可能引用过时模型或 API。教程建议长任务计划使用普通语言，解释仓库上下文、预期用户行为、准确文件和命令，并给出验证步骤与可观察结果。
- 来源：[OpenAI Cookbook — Using PLANS.md for multi-hour problem solving](https://developers.openai.com/cookbook/articles/codex_exec_plans)（2025-10-07 发布；页面注明 archived，检索于 2026-12-07）。
- 边界：这是可参考的计划写法示例，不是当前 Codex API 合同，也不是所有代码任务必须使用的固定计划格式。

## Agent 工具界面的评估

- SWE-agent 论文（arXiv v3，2024-11-11）研究 Agent-Computer Interface 对软件工程 Agent 行为的影响，并在 SWE-bench、HumanEvalFix 等论文定义的任务和环境中评估其系统。
- 来源：[SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793v3)（论文 v3，检索于 2026-12-07）。
- 边界：支持“工具界面设计值得评估”这一结论，不证明某种界面在所有仓库或 Agent 上都有相同效果。

## 功能测试与代码审查约束

- SWE-Gate 预印本 v1（提交于 2026-09-03）构造了 303 个仓库级修复任务，覆盖 75 个 Python 开源仓库。论文报告，在 644 个通过功能测试的修复中，有 221 个未满足其提供的 review constraints；该比例约 34.3%。
- 来源：[SWE-Gate: Passing Functional Tests Is Not Enough for Software Engineering Agents](https://arxiv.org/abs/2609.04167v1)（预印本 v1，检索于 2026-12-07）。
- 边界：数字仅对应论文的任务、约束定义、Agent scaffold 和评估方法，不能当作通用生产失败率。

## 约束遵循与执行轨迹评估

- ANCHOR 预印本 v3（2026-11-17 修订）把代码修改范围、工作流顺序、验证、工具使用和报告列为仓库任务中的工程约束类型；其评估同时使用最终代码 diff 与执行轨迹，并对关系约束进行判定。
- 来源：[ANCHOR: Assessing Naturalistic Constraint Hierarchies and Ordering in Repository-Grounded Agentic Coding](https://arxiv.org/abs/2610.16859v3)（预印本 v3，检索于 2026-12-07）。
- 边界：论文的约束类型、Agent scaffold、任务集和判分方法是具体研究设计，不构成所有项目的标准要求清单。
