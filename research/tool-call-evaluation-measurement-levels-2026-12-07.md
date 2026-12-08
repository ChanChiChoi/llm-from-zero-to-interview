# 工具调用评估测量层次与 benchmark 口径

研究日期：2026-12-07

适用范围：第二十二册第八章。核对调用选择/参数评估、工具执行与环境结果评估、BFCL 各版本、ToolSandbox、ToolTalk 及 Agent eval 基本对象。

## 指标与 benchmark 观察对象

| 来源 | 方法/定义 | 正文采用的边界 |
| --- | --- | --- |
| OpenAI API 官方指南 | [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) 分列 tool selection（是否选对工具）、data precision（参数是否从历史正确提取）和功能/执行评价，并展示工具调用的 eval 样例。 | 把调用决策、工具选择、参数和功能结果视为不同构念；不得把一个准确率名称当成未说明分母的统一指标。 |
| Berkeley Function Calling Leaderboard | [BFCL v1 methodology](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html) 使用 AST 与可执行函数评价；[BFCL v3](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) 引入多轮/多步，在多轮任务上结合状态与响应检查；[BFCL V4 leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) 已加入多轮与 agentic 评估维度。 | 这些版本和分类测量对象不同；AST 比对调用表达不是最终外部状态正确的直接证据。V3 自身也指出单靠状态检查看不出部分只读中间调用。 |
| ToolSandbox | [NAACL 2025 Findings paper](https://aclanthology.org/2025.findings-naacl.65/) 设计有状态工具执行、模拟用户、交互轨迹，以及 milestones/minefields 检查中间与最终事件。论文 limitations 提到有意义的中间 milestone 需要领域知识并不易扩展。 | 可用来说明任务级轨迹和中间状态检查；数据设计和用户模拟仍影响评估，不把 benchmark 分数视为普遍产品结果。 |
| ToolTalk | [ToolTalk paper](https://arxiv.org/abs/2311.10775) 以 78 段对话、28 个模拟工具评估多轮调用；单轮报告工具调用 recall 与 incorrect action rate；其会话成功定义要求完整 reference call recall 且没有错误 action。 | 这是该 benchmark 的成功定义，尤其通过其 side-effect tool 分类衡量，不是企业工具调用的通用成功公式。论文实验基于 2023 年模型/API，正文不把旧分数作为当前模型能力证据。 |
| Anthropic Agent evals | [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) 区分 task、trial、grader、transcript、environment outcome、evaluation harness、agent harness。以环境最终状态而非最后一句声称作为 outcome。 | 支持将完整轨迹、最终业务状态和模型答复分开记录；这是官方经验材料，不是跨产品实测。 |
| UMD CMSC389A | [Prompt Engineering and Evaluation §16.15](https://www.cs.umd.edu/class/fall2026/cmsc389A/Prompting.html) 区分公开 benchmark 与针对特定 prompt/模型任务的 eval，并讲解 eval 输入、参考、模型输出与 grader。 | 用于说明榜单和应用内部评估回答不同问题；教学页面不作为统计实验结果。 |

## 口径边界

样本级调用决策与调用条目级选择的分母不同；会话成功、环境状态和最终答复质量也不是同一个观察对象。任何计算示例都必须说明这是哪一种计数口径。多轮任务可有多条有效路径，若把唯一人工标注路径当作唯一答案，评分设计可能误伤合理替代路径；同样，最终状态正确也可能掩盖额外、有害的中间动作。报告需根据业务风险同时保存必要的路径和状态证据。

本轮不报告跨 benchmark 的排行榜结论，也不把 2023–2025 论文中的模型分数移植到当前模型/API。指标只有在样本、工具定义、初始状态、交互限制、模型版本、harness 和 grader 均交代后才可比较。
