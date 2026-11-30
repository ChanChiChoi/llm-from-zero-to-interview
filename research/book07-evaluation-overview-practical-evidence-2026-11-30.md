# 第七册第 1 章：评估总览实践证据补充

检索与阅读日期：2026-11-30。检索范围是评估总览中面向工程实践的评测闭环，以及多步 Agent 评测中的任务、运行记录、过程轨迹、最终状态和判分边界。目标读者是需要读懂模型/应用评估并能向工程面试官解释证据范围的初学者。

检索词包括 `LLM eval driven development engineering traces failure cases`、`Anthropic agent evaluation task trial transcript outcome harness`、`HELM multiple metrics scenarios evaluation`、`OpenAI evaluation platform deprecation November 30 2026`。使用 Web 搜索并打开原始工程文章、官方研究材料和论文摘要；既有的污染、SWE-bench 与 judge 位置偏差证据仍参考 `book07-evaluation-overview-evidence-2026-11-26.md`，本补充不重新验证那些不变的主张。

## 新增与复核的证据

- **从真实错误建立评测**：[Airbnb 工程团队的 Eval-driven development](https://airbnb.tech/ai-ml/eval-driven-development-lessons-from-evaluating-genai-at-scale/)建议先人工阅读模型输出与完整轨迹、归类失败，再将观察到的错误变成测试；文章也讨论先定义目标和门槛、使用程序检查/LLM judge/人工评审的组合，以及在 Agent 任务中观察过程轨迹。团队提到用 100 个例子作为原型检查起点，并非统计学样本量设计；文章明确指出其建议不是一套适用于所有团队的固定处方。本文仅将它作为工程经验和讲解入口，不把建议数字写成通用门槛。
- **Agent 评测的对象边界**：[Anthropic, “Demystifying evals for AI agents”](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，发布于 2026-01-09。其定义 task 为固定输入和成功条件，trial 为一次尝试，transcript 为完整交互记录，outcome 为环境最终状态；evaluation harness 负责调度、记录、判分和汇总，agent harness 则连接模型、工具与环境。文章强调多次 trial、读轨迹、核对实际 outcome，并说明自动 eval、线上监控、A/B、用户反馈和人工审阅各有覆盖边界。属于 Anthropic 工程实践与概念定义，不是跨行业效果比较；客服示例是本书的教学迁移。
- **多指标和场景覆盖**：[HELM 原始论文](https://arxiv.org/abs/2211.09110)把评估空间拆为场景和指标，并在可行时同时观察多个指标。它支撑“报告应暴露取舍而非只给平均准确率”的设计动机；指标集合和实验对象仍受论文年份、场景及可行性限制。
- **官方产品文档的时效边界**：[OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)仍含通用方法说明，但页面同时显示 OpenAI Evals 平台计划于 2026-11-30 停止服务。正文不再将其作为现行 API/平台建议；其“任务数据—判分—比较—持续评估”工作流只作为方法性内容理解，且已有其他工程来源支撑本章讲解。

## 讲解与采纳范围

本章使用同一客服 RAG 任务串起任务契约、证据检查、判分器、过程轨迹、环境状态和发布门槛。将 metric、threshold、decision 分开解释；用原子声明说明整体分数如何掩盖政策错误；在评估工具一节补入 task/trial/transcript/outcome/evaluation harness/agent harness 的对应关系。案例数值均为教学设定。Airbnb 的样本数仅作有边界的来源经验，不作为书中推荐的通用样本量。

本记录不证明某种讲法普遍提升学习效果，也不报告本地实验或产品效能数据。
