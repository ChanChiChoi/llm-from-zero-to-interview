# 第十七册第四章：规划、任务拆分与执行边界研究证据

日期：2026-12-03

## 研究策略与外部规划器

Plan-and-Solve Prompting 将多步推理组织为“先制定子任务计划，再按计划逐项求解”的提示策略；原论文在十个数据集、三类推理任务上评估。它不是规定工具权限、任务状态或外部服务副作用的运行时协议。

LLM+P 将自然语言规划问题转换成 PDDL 描述，交给经典规划器搜索，再把求得的计划转换回自然语言。该组合依赖任务领域和动作模型描述正确；论文的结果不能推广到未建模的外部状态或任意企业工作流。

Tree of Thoughts 探索多个连贯文本思路作为中间节点，由模型评估、扩展或回看候选分支；论文实验包括 Game of 24、创意写作和 Mini Crosswords。文本推理搜索不自动等于带资源、授权、依赖和执行状态的外部任务 DAG。

来源：[Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091)、[LLM+P](https://arxiv.org/abs/2304.11477)、[Tree of Thoughts](https://arxiv.org/abs/2305.10601)。

## 工具审批、沙箱和护栏的边界

OpenAI Agents SDK Tools 文档（2026-12-03 查阅）说明，本地 shell 和文件编辑工具的 `needs_approval` 默认值为 `False`；设置为 `True` 后，运行会在调用实际执行器或编辑器前暂停等待批准。文档同时明确，SDK 的审批开关本身不提供沙箱；应用执行器负责确定命令运行位置、文件修改范围及资源隔离。这是该 SDK 的具体接口行为，但可用于教学上区分“谁批准动作”与“执行器能访问什么”。

SDK Guardrails 文档说明，工具护栏可以在受支持的函数工具调用前后检查或阻断调用；这类护栏适用范围由 SDK 的工具执行管线决定，不能假设覆盖所有托管工具、内置执行工具或 Agent 交接。因此，执行范围与安全检查应按具体工具类型和版本核实。

来源：[OpenAI Agents SDK Tools](https://openai.github.io/openai-agents-python/tools/)、[OpenAI Agents SDK Guardrails](https://openai.github.io/openai-agents-python/guardrails/)。
