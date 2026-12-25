# 第 17 册第 13 章：Agent 环境闭环证据

记录日期：2026-12-04。本文记录本章联网核验的新证据及其边界；章节修改过程和验收状态记录在对应 `progress/` 文件。

## 来源与阅读记录

### 1. Gymnasium Environment API

- 来源：[Gymnasium Env API](https://gymnasium.farama.org/api/env/)，官方文档；2026-12-04 阅读。
- 类型与证据：公开 API 文档，支持该接口当前定义，不是通用业务系统规范。
- 来源支持：`reset()` 初始化环境并返回 episode 的首个 observation 与 info；`step()` 接收 action 并返回下一 observation、reward、terminated、truncated 和 info。terminated 与 truncated 分开表达，调用方不能把预算耗尽、时间到等截断自动当成任务成功。
- 边界：Gymnasium 的 episode/reset 语义不负责清理业务数据库、用户会话或真实外部副作用；这些要由 Agent harness 自己设计和验收。

同日还核对了 [Handling Time Limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) 教程：`terminated` 表示环境定义内的终止状态，可能是成功或失败；`truncated` 表示 MDP 范围外的停止条件，例如评测运行时限。有限时长任务若将时限写进环境定义，边界处理不同。此区分不能取代业务 verifier；出现 `truncated` 后仍要看有没有额外状态证据。

### 2. LangGraph fault tolerance

- 来源：[LangGraph fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)，官方文档；2026-12-04 阅读重试边界、幂等和缺少确认的处理部分。
- 类型与证据：框架官方实现文档，支持该框架所描述的重试和恢复设计，不是独立效果评测。
- 来源支持：对外部副作用使用稳定幂等键时，关键在于恢复后仍能重建相同 key，且外部服务实际遵守该 key；缺少服务端确认不能证明副作用没有发生，应查询外部对象状态；无法使副作用幂等的调用需要避免放在可盲目重跑的边界内。
- 边界：框架保存 checkpoint 不代表业务状态与外部服务必然原子一致；外部服务是否去重、查询接口是否可靠，须由目标服务契约证明。

### 3. OpenAI：Evaluate agent workflows

- 来源：[Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals)，OpenAI 官方 API 文档；2026-12-04 阅读。
- 类型与证据：厂商评估工具使用文档，支持其提出的 trace 检查和重复评估流程；不提供所有 Agent 系统都有效的独立实验结论。
- 来源支持：文档建议检查失败 run 的 trace，定位工具选择、参数或审批环节的偏差；将失败转成可重复用例，并同时为最终响应和重要中间动作定义检查。
- 边界：trace 可观察到的事件受 instrumentation 影响；记录了工具调用不等于外部业务状态已正确改变，业务成功仍需合适的外部 verifier。

### 4. OSWorld 2.0 论文与 OSWorld-V2 当前仓库说明

- 来源：[OSWorld 2.0 论文 v2](https://arxiv.org/html/2606.29537v2) 和 [OSWorld-V2 官方仓库](https://github.com/xlang-ai/OSWorld-V2)；论文内容和仓库 README 于 2026-12-04 复核。
- 类型与证据：论文预印本支持其固定实验设计和报告结果；官方仓库 README 支持仓库在核验时的推荐版本与组件对齐要求。
- 来源支持：论文 v2 描述 108 个长程桌面工作流及其特定任务和评分协议。官方仓库在核验日把 `osworld-v2.1` 标为推荐 benchmark release，并要求匹配代码、任务文件、资产、网站和 VM 镜像。
- 边界：OSWorld 2.0 论文结果仍绑定论文自己的模型、任务、工具预算和 grader；仓库推荐的 v2.1 不能被用来重新标注或复述论文 2.0 实验结果。仓库是动态材料，后续复现需再次锁定 tag/commit 和配套快照。

### 5. AgentWorld 论文元数据

- 来源：[AgentWorld arXiv 页面](https://arxiv.org/abs/2609.31590)，2026-12-04 核验页面元数据和 HTML 摘要。
- 类型与证据：论文页面和论文作者实验，支持其研究任务、指标和对应实验口径；不是通用 Agent 环境定义。
- 来源支持：页面将 AgentWorld 描述为长周期多 Agent 协作 benchmark；摘要称任务需要 3—20 个 Agent，并提出 Causal Collaboration Effectiveness（CCE）来衡量团队动作与结果的因果贡献。页面当前列明论文被 COLM 2026 接收。
- 边界：CCE 的数据和结论只适用于论文给定任务、模型、环境及标注方案。AgentWorld 是该 benchmark 的专名，不能拿来泛指所有 Agent—环境交互。

## 未验证边界

- 未运行任何 benchmark、模型、demo 或恢复流程；未对论文报告的分数作独立复现。
- 未确认上述接口或 harness 能直接满足目标生产系统的权限、合规、事务和保留要求。
- 动态文档和 benchmark release 以后可能变化；任何跨版本比较都要固定模型、任务、observation/action schema、权限、预算、grader、环境快照和 reset。
