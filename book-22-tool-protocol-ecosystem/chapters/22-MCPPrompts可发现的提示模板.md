# 第 22 章：MCP Prompts：可发现的提示模板

值班工程师经常要整理故障摘要。每次都从空白对话写一遍要求，容易漏掉服务名、时间范围或输出格式。MCP Server 可以发布一份“故障摘要”提示模板，让 Host 把它显示成菜单项。用户选中并填写参数后，Host 取回消息，再决定怎样交给模型。

因此，MCP Prompt 最适合先理解成“可发现、可填写、可取回的消息模板”。它不是自动运行的流程，也不是能替 Host 设置最高优先级指令的安全通道。下文用同一份故障摘要模板说明它怎么工作，以及它与 Tool、Workflow、Skill 的区别。

## 22.1 Prompt 定义与结构化消息

Server 可以通过 `prompts/list` 发布可用模板。列表项会告诉 Host 模板名称、可选标题和说明，以及用户需要填写的参数。用户选择某个名称后，Host 用 `prompts/get` 和参数向 Server 取回实际消息。列表与正文分开：看到“故障摘要”这个菜单项，不代表模板正文已经拿到，更不代表模型已经收到它。[MCP Prompts 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)

例如，Server 可以发布 `incident-summary`，参数为 `service` 和 `time_range`。用户选择模板并填写“支付服务”“最近一小时”后，Host 请求 `prompts/get`。下面只展示响应 `result` 中的核心内容，省略外层 JSON-RPC 请求 ID：

```json
{
  "resultType": "complete",
  "messages": [
    {
      "role": "user",
      "content": {
        "type": "text",
        "text": "整理支付服务最近一小时的故障摘要；列出证据和仍未确认的信息。"
      }
    }
  ]
}
```

Host 再按产品需要把这条消息加入当前会话、显示给用户，或与其他上下文组合。MCP 定义消息如何交换，不替 Host 决定界面、对话历史或使用哪家模型 API。

Prompt 消息只能使用 `user` 或 `assistant` 角色，没有 `system` 或 `developer` 角色。内容可以是文本、图片、音频、Resource 链接，或直接嵌入的 Resource 内容。角色名 `assistant` 也不会让消息获得覆盖 Host 安全策略的权限。若 Prompt 提到“查询生产指标”，它只是消息中的要求；是否调用工具仍要走模型 API、Host 和工具服务各自的合同。[MCP Prompt 消息类型](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)

## 22.2 用户控制与模板内容

MCP 说 Prompt 是 **user-controlled**，意思是用户决定何时选用它；模板文字仍然由 Server 提供。产品可以把它做成斜杠命令、按钮、命令菜单或其他界面，规范没有规定唯一的交互方式。[MCP Prompts 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)

这个例子里，值班人员点选“整理故障摘要”，只代表他决定开始这类任务。它不代表模板内容已经审查无误，也不代表用户获准读取所有生产指标。Host 可以展示模板来源和参数，并按用户身份筛选可用模板；即使 Server 返回了某个模板，实际工具调用仍需单独检查用户、租户、资源范围和操作权限。

模板由 Server 提供，所以 Host 还要把内容当作外部输入审视。模板可以有用，也可能写得不准确或包含不应执行的要求。用户选择、模板来源和工具授权是三件不同的事：选择表示“现在使用这个模板”，来源用于判断从哪里来的，授权决定具体操作能不能执行。清单也可能按当前请求的授权而变化；Host 应避免将一个身份看到的菜单缓存后展示给另一个身份。

## 22.3 参数、补全和提示内容的边界

`service` 和 `time_range` 让同一模板可以服务不同任务。MCP Prompt 参数用名称、说明和是否必填描述；取值是字符串，不是 Function Calling 使用的完整 JSON Schema。如果 `time_range` 必须是规定格式，Host 或 Server 要自己检查，不能只因字段已填写就认为输入正确。

用户输入 `pay` 时，Host 可以请求 Completion，让 Server 建议 `payments-api` 等候选值。它类似输入框里的自动补全，能帮助用户填写，却不是必须选的白名单、权限检查或格式校验结果。涉及敏感服务名时，Completion 服务也要控制可见范围、验证输入并限制请求频率。[MCP Completion 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/completion)

Completion 和 MRTR 解决的时机不同：

| 机制 | 发生时机 | 例子 | 结果代表什么 |
| --- | --- | --- | --- |
| Prompt 参数 | 用户开始这次模板调用时 | `service=payments-api` | Host 请求模板时带入的初始字符串值 |
| Completion | 用户正在填写参数时 | 输入 `pay` 后显示 `payments-api` | 可选候选值，仍需 Host/Server 做检查 |
| MRTR 额外输入 | Server 已收到 `prompts/get`，但发现还缺信息 | Server 需要用户确认环境是测试还是生产 | Client 收集信息后重试原请求，Server 再继续处理 |

MRTR（Multi Round-Trip Requests）可以按一次补问来理解：Host 发起 `prompts/get`；Server 返回 `resultType: "input_required"` 并描述缺少的输入；Host 收集用户回答后，使用新的 JSON-RPC ID 重试原请求，并带上对应的 `inputResponses`。Server 还可以附带不透明 `requestState`，Host 必须原样带回，不能解析或改写。Server 若用它影响授权或业务操作，必须验证完整性，因为客户端带回的状态也可能被篡改。[MCP MRTR 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)

这三种机制不会自动生成后续行动：参数填了什么、Completion 建议了什么、MRTR 补问了什么，都只是模板请求的数据往返。模型拿到最终消息后是否调用工具，是后续模型/API 和 Host 的决策；跨多步任务的状态与失败恢复也不由 Prompt 模板负责。

## 22.4 与 Tool、Workflow 和 Skill 的比较

遇到“这算不算一个 Prompt”时，先问它交付什么、谁执行外部操作：

| 对象 | 它提供什么 | 会不会自己执行外部动作 | 适合解决什么问题 |
| --- | --- | --- | --- |
| MCP Prompt | 可由用户选择、可填写参数的结构化消息 | 不会 | 复用任务说明或对话模板 |
| MCP Tool | 一项可请求 Server 执行的操作 | 会由 MCP Server 执行 | 查指标、更新工单、读取业务状态 |
| 应用 Workflow | 多步骤、分支、重试和持久状态组成的流程 | 由应用或 Runtime 调度 | 保证业务步骤按条件推进并处理失败 |
| Agent Skill | 面向某个 Host 的任务指南；开放格式至少有 `SKILL.md`，可附脚本、引用和资源 | 由 Host 决定如何加载；实际动作仍依赖工具或执行环境 | 把做事方法和配套材料作为可复用能力包分发 |

故障摘要任务可以同时使用它们：用户先选 Prompt 并填时间范围；模型读到消息后提出 `query_metrics` 调用；Host 检查授权并由 MCP Tool 查询指标；应用把结果交回模型。若这项任务还要求固定审批、失败重试和跨小时恢复，则由 Workflow/Runtime 管理这些步骤。Prompt 负责给模型和用户一份可复用的任务说明，不负责保证流程执行到哪一步。

开放 Agent Skills 格式与 MCP Prompt 也不是同一种对象。Skill 是一个含有 `SKILL.md` 的目录，可选带有 `scripts/`、`references/` 和 `assets/`；Prompt 是 Server 按 MCP 消息格式返回的模板。具体产品有时会用相近名称描述不同功能，工程上要查清格式、触发方式、执行主体和状态由谁维护。[Agent Skills 格式规范](https://agentskills.io/specification)

面试时可以这样回答：MCP Prompt 是 Server 发布、用户选择、Host 取回的消息模板；它可以带参数，也可以用 Completion 给输入建议，或通过 MRTR 补问信息，但它不会执行工具或管理整个工作流。我要把模板来源、参数校验和工具授权分开检查；需要副作用时走工具合同，需要多步可靠执行时再由应用 Workflow 或 Runtime 负责。

## 本章面试题

**Q1：MCP Prompt 是什么对象？**
回答要点：Server 通过 prompts/list/get 暴露的可发现提示模板：名称、描述、参数定义和结构化消息内容（角色/内容块，随规范）；Host 可展示/让用户选择并获取渲染后的模板，把它作为输入内容。

**Q2：Prompt 与普通系统提示/工具描述有什么区别？**
回答要点：Prompt 是 Server 提供的可复用模板/消息集合，由 Host/用户选择后纳入上下文；工具描述说明可调用能力，系统提示是宿主控制。Prompt 不自动执行工具、不授予权限，也不是固定系统规则。

**Q3：参数化 Prompt、补全与 MRTR 怎样协同？**
回答要点：Prompt 可声明参数，Host 收集/补全（如 completion helper）后调用 prompts/get 获取内容；MRTR 可为需要额外输入的操作请求多轮/补充（按规范版本）。补全值仍要校验/用户确认，不能自动填敏感项或替代授权。

**Q4：为什么 Prompt 的 user-controlled 不等于内容安全？**
回答要点：规范强调由用户/用户界面决定何时使用，不代表模板内容可信/无注入/无需审查；Host 仍要显示来源、控制上下文、执行权限和确认。用户主动选择恶意模板也可能造成风险。

**Q5：Prompt 是否替代 Workflow 或 Skill？**
回答要点：不替代。Prompt 是消息模板/上下文内容，Workflow 定义执行步骤/控制流，Skill 是可复用指引/资源包（可能含脚本/上下文），Tool 执行动作。它们可组合：Host 选 Prompt→模型生成→工具执行。

**Q6：Prompt 与 Function Calling 的输入 schema 有何不同？**
回答要点：Function Calling schema 约束工具调用参数；Prompt 参数是模板变量/用户可填内容，渲染为消息，不直接执行。两者都可结构化，但用途/校验/权限边界不同。

**Q7：Prompt 内容怎样进入上下文，如何进行版本/来源管理？**
回答要点：Host 获取后按协议角色/内容块加入对话，保留 Server/名称/参数/版本/来源（若可见）；模板可能变化，Host 应缓存/刷新并显示来源，避免旧内容与新服务不一致。

**Q8：为什么 Prompt 不应自动触发危险动作？**
回答要点：Prompt 只是文本模板，模型看到后仍只生成调用提议；执行需策略/授权/确认。若把模板当自动工作流/系统指令，外部内容可绕过用户控制；Host 应限制自动执行和上下文注入。

**Q9：Prompt 的测试/评估应看什么？**
回答要点：测 list/get/参数渲染、角色/多模态内容、缺失参数/转义/注入、用户选择/取消、来源/版本、进入上下文后的行为/任务质量与安全；区分模板质量与模型/工具执行。

**Q10：MCP Prompts 的现实价值与限制是什么？**
回答要点：价值是把常用提示/角色消息由服务提供并可在多个 Host 发现复用；限制是产品 UI/执行策略差异、内容信任、模板碎片化和权限仍需宿主。适合重复任务指引，不替代协议治理/安全。
