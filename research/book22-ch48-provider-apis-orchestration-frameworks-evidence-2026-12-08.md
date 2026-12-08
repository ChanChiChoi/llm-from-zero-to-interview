# 第 22 册第 48 章研究证据：供应商 API 与编排框架

核查日期：2026-12-08

本记录只存本章新增的产品合同与适用边界。工程教学路径和章节修改过程记录在 `progress/book-22-tool-protocol-ecosystem/chapter-48-beginner-practical-refinement-2026-12-08.md`。

## OpenAI API 与托管能力

- [Function calling](https://developers.openai.com/api/docs/guides/function-calling)：Responses API 的函数调用项带 `call_id`；应用通过 `function_call_output` 和对应 ID 回传结果。工具选择包括自动、必需、指定工具和不调用；`parallel_tool_calls: false` 限制一轮至多一个函数调用。`strict` 约束受支持 JSON Schema 范围内的参数结构，不验证业务事实或授权。不同 API 端点可能有不同兼容行为，正文仅描述 Responses API。
- [Tools](https://developers.openai.com/api/docs/guides/tools)：区分应用提供的函数与供应商托管工具；Agents API 提供更高层的 Agent 运行循环，应用自有函数仍由应用执行。
- [Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)：Responses API 可配置 PTC 及工具调用者范围，生成的 JavaScript 在隔离 V8 环境运行；文档列出的环境限制包括无 Node.js、包安装、直接网络、通用文件系统、子进程和持久 JS 状态。应用自有函数仍由应用执行。Agents API 可管理循环；该功能是 OpenAI 产品能力，不是通用互操作协议。
- [Async Tool Calling](https://developers.openai.com/api/docs/guides/async-tool-calling)：应用执行的自定义工具可以异步返回，并以原调用 ID 交回结果。它描述工具执行协作，不等于 Background Mode，也不代表工具被供应商托管。具体模型支持随版本变化，本章不列易变的模型清单。

## Anthropic Messages API

- [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)：client tool 调用在 assistant 内容中以 `tool_use` 表示；应用用 `tool_result` 和对应调用 ID 返回执行结果，错误也可用工具结果标识。调用结构与其他供应商不同，不能仅按字段相似推断兼容。
- [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)：`strict: true` 限制到受支持的 JSON Schema 子集并约束参数结构；这不替代业务规则校验或服务端授权。工具选择选项的模型/设置支持范围需按当前 API 文档确认。
- [Parallel tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use)：一轮可出现多个工具调用，应用决定如何执行；是否并发需结合工具之间的依赖和应用合同判断。
- [Server tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools)：供应商托管工具与应用执行的 client tool 属于不同执行路径；server-side 流程可出现 `server_tool_use` 和 `pause_turn` 等状态。本章不把该续接机制等同于应用后台任务。

## Gemini API

- [Function calling](https://aistudio.google.com/docs/function-calling)：应用定义的函数由应用实际执行；文档列出的工具选择模式含 `auto`、`any`、`none` 和 `validated`。schema/validated 约束不能证明输入符合业务政策。Gemini 内置托管工具与自定义 client function 的执行主体不同。
- [Interactions API](https://ai.google.dev/gemini-api/docs/interactions) 与[流式交互](https://ai.google.dev/gemini-api/docs/streaming)：交互由有序步骤组成，客户端函数调用与结果通过调用 ID 关联；流式工具参数可能分段到达，应用需组装完整参数后再执行。`requires_action` 表示应用需处理待执行的函数调用并续接交互。
- Google 当前文档在 2026 年 6 月宣布 Interactions API 达到 GA 并推荐新项目使用；`generateContent` 仍受支持。正文仅说明当前推荐方向，不把两个接口的消息和状态字段混为一套合同。

## 编排框架

- [LangChain agents](https://docs.langchain.com/oss/python/langchain/agents)：`create_agent` 组织模型与工具循环；prompt、tools、middleware 等共同构成运行 harness。provider 适配器的实际字段映射需按版本验证。
- [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)：提供基于 state、nodes、edges 的低层工作流编排与运行时；持久化需要配置相应的 checkpointer，框架不替应用定义 prompt 或业务架构。
- [LlamaIndex agent](https://developers.llamaindex.ai/python/framework/understanding/agent/) 与[状态管理](https://developers.llamaindex.ai/python/framework/understanding/agent/state/)：`FunctionAgent` 面向工具调用，`AgentWorkflow` 可组织多个 Agent；`Context` 管理运行状态，AgentWorkflow 不传入需复用的 Context 时默认不跨 run 保存先前状态。实际 API 需以所用版本为准。

## 证据边界与教学用法

以上来源是产品/API 的一手文档，支持正文对调用对象、结果关联、执行归属和框架职责的描述。产品文档不能证明哪个供应商准确率最高，也不能据产品功能名推断实际安全性、业务授权、数据留存或总成本。正文中“同一任务应固定输入与成功标准、按模型/API/harness 拆分比较变量”是实验设计建议；采用退款任务仅用于教学，不代表任何真实平台退款规则。
