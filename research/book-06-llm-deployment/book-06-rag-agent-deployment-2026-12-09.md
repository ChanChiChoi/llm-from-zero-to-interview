# 第六册 RAG 与 Agent 部署研究（2026-12-09）

## 当前官方工具调用合同

- OpenAI Function Calling 当前文档将 tool call 定义为模型发出的请求：应用读取调用、在应用侧执行工具、把带有对应 call ID 的结果送回模型，再取得最终答复。模型提出调用不表示业务动作已经执行或提交。
- Function Calling 的 strict 模式要求调用参数符合声明的 schema；文档要求 object 的 `additionalProperties` 为 `false`，并将 properties 字段标为 required。它约束结构形状，不提供用户身份、资源归属或业务授权判断。由此可推得，应用和工具服务仍须自行执行授权与业务校验。
- 当前 Programmatic Tool Calling 文档要求 Responses API 请求显式启用该 hosted tool，并以 `allowed_callers` 限制工具可由模型直接调用、由程序调用或两者皆可；文档称 Agents API 默认启用该能力并管理 Agent loop。启用前应核对模型是否支持。
- 该文档描述的程序执行环境是新的隔离 V8 runtime，不提供 Node.js、包安装、直接网络、通用文件系统、子进程、console 或跨运行持久 JS 状态；程序只能通过请求中启用的工具访问外部系统。该环境隔离不替工具宿主服务实现认证、授权、审批和数据保留。

## 来源与证据边界

1. [OpenAI Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling)：官方动态 API 文档，访问于 2026-12-09。支持当前模型调用/应用执行/结果回传流程，以及 Responses 与 Chat Completions 在 strict 默认行为上的差别。
2. [OpenAI Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)：官方动态 API 文档，访问于 2026-12-09。支持 Responses API 的显式启用和 `allowed_callers` 配置、Agents API 的默认行为、模型支持检查与当前隔离运行时边界。
3. [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)：官方动态 API 文档，访问于 2026-12-09。作为 schema 约束机制的交叉入口；严格 schema 通过不证明业务授权或外部事务成功。

接口、模型支持与数据保留合同会变化；本文只记录访问日页面所说明的公开行为，不能外推至所有模型、API、MCP 工具或未来版本。事务幂等、资源授权和回滚仍要在目标应用与下游系统中验证。
