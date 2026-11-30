# 第 20 章 MCP Tool 与 Function Calling 的分工

本章比较 MCP tool 与 provider function calling 所处的不同边界，解释它们怎样组合而非互相替代。核心区别是模型 API 的调用输出合同与 Host/Client/Server 之间的互操作协议；实际 Host 可以把 MCP server 暴露的 tools 转成模型可见工具，但映射方式由产品/应用决定。

## 20.1 模型可见的 Function Calling 合同

本节回顾模型 API 接收工具描述、产生调用请求、应用执行并回填结果的交互形式。具体 tool name/argument/call ID 与 hosted tools 归属都依 provider/API 而变；Function Calling 本身不是跨工具服务器发现和认证协议。

## 20.2 MCP 的服务发现与工具请求

本节说明 MCP Client 可向 Server 请求 `tools/list` 并通过 `tools/call` 调用已发现能力，消息有自身协议版本、能力、错误及 transport 语义。MCP 的 caller 是 Client/Host 侧协议端点，MCP 协议不直接规定下游 provider 模型生成什么 function call。

## 20.3 一种常见组合映射及其边界

本节说明 Host 可将 MCP Tool descriptor 翻译为模型 API 的 function schema，再把模型生成的调用映射回 MCP `tools/call`，并将结果再映射回模型会话。字段、schema 支持、调用标识、错误表示和内容类型在映射时可能不完全等价，应识别信息损失和额外校验点。

## 20.4 原语差异与选型问题

本节按能力发布/发现、消息接口、上下文资源、Prompt 模板、认证授权与执行主体比较两者的责任范围。单应用内、单模型工具调用可直接使用 provider API；需要可复用 server/client 接口时 MCP 可增加互操作层，但标准接入并不自动消除模型侧调用合同。
