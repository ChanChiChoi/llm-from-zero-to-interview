# 第二十二册第 29 章精修记录

## 本轮范围

- 任务类型：中心不变重写，直接修改原章节文件。
- 正文依据：本章原文、有效 02a 章节设计，以及章节正文编写、研究证据、技术呈现和验收规范。
- 核心教学目标：让初学者从采购助手的内部工具、规则资料和远端供应商 Agent 三条连接出发，判断 Function Calling、MCP、A2A 各自连接谁、交换什么、由应用承担什么责任。

## 写作决定

- 保持 02a 设计的 29.1–29.5 标题、顺序和主题。
- 用一次采购流程贯穿协议对象差异与组合路径；解释 MCP Tools、Resources、Prompts 和 A2A Agent Card、Message、Task、Part、Artifact。
- 根据当前官方 MCP 规范补充 2026-07-28 Tasks extension 的事实边界：该扩展在核验日仍为 Draft，当前异步增强对象是 `tools/call` 请求；它与 A2A Task 名称相似但服务不同合同。
- 在协议桥接部分说明 Skill/Tool、Task 状态、Artifact、身份和错误映射的工程责任；明确“无完整透明转换合同”是从两套独立规范得出的工程推断。
- 用 Function Calling 的模型/API—应用往返及一段面试表达收尾，强调协议不会自动提供 Runtime 和业务审批。
- 移除旧版厂商部署故事和过时的产品 Card 示意，以当前官方版本文档说明协议边界。

## 研究依据

- 研究记录：[A2A 与 MCP 边界、桥接证据](../../research/book-22-tool-protocol-ecosystem/book22-ch29-a2a-mcp-boundary-bridge-evidence-2026-12-07.md)。
- 核对 A2A v1.0.1 官方比较和规范、MCP 2026-07-28 架构与 Tool/Resource/Prompt 规范、Tasks 扩展草案页面状态、OpenAI Function Calling 指南。
- 重点确认参与者差别、每种 primitive 的外部合同、MCP Tasks extension 当前草案和调用范围，以及模型函数请求由应用执行的流程。

## 验收

- 正文 29.1–29.5 标题与有效 02a 顺序一致。
- 本章及进度/研究记录的 Markdown 围栏、相对链接、行尾空白检查通过；`git diff --check` 通过。
- 未运行跨协议适配器、MCP Tasks Server、Function Calling 或 PDF 构建；未声称协议互操作或生产拓扑已验证。

## 状态

正文已依据 02a 锚点重写，静态文档检查通过。MCP Tasks 草案状态、双方实现能力、适配器映射、身份传播与业务结果仍需在目标版本和环境中验证。
