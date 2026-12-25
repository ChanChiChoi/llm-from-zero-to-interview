# 第 17 章精修记录：MCP 解决的问题与协议边界

日期：2026-12-07
状态：正文重写完成，静态校验进行中。

## 本轮诊断

原文对 MCP 的中心、层次和版本已说明准确，但开头主要以概念陈述解释重复集成，模型工具调用层与 MCP Client—Server 层也较容易混淆。扩展列表尚未区分成熟阶段，读者容易把“使用 MCP”误读为所有扩展都已可用。

## 修改决策与实施

- 按当前有效 02a 保留章名和 17.1–17.4 标题及中心，不改变 MCP 协议边界范围。
- 采用主题思想不变重写：用两个 AI 应用接 GitHub/Jira 的集成场景解释标准合同减少何种重复工作，再用模型提出调用、Host 处理、MCP Client 请求 Server、结果返回的顺序说明协议层次。
- 将 MCP 承诺与不承诺改为读者可逐项检查的表格；说明 Host/Client/Server 与 Prompts/Resources/Tools 控制归属，避免术语堆叠。
- 加强用户同意、认证与业务授权的区分，以及协议消息不能证明业务结果真实或执行成功的说明。
- 以 `2025-11-25` 握手生命周期和 `2026-07-28` 无会话现代核心作版本化对照，说明 Server discovery、显式订阅流、多轮输入与应用业务状态可继续存在。
- 根据官方扩展目录截至 2026-12-07 的状态，把 MCP Apps Stable、Tasks 和 Skills over MCP Beta 写清，并强调扩展需显式支持和验证。
- 本轮联网复核了 MCP 规范概览、Server 原语、Tools、安全说明、版本发布与扩展生命周期；来源和适用边界写入 [`research/book-22-tool-protocol-ecosystem/mcp-problem-scope-protocol-version-boundaries-2026-12-07.md`](../../research/book-22-tool-protocol-ecosystem/mcp-problem-scope-protocol-version-boundaries-2026-12-07.md)。

## 验收

- 正文标题层级与当前 02a 一致；四节中心均有正文承接。
- 正文链接、标题、围栏、尾随空白及补丁格式采用静态检查。
- 本轮没有新增代码、公式或图表，不涉及其专项门禁。
