# 第二十二册第 25 章精修记录

## 本轮范围

- 任务类型：中心不变重写，直接修改原章节文件。
- 正文依据：本章原文、有效 02a 章节设计，以及章节正文编写、研究证据、技术呈现和验收规范。
- 核心教学目标：让初学者沿着一次采购询价讲清 A2A 的发现、消息、任务和交付物，并能向资深工程师说明协议覆盖范围、黑盒边界、身份授权、结果验收与故障恢复责任。

## 写作决定

- 保持 02a 设计的 25.1–25.5 标题、顺序和中心内容。
- 以“供应商询价和合规审查”作为贯穿场景，先讲实际接入问题，再逐步引出协议对象。
- 用简单的交互顺序解释 Agent Card、Message、Part、Task、Artifact，区分简单消息和可跟踪任务。
- 将 Agent Card 自我声明、认证与授权、Task 完成与业务正确性、协议交互与运行时编排分别说明。
- 用 Function Calling、MCP、A2A 的交互两端对照收尾，并给出可用于面试的落地回答。
- 对 A2A v1.0.1 术语和版本字段使用版本化官方规范；未把教学示例当作规范固定流程，也未声称协议自动消除业务适配。

## 研究依据

- 研究记录：[A2A 协议边界证据](../../research/book-22-tool-protocol-ecosystem/book22-ch25-a2a-protocol-boundary-evidence-2026-12-07.md)。
- 核对 A2A v1.0.1 规范、Core Concepts、Life of a Task、Agent Discovery、Enterprise Features 和 A2A/MCP 官方比较材料。
- 重点核对 `protocolVersion` 示例、标准 bindings、Agent Card 与黑盒视角、Message/Task/Part/Artifact、认证和 Server 授权责任，以及协议状态的语义边界。

## 验收

- 正文 25.1–25.5 标题与有效 02a 顺序一致。
- 本章及进度/研究记录的 Markdown 围栏、相对链接、行尾空白检查通过；`git diff --check` 通过。
- 未运行协议客户端、远端 Agent、测试套件或 PDF 构建；没有声称真实互操作、性能或业务准确性已得到验证。

## 状态

正文已按 02a 锚点完成重写，静态文档检查通过。真实服务的协议版本、binding、认证授权、能力声明和业务结果仍须在目标环境中核实。
