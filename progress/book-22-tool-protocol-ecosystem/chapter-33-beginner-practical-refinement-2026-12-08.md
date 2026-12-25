# 第二十二册第 33 章精修记录

## 本轮诊断与范围

- 任务类型：依据有效 02a 审视已定稿正文，保留 33.1–33.6 的标题与中心思想，对关键事实和讲解边界作针对性精修。
- 原文已使用会议跟进案例、责任层表格和末节核对清单，讲解结构整体适合初学者；术语较多是本章主题本身所需。本轮没有为显示修改而重写已清楚的产品例子和主要结构。
- 审视发现 MCP 用户同意段落仍只写成一般建议，没有反映 `2026-07-28` 规范的明确要求；Plugin 与可选 UI 的归属表述也可更清楚。

## 写作决定

- 保留会议跟进作为贯穿场景，继续按模型指引、可调用操作、能力服务、外部连接、执行流程、分发包解释各层。
- 以固定版 MCP 架构/传输规范解释 MCP Server 可以是本地或远程部署。
- 明确 MCP `2026-07-28` 总规范要求 Host 在调用 Tool 前取得用户明确同意；区分 Host 同意流程与 Server 的身份/业务授权；不臆造唯一交互 UI。
- 根据 OpenAI Plugin 当前架构说明，区分 MCP Server 返回的可选 UI 资源与 Plugin 本身的组件，避免读者以为所有 Plugin 都自带 UI。
- 用 Microsoft 365 Copilot 的 Connector 示例说明同步索引与查询时获取的区别，并限定其产品范围；增加对应的用户权限/确认边界。
- 在 33.6 增加会议跟进案例的面试回答框架，让读者能按组件职责讲清一条从指引到副作用的链路。

## 研究依据

- 研究证据：[能力封装对象与术语边界](../../research/book-22-tool-protocol-ecosystem/book22-ch33-capability-packaging-terms-evidence-2026-12-08.md)。
- 核验 MCP `2026-07-28` Specification、Agent Skills 格式、OpenAI API Skills/GPT Actions/Plugin 官方文档、Microsoft 365 Copilot Connectors 文档及 MCP .NET SDK v2 传输示例。
- 将开放协议要求、文件格式保证、产品实现和 SDK 示例分别表述。

## 验收

- 正文标题与有效 02a 的 33.1–33.6 一致；本轮保留原章节内外链并静态检查链接目标。
- 检查 Markdown 围栏、相对链接、行尾空白及限定范围 `git diff --check`。
- 未运行 MCP Server、OpenAI API 示例、产品连接器或测试套件。
