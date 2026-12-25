# 第二十二册第九章精修记录：工具注册表与能力描述

日期：2026-12-07

范围：根据目录和章节设计审阅《工具注册表与能力描述》，保留 9.1–9.5 的中心和结构。本轮没有读取旧 `progress/` 记录。

## 诊断与讲解决定

原稿已经把 Registry、模型可见工具集、端点和执行器分开，也对公共 MCP Registry、OpenAI Tool Search、MCP `tools/list` 的职责做了较细的说明。对初学者来说，跨层概念表比较多，尚缺少一份一眼能看懂的目录条目，以及它怎样从“被登记”变成模型本轮看见的候选并最终到达执行服务的具体过程。

保留概念分层与标准比较，新增“修改一场会议时间”的内部目录卡片和请求发现路径。明确卡片是企业自定义示例，不是 MCP/各 provider 的标准字段。复核并更新 MCP Registry Preview 和 OpenAI Responses Tool Search 支持范围的核验日期。

## 研究依据

核对 MCP 2026-07-28 Tools specification、官方 MCP Registry 关于公开/私有范围和 Preview 状态的文档、OpenAI Tool Search 指南、Anthropic Define tools 指南。协议字段、发布者与服务运行边界、企业自定义元数据的适用范围记录在 `research/book-22-tool-protocol-ecosystem/tool-registry-capability-descriptions-2026-12-07.md`。

## 修改内容

- 9.1 新增一个会议改期能力目录卡片，展示用途、输入/输出、来源 owner、兼容版本和副作用字段如何帮助消费者。
- 9.2 将登记、筛选、模型暴露和端点执行串成一次请求路径，明确 Registry 不执行路由、授权或工具调用。
- 更新公共 Registry Preview 状态和 OpenAI Tool Search 支持范围日期至 2026-12-07。
- 保留 Anthropic 关于整合相关工具的建议，并仍以独立权限、副作用和错误合同作为粒度拆分依据。

## 验收

标题结构、链接、Markdown 与 `git diff --check` 检查结果待完成静态检查后追加。没有构建 PDF，也没有运行自动化测试或目标平台渲染。
