# 第二十二册第 22 章精修记录

## 本轮范围

- 任务类型：中心不变重写；直接修改原章节文件。
- 依据：完整对照本章正文、有效 02a 章节设计和已加载的正文教学、研究证据及验收规范；不依赖旧 `progress/` 判断哪些章节可跳过。
- 教学目标：初学者能从一次“用户选模板—Host 收集参数—Server 返回消息—模型收到消息”的操作过程，解释 MCP Prompt 的职责和限制。

## 写作决定

- 保持 02a 的 22.1–22.4 标题、顺序和知识中心。
- 用值班工程师的故障摘要模板贯穿清单发现、参数填写、Completion、MRTR 和与 Tool/Workflow/Skill 的协作。
- 先讲一项模板如何被选中和交付，再解释消息角色、字符串参数、补全候选与额外输入的协议边界。
- 强调 user-controlled 表示用户决定是否使用，模板仍由 Server 提供；用户选中模板不等于授权工具访问或认可内容安全。
- 增加面试回答，能区分消息模板、外部动作执行和多步流程管理。

## 研究依据

- 研究记录：[MCP Prompts 模板与输入往返证据](../../research/book-22-tool-protocol-ecosystem/book22-ch22-mcp-prompts-templates-inputs-evidence-2026-12-07.md)。
- 核对 MCP `2026-07-28` Prompts、Completion、MRTR 和协议 Schema，以及 Agent Skills 开放格式规范。
- 重点核验参数映射类型、可用消息内容、user-controlled 的规范定义、补全/输入请求的区别和 `requestState` 安全处理要求。

## 验收

- 正文 22.1–22.4 标题与有效 02a 一致。
- Markdown 本地链接、代码围栏、行尾空白和编号检查通过；正文标题与 02a 一致，`git diff --check` 通过。
- 未运行测试、MCP Server、模型 API 或 PDF 构建；没有声称示例已执行。

## 状态

第 22 章正文精修完成。具体 Host 对 Prompt 来源展示、参数校验、MRTR 交互与工具授权的实现仍需在目标产品中确认。
