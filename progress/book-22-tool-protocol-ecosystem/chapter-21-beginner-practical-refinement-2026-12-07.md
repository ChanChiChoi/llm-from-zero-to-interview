# 第二十二册第 21 章精修记录

## 本轮范围

- 任务类型：中心不变重写；直接修改原章节文件。
- 依据：完整对照本章原稿、有效 02a 章节设计及已加载的正文教学、研究证据、代码/图表与引用和验收规范；不按旧 `progress/` 决定跳过或保留旧稿。
- 教学目标：读者能沿着“发现 URI—读取内容—Host 决定上下文—缓存/通知刷新”的实际链路解释 Resources，并能定位权限、格式、新鲜度和来源问题。

## 写作决定

- 保持 02a 的 21.1–21.5 标题、顺序和知识中心。
- 用团队发布说明贯穿 Resource 与 ResourceTemplate、list/read、Host 选择、分页、更新订阅、缓存和 RAG 分工。
- 把 URI 元数据、内容块和协议机制解释为排查问题时的检查点；避免从字段枚举或机制名称开始堆定义。
- 减少 Roots 等不在本章中心的枝节；协议版本和缓存/订阅的新事实移入研究记录供追溯。
- 增加面试表达，要求读者能分清 URI 可见、数据读取、模型上下文和访问授权四个判断。

## 研究依据

- 研究记录：[MCP Resources 选择与新鲜度证据](../../research/book-22-tool-protocol-ecosystem/book22-ch21-mcp-resources-selection-freshness-evidence-2026-12-07.md)。
- 核对 MCP `2026-07-28` Resources、Subscriptions、Pagination、Caching 与 Roots 官方规范。
- 重点核验模板与固定资源区别、Resource 内容表示、授权主体下列表可见性、通知流与更新内容的区别、cursor 和缓存提示边界，以及 URI/文件路径安全。

## 验收

- 正文 21.1–21.5 标题与有效 02a 一致。
- Markdown 相对链接、JSON 围栏、行尾空白和编号检查通过；正文标题与 02a 一致，`git diff --check` 通过。
- 未运行测试、MCP Server、模型 API 或 PDF 构建；没有宣称 Host 已自动刷新缓存或模型上下文。

## 状态

第 21 章正文精修完成。目标 Host 对 Resource 多模态内容、授权上下文缓存和通知后的会话刷新仍需在实际环境中验证。
