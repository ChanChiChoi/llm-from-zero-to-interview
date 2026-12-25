# 第二十二册第六章精修记录：工具结果回填与模型上下文

日期：2026-12-07

范围：复核并精修《工具结果回填与模型上下文》，保留 6.1–6.4 的章节中心和顺序。本轮没有读取旧 `progress/` 记录。

## 诊断与讲解决定

原稿已有较清晰的 API 差异表，并使用会议室预约说明“查到空闲不等于预订成功”；章节主线基本符合实战要求，但 6.1 的两次同名工具请求主要依赖抽象 ID 说明，初学者可能仍难把“结果错配”想象成实际故障。6.2 也可以用一个具体的“传文件名不等于模型看到文件”场景解释多模态内容边界。

本轮以保留为主，只补能直接提升理解的情境：把两次同名查询视为两个待回执请求，用不同关联 ID 对上上午/下午结果；用会议室平面图说明文件名不等于内容已经进入模型上下文。未改写 API 合同表和已有章节分工，避免重复讲解第二十册 Runtime 与第四十三章来源溯源。

## 研究依据

逐项核对 OpenAI Function Calling/Responses 迁移指南、Anthropic Handle tool calls、Gemini Interactions API v1 和 Google AI Studio Function Calling。字段映射、内容类型和适用边界记录在 `research/book-22-tool-protocol-ecosystem/tool-result-return-and-context-boundaries-2026-12-07.md`。

## 验收

- 6.1–6.4 标题顺序保留；Markdown 围栏成对；章节内引用均为明确网页链接。
- `git diff --check` 通过。不构建 PDF，不运行自动化测试或目标平台渲染。
