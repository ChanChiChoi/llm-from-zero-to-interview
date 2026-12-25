# 第二十二册第 28 章精修记录

## 本轮范围

- 任务类型：中心不变重写，直接修改原章节文件。
- 正文依据：本章原文、有效 02a 章节设计，以及章节正文编写、研究证据、技术呈现和验收规范。
- 核心教学目标：让初学者沿着“提交审核要求和文件—Agent 处理—接收报告”的数据路径，讲清 Message、Part、Artifact 各自解决什么问题，以及接入时应验证的格式和来源边界。

## 写作决定

- 保持 02a 设计的 28.1–28.5 标题、顺序和主题。
- 以采购方提交保险证明、接收供应商准入检查结果为贯穿例子。
- 先用 Message、Part、Artifact 的角色区分建立心智模型，再介绍四种互斥 Part 内容类型。
- 把 `raw`/`url` 的文件传递差别、`data` 与业务 schema 的差别以及媒体标签的验证边界写成接入检查。
- 保留分块 Artifact 的 `append`/`lastChunk` 含义，并明确它们不代表 Task 已结束；Artifact 引用与版本链由 Client 按协议指南管理。
- 移除旧版本/第三方示例对主线的干扰，按 A2A v1.0.1 规范和官方 Task 指南引用。

## 研究依据

- 研究记录：[A2A Message、Part 与 Artifact 证据](../../research/book-22-tool-protocol-ecosystem/book22-ch28-message-part-artifact-evidence-2026-12-07.md)。
- 核对 A2A v1.0.1 Message/Role/Part/Artifact schema、TaskArtifactUpdateEvent、媒体字段、artifactId 唯一范围，以及官方 Life of a Task 中的既有 Artifact 引用和版本追踪建议。

## 验收

- 正文 28.1–28.5 标题与有效 02a 顺序一致。
- 本章及进度/研究记录的 JSON 围栏、相对链接、行尾空白检查通过；`git diff --check` 通过。
- 未运行 A2A 服务、文件下载、schema validator、测试套件或 PDF 构建；没有声称示例载荷已被实际服务接受。

## 状态

正文已依据 02a 锚点重写，静态文档检查通过。真实接入仍需验证业务 schema、Part 支持、URL 可达性、内容安全与 Artifact 更新/持久化方式。
