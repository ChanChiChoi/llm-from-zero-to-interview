# 第二十二册第 18 章精修记录

## 本轮范围

- 任务类型：主题思想不变重写；直接改原章节文件。
- 依据：完整阅读本章当前正文、有效 02a 大纲和第二十二册总纲；依据写作规范模块 02 选择讲解路线，并按模块 03 核验当前协议行为、模块 04 处理 JSON 示例和引用、模块 05 做交付检查。
- 本轮未把既有 `progress/` 中的状态作为跳过章节或判断正文是否应保留的依据。

## 理解断点与写作决定

- 旧稿的事实覆盖较完整，但较早进入 JSON-RPC、版本元数据和无会话等抽象术语；角色表与后续消息讲解之间缺少一条初学者可追踪的具体请求链路。
- 以“查询工单 2187”贯穿 Host/Client/Server、模型调用与 MCP 调用的边界、JSON-RPC 请求/响应配对、协议错误与工具业务失败；通过简化 JSON 示例、错误层次表和 MRTR 补充输入说明组合呈现。
- 18.3 对照旧 `initialize` 与现代逐请求元数据，修正 `serverInfo` 的位置和信任边界；18.4 用显式工单标识和多实例部署说明协议无 session 不代表业务系统无状态；18.5 区分通用消息机制、长订阅流和显式协商扩展。
- 保持 02a 的 18.1–18.5 标题、顺序和中心思想；不新增编号标题。示例工单与姓名为虚构教学数据。正文不承诺可运行协议实现或生产性能。

## 研究依据

- 研究记录：[MCP 消息与无会话生命周期证据](../../research/book-22-tool-protocol-ecosystem/book22-ch18-mcp-message-lifecycle-beginner-evidence-2026-12-07.md)。
- 主要核验资料：MCP `2026-07-28` Base Protocol、Discovery、Versioning、Tools、MRTR、Subscriptions 和 Extensions 官方规范；JSON-RPC 2.0 规范；MCP 官方发布说明及 Go/TypeScript SDK 生命周期资料。
- 重点复核：请求 ID 配对及独立性；现代请求必需元数据和可选 `clientInfo`；`server/discover` 的 Server/Client 责任差异；响应 `_meta` 中自报 `serverInfo` 的非认证边界；MRTR 重新请求及 `requestState` 安全；`subscriptions/listen` 的显式订阅生命周期。

## 验收

- 02a 章节标题和 18.1–18.5 正文标题一致，顺序未变。
- 本章外链目标已在线核对；已检查 Markdown 本地链接、代码围栏配对、行尾空白和章节编号。
- 本章没有数学公式或需本地运行的实现代码；未运行测试或 PDF 构建。
- 已执行 `git diff --check`，结果通过。

## 状态

第 18 章正文精修完成。PDF 构建与渲染未作为本轮交付目标；如后续要交付更新后的 PDF，再按该书构建流程单独处理。
