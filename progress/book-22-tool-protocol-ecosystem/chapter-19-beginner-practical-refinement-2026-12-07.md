# 第二十二册第 19 章精修记录

## 本轮范围

- 任务类型：主题思想不变重写；直接改原章节文件。
- 依据：完整阅读本章当前正文、有效 02a 大纲和第二十二册总纲；按模块 02 设计初学者讲解支架，按模块 03 核验协议和当前 SDK 行为，按模块 04 检查代码、版本及引用，按模块 05 记录验收范围。
- 本轮未用既有 `progress/` 的状态决定跳过章节或保留旧文。

## 理解断点与写作决定

- 旧稿已有完整的 Tool/Resource/Prompt 示例和较多工程细节，但协议术语、缓存、传输与实现代码连续出现，读者不易看出“为什么需要这三种能力、每种请求怎样找到对应 handler、错误应该由谁处理”。旧稿还提到启动命令做过环境执行，但示例的协议交互并未逐项验证；本轮不沿用旧执行声称。
- 用一个共享术语表承载三种原语：先按调用目的比较 Tool/Resource/Prompt，再用 `discover → list → call/read/get` 对齐请求，随后通过同一个 TypeScript Server 实现三种注册。
- 用入参 schema、工具未命中、三类错误、MRTR 补充确认和 stdio/HTTP 取消解释实现责任；强调 schema 不等于业务授权、缓存提示不等于权限、注册接口不等于生产部署。
- 保持 02a 的 19.1–19.5 标题、顺序和知识中心，不新增编号标题。代码示例锁定 TypeScript SDK v2.4.0，明确为合成数据并标记“静态审阅，未运行”。

## 研究依据

- 研究记录：[MCP Server 合同与最小实现证据](../../research/book-22-tool-protocol-ecosystem/book22-ch19-minimal-mcp-server-contract-practical-evidence-2026-12-07.md)。
- 主要依据：MCP `2026-07-28` Server Tools/Resources/Prompts、Discovery、Pagination、Caching、Subscriptions、MRTR、stdio 与 Streamable HTTP 规范；TypeScript SDK v2.4.0 发布记录、Server 入门和错误/schema 文档；MCP Inspector 文档。
- 重点核验：三种 primitive 的控制归属；Zod schema 导出与验证；当前 TypeScript SDK 对 Tool 失败和 Prompt/Resource 错误的不同映射；缓存范围与每请求权限；MRTR 的 ID/state 信任；stdio/HTTP 消息 framing、取消和开发工具环境要求。

## 验收

- 正文 19.1–19.5 标题与 02a 一致，顺序及中心思想保持。
- 代码和版本引用按 TypeScript SDK v2 文档复核；代码仅做静态审阅，未运行、未声称编译通过。Inspector 提供给读者的操作步骤未在本轮执行。
- 已检查本章有效外链目标及其对应官方文档；Markdown 本地链接、代码围栏、空白和编号检查通过，正文标题与 02a 一致，`git diff --check` 通过。
- 未运行测试或 PDF 构建。

## 状态

第 19 章正文精修完成。代码本地运行与目标 Host/Inspector 互操作仍待读者或后续执行环境验证；本章已清楚标示验证边界。
