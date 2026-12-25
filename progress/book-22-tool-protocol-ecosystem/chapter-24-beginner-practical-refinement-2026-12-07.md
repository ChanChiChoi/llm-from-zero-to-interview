# 第二十二册第 24 章精修记录

## 本轮范围

- 任务类型：中心不变重写；直接修改原章节文件。
- 依据：完整对照本章原文、有效 02a 设计和正文教学、研究证据与验收规范；不依照旧 `progress/` 决定跳过或保留原稿。
- 教学目标：初学者能沿着“订单 API—MCP Adapter—Host—多个 Server—transport/Gateway”讲清系统怎样接起来，并能讨论身份、错误、重试、延迟与维护成本。

## 写作决定

- 保持 02a 的 24.1–24.5 标题、顺序和主题。
- 用“查询订单、读取退款规则”的场景说明 Adapter、多个 Server、stdio/HTTP、Gateway 和选型。
- 把输入/输出/权限/错误语义、名称路由、调用者身份与重试边界变成读者可实际检查的问题。
- 明确聚合器和厂商部署案例属于候选架构/单组织经验，不宣称为普遍比例或最优实践；论文中已撤回的工具数量结论不进入正文。
- 增加落地评估步骤和面试表达，使读者能解释何时直接调用 API、何时增加 MCP 和 Gateway。

## 研究依据

- 研究记录：[MCP 集成与部署模式证据](../../research/book-22-tool-protocol-ecosystem/book22-ch24-mcp-integration-deployment-patterns-evidence-2026-12-07.md)。
- 核对当前 MCP Architecture、stdio、Streamable HTTP、Tools 官方规范、OpenAI Agents SDK MCP 文档、arXiv v2 模式论文、Cloudflare/AWS 部署案例及 AWS 幂等重试工程资料。
- 重点确认 transport 当前 framing/session 边界、Host 管理多个 Client、工具错误分类、Gateway 模式研究样本范围和幂等重试责任。

## 验收

- 正文 24.1–24.5 标题与有效 02a 一致。
- Markdown 相对链接、代码/ASCII 架构图围栏、表格、行尾空白和编号检查通过；正文标题与 02a 一致，`git diff --check` 通过。
- 未运行 Adapter、Gateway、MCP transport、测试或 PDF 构建；没有声称实际部署或性能测量已完成。

## 状态

第 24 章正文精修完成。目标 API、身份系统、MCP Server、Gateway 和目标 Host 的互操作、权限隔离及性能仍需在实际部署中确认。
