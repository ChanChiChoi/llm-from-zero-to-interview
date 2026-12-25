# 第二十二册第 23 章精修记录

## 本轮范围

- 任务类型：中心不变重写；直接修改原章节文件。
- 依据：完整对照本章正文、有效 02a 章节设计与正文教学、研究证据和验收规范；不以旧 `progress/` 判断章节是否需要修改。
- 教学目标：读者能顺着“用户同意—远程令牌—业务授权—本机执行权限”定位 MCP 安全问题，并能向资深工程师说明具体攻击条件和控制位置。

## 写作决定

- 保持 02a 的 23.1–23.5 标题、顺序和主题范围。
- 用“读本地日志、查远程指标、创建故障单”的排障任务贯穿用户同意、OAuth、业务授权和副作用确认。
- 先交代各层由谁执行，再引入 Host/Client/Server、resource 参数、token passthrough、confused deputy、SSRF 与运行隔离等术语。
- 将规范 MUST/SHOULD、可选部署方式和安全指南描述的特定风险条件分开，避免把风险写成所有系统的必然结果。
- 将远程 HTTP、本地 stdio、本地 HTTP 的检查点整理成一张排查表，并用职责表区分协议外的业务、OS 与组织控制。

## 研究依据

- 研究记录：[MCP 授权与安全边界证据](../../research/book-22-tool-protocol-ecosystem/book22-ch23-mcp-auth-security-boundaries-evidence-2026-12-07.md)。
- 核对 MCP `2026-07-28` Authorization、Authorization Security Considerations、Streamable HTTP、Roots 规范及 MCP Security Best Practices/Local Server Security，并核对 RFC 8707。
- 重点确认 HTTP 与 stdio 的授权适用范围、资源受众、DCR 状态、confused deputy 的条件组合、SSRF、Origin、参数镜像和本地进程权限边界。

## 验收

- 正文 23.1–23.5 标题与有效 02a 一致。
- Markdown 本地链接、表格、行尾空白和编号检查通过；正文标题与 02a 一致，`git diff --check` 通过。
- 未运行测试、OAuth 流程、渗透测试或 PDF 构建；没有声称实际实现已通过安全审计。

## 状态

第 23 章正文精修完成。具体 OAuth Server、MCP Client、网关和本地运行时的安全策略仍需在目标部署中逐项验证。
