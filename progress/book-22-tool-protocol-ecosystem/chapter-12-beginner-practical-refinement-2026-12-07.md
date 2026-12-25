# 第二十二册第十二章精修记录：工具身份与授权模型

日期：2026-12-07

范围：以当前 02a 章节契约逐项检查 12.1–12.5，并对原章节作中心不变的实战化精修。没有依据历史 progress 记录跳过章节。

## 诊断与讲解路径

原稿的中心判断和主要技术事实较完整，但身份主体表按参与者分类，没有让初学者沿一笔真实请求看清每一跳“接收方验证了谁、验证结果能证明什么”；委派部分从协议语义直接展开，也容易让读者把 RFC、JWT claim 和厂商 token profile 混为一谈。

按 02 的锚点组合场景与结构化呈现：以 U17 请求取消 A-104 为主线，把用户到应用、应用到模型、模型输出、工具到订单 API、订单服务读取业务记录串成逐跳表；随后先给读者服务凭据与用户委派的选择问题，再解释 audience、scope、token exchange 和授权边界；委派部分用示意 claim 表标出下游仍需验证的项目，并说明字段格式取决于 token profile。

## 研究依据

核对 OpenID Connect Core、RFC 9700、RFC 8707、RFC 8693、Microsoft Entra OBO、MCP 2026-07-28 Authorization 与 Security Best Practices、AuthZEN Authorization API 1.0、AWS Cognito Agent token exchange 实践和 OWASP Authorization Patterns。来源、支持范围与不支持的推论记录于 `research/book-22-tool-protocol-ecosystem/tool-identity-authorization-delegation-2026-12-07.md`。

## 修改内容

- 12.1 改成按真实请求跳转解释凭据和数据，突出登录成功、模型输出、服务认证与对象授权各自的边界。
- 12.2 增加用“下游是否需要独立确认用户权限”选择服务身份或用户委派的入门判断，并说明 audience 和 scope 不能证明对象归属。
- 12.4 前置 token 受众不匹配的实际问题，以示意字段表解释主体、行动服务、目标资源、操作范围和有效期；保留 RFC 与厂商实践的适用边界，并强调 token exchange 所处的调用层会影响 actor 归因。
- 保持原有 12.1–12.5 标题、中心和 A-104 场景；未把教学字段表写成跨厂商统一格式。

## 验收

正文标题层级与 02a 的 12.1–12.5 一致；本章和新增研究记录中的链接与代码围栏已作静态检查；引用的一手资料已在线核对；`git diff --check` 无输出。未构建 PDF、未运行自动化测试；本轮未改公式或代码。
