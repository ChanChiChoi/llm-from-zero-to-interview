# Agent 授权互操作与运行时控制标准资料

检索日期：2026-11-03。本文只记录官方标准页面及规范草案支持的事实，不记录章节审阅过程或修改决定。

## AuthZEN Authorization API 1.0

- OpenID Foundation 于 2026-01-12 批准 Authorization API 1.0 为 Final Specification。该 API 为 Policy Decision Point（PDP）与 Policy Enforcement Point（PEP）交换授权请求和决定提供接口，不要求双方了解彼此内部实现。
- 请求信息模型围绕 subject、action、resource 与 context；规范提供 API 和数据交换语义，不统一部署方的内部策略语言、风险阈值或业务授权规则。
- 来源：[Final Specification 批准公告](https://openid.net/authorization-api-1-0-final-specification-approved/)；[Authorization API 1.0](https://openid.net/specs/authorization-api-1_0.html)；[AuthZEN 工作组规格状态](https://openid.net/wg/authzen/specifications/)。
- 证据边界：最终规范证明接口标准状态和公开接口内容，不证明任何具体 PDP、PEP 或 Agent 部署正确执行授权。

## AuthZEN Access Request and Approval Profile（ARAP）1.0

- OpenID Foundation 于 2026-06-15 宣布 AuthZEN 工作组批准 AARP 为 Working Group Draft。草案为当前拒绝但允许补齐前置条件的访问请求定义扩展流程，包括 requestable denial、申请 task/status handle、异步满足审批等条件和重新评估。
- 草案要求拒绝提示带过期时间和可验证绑定信息（如 evaluation ID 或 binding token）；请求处理完后，策略决策点仍在执行时重新评估授权，批准本身不会把原拒绝变成 allow。
- 来源：[AuthZEN 工作组草案公告](https://openid.net/openid-foundation-advances-authorization-for-the-agent-era-with-new-authzen-working-group-drafts/)；[AARP 1.0 Draft 1](https://openid.github.io/authzen/authzen-access-request-approval-profile-1_0.html)；[AuthZEN 工作组规格状态](https://openid.net/wg/authzen/specifications/)。
- 证据边界：截至检索日仍标为工作组草案，不是 Final Specification；草案描述的互操作流程不证明任何组织的审批身份或权限配置有效。

## COAZ 与 COAZ-MCP

- COAZ（Compatible with OpenID AuthZEN）框架把具体协议/接口的信息模型映射为 AuthZEN Authorization API 请求。COAZ-MCP 是面向 Model Context Protocol（MCP）的绑定；草案描述如何从 MCP 操作及 tool schema 的映射数据构造 AuthZEN 请求并在 PEP 侧执行决定。
- OpenID Foundation 于 2026-06-15 将 COAZ / MCP 授权 profile 列为 Working Group Draft；工作组规格页将 COAZ Framework 1.0、COAZ-MCP Binding 1.0 标为草案。
- 来源：[AuthZEN 工作组草案公告](https://openid.net/openid-foundation-advances-authorization-for-the-agent-era-with-new-authzen-working-group-drafts/)；[COAZ Framework 1.0 Draft 1](https://openid.github.io/authzen/authzen-coaz-framework-1_0.html)；[COAZ-MCP Binding 1.0 Draft 1](https://openid.github.io/authzen/authzen-coaz-mcp-binding-1_0.html)；[AuthZEN 工作组规格状态](https://openid.net/wg/authzen/specifications/)。
- 证据边界：协议映射草案不授予业务权限。主体身份、资源 scope、参数真实性和执行点仍由部署方的信任与策略边界负责。

## OWASP Agent Control Standard（ACS）

- OWASP ACS 官方文档站在 2026-11-03 显示当前发布 `v0.1.4`、规范版本 `v0.1.0`。其 Instrument 规范定义 Agent 平台的生命周期 hook、与 Guardian 的运行时交互合同及决策 disposition；Trace 和 Inspect 另由相应规范描述。
- ACS 与 AuthZEN 的层次不同：ACS 标准化 Agent 运行时如何接入拦截和控制；它不替部署方定义具体授权规则。ACS 可以与策略引擎配合，但接口存在本身不是权限判断正确的证据。
- ACS v0.1.4 符合性资料明确说明，当前 profile 声明为自我声明，尚无独立验证方、符合登记册或随版本发布的符合性测试套件。
- 来源：[OWASP ACS 状态页](https://owaspacs.org/)；[ACS Instrument 规范](https://owaspacs.org/docs/spec/instrument/specification/)；[ACS 符合性配置文件](https://owaspacs.org/docs/spec/conformance/)；[OWASP ACS 发布公告](https://genai.owasp.org/resource/agent-control-standard-acs/)。
- 证据边界：版本、profile 和验证状态是检索日期的官方页面状态；规范文档与自我声明不证明某一实现符合、安全或适配所有 Agent 框架。

## 2026-11-27 官方状态复核

- **AuthZEN Authorization API 1.0：** 重新核对[规范正文](https://openid.net/specs/authorization-api-1_0.html)和[工作组规格页](https://openid.net/wg/authzen/specifications/)。API 1.0 仍为 Final Specification，页面标记 2026-01-11 发布；它规定 PDP 与 PEP 交换授权请求/决定，不统一内部策略语言或具体部署的授权正确性。
- **Access Request and Approval Profile：** 工作组当前列出名称为 AuthZEN Access Request and Approval Profile 1.0；[Draft 1](https://openid.github.io/authzen/authzen-access-request-approval-profile-1_0.html)页面自称 ARAP，发布日期为 2026-11-23。它支持 PEP 在“requestable denial”后提交异步访问申请；获批后仍要重新评估，且 denial 不得被当成访问。此前公告使用 AARP 名称，本次章节按当前 Draft 1 标题称 ARAP。
- **COAZ-MCP：** 重新核对[工作组规格页](https://openid.net/wg/authzen/specifications/)和[COAZ-MCP Binding Draft 1](https://openid.github.io/authzen/authzen-coaz-mcp-binding-1_0.html)。截至本次访问仍为 Working Group Draft；用途是把 MCP JSON-RPC 操作映射到 AuthZEN 授权请求，草案不能证明具体网关正确执行策略。
- **OWASP ACS：** [官方状态页](https://owaspacs.org/)当前列出 release `v0.1.5`、specification `v0.1.0`；[conformance 页面](https://owaspacs.org/docs/spec/conformance/)将各 profile 描述为握手中的自我声明，并明确称其为 self-declared claim，而不是 verified fact。故应将 ACS 视为运行时控制接口参考，不能把接口接入或 profile 声明写成独立安全验证。

证据状态：均为 2026-11-27 访问的 OpenID Foundation 工作组/规范页面与 OWASP ACS 官方规范页面；规格发布状态会随时间变化，本文仅记录本次复核时的状态和明确边界。

## 2026-11-30 官方页面与发布标签复核

- **AuthZEN：** 重新核对 [OpenID Foundation 规格状态页](https://openid.net/wg/authzen/specifications/)、[Authorization API 1.0](https://openid.net/specs/authorization-api-1_0.html)、[ARAP Draft 1](https://openid.github.io/authzen/authzen-access-request-approval-profile-1_0.html) 和 [COAZ-MCP Draft 1](https://openid.github.io/authzen/authzen-coaz-mcp-binding-1_0.html)。Authorization API 1.0 仍为 Final Specification；COAZ Framework 1.0、COAZ-MCP Binding 1.0、ARAP 1.0 仍列为 Working Group Drafts。ARAP Draft 1 页面发布日期为 2026-11-23，且明确批准后仍需 PDP 重新评估。
- **ACS release：** [GitHub release 页面](https://github.com/GenAI-Security-Project/agent-control-standard/releases/tag/v0.1.5) 将 0.1.5 列为 Latest，发布日期为 2026-11-20；[CHANGELOG](https://github.com/GenAI-Security-Project/agent-control-standard/blob/main/CHANGELOG.md) 明确该 release 沿用 `v0.1.0` 规范/schema namespace，且 schema URI 内容随 release 更新，因此实现应 pin release/tag 或 commit，不应只绑定 `$id`。
- **ACS 页面版本表述冲突：** 当前 [OWASP docs 首页](https://owaspacs.org/docs/)称 release 0.1.5 implements specification v0.1.5；但 release note、CHANGELOG、[FAQ](https://owaspacs.org/docs/topics/faq/)和 repository walkthrough 仍称 release 0.1.5 implements specification/schema namespace v0.1.0。记录此冲突，不将首页标签当作规范 namespace 的唯一依据。
- **ACS 符合性边界：** [Conformance 页面](https://owaspacs.org/docs/spec/conformance/)仍明确 profile 是 handshake 的自我声明、不是验证事实，并称 v0.1.5 当前没有独立的 ACS-Core 符合登记或认证。reference implementation 自带的测试只覆盖其自身实现，不能证明任意部署符合标准。

证据状态：均为 2026-11-30 访问的 OpenID Foundation、OWASP ACS 与项目 GitHub 一手页面；ACS 的 release 编号、schema namespace 和站点概览文字有差异，集成记录应保存 tag/commit、schema `$id` 与实际 conformance 测量结果。
