# 第 16 章精修记录：企业能力接入控制面

日期：2026-12-07
状态：正文重写完成，静态校验进行中。

## 本轮诊断

原文已有售后助手贯穿案例，覆盖控制面对象、来源审查、请求时暴露、策略执行、更新撤销和审计，范围与 02a 对齐。主要理解断点在于抽象治理术语集中出现，读者需要自行把 PDP/PEP、MCP/A2A 认证、候选过滤与后端权限连接为一次实际业务操作；部分供应商发现机制也需要按当前 API 行为说明。

## 修改决策与实施

- 按有效 02a 保留第 16 章及 16.1–16.6 的标题和职责，不改变跨协议控制面范围。
- 采用主题思想不变重写，以企业售后 Agent 的订单/物流查询和 `cancel_order(A-317)` 贯穿六节；对第 16.4 节明确写出模型请求、可信主体绑定、PDP 决策、PEP 拦截/放行、后端最终检查的因果顺序。
- 用直接问题解释来源审查、模型可见集合、缓存与撤销；将 Agent Card 签名、MCP server access token、业务级授权和后端实际执行区分开。
- 核对并更新截至 2026-12-07 的 MCP Registry Preview/公开元数据范围、MCP 2026-07-28 按请求列表授权与 `ttlMs`/`cacheScope`/`subscriptions/listen` 行为、A2A v1.0.1 Agent Card 和授权范围，以及 OpenAI/Anthropic 当前工具发现方式。
- 用 OPA 官方 Agent Tool Calling 流程说明 PDP/PEP，用 Envoy 外部授权 filter 作为独立网关示例；将两者明确标成可选实现，不扩写为统一产品架构。
- 更新时间并限定 OpenTelemetry execute-tool 约定状态、敏感参数/结果以及日志和 W3C trace 关联的证据边界。

## 验收

- 正文标题层级与当前 02a 一致；各节中心均有正文承接。
- 新证据和适用边界记录在 [`research/book-22-tool-protocol-ecosystem/enterprise-capability-control-plane-practical-evidence-2026-12-07.md`](../../research/book-22-tool-protocol-ecosystem/enterprise-capability-control-plane-practical-evidence-2026-12-07.md)。
- 本轮没有新增代码、公式或图表；正文链接、标题、代码围栏和空白由静态检查验收。
