# 工具接口版本与兼容治理：研究证据

日期：2026-12-07
范围：第二十二册第 15 章正文修订。仅用于本章版本语义、兼容性层次、迁移/回滚和验证对象；不构成对所有供应商、企业系统或部署组合的通用保证。

## 证据与适用范围

| 来源 | 本章采用的事实 | 边界 |
| --- | --- | --- |
| [Google AIP-180: Backwards compatibility](https://google.aip.dev/180) | API 兼容性需分别考虑源码、线格式与语义层；其检查表不是穷尽清单。 | Google API 指南，不是工具协议或模型调用的专属规范。本章用它提醒读者沿消费者检查，未把它当兼容性的完整定义。 |
| [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) | MAJOR、MINOR、PATCH 的含义以项目定义的公共 API 及其兼容承诺为前提。 | 这是可选择的版本约定，不会自行证明模型行为、服务副作用或授权兼容。 |
| [MCP Versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)；[MCP 2026-07-28 发布说明](https://blog.modelcontextprotocol.io/posts/2026-07-28/) | MCP `2026-07-28` 的请求逐次声明协议版本；Streamable HTTP 同时带 `MCP-Protocol-Version`。现代无握手生命周期与 `2025-11-25` 及更早版本的 `initialize` 生命周期不同。 | 只描述这些 MCP 版本及其规范/发布说明，不推断特定 SDK、代理或部署已同时实现两个生命周期。接入时仍须查具体实现支持矩阵。 |
| [MCP Versioning and deprecation policy](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)；[SEP index](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/seps/index.mdx) | MCP 的 Active/Deprecated/Removed 生命周期中，弃用功能通常至少保留 12 个月；规范页面载有至少 90 天的加速移除例外。 | 该期限属于 MCP 规范治理规则；本章未把例外的触发条件概括为通用 API 策略，项目应回查原文及当时政策。 |
| [A2A releases](https://github.com/a2aproject/A2A/releases)；[A2A specification versioning](https://a2a-protocol.org/latest/specification/) | 截至 2026-12-07，发布页列出的最新 tag 为 `v1.0.1`；协议协商使用 major.minor（如 `1.0`），规范 patch 不参与协商。 | A2A 的发布 tag、规范版本和请求协商值是不同标识；“latest”是核验日的快照，后续可能变化。 |
| [Anthropic API versioning](https://platform.claude.com/docs/en/api/versioning)；[Model IDs and versions](https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions) | API 版本通过 `anthropic-version` 指定；截至 2026-12-07 页面列出的当前值为 `2026-10-21`。模型 ID 文档另行描述别名与快照标识。 | 只说明该供应商文档的当前 API/model 标识约定，不外推到其他 provider，也不保证周边 serving 环境恒定。 |
| [Kubernetes Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) | Deployment 回退针对其管理的 Pod template revision；它不是外部数据库状态或业务副作用的通用回滚机制。 | 这是 Kubernetes Deployment 的控制范围说明。本章只借此说明基础设施回滚与业务补偿需分别考虑。 |
| [MCP Conformance Test Framework](https://github.com/modelcontextprotocol/conformance) | 测试可按协议版本、需求集和场景运行；通过结果只覆盖相应被测要求。 | 不证明未覆盖的能力、具体服务合同、模型任务质量或端到端业务正确性。具体项目应记录所用测试版本和要求集。 |
| [Pact: How Pact works](https://docs.pact.io/getting_started/how_pact_works) | Pact 将消费者依赖的请求/响应交互记录为合同，并由提供方验证是否满足该合同。 | 证明范围由写入的交互决定；不替代完整业务或端到端验证。 |

## 教学组织依据

本章采用单一可追踪的 `get_order` 输出状态变更作为贯穿例子：新增 `partially_refunded`，让读者沿模型、应用、服务、历史任务追踪潜在影响；后续五节再逐步引入版本并列登记、旧消费者迁移、分批暴露与回退、分层验证。它是解释兼容性判断的教学案例，不声称来自真实生产故障或代表某企业的发布流程。

核心实践认识是：JSON 可解析与业务语义兼容是两回事；“新增可选字段”或 SemVer patch/minor 标签都不能代替对具体消费者和默认行为的核验；目录撤回、执行拦截、在途取消和已完成副作用补救需分开判断。未加入通用阈值、SLO 或普遍迁移窗口，因为上述来源不支持这样的外推。
