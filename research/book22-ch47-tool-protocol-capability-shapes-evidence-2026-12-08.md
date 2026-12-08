# 第 22 册第 47 章：工具协议与能力形态比较——研究证据

研究日期：2026-12-08

本记录保存正文中的技术事实、当前产品行为与讲法依据。协议对象模型、供应商 API、产品扩展和工程选择经验分别表述；产品示例不外推为行业通用合同。

## 主要证据

### OpenAI Function Calling：模型请求与应用执行分开

- 来源：[OpenAI API — Function calling](https://developers.openai.com/api/docs/guides/function-calling)
- 证据：文档把工具调用说明为应用与模型之间的多步往返：应用发送可用工具，模型返回一个或多个调用请求，应用侧执行代码，再把对应输出交回模型。工具调用请求可通过 `call_id` 与结果关联；工具调用本身不是应用操作已执行的证明。
- 正文用途：支撑“Function Calling 描述模型向应用提出结构化操作请求；应用仍须负责校验、执行和回填”的基本区分。
- 边界：这是 OpenAI API 当前公开合同；不同供应商的工具调用消息字段和运行责任须查对应 API 文档。不能把 API 例子当作全部函数调用实现的共同字段规范。

### MCP 2026-07-28：Host、Client、Server 与三类服务端能力

- 来源：[MCP 2026-07-28 Architecture](https://modelcontextprotocol.io/specification/2026-07-28/architecture)、[Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)、[Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)
- 证据：该版本架构页将 Host 描述为创建和管理多个 Client、协调模型、执行安全策略和用户授权的一方；每个 Client 对接一个 Server。Server 可暴露 Tools、Resources、Prompts。Tools 面向模型请求外部操作，Resources 的上下文纳入由 Host 应用驱动，Prompts 是用户可发现/选择的消息模板。当前版本的基础请求是自包含的无状态协议消息；协议不规定唯一 UI 或工具选择策略。工具页面建议应用让用户看到暴露和调用情况，并在适当操作上提供拒绝/确认能力。
- 正文用途：支撑 MCP 不是“模型直接执行工具”的别名，并解释同一 Server 的 Tool、Resource、Prompt 不能合并成一个概念。
- 边界：所述合同固定在 2026-07-28 规范；MCP 历史版本、可选扩展和不同 Host 实现可能不同。协议建议不是所有产品实现已经提供的 UI 或安全保证。

### A2A v1.0.1：Agent 之间的消息、Task 与产物

- 来源：[A2A v1.0.1 GitHub specification](https://github.com/a2aproject/A2A/blob/v1.0.1/docs/specification.md)、[A2A v1.0.1 release](https://github.com/a2aproject/A2A/releases/tag/v1.0.1)
- 证据：固定版本规范把 A2A 定位为不同 Agent 系统之间发现能力、协商交互形式、管理协作任务和交换信息的开放协议；Task 可有状态，可经查询、流式事件或推送机制获取状态更新；Message 用于通信和补充交互，Artifact 关联任务结果。规范要求服务端实施认证、授权、输入校验和任务数据访问范围控制。协议允许直接 Message 响应，也允许 Task 生命周期，因此不是每次交互都必须创建长任务。
- 正文用途：解释当系统确实要把任务交给远端 Agent 并追踪任务或交付物时，A2A 的任务对象比单个工具返回值多承载哪些状态。
- 边界：固定仓库文件用于字段核验，不代表任意产品或远端 Agent 已实现这些能力。2026-12-08 查阅时，仓库 `v1.0.1` 文件正文仍自标“Latest Released Version 1.0.0”；因此正文不将 v1.0.1 称为当前最新版本，而说明需按部署锁定的规范、binding、SDK 和实际能力复核。

### Agent Skills：目录格式提供可复用指引，不授予执行权

- 来源：[Agent Skills — Specification](https://agentskills.io/specification)
- 证据：规范要求 Skill 目录至少包含 `SKILL.md`，可选 `scripts/`、`references/`、`assets/`；元数据、说明和按需加载资源可分阶段暴露。规范文件不规定某一 Host 必须何时激活 Skill、怎样执行脚本或赋予哪些业务权限。
- 正文用途：支撑 Skill 更接近可复用的过程说明与配套资源，而不是服务端点、工具执行器或权限凭证。
- 边界：分阶段加载行为取决于规范与宿主实现；不能由目录存在推断脚本一定可运行或已获授权。

### Anthropic：固定 Workflow 与模型动态决策的工程区分

- 来源：[Anthropic — Building effective AI agents](https://www.anthropic.com/research/building-effective-agents)
- 证据：文章以自身术语区分由预定义代码路径编排 LLM/工具的 Workflow，与由模型动态决定步骤和工具使用的 Agent；建议从满足需求的简单方案开始，并把更高的延迟、成本与任务表现等取舍纳入判断。页面注明文章发表于 2024-12-19，并提示其中不少工具环境已变化。
- 正文用途：提供可追踪的工程选择思路，说明 Workflow/Agent 是一种编排差异，不是与 MCP、A2A 同层的线协议比较。
- 边界：这是 Anthropic 的工程文章和术语口径，不是跨产品标准，也不能证明某类任务普遍由某架构获胜。正文采用其结构性区分，不沿用过时产品工具细节。

### OpenAI GPT Actions：产品内 API 集成对象

- 来源：[OpenAI API — GPT Actions](https://developers.openai.com/api/docs/actions/introduction)、[Getting started with GPT Actions](https://developers.openai.com/api/docs/actions/getting-started)
- 证据：OpenAI 文档说明 GPT Actions 保存在 Custom GPT 中，使用 Function Calling 选择 API 操作并形成 JSON 输入，再调用外部 REST API；配置可使用 API Key 或 OAuth。
- 正文用途：展示 Action 是具体产品内的 API 集成对象，能组合自然语言说明、schema、认证和 API 请求；应与开放协议或通用能力类别分层。
- 边界：只说明 OpenAI GPT Actions，不把“Action”一词定义为行业标准，不外推到其他产品的同名对象。

### Microsoft 365 Copilot Connectors：同步索引和联邦实时查询

- 来源：[Microsoft 365 Copilot connectors overview](https://learn.microsoft.com/en-us/graph/connecting-external-content-connectors-overview)、[Federated connectors overview](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)
- 证据：截至 2026-12-08 查阅，Microsoft 文档描述 Synced Connector 将外部数据同步并索引到 Microsoft Graph；Federated Connector 基于 MCP 在查询时从源系统取数据而不索引到 Microsoft 365。联邦 Connector 可使用用户身份和权限，部分提供相应工具的连接器可在某些 Copilot 体验中读写数据并经用户批准；Researcher 体验不支持写、更新和删除，管理员可管理可用范围，具体认证和权限行为按连接器及目标体验文档核查。
- 正文用途：用一个具体产品说明 Connector 可能指数据同步/索引接入或查询时联邦接入，并且产品对象可封装 MCP 工具；数据新鲜度、索引、身份和副作用均不能凭名字推断。
- 边界：只适用于 Microsoft 365 Copilot 的文档所述连接器模型与体验；可用性会随产品更新，不代表所有 Connector 支持写操作。选用写能力前必须复核目标连接器和宿主体验的当期权限合同。

## 教学组织依据

- 以一项会读数据也可能产生退款副作用的支持任务串联抽象对象，帮助读者持续追踪调用方、执行方、状态所有者和授权位置。
- 先区分层次，再比较消息对象；随后沿能力发现和实际执行追踪责任，避免把“能看见”“模型提出请求”“服务执行”和“业务操作成功”混为一谈。
- 适配表只列出会改变工程决定的语义缺口，例如任务状态、授权身份、数据时效、人工审批和结果出处。选择表按需求匹配形态，不对协议做脱离任务的固定排名。
