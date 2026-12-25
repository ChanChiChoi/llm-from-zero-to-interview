# 第二十二册第 37 章：Connector 数据与动作接入研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：解释 Connector 是产品接入概念而非单一协议，比较同步索引、联邦查询和动作连接，并说明身份、权限、数据生命周期与目标宿主的关系。
- 本轮以一个工单任务为锚点，分别研究“搜索历史案例”和“修改当前工单”两类需求。
- 来源以 Microsoft Learn、Microsoft Graph 和 MCP 固定版规范为主；产品能力按明确的连接模式、用户身份、目标 Copilot 体验和核验日期限定。

## 已核实事实

### 1. Connector 名称不表示唯一协议或能力

Microsoft 的 Connector 类型文档并列比较 Microsoft 365 Copilot synced connector、federated connector 和 Power Platform connector，并提醒具体产品入口与目标体验支持范围不同。Synced 模式将外部内容索引到 Microsoft Graph；federated 模式查询时通过 MCP 访问源系统；Power Platform Connector 向应用、流程和 Agent 提供 Actions 和可选 Triggers。Power Platform 架构把 Trigger 分为轮询与推送两类。

来源：[Copilot connectors as plugin capabilities](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)、[Power Platform connectors architecture](https://learn.microsoft.com/en-us/connectors/connector-architecture)。

### 2. Synced Connector 查询 Graph 索引，权限与新鲜度依赖同步合同

Microsoft Graph `externalItem` 包含内容、属性和 ACL。Graph Connector 的更新/删除操作作用于索引项；删除该索引项不等于删除源系统的业务记录。

Microsoft 365 admin-center 部署指南说明，增量爬取处理新增或变化的数据，但不处理权限更新；应按产品合同安排全量爬取以维护权限和索引准确性。某个查询返回的同步内容因此代表已写入索引的状态，而不保证等于源记录刚刚更新后的状态。

来源：[Create, update, and delete items in a Microsoft Graph connection](https://learn.microsoft.com/en-us/graph/connecting-external-content-manage-items)、[Deploy connectors in the Microsoft 365 admin center](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/deployment-overview)、[Manage access permissions for connectors](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/manage-access-permissions)。

### 3. Federated Connector 在目标支持的体验中按用户访问源端

当前 Microsoft federated connector 详细文档说明：查询时使用 MCP 获取源端数据，不把这些数据写入 Microsoft 365 索引；用户使用自己的凭据；源系统对查询和动作执行权限检查。可用的操作取决于 Server 暴露的 Tools 和目标 Copilot 体验。Researcher 不支持写、更新或删除；联邦写工具在支持的体验中需要用户批准，用户可以检查参数和调整每个工具的批准范围，用户拒绝后操作不会发送到源系统。

同日核对的通用 Copilot connector overview 页面仍把 federated connector 概括为只读，并显示最后更新日 2026-10-06；较具体的 Federated connectors overview 则列出了写、更新、删除工具及体验差异。因此正文保留产品文档口径尚未完全同步的事实，并让读者按目标宿主和具体连接器合同复核，不能概括成所有 federated connector 只读或全部可写。

来源：[Federated connectors overview](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)、[Copilot connectors overview](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/overview)、[Copilot connectors as plugin capabilities](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)。

### 4. 用户身份和索引生命周期随接入模式变化

- 租户管理员配置的同步型 Connector 使用配置的源凭据（必要时包括服务账号），源 ACL 映射到 Graph 索引项以控制可见性。
- Microsoft self-serve sync connectors 仍处于预览并只向部分客户开放；连接用用户自己的身份，按用户隔离索引。用户断开或管理员禁用后，该产品路径会删除对应索引内容并停止同步。
- 自定义 federated connector 使用用户连接的凭据在查询时访问源系统；管理员禁用会暂停 Connector 但保留配置，删除会移除自定义 Connector 配置。设置更改可能需要最多 10 分钟传播到各体验。
- Microsoft Plugin 的阻止/卸载与 Connector、远端 Server、授权和索引数据不是同一控制；阻止 Plugin 不一定停止服务、撤销授权或删除索引内容。

来源：[Manage self-serve sync connector availability](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/manage-personal-sync-connectors)、[Set up custom federated connectors](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/set-up-custom-federated-connectors)、[Govern access, tools, and connections for plugins and agents](https://learn.microsoft.com/en-us/plugins/manage)。

### 5. MCP Resource 与 Tool 区分上下文数据和可调用操作

MCP Resources 提供可列举/读取的资源内容；MCP Tools 是宿主可发现并请求服务器执行的操作，工具的实际业务意义由 Server 定义。MCP 规范建议在工具调用中保留人类拒绝能力、显示调用信息并在适当操作前提示确认，但不规定统一交互方式。Microsoft federated connector 对写工具另有更具体的产品审批合同，不能把产品确认政策误称为 MCP 协议要求。

来源：[MCP 2026-07-28 Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)、[MCP 2026-07-28 Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。

## 证据边界与正文处理

- 同步索引、实时查询、Power Platform Action/Trigger 是具体产品对接入路径的区分；不抽象成所有平台都采用的通用 Connector taxonomy。
- 联邦模式的“查询时访问”不保证固定时延、线性一致性或源系统完全没有缓存。
- Microsoft 通用 overview 与 federated 详细页仍有只读能力口径差异；正文标明查阅日、目标体验差异和查验责任，不用一页旧概括代替发布前验证。
- 用户授权、Host 确认、源端业务权限、ACL 可见范围和管理员 Connector 可用性是不同控制层。
- `externalItem` 删除影响 Graph 索引项；没有据此声称会删除源系统记录。
- 本轮未连接任何 Microsoft 365、Graph、Power Platform 或 MCP 服务，未运行爬取、索引删除、动作调用或确认流程。
