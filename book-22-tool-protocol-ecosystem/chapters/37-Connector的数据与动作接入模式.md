# 第 37 章 Connector 的数据与动作接入模式

“接上一个 Connector”并没有说明数据怎样到达模型、调用发生在什么时候，也没有说明连接能否修改源系统。本章沿着外部数据的路径和用户动作的路径辨认接入方式。Microsoft 365 Copilot 的同步与联邦 Connector、Power Platform 的 API Connector 是具体产品例子；这些产品词义不能拼成跨平台标准。

## 37.1 Connector 是产品接入概念，不是单一协议

Connector 通常是产品给“连接某个外部数据源或服务”这件事起的名字。它可能指一条定期把内容同步进搜索索引的管道、一组让用户登录外部服务的连接设置，也可能指把 API 操作包装成 Agent 或工作流可调用能力的适配器。判断它是什么，要看数据如何流动、谁在什么时候访问源系统、接口实际暴露什么，不能只凭 Connector 这个词推出协议、权限或写入能力。

Microsoft 的产品文档正好展示了这些差别：Microsoft 365 Copilot 的 synced connector 把外部内容索引到 Microsoft Graph；federated connector 在查询时通过 MCP 访问外部服务；Power Platform connector 则向 Power Apps、Power Automate 和 Copilot Studio 等产品暴露服务操作及触发器。[Microsoft 对三种 Connector 的比较](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)把它们作为不同接入路径分别处理。[Power Platform 的 Connector 架构说明](https://learn.microsoft.com/en-us/connectors/connector-architecture)也把 action 与 trigger 定义为连接器提供的操作类型。

| 产品语境 | Connector 连接的对象 | 典型数据或调用路径 |
| --- | --- | --- |
| Microsoft 365 synced connector | 外部内容源与 Microsoft Graph 索引 | 源内容被采集、映射并写入索引，Copilot 或搜索体验再查询索引 |
| Microsoft 365 federated connector | Microsoft 365 Copilot 与外部 MCP Server | 查询时由宿主调用 MCP 工具，服务端访问源系统并返回结果 |
| Power Platform connector | Power Platform 产品与外部服务 API | App、Flow 或 Agent 使用预置或自定义 action；部分连接器还提供 trigger |

设想一名支持工程师要查找工单并调整优先级：搜索过去一年的工单，与把当前工单优先级改为“紧急”，是两个不同任务。前者需要一条可检索的数据路径；后者需要一个会在工单系统中产生副作用的操作。一个产品入口可能把两者组合起来，但组合不等于它们拥有同一套数据存放、权限和执行语义。

## 37.2 同步索引与联邦实时访问

在 Microsoft 365 的 synced 模式中，数据通过具体连接器支持的采集或提交方式进入 Microsoft Graph；每条 external item 包含记录内容、可搜索属性和访问控制列表（ACL）。搜索和 Copilot 查询的是已索引内容；源记录发生变化后，变更也需要按连接器的合同同步到索引。[Microsoft Graph 的 external item 说明](https://learn.microsoft.com/graph/connecting-external-content-manage-items)把内容、属性和 ACL 列为索引对象的组成部分，并分别说明新增、更新和删除索引项的操作。

这个过程可以按“源记录 → 采集/提交与字段映射 → Graph 索引 → 搜索/问答结果”来理解。同步策略和调度决定索引何时看到新增或改动，ACL 映射决定谁能看到索引中的记录。因此，检索结果代表索引最近保存的视图，不应在未核对同步周期和失败处理前被当成源系统的即时状态。Microsoft 的部署文档还特别指出，增量爬取不会处理权限变更，需定期运行全量爬取以维持同步准确性。[同步与权限更新说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/deployment-overview)

在 federated 模式中，查询沿着“用户问题 → Copilot 宿主与 MCP Client → MCP Server → 外部系统 → 返回结果”的路径进行。外部内容不被写入 Microsoft Graph 索引；服务端在查询时用获准的身份访问源系统，然后将该次请求所需的结果返回宿主。[Microsoft 的联邦 Connector 概览](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)说明该路径使用 MCP、以用户身份和权限访问数据，并将源系统保留为记录权威。这里的“实时”表示查询时访问源端，不等于线性一致性、固定时延或任何服务等级保证；源系统本身的副本、缓存与更新规则仍会影响实际结果。

两种路径都能让 Copilot 使用外部信息，但回答所依据的数据位置不同。同步索引把源内容的一个受权限控制的副本纳入目标产品的搜索面，适合需要在该产品索引中发现内容的场景；联邦访问把每次查询交给在线服务端，适合不希望将内容导入该索引或必须在查询时调用源系统的场景。Microsoft 在 2026 年 11 月更新的[Connector 选择文档](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)也把数据访问、时效、是否索引和工作流需求列为选择维度。这个产品案例不证明所有供应商都按相同的两类模式划分 Connector。

## 37.3 内容检索连接与动作执行连接

内容检索回答“哪些资料或记录与问题相关”。常见接口是搜索、过滤、读取记录或返回内容与引用；它可以查索引，也可以在查询时调用源系统。动作执行回答“要对外部系统做什么”，例如创建工单、改写字段、发评论或关闭记录。动作必须有一个真正执行操作的 API、MCP Tool 或平台 Action；仅能搜索到一条记录并不意味着能修改它。

Microsoft Graph Connectors API 中的 `externalItem` 更新和删除操作维护的是 Microsoft Graph 索引项，不是原工单系统里的业务记录。若要改工单本身，还需要另一个有写入能力且经过源系统授权的操作接口。[Microsoft Graph 文档](https://learn.microsoft.com/graph/connecting-external-content-manage-items)分别把索引项内容更新和删除描述为索引管理操作。这个区别很容易被“连接器支持更新/删除”这样的表述遮住：先问更新的是索引副本，还是权威数据源。

同一接入点可以同时提供读取与写入能力，也可以把它们拆开。MCP 规范中的 Tool 是宿主能够发现并调用的操作接口，具体工具可查询数据库、调用 API 或执行计算；规范不规定它必须只读，也不替源服务授予业务权限。[MCP 2026-07-28 Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)说明宿主如何列举和调用工具，同时建议应用为调用提供可见性与人工拒绝的机会。对应地，MCP Resource 是服务器向客户端提供上下文数据的接口，使用方式由宿主决定；它不等于一次写入动作。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

在 Microsoft 365 Copilot 的联邦 Connector 中，MCP Server 可以只公开检索工具，也可以公开创建、更新或删除工具。当前联邦 Connector 详细文档说明，若提供了相应工具，支持的 Copilot 体验可在用户确认后执行这些动作；源系统仍按该用户的权限授权，而 Researcher 体验不支持写入。[联邦 Connector 的动作与体验说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)。需要注意，Microsoft 的[一般 Connector 总览页](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/overview)截至 2026-12-01 的复核仍在写动作计划之后保留“联邦 Connector 只读”的概括，与详细页面按宿主区分能力的说明不一致。判断当前可用能力时应查看目标宿主的具体支持页和连接器暴露的工具，而不能把总览页的旧概括推广到所有体验。

截至 2026-12-01 的复核，该页面将写、更新和删除工具默认设为逐工具确认；用户可选择仅允许本次、允许当前会话或始终允许。服务商新增或修改写工具后，该工具会重新要求批准；读取工具不需要确认。用户可以展开确认卡片查看操作参数；在用户回应前，宿主不会把待确认操作发送到连接系统，用户取消则不执行该操作。这些是 Microsoft 宿主的产品行为，不是 MCP 规范统一规定的交互策略。用户确认、宿主策略和源系统授权解决的是不同问题：确认用于让用户审阅本次拟执行的操作，连接凭证用于证明调用主体是谁，源系统授权决定该主体能不能真的修改该记录。对于“搜索并调高优先级”的流程，合理的数据路径可以是索引先找出候选，再由一个独立的 API 或 MCP Tool 对已确认的工单执行更新，最后将操作结果返回给用户。索引搜索结果负责定位，源端操作结果负责确认副作用是否发生。

## 37.4 身份、源权限和数据生命周期

接入是否安全，不能只看用户有没有在 Copilot 中看到 Connector。至少要分清三道控制：管理员是否让该连接对某些用户可用；连接向外部系统以什么身份认证；源系统如何判断该身份能读或改哪些数据。管理员启用连接并不自动让每位用户获得源系统权限；模型选中一个工具也不是授权决定。

Microsoft 的 tenant-configured synced connector 由管理员配置连接和数据源凭证，连接器可使用服务凭证采集组织内容，再把源 ACL 映射到索引项，让不同用户仍只能看各自有权访问的内容。配置错误可能把索引设为组织内人人可见，造成内容过度共享；详见[同步连接权限配置](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/manage-access-permissions)。对自助同步连接，管理员先允许连接，用户再使用自己的身份和授权；截至 2026-12-01 的复核，Microsoft 仍将该功能标为预览且仅向部分客户提供。该模式按用户索引内容，用户断开连接或管理员停用时会删除相应索引内容并停止同步，详见[自助同步连接说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/manage-personal-sync-connectors)。

联邦 Connector 则由用户使用自己的凭证连接外部数据源，源系统在查询或动作执行时检查该用户的访问权。管理员可控制连接是否可用及其用户范围；用户撤销连接会影响个人接入，管理员禁用会暂停整个连接，但不等于删除外部服务中的源数据。自定义联邦 Connector 的文档区分“禁用连接”和“删除连接配置”，并指出设置变更可能需要时间传播到各 Microsoft 365 体验。[联邦连接的管理与禁用说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/set-up-custom-federated-connectors)

还要分清几种被含混称作“删除”的对象：删除源工单是业务动作；删除 Graph external item 是清理索引副本；删除 Graph connection 会移除该连接下索引的项目；禁用联邦 Connector 是暂停该产品入口；删除联邦 Connector 配置是移除连接设置。Microsoft Graph 文档说明了[删除连接的行为](https://learn.microsoft.com/en-us/graph/connecting-external-content-manage-connections)，但这不等于删除源系统业务记录；产品连接的管理操作也不能自动撤销同一远端服务被其他 Agent 或集成使用的凭证。断开连接不会自动等价为“所有副本、缓存、日志和其他应用都已清除”，需要逐层核对各系统的生命周期与保留规则。

## 37.5 Connector、MCP Server 与 Plugin 的组合

把这三个对象放在不同层，组合关系就清楚了：Connector 描述某产品如何接入外部数据或服务；MCP Server 是一个可独立运行并通过 MCP 暴露 Tools、Resources 等能力的端点；Plugin 是特定产品用于发现、分发或管理能力的包或入口。它们可以被组合，但名称相近不代表彼此包含或由同一层负责。

例如，Microsoft 365 Copilot 的 Plugin 可以组合一个 Agent、若干 Skill、Connector 配置，以及指向远端 MCP Server 的连接信息。微软文档明确指出，远端 MCP Server 和连接服务通常独立于包运行；包可以带引用或配置，但不会因为已安装 Plugin 就替用户完成源系统授权，也不会接管 MCP Server 的运行与可用性。[Plugin 组件选择说明](https://learn.microsoft.com/en-us/plugins/choose-plugin-components)还提醒，连接器是否可打包、怎样鉴权和哪些宿主支持，取决于目标 Microsoft 体验；同一包不能被假定在每个 Copilot 入口中行为相同。[Connector 与 Plugin 的产品边界](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)

沿用[上一章的 Plugin 与 Action 分层](36-Plugin与Action的封装层级.md)，可以把一次支持工单任务拆成：Plugin 负责让目标宿主发现和分发组合；Skill 给 Agent 可复用的处理指引；Connector 让它找到工单数据；远端 MCP Server 或 API Action 执行查询、更新等操作；工单服务本身保存业务记录并执行最终权限检查。若其中某一服务离线、用户撤销权限或包被隐藏，每一层需要各自响应。Microsoft 的管理说明指出，阻止或卸载 Plugin 不一定会停止远端服务、撤销授权、删除 Connector 索引数据，或阻止其他 package 使用同一服务。[产品管理边界](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/manage)

## 37.6 按任务选择接入路径

选型先写清用户要得到什么结果，再问数据在哪里、何时取、是否需要副作用以及谁来授权。之后确认目标 Agent 宿主支持哪一种产品入口、连接由谁维护、出现权限变更或服务故障时如何恢复。Connector 的营销名称不能替代这些问题。

| 任务需要 | 可优先评估的路径 | 需要核对的条件 |
| --- | --- | --- |
| 在大量组织内容中统一搜索、筛选并引用 | 面向目标产品的同步索引 Connector | 可否复制内容；同步周期；源 ACL 如何映射及更新；索引删除责任 |
| 回答必须在查询时访问动态或敏感数据 | 支持的联邦 Connector 或直接服务连接 | 目标宿主是否支持；用户凭证如何传递；源系统是否执行最终授权；服务是否在线 |
| 需要创建、修改、删除或提交记录 | API Action、Power Platform Action 或 MCP Tool | 工具实际暴露的操作；用户确认策略；源系统权限与操作结果；是否会产生不可逆副作用 |
| 需要事件触发后自动启动流程 | 提供相应 trigger 的工作流/平台 Connector | 轮询或推送方式；触发条件；重复事件与失败恢复由哪个系统负责 |

复杂任务可以混合路径。以工单为例：历史经验和相关知识可来自同步索引；当前负责人和状态可通过查询时的服务读取；修改优先级由独立写操作完成；成功后由源系统保留权威记录，索引按自己的同步合同更新。混合设计需要说明记录版本、失败恢复和访问权限怎样在检索与动作之间衔接，不能只把几个连接器名称放进同一 Plugin。

这些路径没有脱离任务的通用优劣排序。同步索引改变了内容存放和新鲜度责任；联邦访问依赖查询时的服务可用性与身份传递；动作接入需要面对副作用与源端授权；工作流 Connector 还可能按触发器自动启动流程。比较延迟、安全性或维护成本时，必须固定具体产品、连接方式、数据规模、更新策略和目标宿主，再依据对应测量或文档作结论。
