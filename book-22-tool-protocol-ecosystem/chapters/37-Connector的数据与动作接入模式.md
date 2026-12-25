# 第 37 章：Connector 的数据与动作接入模式

“接上一个 Connector”还没有说清楚数据怎样到达 Agent、什么时候访问外部系统、能不能修改源数据。本章沿一个支持工单的任务把这些问题拆开：工程师需要查找过去的相似问题，也想把当前工单的优先级调高。查找内容和修改工单是两种不同操作，即使产品把它们放在同一个 Connector 入口中。

## 37.1 Connector 是产品接入概念，不是单一协议

Connector 是产品对“连接外部数据或服务”的一种称呼，不是所有平台共用的一种协议。判断它的作用，要看数据从哪里来、在什么时候访问源系统、结果放在哪里，以及它实际提供读取还是写入。

Microsoft 的文档用三种产品路径说明这个差异：

| 产品语境 | Connector 接入什么 | 典型路径 |
| --- | --- | --- |
| Microsoft 365 同步型 Connector | 外部内容与 Microsoft Graph 索引 | Connector 把内容写入索引，Copilot 或 Search 再查索引 |
| Microsoft 365 联邦型 Connector | Copilot 与外部 MCP Server | 用户查询时，宿主请求 Server 访问外部系统并返回结果 |
| Power Platform Connector | Power Apps、Power Automate、Copilot Studio 等产品与服务 API | 应用或流程调用 Action；部分 Connector 还提供事件触发器 |

这三类不是行业标准分类，而是 Microsoft 对其产品接入方式的区分。Power Platform 的 Action 是用户或流程发起的操作；Trigger 则在事件发生或轮询发现新数据时启动流程。[Microsoft Copilot Connector 类型比较](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)；[Power Platform Connector 架构](https://learn.microsoft.com/en-us/connectors/connector-architecture)。

回到工单任务：“搜索过去一年与登录失败有关的案例”需要查内容；“把 SR-1042 的优先级改成紧急”需要执行写操作。前者可以依赖索引或查询时访问源系统，后者必须由有写权限的 API Action、MCP Tool 或平台操作完成。一个接入入口可以组合两者，但不能因此认为数据存放和权限相同。

## 37.2 同步索引与联邦实时访问

### 37.2.1 同步型：先把内容送进索引，再查询

同步型路径可以画成一条直线：

```text
工单系统 → 采集/字段映射 → Microsoft Graph 索引 → 搜索与 Copilot 查询
```

在 Microsoft Graph Connector 中，每个外部记录会成为一个 `externalItem`。它包含可搜索内容、属性和访问控制列表（ACL）；ACL 告诉 Microsoft 体验哪些用户或组可以看到这条索引记录。[Graph externalItem 文档](https://learn.microsoft.com/en-us/graph/connecting-external-content-manage-items)说明了这三部分。

用户搜索到的是索引里最近一次保存的内容，不一定是工单系统刚刚更新的状态。管理员要选择同步频率、字段映射以及 ACL 更新方式。Microsoft 当前部署指南说明，增量爬取同步新增或变化的项目，但不处理权限变更；需要定期全量爬取来校正权限和索引状态。[同步安排与权限更新说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/deployment-overview)。

### 37.2.2 联邦型：用户提问时再访问源系统

联邦型查询可以沿着这条路径理解：

```text
用户问题 → Copilot/MCP Client → 联邦 Connector 的 MCP Server → 工单系统 → 返回结果
```

Microsoft 当前联邦 Connector 文档说明，内容不会因此被写入 Microsoft 365 索引；用户用自己的凭据连接数据源，源系统按用户权限返回内容，源系统仍是工单记录的权威位置。[Federated connectors overview](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)。文档里的“查询时访问”表示这次请求会到源端取结果，不保证固定响应时间，也不承诺源服务没有缓存或延迟。

| 比较点 | 同步型 | 联邦型 |
| --- | --- | --- |
| 查询时读取的位置 | Microsoft Graph 索引 | 外部系统当前提供的结果 |
| 源数据是否复制到该索引 | 是 | 否 |
| 新内容怎样变得可查 | 等待下一次同步或刷新 | 查询时调用在线服务 |
| 谁检查源系统权限 | 索引 ACL 反映源权限，再由 Microsoft 体验过滤 | 外部系统按已认证用户的权限检查 |
| 常见故障点 | 同步失败、映射错误、ACL 未更新 | MCP Server、网络、认证或源系统暂时不可用 |

核对 Microsoft 文档时还发现一个重要的版本边界：详细的联邦 Connector 页面目前列出写、更新和删除工具，但明确说 Researcher 体验不支持这些操作；通用 Connector 总览页仍保留“联邦 Connector 只读”的旧概括，页脚显示它在 2026-10-06 更新。[通用总览页](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/overview)。因此，项目上线前要看目标 Copilot 体验的具体能力页和 MCP Server 当前暴露的工具，并在该体验中验证；不要只凭“Connector”名称或一页总览判断能否写入。

## 37.3 内容检索连接与动作执行连接

检索和动作可以在同一产品中出现，但它们回答不同问题：

| 请求 | 系统需要做什么 | 结果发生在哪里 |
| --- | --- | --- |
| “找出过去一年类似的登录故障” | 搜索或读取相关内容 | 返回索引记录或源系统查询结果 |
| “把 SR-1042 的优先级设为紧急” | 调用会改变记录的 Action/Tool | 工单系统中的业务记录发生变化 |

还有一个容易混淆的例子：通过 Microsoft Graph Connectors API 更新 `externalItem`，更新的是 Microsoft Graph 里的索引记录；它不会自动更新源工单。删除这个 `externalItem` 是清理索引内容，不是删除工单。[Graph 对 externalItem 更新和删除的说明](https://learn.microsoft.com/en-us/graph/connecting-external-content-manage-items)。

MCP 也区分两类接口。Resource 用来提供可读取的上下文数据；Tool 则是 Agent 可以请求服务器执行的操作，具体可以查询、创建或修改业务记录。MCP 规范建议应用让用户看见可用工具和调用过程，并在操作前给用户拒绝的机会，但它不规定每个宿主必须使用哪一种确认界面。[MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)；[MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。

Microsoft 联邦 Connector 对具体产品行为规定得更细：写、更新和删除工具需要用户批准；用户可以查看拟操作参数并选择本次允许、当前对话允许或一直允许；用户拒绝后不会向外部系统发送该操作。新增或修改的写工具会重新要求批准。Researcher 体验仍是只读；其他支持的体验也要看具体工具和连接器设置。无论用户是否确认，源系统仍按用户的实际权限执行最终检查。[联邦 Connector 写操作与确认规则](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)。

这个边界在面试中可以这样说：搜索结果告诉我“发现了哪个工单”；它本身不证明修改已发生。我会检查是否真的调用写工具、用户是否批准、源系统是否接受，以及最终记录是否变化。

## 37.4 身份、源权限和数据生命周期

连接配置、用户登录、业务权限和索引副本是不同环节。可以用下面的表先定位每种路径的权限由谁执行：

| 接入方式 | 请求使用什么身份 | 权限在哪里检查 | 断开或禁用意味着什么 |
| --- | --- | --- | --- |
| 租户管理员配置的同步型 Connector | 管理员配置数据源凭据；如产品需要，也可能使用服务账号 | Graph 索引项中的 ACL 控制用户能否看见记录 | 停止同步与清理 Graph 索引项是不同操作；不能据此推断源工单会被删除 |
| Microsoft 自助同步 Connector | 用户用自己的凭据连接 | 源系统按用户权限决定可同步范围，Microsoft 为该用户建立独立索引 | 该功能仍为预览并只向部分客户开放；用户断开或管理员关闭后，索引内容删除且同步停止 |
| Microsoft 联邦 Connector | 用户用自己的凭据在查询时连接 | 外部系统在查询或动作执行时检查该用户权限 | 管理员禁用会暂停 Connector 但保留配置；删除自定义 Connector 才会移除配置 |

租户同步 Connector 里，源权限要正确映射到索引 ACL；错误地把内容设成“所有人可见”会造成过度共享。[Microsoft 对 Connector 权限的管理说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/manage-access-permissions)。同步更新权限也要注意：Microsoft 的增量爬取不处理权限变更，管理员需按其部署合同安排全量刷新。

自助同步 Connector 的预览范围、用户身份和索引清理规则是 Microsoft 产品行为，不能外推给别的平台。Microsoft 当前文档说明它按用户建立隔离索引，用户断开或管理员禁用后会删除对应索引内容并停止同步。[自助同步 Connector 当前说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/manage-personal-sync-connectors)。

对自定义联邦 Connector，Microsoft 将“禁用”和“删除”分开：禁用会暂停接入并保留配置；删除会移除 Connector 配置。设置传播到 Microsoft 365 各体验最多可能需要 10 分钟，用户也可能需要刷新页面或开新会话。[联邦 Connector 管理说明](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/set-up-custom-federated-connectors)。

也要把“隐藏 Plugin”“禁用 Connector”“停止远端 MCP Server”“撤销外部账号授权”“删除索引内容”分别核对。Microsoft 的治理文档明确指出，阻止或卸载 Plugin 不一定会停止远端服务、撤销授权或移除 Connector 索引；同一个服务还可能被其他 Plugin 使用。[Microsoft Plugin 管理边界](https://learn.microsoft.com/en-us/plugins/manage)。

## 37.5 Connector、MCP Server 与 Plugin 的组合

三者可能一起出现，但责任在不同位置：

| 对象 | 它在系统里做什么 | 工单场景中的例子 |
| --- | --- | --- |
| Connector | 让某个产品按其合同接入数据或服务 | Microsoft 365 里配置工单数据源 |
| MCP Server | 运行并通过 MCP 提供 Resources 或 Tools 的服务 | 查询当前工单、调高优先级的远端接口 |
| Plugin | 产品用来发现、分发或管理一组能力的包或入口 | 一个包含 Agent/Skill、连接配置和图标的可安装包 |

一个 Plugin 可以声明 Connector 配置、提供 Skill 指引，并引用远端 MCP Server；但是远端 Server 仍由它自己的运行环境维护。安装 Plugin 不会自动部署 Server、替用户登录源系统，也不接管其业务授权。Microsoft 的 Connector 文档同样提醒，某项 Connector 是否能放入 Plugin package、在哪个 Copilot 体验中可用，要按目标产品路线核实。[Microsoft Connector 与 Plugin 组合说明](https://learn.microsoft.com/en-us/plugins/plugin-type-connectors)。

因此，出现“用户找不到工具”时，应分别查 package 是否可见、Connector 是否对用户开放、MCP Server 是否在线、工具是否在其清单中、外部账号是否已连接。把所有问题统称为“Plugin 坏了”，容易让负责清单、产品权限和服务运行的团队互相推诿。

## 37.6 按任务选择接入路径

选接入方式时，先把任务拆成“要查什么”和“要改什么”，再确认源数据是否能复制、查询时是否必须访问最新状态、谁来认证以及目标产品支持哪些操作。

| 用户需要完成的事 | 可以优先评估的接入路径 | 上线前要验证什么 |
| --- | --- | --- |
| 在大量历史内容中搜索并引用 | 目标产品支持的同步索引 Connector | 内容复制范围、字段映射、ACL、刷新频率、删除索引的责任 |
| 查询源端当前状态且不想导入产品索引 | 联邦 Connector 或直接 MCP/API 查询 | 目标宿主是否支持、用户身份怎样传递、源权限怎样检查、服务不可用时怎样报错 |
| 创建、更新或删除外部记录 | API Action、Power Platform Action 或 MCP Tool | 是否真正暴露写操作、确认和权限策略、失败重试是否会重复副作用、结果怎样核实 |
| 某个外部事件发生后启动流程 | 提供 Trigger 的工作流 Connector | 是定时轮询还是事件推送、触发延迟、重复事件和失败恢复由谁处理 |

工单项目可能同时用几条路径：历史案例放入索引供搜索；当前工单状态通过联邦查询获取；优先级更新由一个独立写 Tool 执行；操作完成后以工单系统的返回结果为准。每条路径都要记录数据位置、所用身份、权限判断、版本和失败恢复。同步与联邦没有脱离任务的普遍优劣排序；成本、延迟和安全结论需要在具体产品、数据规模、刷新规则和目标宿主下评估。

面试时可以用一句话总结选择理由：我先判断任务要读取索引、查询源端还是改变业务记录，再核对 Connector 的数据副本、用户身份、源端权限、确认策略和失败恢复；Connector 的产品名称本身不足以说明它能做什么。

## 本章面试题

**Q1：为什么 Connector 是产品接入概念而非单一协议？**
回答要点：不同产品把连接器定义为数据同步、联邦查询、动作执行或插件连接（如 Microsoft/OpenAI/企业平台），协议/部署/权限各不相同；应记录具体产品/版本/数据流，不能把它当通用协议名。

**Q2：同步索引与联邦实时访问有什么区别？**
回答要点：同步型先把源内容抓取/索引到平台存储，查询用索引，延迟较低但会过期/复制权限；联邦型在用户提问时访问源系统，较新但依赖源可用/延迟和实时权限。安全/数据保留/部署要求不同。

**Q3：Connector 的内容检索连接与动作执行连接有何区别？**
回答要点：检索连接读数据进入上下文/索引，风险偏向泄露/过期/权限过滤；动作连接可写/发送/修改外部系统，风险是副作用/授权/幂等。同一 Connector 可能兼有两类，要分开权限/确认/审计。

**Q4：Connector 的身份、源权限与数据生命周期怎样处理？**
回答要点：使用用户/服务身份认证到源系统，按源 ACL 过滤检索/同步；保存同步副本/索引/缓存时有来源/版本/保留/删除，权限撤销/删除应传播。不能用服务账号看到所有数据再展示给无权限用户。

**Q5：Connector、MCP Server 与 Plugin 怎样组合？**
回答要点：Connector 可由 MCP Server/API/专用同步服务实现；Plugin 可打包 Connector/Skill/UI；宿主通过两者接入数据/动作。组合需明确执行/存储/权限/协议，不让包装层掩盖真实边界。

**Q6：为什么同步型 Connector 容易泄露已撤销权限？**
回答要点：索引副本/缓存与源系统权限不同步；用户失去源访问后仍可能检索到旧文档/片段/向量。需要权限同步/撤销传播/版本/重新过滤和缓存失效，不能只在下游展示时隐藏。

**Q7：按任务怎样选择接入路径？**
回答要点：高频/低延迟、可容忍轻微过期 → 同步索引；需实时状态/权限/敏感数据不可复制 → 联邦；只执行动作 → Action/MCP；本地插件/代码/UI → Plugin/宿主集成。结合权限/成本/体验评估。

**Q8：Connector 动作执行要哪些保护？**
回答要点：对象/资源权限、参数/金额/范围校验、用户确认、幂等/重试/回滚、超时/未知状态查询和审计；写操作不能因检索同步过文档而视为授权。

**Q9：Connector 的评估与监控指标有哪些？**
回答要点：同步覆盖率/延迟/错误/重复/去重、索引新鲜度/权限撤销传播、检索命中/引用、动作成功/副作用/确认、源系统负载/配额、成本/保留/删除；按 Connector/数据源/用户切片。

**Q10：企业接入 Connector 的组织边界是什么？**
回答要点：数据所有者/来源系统/平台/安全/用户责任，合同/许可/数据处理/访问审计，供应商/跨境/保留删除；产品功能说明不能替代源系统授权或法规评估。
