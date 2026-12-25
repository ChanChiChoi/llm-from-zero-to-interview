# 第二十二册第 37 章精修记录

## 本轮诊断与范围

- 任务类型：中心不变重写，直接修改原章节文件；保持有效 02a 的 37.1–37.6 结构。
- 旧稿以支持工单为例，覆盖了索引、联邦、MCP Tool、身份、权限和 Connector 生命周期，但小节中堆叠了多段产品细节，读者不容易先建立一条完整的数据路径。
- 研究还发现 Microsoft 当前联邦 Connector 详细文档已列出部分体验的写操作及逐工具确认；通用 overview 页面仍保留只读概括。旧稿对此有较长的冲突说明和旧日期，需要用当前日期及目标宿主边界重新讲清。

## 写作决定

- 用一次支持工单任务贯穿“找历史案例”和“修改当前记录”两种需求，先明确读取与写入不是同一操作。
- 37.1 用产品接入路径表说明同步型、联邦型和 Power Platform Connector 的差别；Connector 不是单一协议。
- 37.2 用数据流箭头和对照表解释内容是否进入 Graph 索引、何时读取源端、权限和新鲜度在哪里处理。
- 37.3 区分索引项更新、源工单更新、MCP Resource 与 Tool；将 MCP 的人类审核建议与 Microsoft 联邦产品的写操作确认合同分开。
- 37.4 按租户同步、自助同步和联邦访问说明身份/ACL/索引清理，并区分暂停、删除 Connector、卸载 Plugin 等产品管理动作。
- 37.5 用 Connector、MCP Server、Plugin 责任表说明组件可以组合，但不互相代替。
- 37.6 以查询内容、读最新数据、写入记录和事件驱动为选型表，保留在具体产品、数据规模、更新规则和目标宿主下验证成本与效果的边界。
- 按 2026-12-08 官方在线文档核验；未增加公式、代码或标题层级。

## 研究依据

- 研究证据：[Connector 数据与动作接入](../../research/book-22-tool-protocol-ecosystem/book22-ch37-connector-data-action-access-evidence-2026-12-08.md)。
- 核验 Microsoft Copilot Connector 类型、Microsoft Graph externalItem 与同步部署、联邦 Connector 当前能力/确认/身份、self-serve sync 预览、Power Platform Connector Action/Trigger、Plugin 管理，以及 MCP 2026-07-28 Tools/Resources 规范。
- 在正文保留 Microsoft 通用 overview 与联邦详细页的现行口径差异，要求按目标体验验证，而非把差异扩展为所有平台的结论。

## 验收

- 正文标题与有效 02a 的 37.1–37.6 一致；已检查 15 个 Markdown 链接、相对链接目标、两段数据流围栏、行尾空白和最终换行，均通过。
- 正文的限定范围 `git diff --check` 通过；研究和进度记录的行尾空白/最终换行检查通过。
- 未连接产品服务或执行数据同步、索引操作、MCP Tool、业务写操作或权限确认。
