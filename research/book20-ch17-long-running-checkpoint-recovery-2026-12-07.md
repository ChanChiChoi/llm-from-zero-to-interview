# 第20册第17章长任务恢复：当前资料与证据边界

检索日期：2026-12-07  
证据状态：source-backed。核对了公开标准、框架与云服务合同、系统课程和两篇预印本。它们不能证明本仓库 Runtime 的实现行为，也不构成所有 Agent 的通用保证。

## 研究范围

本章以代码升级任务 `task-42` 为教学构造，讨论 worker 中断后怎样检查代码版本、CI 结果和外部代码审查动作；回执丢失时，怎样区分可查询、可重试和仍未知的状态。重点核查了 checkpoint 与模型上下文的边界、重放与重复执行、事务发件箱、幂等键有效期、worker 接管、版本变更后的重新验收，以及怎样用故障注入检查真实状态。

## 直接来源支持的内容

| 本章内容 | 来源支持 | 边界 |
|---|---|---|
| Workflow replay 与确定性有关系，非确定外部操作需要放在相应 Activity 边界。 | Temporal 的 Workflow Definition 文档要求 workflow 代码满足重放所需的确定性，并将外部 API、数据库等交互放入 Activity。 | 这是 Temporal 的公开合同；其它框架不一定用相同事件模型或恢复语义。 |
| Activity 可能被执行多次，业务副作用需要按业务要求设计幂等。 | Temporal 的 Activity 文档明确指出 worker 崩溃等情形可能导致 Activity 重试；Activity 可能部分执行多次，推荐业务逻辑幂等并考虑拆分步骤。 | “完成结果被工作流观察一次”不等于活动代码只执行一次。外部服务能否去重取决于服务合同。 |
| 节点重试、checkpoint 与外部副作用不是同一件事。 | LangGraph 当前持久化文档说明 checkpoint 保存图状态；故障处理文档说明节点重试从节点函数开头执行，副作用应先持久化幂等标识，缺少回执时查询服务方。 | 具体行为依赖 SDK、版本、checkpointer 与部署配置；不应把开启 checkpoint 理解为副作用自动 exactly-once。 |
| 本地数据库状态与消息发送存在双写窗口。 | AWS transactional outbox 指南把业务记录与 outbox 消息放进同一数据库事务，再由派发方发送；同时提醒下游消息可能重复，消费者应能识别重复处理。 | Outbox 解决本地事务与待发消息的一致性，不把第三方 HTTP API 纳入本地数据库事务，也不单独保证远端业务效果只发生一次。 |
| 幂等键的语义和有效期按具体服务定义。 | DynamoDB `TransactWriteItems` 的 ClientRequestToken 有 10 分钟有效窗口；窗口内同 token 改参数会触发参数不匹配。 | 这是 DynamoDB 的特定事务 API 合同，不能推广到其他 AWS API 或第三方服务。任务暂停较久时应重新核对相应服务文档。 |
| HTTP 幂等性是方法语义，不能把它等同于“每个 POST 都支持幂等键”。 | RFC 9110 §9.2.2 定义幂等方法及自动重试语义，并指出客户端不应自动重试非幂等请求，除非知道其应用语义幂等或原始请求未应用。 | 应用层可能额外提供去重键或查询能力；需要查具体服务合同。 |
| worker 的锁令牌必须在资源接收端检查，才能拒绝过期持有者。 | Chubby 论文描述 sequencer 携带锁代数，由资源服务验证有效性并拒绝旧令牌。 | 这是分布式锁设计实例。若外部 API 不认识令牌，Runtime 需在自己控制的存储/派发边界执行 fencing；无法追回已发出的在途请求。 |
| MIT 课程先实现共识/日志，再构造容错键值服务，并显式处理崩溃恢复、at-most-once 和线性一致历史。 | 6.5840 Spring 2026 Lab 3/4 教学材料给出该工程学习顺序和服务语义。 | 本章只采用“从故障场景走到状态、接口和测试”的组织方式，不暗示 Agent checkpoint 等同于 Raft，也不移植完整课程内容。 |
| 恢复评估可以核对任务外部状态和执行步骤。 | `AgentFaultBench` v1 在隔离 GitLab 中注入工具错误，检查文件、issue、必要读取/验证和最终答复；作者说明未收集人工验证。 | 单作者预印本，提交 NAACL 2027 Industry Track；样本任务、环境和模型有界，不能据此声称生产故障率或普遍恢复能力。 |
| “能恢复”可转成可机器检查的持久化语义。 | `Resume Means Resume` v3 提出恢复属性，并报告对锁定版本框架的故障测试；arXiv 记录显示单作者，v3 修订不改变论文结果。 | 单作者预印本，尚无独立复现证据；其对具体 SDK 版本的结果不代表当前其它版本，也不能替代本项目按实际配置做验证。 |

## 来源卡

- Temporal：[Workflow Definition](https://docs.temporal.io/workflow-definition)、[Activity Definition](https://docs.temporal.io/activity-definition)，访问日期 2026-12-07。
- LangGraph：[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)、[Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)，访问日期 2026-12-07。
- AWS：[Transactional outbox pattern](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html)、[DynamoDB transactions](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/transaction-apis.html)，访问日期 2026-12-07。
- IETF：[RFC 9110 §9.2.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2)，访问日期 2026-12-07。
- Google：[Chubby: The Lock Service for Loosely-Coupled Distributed Systems](https://www.usenix.org/legacy/events/osdi06/tech/full_papers/burrows/burrows_html/)，访问日期 2026-12-07；etcd：[lock/fencing 示例](https://github.com/etcd-io/etcd/blob/main/contrib/lock/README.md)，访问日期 2026-12-07。
- MIT：[6.5840 Lab 3: Raft](https://pdos.csail.mit.edu/6.5840/labs/lab-raft1.html)、[Lab 4: Fault-tolerant Key/Value Service](https://pdos.csail.mit.edu/6.824/labs/lab-kvraft1.html)，访问日期 2026-12-07。
- 预印本：[AgentFaultBench v1](https://arxiv.org/abs/2611.20711v1)，访问日期 2026-12-07；[Resume Means Resume v3](https://arxiv.org/abs/2608.03836v3)，访问日期 2026-12-07。

## 教学构造与未验证边界

- `task-42`、`ci-884`、`review-481`、`r41`/`r42` 和 token 预算均是教学构造；其中 CI 可按编号查询是本例明确给定的能力，不代表任意 CI 或代码托管服务都支持该查询。
- transactional outbox、compare-and-swap、effect ledger 和 fencing token 是可用于设计讨论的模式；仓库没有实现或运行本章示例系统。
- 代码平台的操作查询、幂等键作用范围、过期时间、取消和补偿机制都需按所用 API 版本确认。
- PDF 构建预检因本机缺少 Pandoc 未能运行通过；公式的 Markdown 源语法已检查，PDF 中的公式字体、换行和渲染效果未验证。
