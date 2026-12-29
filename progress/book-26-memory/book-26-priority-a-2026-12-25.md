# 第 26 册：优先级 A 五框架

2026-12-29（第 86 条）：停止 [EverOS](../../projects-26-message-driven-memory-system/external/everos/report.md) 专项实验，不将画像算子观察等同于端到端验证。转入 [Cognee](../../projects-26-message-driven-memory-system/external/cognee/report.md)：先区分会话命中是否阻止合同进入候选、合同进入后是否被采信，再比较直接查合同与沿关系找适用条款的增益和维护代价。现有路由表是源码推导，不是合同问答实测。

## 研究目标（第 66 条）

2026-12-26：[五框架业务对照](../../projects-26-message-driven-memory-system/external/comparison.md) 汇集五份报告、书稿案例线索、治理边界和 P0–P2 建议。RQ-065–069 对应共同来源失效、画像归属、权威来源、更新责任和派生权限。复核固定包源码，沿用已有组件观测，未将后三套服务描述成端到端实测。接续应讨论交接进度、可信对象和撤回时限，不默认启动旧实验队列。以下为此前分步记录。

2026-12-26：[MemOS 业务报告](../../projects-26-message-driven-memory-system/external/memos/report.md) 区分初写、精读和可选 Dream；RQ-063、064 记录跨 Agent 可见性及推断边界。未执行插件或追加去重实验。下一样本 Hindsight：当支持一条观察的来源中只有一条被纠正，系统应保留什么？

逐个评估 Mem0、MemOS、Hindsight、EverOS、Cognee 如何承担调用方原本需要自行实现的记忆决策。每个样本给出业务场景、机制依据、反例、代价和自研取舍，最后用同一跨 Agent 案例合并判断。实验前回答：这个实验的不同结果，会不会改变我们对 Memory 的理解，或者改变我们未来的系统设计？不能改变就停止。以[业务测评](../../projects-26-message-driven-memory-system/external/comparison.md)为入口，不把旧 Goal 的测试清单作为完成条件。

2026-12-26：以用户原话第 64 条及[研究模板](../../projects-26-message-driven-memory-system/external/TEMPLATE.md)为准。停止按 RQ 编号递推实验，RQ-062 留作背景。接续 MemOS 时，先解释近期对话与长期记忆如何分工、后台整理期间新更正如何影响跨 Agent 使用，再与 Mem0 对照。随后逐个研究 Hindsight、EverOS、Cognee 各自有代表性的记忆机制。以下旧记录中的下一步不再自动执行。

2026-12-25：[PG-09、10](../../projects-26-message-driven-memory-system/external/memos/report.md)公开单读、批读、删除、重开和读取异常对照通过。下一步 RQ-046，原生 Reader 与本地模型；尚未验证公开语义搜索。

2026-12-25：[PG-08](../../projects-26-message-driven-memory-system/external/memos/report.md)实测同步写路由部分失败，六个回执 ID 仅五个持久可搜。下一轮 RQ-044 补公开读删，尚缺真实 Reader、模型及生命周期问答。

2026-12-25：[PG-06、07](../../projects-26-message-driven-memory-system/external/memos/reliability.md)连同旧组共八组断言通过，登记 RQ-042、043。下一步先跑 MemOS 公开消息入口的地址生命周期，再对照故障和真实模型；尚未完成框架深研。

2026-12-25：[PG-04、05](../../projects-26-message-driven-memory-system/external/memos/reliability.md)完成原生消费者串行、屏障双读和后继批写失败重开对照。下一轮 RQ-040、041，对比固定 ID 与部分提交。仍未完成公开入口、真实模型及 74 项审计。

2026-12-25：[PG-03](../../projects-26-message-driven-memory-system/external/memos/replay.md)在 `/tmp/mos26native` 安装固定 wheel，非特权用户运行原生消费者方法和 PostgreSQL，两次重启验证通过。下一轮 RQ-039 串行与并发对照。仍缺公开入口、真实模型及审计，不结项。

2026-12-25：[PG-02](../../projects-26-message-driven-memory-system/external/memos/replay.md)四组 PostgreSQL 延迟读取对照通过，RQ-037 限定到转换入口，后继可见性由 RQ-038 继续。按模板每组同步记录发现、反思和验证条件。

按 [Mem0 七步模板](../../projects-26-message-driven-memory-system/external/TEMPLATE.md)修正验收口径：五框架对照是初筛，不是深研结项。依次完成 MemOS、Hindsight、EverOS、Cognee，不用某个框架的证据填另一个框架的缺口。

| 样本 | 已有证据 | 尚缺 |
|---|---|---|
| Mem0 | 七步参照，74 项中 16 项局部证据 | 58 项仍待核，不作满分基准 |
| MemOS | 分支、组件及[真实 PostgreSQL 重启](../../projects-26-message-driven-memory-system/external/memos/replay.md) | 公开入口生命周期、本地模型、并发故障、74 项审计、报告复核 |
| Hindsight | 源码初筛与融合组件 | 从 retain 实际写入开始补完整链路及步骤 3–7 |
| EverOS | 源码初筛与身份、缓冲组件 | 从 add 和 flush 开始补完整链路及步骤 3–7 |
| Cognee | 源码初筛与文本转换组件 | 从 remember 公开路由开始补完整链路及步骤 3–7 |

2026-12-25：复用 Mem0 研究；补 MemOS 读取与重放对照；核对 Hindsight、EverOS、Cognee 固定 wheel，运行组件对照。入口：[五框架对照](../../projects-26-message-driven-memory-system/external/comparison.md)。更新 RQ-030，新增 RQ-031 至 036。未启动五服务同环境评测；后续先验证公开接入与真实存储，再做统一问答、删除与故障恢复。未改正文或自研框架。
