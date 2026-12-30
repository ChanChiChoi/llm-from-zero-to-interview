# 第 26 册：优先级 A 五框架

## 2026-12-30 · 第 105 条：EverOS 转述与画像纠错

[八组算子对照](../../projects-26-message-driven-memory-system/external/everos/report.md)：后一段请求未带联系人前句，错误批准可同时进入经历和摘要。受控删除能移除指定画像项，未证明自主纠错或历史经历退出搜索。

## 2026-12-30 · 第 104 条：MemOS 无 ID 反馈

[三组反馈重启对照](../../projects-26-message-driven-memory-system/external/memos/report.md)：本地模型判断未解析；正确意图下 PG 边检查异常导致新增而非替换；仅模拟无边并受控选择动态 ID 时更新成功。不能认定已实现自主纠错。

## 2026-12-30 · 第 103 条：MemOS 写后纠错

[增强与纠错](../../projects-26-message-driven-memory-system/external/memos/report.md)：两次增强请求、六组 PG 重启验证。指定旧项的反馈能纠正检索；时间回退可反向保错，图合并在该后端未提交。未验证自然语言反馈能否定位旧项，不展开后端修补。

## 2026-12-30 · 第 102 条：MemOS 生成与持久化回查

[MemOS 深挖](../../projects-26-message-driven-memory-system/external/memos/report.md)：故意错误候选写入临时 PG，重启后正文和两条来源仍在。按需加载向量注册依赖后，三种产品搜索配置均带回错误批准与否定原话。不能等同于最终回答已纠错。

## 2026-12-30 · 第 101 条：MemOS 转述候选

[Reader 对照](../../projects-26-message-driven-memory-system/external/memos/report.md)：12 组均保留来源，也接纳了受控错误断言。下一步核对同一候选持久化后搜索能否带回来源，不把受控响应算作模型生成。

## 2026-12-30 · 第 100 条：Hindsight 持久化回查

[真实 PG 组件回放](../../projects-26-message-driven-memory-system/external/hindsight/report.md)：两条同文事实提交重连后，倒序取候选，按块 ID 正确找回两份相反立场，缺失 ID 无结果。验证了给定关联的保存与读取，未证明自动归属、候选选择或最终回答正确。

## 2026-12-30 · 第 99 条：Hindsight 首组取证

[转述对照](../../projects-26-message-driven-memory-system/external/hindsight/report.md)完成四条局部提示生成、原文合并和预算循环验证。立场可能在抽取或截断时消失。PG 写入、真实块关联及完整 retain → recall 仍未实测，不将局部生成当作框架最终回答。

## 2026-12-30 · 第 98 条：来源保真回放

[第一组深挖](../../projects-26-message-driven-memory-system/external/comparison.md#抽取后再读原话与派生陈述是否仍能区分)：六个通用提示样本和两个 Mem0 原生模板样本分别回放原文与派生结果。16 组本地重开检索通过，表示存储忠实，不表示语义正确。正反立场在生成时已不可区分。其他四框架仍为输入与源码层证据，下一项优先核对 Hindsight 的发言人提示和持久事实引用，不更换主题。

## 2026-12-30 · 第 97 条：语境与来源

首组 SEM-001、SEM-003、SRC-004 已完成[五框架输入对照](../../projects-26-message-driven-memory-system/external/comparison.md#谁说要改址谁同意了)，十组组件输出符合断言。只到文本、窗口、切块和消息 ID，不是模型或业务采信实测。其余 12 项完成首轮横查，增加 EverOS 缓冲乱序与同分对照，未重开模型专项。CAU-003、ENT-004、SOC-002、REL-003 仍无足以归类的直接证据；其他格子只覆盖标明环节。优先追踪转述经过真实抽取后是否仍保留否定、归属和原轮引用。

## 2026-12-30 · 第 96 条：首轮 39 项缺证复核

[责任表](../../projects-26-message-driven-memory-system/external/comparison.md)补回 4 条局部观察，另 35 项按下表分流（编号省略 MEM-）。这是对现有材料的复核，不是重新运行五套服务。没有一项可据此认定为行业空白。

| 取证顺序 | 问题 | 要区分的解释与设计影响 |
|---|---|---|
| 先查：谁说的 | SEM-001、SEM-003、SRC-004 | “他说改到乙，我没同意”与“我同意改到乙”对照。查原消息、抽取主体和来源引用；若丢失说话人，不得自动更新默认值。 |
| 先查：何时成立 | TEM-001、TEM-003、CAU-002、CAU-003、UPD-004 | 下月生效、提前取消、旧消息迟到分别查过去和当前；区分提示词理解与持久版本约束。 |
| 先查：谁可使用 | ENT-004、PRI-002、SOC-002、SOC-003 | 代理撤权后复查旧副本；同一通知经两人转述不等于独立授权。分区或多个副本不是证明。 |
| 先查：错误如何传播 | SEC-001、FOR-003、REL-003 | 比较纠正前后、重建后的原文、派生结果和缓存；正常重启不能替代备份恢复。 |
| 部署前：资源与迁移 | CAP-002、CAP-003、REL-002、EXT-002、EXT-003、OPS-003 | 固定负载和租户预算，核对淘汰、限额及导出再导入后的关系和来源；仅有抽象接口不足以证明可迁移。 |
| 部署前：治理 | FOR-004、SEC-002、SEC-004、PRI-003、OPS-001、OPS-004、HCI-002、HCI-003 | 分开查权限职责、数据处理范围、审计与申诉凭据。第三方删除需要下游完成凭据，不能从本地删除推断。 |
| 按场景：行动 | FUT-001、FUT-002 | 区分保存计划、定时触发与执行前再授权，先确认任务系统和记忆接口各负责什么。 |
| 贯穿评测 | SEM-004、EVL-001、EVL-002、EVL-003 | 用措辞、语言和时间变化检查泛化；区分评测工具与产品原生能力，分别记检索、回答、行动和治理结果。 |

先查 15 项不等于开 75 个实验。首个对照优先看 Mem0 的陈述和 EverOS 的所有者副本是否保留转述来源；如固定版源码只展示提示意图，则将模型结果和存储结果分开取证。其余框架按同一问题补证，不以某一家的行为代替其他四家。

## 2026-12-30 · 第 95 条：复审后补全

按顺序完成[责任映射与横向取舍](../../projects-26-message-driven-memory-system/external/comparison.md)、五份报告补项及机制比较。先按本体逐项归类，后补地址排序、交接时点、重算期回退、多人画像读取、合同副本撤回，最后按适用条件和替代办法比较。第 94 条表格保留为补项前快照。未新增实验或确定架构；未核实项不作为产品缺陷，仍缺同条件端到端证据。

## 2026-12-30 · 第 94 条：完整性复审

按[登记册](../../ideas/26-message-driven-memory-system/第二阶段-调研问题登记册.md)检查固定版本报告及配套材料，不重跑实验。**主问题均已有取舍依据，统一验收尚未完成。** “足”指该项材料可解释代表任务，不是产品能力已证；“局部”表示链路或对照有限；“待补”表示缺少可比较的归纳。生命周期看能否追踪步骤，质量看是否实际观察采信与行动。

| 报告 | 背景定位 | 对象 | 责任 | 生命周期 | 覆盖映射 | 质量对照 | 工程代价 | 设计取舍 |
|---|---|---|---|---|---|---|---|---|
| [Mem0 2.2.1](../../projects-26-message-driven-memory-system/external/mem0/report.md) | 足 | 足 | 足 | 足 | 局部 | 局部 | 足 | 足 |
| [MemOS 2.0.33](../../projects-26-message-driven-memory-system/external/memos/report.md) | 足 | 足 | 足 | 足 | 局部 | 局部 | 足 | 足 |
| [Hindsight 1.4.1](../../projects-26-message-driven-memory-system/external/hindsight/report.md) | 足 | 足 | 局部 | 局部 | 待补 | 局部 | 局部 | 足 |
| [EverOS 1.8.0](../../projects-26-message-driven-memory-system/external/everos/report.md) | 局部 | 足 | 局部 | 局部 | 待补 | 局部 | 局部 | 足 |
| [Cognee 1.6.19](../../projects-26-message-driven-memory-system/external/cognee/report.md) | 足 | 足 | 足 | 局部 | 待补 | 局部 | 足 | 足 |

### 代表问题与证据上限

- Mem0（RQ-068）：追加和按 ID 更新足以区分保存事件与修改当前值。回放和模型输出不能证明履约端正确区分本单与下一单；对照表应把预期地址和实取地址分栏。
- MemOS（RQ-063）：初写、精读、Dream 与 PG-26/27 的条件不同，不能拼成 B 即时读到 A 更正的整链。分列同一范围下整理前后可见性，没有配对读取则标未核。
- Hindsight（RQ-065）：共同来源撤回是 PostgreSQL 分支源码推演，融合组件没有执行撤回。补明 bank 范围由谁决定、重算期间谁选择回退，以及直接读事实与 reflect 的服务依赖；不承诺缓存同步失效。
- EverOS（RQ-066）：事件副本不等于个人偏好。甲解析失败、乙有效空结果，均不能证明画像已正确落库。补齐适用用户、事件与画像分别如何被读出、更正后谁负责刷新及模型开销；遵守停止专项实验的决定。
- Cognee（RQ-067）：会话排序、来源路由和合同换版分别有证据，未串成最终采信。三块图遍历与四块独立检索不可算胜率；补明原文、图、会话各自撤回范围，不据此判定专业检索器优劣。

### 进入横向对照前

1. 先补责任映射。Mem0 的 `audit.md` 与 MemOS 的 `audit-74.md` 各列 74 个编号，证据状态不是责任分类。其余三家在各自工程目录 Markdown 中分别仅显式引用 1、1、2 个不同编号，登记册另有 RQ 关联；该数字只反映索引，不是支持项数。优先回填跨会话、跨 Agent、时效与范围、来源撤回、权限、失败恢复，分开记录原生、配置或外部、调用方、非目标与未核实。
2. 再补上面指出的角色、生命周期和工程说明。以现有证据为限，标出实际观察停在回执、落库、召回、采信还是行动。统一地址案例是验收预期，不是五组同条件成绩。
3. 上述材料足以支持机制比较时停止。只有在决定承诺即时交接、撤回时限或部署图服务时，才另议对应的最小验证；不以跑满 74 项或生产压测为前提。

## 既往交接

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
