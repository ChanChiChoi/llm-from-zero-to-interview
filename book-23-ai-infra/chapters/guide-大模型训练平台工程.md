# 第三章：大模型训练平台工程

训练平台要把一次实验变成可提交、可调度、可观察、可恢复、可审计的工作负载。平台不替代训练框架；它为用户、调度器、分布式执行、数据和产物定义稳定的状态与版本契约。本章按一次任务的生命周期组织这些机制。

## 3.1 核心对象：Job、Attempt 与产物

Job 表达用户要运行的逻辑训练任务；Attempt 表达一次具体资源分配与进程执行；Checkpoint、Evaluation、ModelArtifact 和 AuditEvent 各自有独立的状态。某次 attempt 失败，不自动意味着已有 checkpoint 无效；训练进程退出成功，也不代表评估通过或模型已获发布许可。

训练任务 API 至少需要 owner/tenant、代码引用、数据集 manifest、镜像 digest、配置、资源规格、并行策略、启动命令、checkpoint policy、权限和产物引用。API 返回稳定的 run/job id、状态查询方式与产物预期，而不只是一个 shell 进程号。

## 3.2 状态机与事件记录

任务状态可以概括为：

~~~text
SUBMITTED -> VALIDATING -> QUEUED -> ALLOCATING -> RUNNING
RUNNING -> SUCCEEDED
RUNNING -> FAILED -> RETRYING -> QUEUED
RUNNING -> PREEMPTED -> RESTORING -> RUNNING
任意可取消状态 -> CANCELED
~~~

每次状态转移记录时间、actor、reason、policy revision 和相关资源。Job、Attempt、Checkpoint、Evaluation 与 Artifact 分别维护状态，避免一个 running/failed 字段覆盖真实生命周期。

## 3.3 冻结一次可复现 run 的输入

一个训练 run 的有效输入至少包含代码、数据快照、模型与 tokenizer、镜像和依赖、训练配置、资源拓扑、随机状态和评估定义。引用用 commit、digest、manifest 或不可变 revision 固定；latest 一类别名只适合作为用户界面入口，执行面必须解析成确定版本。

最小 manifest 可以列出：

| 类别 | 记录内容 |
| --- | --- |
| 代码与环境 | commit、镜像 digest、依赖锁、启动器版本 |
| 数据与模型 | dataset manifest/checksum、base model、tokenizer/config revision |
| 执行 | GPU 型号/数量、节点拓扑、并行配置、随机种子 |
| 恢复与评估 | checkpoint policy、数据游标语义、evaluation suite/revision |
| 产物 | checkpoint、日志、metrics、评估报告和权限域 |

## 3.4 资源申请、配额和准入

资源请求不只是 GPU 卡数，还包括型号、显存、节点拓扑、CPU、主机内存、临时盘、网络、数据亲和性、墙钟上限和可抢占性。准入要校验容量、租户 quota、优先级、权限、镜像与数据能否访问，以及拓扑是否满足分布式通信需求。

排队与拒绝都应记录请求资源、可用资源快照、策略版本和拒绝原因。这样可以区分 GPU 不足、拓扑不符、配额限制、镜像拉取失败和数据准备滞后。

## 3.5 分布式启动：确认每个 rank 都在执行

launcher 为各 worker 配置一致的 world size、rank、master address、网络和运行环境，并将单个 rank 的错误传播为整个 attempt 的状态变化。启动验收要检查设备映射、软件版本、进程数、心跳、通信初始化、数据 shard 和日志路径。

只看 rank 0 或进程存活不足以证明训练正常。平台还需关联 step/token 进度、输入等待、通信异常、loss/梯度异常与节点事件。故障后按整个分布式任务的恢复协议清理或重建资源。

## 3.6 Checkpoint 是带提交状态的恢复协议

恢复所需状态可能包括模型、optimizer、scheduler、scaler、随机数、数据位置与并行状态；具体集合取决于训练框架、优化器和要求的复现语义。保存的完整文件不能只凭路径或进程日志判定有效，必须有 manifest、分片校验和完成标记。

基本提交流程是：

~~~text
写临时分片 -> staging/同步完成 -> 校验分片与 manifest
            -> 提交完成标记 -> 允许读取恢复
~~~

若训练进度为 $s$、最近完整 checkpoint 为 $c$，故障后可能需要重算的窗口为 $s-c$。更频繁保存降低该窗口，但会增加存储写入和训练停顿；异步保存也需要等待其完成事件，不能把尚在 staging 的状态当成恢复点。

PyTorch Distributed Checkpoint 提供多 rank 保存/加载接口，并描述了加载时重分片能力；API 和状态转换依 PyTorch 版本及所用并行策略而定。[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

## 3.7 故障分类、重试和幂等性

节点驱逐、临时网络故障和短时存储错误可能值得重试；坏数据、确定性配置错误、权限拒绝和稳定复现的 NaN 通常需要失败并暴露原因。重试策略要有分类、上限、退避、成本记录和 attempt 独立产物。

Kubernetes Job 控制器可能在同一任务的 pod 重新创建时再次启动程序，文档也明确允许单并发单完成 Job 偶尔重复启动同一程序。因此执行代码和外部副作用要容忍重复；训练平台还要阻止失败 attempt 覆盖已提交 artifact。[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)

写入 checkpoint、指标、模型注册或实验结果时使用临时位置和原子发布标记。取消与重试前确认上次执行是否已完成对应提交。

## 3.8 日志、指标与实验结果

运行观测按控制面、数据面与执行面分组：

| 平面 | 示例 |
| --- | --- |
| 控制面 | queue wait、准入、配额、抢占与状态转移 |
| 数据面 | 数据读取吞吐、缓存、解码等待、数据校验和 checkpoint I/O |
| 执行面 | step time、有效 tokens/s、GPU 活动、通信等待、rank 偏差 |
| 质量与恢复 | loss/gradient、评估切片、恢复成功率、重算窗口 |

将 run、attempt、rank、dataset、checkpoint 和评估版本关联起来。指标用于趋势和聚合，样本/日志用于诊断；高敏感内容放在受控存储中，设置权限和保留周期。

## 3.9 权限与租户隔离

分别授权任务提交、资源使用、数据读取、日志访问、checkpoint 读取、模型注册和取消他人任务。任务 API 权限不能默认继承为整个对象存储、日志系统或容器缓存的读权限。

身份与权限随数据、worker、checkpoint 和人工排障请求传递。记录 actor、resource、action、decision、reason 和 request id；管理员 break-glass 操作也要留下审计。共享镜像或缓存须限定可信写入者和租户内容边界。

## 3.10 Worked example：step 已完成，checkpoint 还未提交

假设训练 worker 已报告 step 20K，最近完整 checkpoint 是 step 18K 的版本。若 worker 此时失效，控制面应恢复到 18K，并记录 2K step 的重算窗口；不能仅按日志中最后 step 假装从 20K 继续。

如果 step 18K 的 manifest 或任一 shard 校验失败，任务应进入明确的 artifact/checkpoint 错误状态并停止重复读取。恢复后再比较数据游标、随机状态、loss 与评估结果，确认平台恢复的是完整实验状态，而非只把进程重新拉起。

## 3.11 最小验收与面试复习

通过固定 run 验证新节点启动、rank 故障、节点抢占、部分 checkpoint 写入、对象存储短时失败、数据 manifest 不存在、用户取消、评估失败、模型注册失败和权限拒绝。每种路径检查最终状态、资源释放、重试决策、最近完整恢复点、租户隔离和产物可追溯。

面试回答可按“任务对象与状态—不可变输入—资源准入—分布式启动—恢复协议—故障分类—安全审计—评估和发布”展开。练习：设计一个多机任务的 attempt 状态；计算 checkpoint 重算窗口；说明哪些故障不该自动重试；从生产模型追溯到 dataset manifest 和评估报告。

## 3.12 来源与实现边界

- [Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)说明 Job/pod 重试与故障策略；它不能代替分布式训练框架的状态与 artifact 协议。
- [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)说明 PyTorch 当前分布式保存、加载与 resharding 能力；不代表所有策略和框架都支持同一恢复语义。
- [OpenLineage Object Model](https://openlineage.io/docs/spec/object-model/)将 Job、Run、Dataset 及其事件/元数据区分，可用作血缘实体建模参考，并非训练平台唯一 schema。

官方 API 随版本更新。平台最终验收必须使用目标框架、launcher、对象存储和调度器的实际版本演练。章节职责见本册[第16–25章](../目录.md)。

## 本章面试题

**Q1：训练平台的核心对象 Job、Attempt 与产物是什么关系？**
回答要点：Job 是用户提交的目标/配置/资源/版本/产物契约；Attempt 是一次执行尝试（可能重试/抢占/换节点/不同时间/状态/日志/checkpoint）；产物（checkpoint/模型/报告）由 attempt 产生并归属 job/run 版本。分离便于幂等/恢复/审计/不把重试当新作业。

**Q2：训练状态机与事件记录怎样设计？**
回答要点：状态含提交/排队/准入/启动/初始化/运行/checkpoint/暂停/抢占/重试/恢复/完成/失败/取消；事件记录时间/原因/操作者/资源/版本/引用/幂等；转换原子/可重放/不能跳状态/未知处理；状态机保护并发/取消/重复/孤儿；查询/告警/审计基于事件。

**Q3：怎样冻结一次可复现 run 的输入？**
回答要点：代码 revision/镜像 digest/依赖/环境/配置/超参/数据版本/样本/预处理/随机种子/启动命令/硬件/拓扑/并行/精度/工具/权限；生成不可变 manifest/ID，恢复/重跑/对比引用同一 manifest，变更生成新 run/diff；只存脚本/参数不够。

**Q4：资源申请、配额和准入怎样设计？**
回答要点：用户/租户/队列/项目/优先级、GPU 类型/数/显存/拓扑/CPU/内存/存储/时长/预算；配额/公平/预留/抢占；准入校验配置/镜像/数据/资源/权限/预算，失败早反馈；避免超额/碎片/滥用；请求/批准/原因可审计。

**Q5：分布式启动怎样确认每个 rank 都在执行？**
回答要点：启动器/进程/rank/world size/master/地址/端口/环境/设备/驱动/NCCL/网络/心跳/首步/通信测试；日志/退出码/信号/超时/重试；确认所有 rank 到达/集合通信/数据/checkpoint；单独进程起来了不代表初始化/通信/训练正常。

**Q6：Checkpoint 为什么是带提交状态的恢复协议？**
回答要点：写入多个分片/元数据/权重/优化器/调度/数据游标/RNG；文件存在/大小不够，需 manifest/完成标记/校验/原子提交、版本/拓扑/一致性、保留/清理、加载验证/恢复演练；异步写入/部分写/旧版本/失败需处理；不是保存一个目录。

**Q7：故障分类、重试和幂等性怎样配合？**
回答要点：区分节点/GPU/网络/存储/数据/代码/配置/权限/OOM/抢占/瞬态；重试仅用于可恢复且幂等/有 checkpoint，退避/次数/预算/隔离坏节点/cleanup/防重复写/端口/锁；未知副作用查询/人工；失败原因/attempt/损失/告警/复盘。

**Q8：日志、指标与实验结果怎样服务训练平台？**
回答要点：作业/rank/step/GPU/显存/吞吐/通信/数据/checkpoint/重试/事件/日志/trace；关联 run/attempt/配置/数据/模型版本；区分平台观测（健康/调度/资源）和实验指标（loss/评估/超参）但共用 ID/权限/保留；告警/面板/查询/审计/成本。

**Q9：权限与租户隔离在训练平台中要覆盖什么？**
回答要点：用户/服务/作业身份/角色/RBAC/ABAC/审批/最小权限/短期凭据；租户/项目/namespace/资源/配额/网络/存储/数据/模型/checkpoint/日志/Secret/镜像/构建/审计；提交/取消/读取/下载/删除/克隆/发布；跨租户/越权/泄露/滥用测试。

**Q10：Worked example: step 已完成但 checkpoint 未提交时故障怎么办？**
回答要点：确认最后完整已提交 checkpoint/step/数据游标/优化器/RNG/attempt；未提交分片/临时文件/损坏隔离不加载；从上一个完整点恢复，校验一致性/数据不重复/学习率/拓扑；记录损失/步数/恢复时间/原因；防恢复器把半成品当完整；复盘 checkpoint 提交/异步/频率。
