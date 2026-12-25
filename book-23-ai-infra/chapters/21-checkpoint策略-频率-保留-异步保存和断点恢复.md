# 第 21 章：Checkpoint 策略：频率、保留、异步保存和断点恢复

上一章说过，训练平台会记录 step、worker、事件和运行指标。本章进一步看这些信息怎样与 checkpoint 配合。假设两节点任务正在训练，最近一个完整 checkpoint 在 step 10,000；step 11,000 的新 checkpoint 仍在写入时，调度器发来终止请求。团队能否说“可以从 step 11,000 恢复”？要先确认它是否写完、所有分片是否齐全、平台是否把它登记为可恢复版本。

本章用这类任务讲保存、保留和恢复。不同训练框架和存储后端的 API 可能不同；下面的 step 数和时间只作教学示例，不是统一的 checkpoint 频率建议。

## 21.0 Checkpoint 要服务哪些目标

团队常把“checkpoint”当成一个词使用，实际可能在说不同对象：

| 用途 | 要拿它做什么 | 保存和验证重点 |
| --- | --- | --- |
| 继续训练（resume） | 进程中断后从已有进度继续 | 除模型参数外，可能还需要 optimizer、scheduler、随机状态、训练步数和数据位置 |
| 评估（evaluation） | 对某个训练阶段的模型跑验证集 | 明确权重版本、tokenizer、评估数据和评估配置 |
| 发布/导出（release/export） | 生成给推理服务或模型仓库使用的模型 | 记录来源权重、转换工具、模型配置、tokenizer、量化参数和评估结果 |
| 回滚/分析 | 比较不同阶段的模型表现 | 保留有分析或业务价值的里程碑及其来源 |

可恢复训练状态、评估权重和发布产物可以相互转换或引用，但不要假设它们是同一套文件。比如只有权重的发布包可能够服务加载，却没有 optimizer 和数据游标，不能据此宣称可以从原训练过程准确续跑。

## 21.1 可恢复状态与模型产物

继续训练时，先问“这项任务要恢复到什么程度”。只加载模型参数，可能适合以已有模型启动新任务；接着原任务训练，则通常还要恢复 optimizer、scheduler、精度相关状态、训练 step、随机数状态、数据 sampler/cursor，以及框架要求的并行元数据。具体字段取决于训练代码和 checkpoint 格式。

PyTorch Distributed Checkpoint（DCP）可以由多个 rank 并行写入和读取分片状态；它的教程展示了在不同 worker 数量下加载，以及加载前由目标模型提供分片信息。PyTorch 2.15 文档也提醒，DCP 保存的 `state_dict` 不保证跨 PyTorch 版本向后兼容。因此，“DCP 支持重分片”不等于“任意 checkpoint、任意模型和任意版本都能恢复”。[PyTorch Distributed Checkpoint 2.15](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) [DCP 入门教程](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)

DeepSpeed 也要区分训练恢复和权重导出。DeepSpeed 的常规 checkpoint 保存/加载面向训练状态；ZeRO checkpoint 还能转换成普通模型 `state_dict`，用于在 DeepSpeed 之外加载或分享，但转换可能需要额外 CPU 内存。这个权重转换结果不能自动代替完整 resume 状态。[DeepSpeed Model Checkpointing](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)

还要辨清名字相同但目的不同的“checkpoint”：PyTorch 的 activation checkpointing 会在反向传播时重新计算部分前向过程，以计算时间换取较少的显存占用；它不是把训练状态保存到持久存储，无法替代中断恢复用的 checkpoint。[PyTorch Activation Checkpointing](https://docs.pytorch.org/docs/2.15/checkpoint.html)

## 21.2 保存触发与恢复目标

checkpoint 可以按训练 step、经过时间、评估里程碑、阶段切换或终止请求触发。选择触发方式时，先看实际训练运行：step 耗时是否稳定？长评估会不会让两个 step 触发点相隔很久？异步上传会不会累积多个未完成请求？

要区分两个“间隔”：配置里写的保存间隔，以及故障时最近一个 **已提交（committed）** checkpoint 到当前进度的差距。沿用开篇例子，step 10,000 已提交，step 11,000 仍在上传，进程在 step 11,300 被终止。此时如果平台尚未验证和登记 step 11,000，恢复端就不能把它当作可靠版本；真正可选的可能仍是 step 10,000。

RPO 可以按最多回退多少 step/token 来表达，也可以按可接受的训练时间损失来表达。它们不是恒等关系：吞吐变化时，回退相同步数代表的时间不同。实际损失要从故障时的训练进度，减去最近可用的已提交版本来判断；不能只把配置间隔当成实际恢复点。

RTO 是从任务故障到训练再次有效推进所需的时间。它包含找到 checkpoint、申请资源、读取分片、检查格式和拓扑、初始化模型以及完成恢复后第一个有效训练 step。要知道这些环节到底花多久，应做恢复演练并记录真实耗时。

保存频率要结合任务能接受的进度损失、同步停顿或异步后台占用、存储成本和故障/抢占情况来调。不要给所有任务指定一个固定最优间隔。

## 21.3 同步保存与异步保存

可以把一次分布式 checkpoint 保存想成“在某个一致的 step 把训练状态封存起来，再把它送到持久存储”。这中间至少有三个阶段：

1. **形成一致快照**：确认要保存的模型和训练状态对应同一个进度边界。
2. **staging（暂存）**：把待写数据整理或复制到保存路径使用的缓冲区。
3. **upload/写入**：将数据和分片实际持久化到存储后端。

**同步保存**会在必要工作完成前暂停训练推进。行为比较直观，但暂停时间可能来自状态整理、GPU 到 CPU 拷贝、序列化、元数据处理和存储写入。

**异步保存**尝试将其中一部分工作和训练计算重叠，但不代表“保存不占资源，也不可能阻塞”。以 PyTorch DCP 2.15 为例，`async_save` 的磁盘写入是异步的；普通 staging 中的 GPU 到 CPU 拷贝仍可能阻塞训练线程。PyTorch 2.9 引入 `DefaultStager` 后，可以把状态字典构造和 D2H 拷贝放到后台线程；这能减少主线程停顿，但会占用 CPU。它的 `staging_completion` 和 `upload_completion` 分别表示暂存与上传阶段完成，不能互相替代。[PyTorch Asynchronous Saving with DCP](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

实际接入异步 API 时要守住两个边界：

- 若后台 staging 还在读取模型状态，训练代码就不能先把同一份状态改掉。PyTorch 教程示例在更新 optimizer 前等待 staging 完成。
- staging 完成只表示待写状态已安全暂存，不表示对象已经全部写入、校验和发布。要等 upload 完成并完成平台的完整性提交，才可以把它作为恢复候选。

同时要限制未完成请求和缓冲区数量。若训练每隔一小段就发起保存，而后台上传一直赶不上，CPU 内存、固定缓冲区和网络流量都会持续增加；还要明确失败 future 如何上报、未完整写入的对象如何清理。

## 21.4 分片保存与完整提交

大模型 checkpoint 常由多个 worker/rank 写出多个分片。某一个目录存在，或部分 rank 已经完成，都不能证明整个版本能恢复。

平台可以为一个 checkpoint ID 记录：训练 step/token、模型和训练配置引用、框架/格式版本、原并行布局、分片清单、各分片校验结果、保存和上传状态，以及创建它的 attempt。需要哪些元数据由具体框架和格式决定，这里不是跨框架强制字段清单。

恢复侧只应看到完整提交的版本。一个实用流程是先写入临时分片和元数据；确认所有所需分片存在并通过适用校验后，再创建一个可查询的 manifest 或 commit 记录。失败写入要标记为 incomplete/failed，不能被 `latest` 解析成恢复目标；清理任务还要能识别它们。

对象存储、文件系统和框架 writer 对目录、rename、版本和并发写入的行为可能不同。提交协议要按实际后端来实现，不要假设跨多个分片有通用原子事务，也不要仅凭上传请求已经返回来认定 checkpoint 可用。

## 21.5 拓扑变化、格式迁移与兼容性

恢复时如果 GPU 数量、rank 数、并行度或软件版本变化，首先看 checkpoint 格式是否支持目标变化，以及目标模型能否提供正确的状态布局。

PyTorch DCP 对受支持的 state dict 提供加载时重分片能力；加载前需要构建目标状态并提供它的分片信息，保存版本也不保证跨 PyTorch 版本向后兼容。平台因此要核对框架版本、模型状态结构和实际并行配置，不能只在任务 UI 上把 GPU 数改掉就认为 resume 兼容。[PyTorch DCP 2.15](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)

DeepSpeed 目前提供 Universal Checkpointing 的特定转换路径。官方流程是先保存常规 DeepSpeed ZeRO checkpoint，再转换成 Universal 格式，之后启用对应加载选项恢复。该路径有具体模型和拓扑要求；例如当前 AutoEP 文档要求目标模型参数名与形状匹配，并只支持文档列出的数据并行规模和相关 AutoEP 布局变化。它不负责把任意模型家族的参数名或架构自动翻译成另一模型。[DeepSpeed Universal Checkpointing](https://www.deepspeed.ai/tutorials/universal-checkpointing/)

平台应把恢复决策做成可解释的结果：

| 结果 | 含义 | 需要留下什么 |
| --- | --- | --- |
| 直接恢复 | 当前代码、拓扑和格式可读取该版本 | checkpoint ID、目标配置和加载结果 |
| 转换后恢复 | 有明确的转换/reshard 步骤 | 工具及版本、输入/输出版本、转换状态和资源耗时 |
| 不兼容 | 缺状态、格式不支持或模型结构不匹配 | 冲突字段、缺少的分片/状态和拒绝原因 |

## 21.6 保留与生命周期策略

保留策略按用途区分对象：

- 最近可用的 resume checkpoint，用来应对短期故障或抢占；
- 训练里程碑或重要评估关联权重，用来比较结果；
- 被选作发布来源的权重或导出包；
- 尚未提交、失败或等待清理的临时分片。

只保留一个名为 `latest` 的对象可能失去上一份可恢复版本；永久保留每一次保存又会让容量和索引成本持续增长。各团队应按恢复目标、任务价值、业务复查和成本决定保留方式，不照抄一个全平台固定数量或固定天数。

如果使用 Amazon S3，要特别检查 bucket 是否开启版本控制。非版本化 bucket 的 `Expiration` 可以永久删除对象；版本化 bucket 的 `Expiration` 通常只在当前版本前加 delete marker，旧版本仍作为 noncurrent version 保留，需要另外配置 noncurrent version expiration。Lifecycle expiration 也不会自动清理未完成的 multipart upload，相关后端需要独立的清理动作。[Amazon S3 Lifecycle Configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)

清理规则先在测试前缀或测试 bucket 验证删除行为、版本保留和恢复入口，再用于正式 checkpoint 路径；对象一旦被永久删除，就不能靠训练平台界面重新构造。

## 21.7 与抢占和终止流程联动

Kubernetes 调度器抢占低优先级 Pod 时，会让 victim Pod 获得配置的 graceful termination period；当前官方文档默认示例为 30 秒。期限内未退出的 Pod 会被强制终止。这个过程不是训练专用 checkpoint 协议，也不保证后台上传能在该窗口结束前完成。[Kubernetes Pod Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/)

容器的 `PreStop` hook 时间也算在同一个 termination grace period 里；hook 结束后容器才收到 TERM 信号，若总时间超过期限，仍会被强制终止。Kubernetes 文档说明 hook 可能被重复调用，因此 hook 需要能安全重复执行。即使写了“收到终止时保存”的 hook，也应把它当作一次尽力收尾，不能替代定期提交 checkpoint。[Kubernetes Container Lifecycle Hooks](https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/) [Pod Termination](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/)

平台需要把训练框架处理终止、checkpoint 暂存、上传完成和强制退出的时间记录在同一条任务时间线上。收到终止请求后可以启动一次额外保存，但只有它完成提交并通过验证后，才能成为新的恢复点。若宽限时间太短，就应使用最近已提交版本并接受相应进度损失。

## 21.8 评估、导出和恢复演练

评估任务要引用明确的权重版本、数据版本和评估配置，并把结果关联回 checkpoint ID。评估失败通常只说明评估流程失败，平台应单独记录，不能默认把训练本身改为失败。

发布导出要记录来源 checkpoint、转换工具及版本、转换参数、最终文件校验和评估结果。发布产物可能只含推理所需权重和配置；需要继续训练时，应使用完整训练状态或经过验证的迁移流程。

保存成功是一个写入结论；恢复成功需要从目标运行环境实际读回状态。恢复演练至少应验证：

1. 能按 ID 找到所有分片和必要元数据，并通过格式/完整性检查。
2. 目标拓扑能加载对应状态；需要转换时，转换输出也能加载。
3. step、optimizer/scheduler 和应用负责保存的数据位置符合预期。
4. 恢复后能完成一个有效训练 step，并确认进度没有重置或重复消费数据。
5. 记录从资源申请到首个有效 step 的耗时，以及不支持的状态和转换边界。

分别演练完整训练恢复、仅模型权重评估加载和发布模型加载，才能知道不同用途是否真的可用。

## 21.9 运行监控与失败定位

平台可在每个 checkpoint ID 下记录阶段和结果：

| 观察项 | 排查时能回答什么 |
| --- | --- |
| 快照开始、staging 完成、上传完成、校验、commit 时间 | 训练停顿发生在哪一段？ |
| 已完成与缺失分片、大小、校验结果 | 这个版本是否完整？ |
| 未完成保存请求和缓冲区占用 | 后台是否积压，异步队列是否赶不上？ |
| 最近已提交版本的 step/token 与当前进度 | 实际可能回退到哪里？ |
| 加载、转换、初始化和首个训练 step 用时 | 真实恢复时间是多少？ |
| 失败清理和生命周期删除事件 | 临时对象为什么还留着，旧版本是否被删？ |

“距上次保存多久”不能独立作为全平台告警。只有任务仍在推进、保存策略适用且后台队列正常时，这个时间差才说明恢复风险；更直接的依据是当前进度、最近 committed checkpoint 的进度以及未完成保存状态。

## 21.10 从保存到恢复的流程

沿用两节点训练任务，一次保存到恢复可以按以下交接来做：

| 阶段 | 训练框架/平台动作 | 这一步完成的证据 |
| --- | --- | --- |
| 1. 触发 | step、时间、里程碑或终止请求触发保存 | 触发原因和对应训练进度 |
| 2. 捕获 | 在一致状态边界收集模型及目标 resume 状态 | checkpoint ID 和 snapshot 对应的 step/token |
| 3. 暂存 | 各 rank 按框架要求完成 staging | staging 已完成；源状态可以安全继续修改 |
| 4. 写入 | 持久化所有分片和元数据 | upload/写入完成、失败分片列表为空 |
| 5. 提交 | 校验所需内容并登记完整版本 | manifest/commit 状态可供恢复端查询 |
| 6. 选择恢复点 | 新 attempt 按策略选择已提交版本 | 源 checkpoint ID、拓扑/格式兼容结果 |
| 7. 加载和验证 | 加载状态，执行需要的转换，再继续训练 | 状态加载结果、恢复后首个有效 step 和用时 |

这条流程里的“已暂存”“已上传”和“已提交”是三个不同证据。界面和 API 要明确显示所处阶段，避免把正在上传的目录误报成可恢复版本。

## 21.11 常见问题

| 现象 | 先查什么 | 常见边界 |
| --- | --- | --- |
| 有 checkpoint 路径，但恢复端找不到 | commit 状态、manifest、分片清单和权限 | 路径存在不等于所有 rank 分片都已提交 |
| 异步保存期间主机内存上升 | staging buffer、后台 CPU 线程和未完成请求数 | 异步上传仍可能同步 staging，或后台 staging 抢占 CPU |
| 抢占后回退超过配置间隔 | 最近 committed step/token、pending upload 和终止时间线 | 触发间隔不是持久化提交保证 |
| 4 卡能加载权重，训练却无法续跑 | optimizer/scheduler、RNG、data cursor 和目标并行布局 | 权重加载成功可能只够初始化新任务 |
| DeepSpeed checkpoint 只能导出权重，不能在原处继续 | 保存格式、ZeRO 状态及实际调用的导出/恢复 API | ZeRO 权重整合不是完整训练状态 resume |
| S3 使用了 lifecycle，却仍占用旧版本空间 | bucket versioning、current/noncurrent version 规则和未完成 multipart upload | 版本化桶的当前对象过期不等于旧版本已永久删除 |

## 21.12 面试回答结构

面试官问“怎样设计大模型训练的 checkpoint 策略”，可以这样回答：

> 我先区分继续训练、评估和发布三种用途。继续训练通常要保存模型以外的 optimizer、scheduler、训练进度、随机状态和数据位置；评估权重和发布产物可以更精简，但必须能追溯来源。具体状态由框架和 checkpoint 格式决定。
>
> 保存流程我会拆成一致快照、staging、各 rank 分片持久化、校验和 commit。异步能把部分复制/写入与训练重叠，但仍占 CPU、内存和网络；staging 完成不等于上传完成，上传完成也要经过平台提交后才作为恢复候选。保存策略要看任务允许损失多少 step/token，以及真实的保存耗时和恢复演练结果。
>
> 遇到抢占时，Kubernetes 只提供有限的终止宽限期，并不保证 checkpoint 一定上传成功，所以周期提交仍是基线。恢复时我会按目标拓扑检查格式和状态；DCP 或 DeepSpeed Universal Checkpointing 支持的转换都有各自格式和模型边界，不能推广为任意 checkpoint 都能换卡续跑。最后按用途设置保留和删除规则，避免 `latest` 成为唯一副本，也避免无限保留带来成本。

回答后可以用 step 10,000 已提交、step 11,000 尚未完成上传的抢占例子，说明配置中的保存间隔和真正可恢复进度为什么可能不同。

## 21.13 练习

1. 一项长任务同时有“每若干 step 保存”和“收到终止请求时额外保存”。画出训练状态捕获、staging、上传和 commit 的时间线，指出哪一步失败会让新版本暂不可恢复。
2. 对比一份完整 resume checkpoint、一份评估权重和一份发布产物，列出各自要保存和校验的内容。
3. PyTorch DCP 使用异步 staging 时，说明为什么要等 `staging_completion`，以及为什么还要等 `upload_completion` 并经过平台 commit。
4. 某任务被抢占时剩余 20 秒宽限期，最近已提交 checkpoint 比当前进度落后较多。提出可操作的恢复方案，并说明没有证据保证的部分。
5. 给 DeepSpeed 训练任务设计一个权重导出流程和一个 Universal Checkpointing 恢复流程，说明两个流程分别解决什么问题、需要什么版本/布局校验。
6. 一个开启版本控制的 S3 bucket 设置了当前版本过期。列出还需要检查的非当前版本和未完成上传清理规则。

## 21.14 本章小结

Checkpoint 先按用途分为训练恢复状态、评估权重和发布/导出产物。保存触发间隔不等于实际恢复点；故障时能用的是最近完整提交并通过验证的版本。

异步保存要分清一致状态捕获、staging、上传、校验和 commit，并限制未完成请求带来的资源占用。拓扑变化和版本迁移取决于框架及格式；Kubernetes 终止宽限期不能保证保存成功。按用途演练恢复并制定对象保留/删除规则，才能知道 checkpoint 在真实故障中是否有用。下一章将讨论训练过程中的节点、通信和 OOM 故障。

## 本章面试题

**Q1：Checkpoint 策略由哪些决策组成？**
回答要点：保存什么（权重/优化器/调度/数据游标/RNG/并行/配置）、频率/触发（时间/step/事件）、同步或异步、保存位置/分层、保留/清理/归档、校验/恢复流程和权限/成本；目标是在可接受损失/恢复时间下减少训练开销和存储。

**Q2：如何选择 checkpoint 频率与触发方式？**
回答要点：按失败率/任务时长、重算损失、写入时间/带宽/存储、可抢占性/节点稳定性动态权衡；固定间隔简单，但故障/抢占前/关键里程碑事件保存更划算；过密阻塞/占空间，过疏损失大。

**Q3：异步保存怎样减少训练停顿，风险在哪里？**
回答要点：训练继续同时后台拷贝/写入持久存储，降低阻塞；但需处理内存/显存快照一致性、写入完成/失败、并发训练步改变权重、版本/分片/提交标记和恢复时只能选完整已提交版本。实现复杂，不能只另起线程写。

**Q4：Checkpoint 保留/清理策略怎样设计？**
回答要点：保留最近 N/多个历史/里程碑/发布/回滚/审计版本，按时间/数量/大小/重要性/合规策略清理；删除前确认恢复点/审计/依赖、软删除/回收、生命周期；防误删唯一可恢复点和磁盘爆。

**Q5：断点恢复如何保证步数、数据与优化器一致？**
回答要点：保存/恢复 global step/epoch、数据 sampler/游标/分片/顺序、RNG、学习率/优化器/动量/AMP scaler、模型参数/缓冲/并行元数据和配置；恢复后校验/对比继续训练，防止重复样本/漂移/学习率跳变。

**Q6：分片/并行拓扑变化时 checkpoint 怎么恢复？**
回答要点：需要支持 reshard/迁移（FSDP/ZeRO/Megatron/DeepSpeed 等分片格式/优化器状态/张量布局），或保持原拓扑；注意参数/优化器分片映射、通信/显存、全局 batch/学习率和 rank 数变化。不能假设改卡数可直接加载。

**Q7：怎样验证 checkpoint 可恢复且未损坏？**
回答要点：写入原子/临时+rename/manifest、分片/哈希/大小/完成标记；恢复时校验/加载各组件并跑短训练/评估对比，检查 loss/step/数据/优化器/指标一致；定期恢复演练，而不等故障时第一次试。

**Q8：Checkpoint 与训练容错/抢占/重试怎样联动？**
回答要点：收到抢占/失败信号先保存或标记可恢复点、带 attempt/时间/原因；重试从最近完整点恢复，处理重复执行/幂等/数据游标/外部副作用（如模型写/评估）；记录抢占/重试损失/恢复时间。

**Q9：Checkpoint 存储/成本/权限问题有哪些？**
回答要点：权重/优化器/多副本/版本/保留占用巨大，共享/对象存储写带宽/请求/分层成本；需压缩/去重/增量/归档/生命周期；访问控制/加密/签名/租户隔离/许可/删除合规；恢复/复制延迟影响可用性。

**Q10：面试中怎样设计一个 checkpoint 方案？**
回答要点：给定任务时长/规模/故障/抢占/恢复目标/硬件/存储→定内容/格式/分片→频率/触发/同步异步/分层→保留/清理/校验→恢复流程/拓扑兼容/演练→监控/成本/安全；说明失败点（写入中断/部分分片/拓扑变化）和回退。
