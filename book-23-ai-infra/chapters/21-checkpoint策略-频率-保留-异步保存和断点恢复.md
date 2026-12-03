
# 第 21 章 Checkpoint 策略：频率、保留、异步保存和断点恢复

第 10 章介绍了 checkpoint 的存储、加载和生命周期，本章从训练平台角度讨论什么时候保存、保留哪些状态、异步保存怎样提交，以及失败或抢占后从哪里恢复。

Checkpoint 是训练状态和模型产物之间的连接点，但不同用途所需数据不同。策略应先明确目标，再结合框架和存储实现验证。

## 21.0 Checkpoint 要服务哪些目标

Checkpoint 常用于：

- **resume**：从中断点继续训练，通常需要训练状态；
- **evaluation**：提供特定模型权重和评估配置；
- **export/release**：把训练中的权重转换成可发布、可部署的模型产物；
- **rollback/analysis**：保存里程碑或异常前后的权重供比较。

这些用途的文件组成、兼容性和保留期限并不相同。将它们统一叫作“checkpoint”容易导致保存状态缺失或存储冗余。

## 21.1 可恢复状态与模型产物

恢复训练需要什么，取决于训练框架和 resume 目标。常见的可选状态包括模型参数、optimizer、scheduler、随机数状态、数据 sampler/cursor、训练步数、并行元数据和最终配置引用。仅保存模型权重可能适合评估或微调初始化，但不一定能精确续跑原训练。

分布式框架的 checkpoint API 可能按 rank 写入分片状态。PyTorch Distributed Checkpoint 支持多 rank 并行读写和 load-time resharding，但其文档不保证不同 PyTorch 版本之间保存的 state_dict 向后兼容；必须按目标框架和版本测试恢复路径。（见 [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)）

DeepSpeed 的 ZeRO checkpoint 也有格式和分片语义。将 ZeRO 状态整合成普通 `state_dict` 是一种导出/转换流程，不等价于保留所有 optimizer 和训练进度状态的 resume checkpoint；整合过程还可能需要大量 CPU 内存。（见 [DeepSpeed Model Checkpointing](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html)）

评估权重和发布产物可从训练状态转换而来。发布包可能包含 tokenizer、模型配置、量化参数和评估证据；这些内容应与来源 checkpoint 关联，但不应让“可部署”被误解成“可完整续训”。

## 21.2 保存触发与恢复目标

保存触发可以由 step、经过时间、评估里程碑、训练阶段切换或终止信号驱动。单一规则不适用于所有任务：step 耗时会变化，长时间评估可能改变 wall-clock 间隔，异步保存也可能形成待完成队列。

RPO 可以用训练进度表达，例如最多回退多少 step 或 token，也可以用时间表达。两者并非恒等：如果吞吐变化，同样的 step 回退对应的时间会不同。实际损失应按故障时最新的**已提交** checkpoint 和当前进度计算，而不能只看配置的保存间隔。

RTO 取决于读取速度、分片数量、初始化、数据恢复和运行拓扑。保存频率要结合任务容忍的进度损失、checkpoint 体积、保存/加载耗时、故障概率和存储资源，通过实际作业数据与恢复演练来调整。

## 21.3 同步保存与异步保存

**同步保存**在一致状态边界生成 checkpoint，并等待必要写入完成后继续训练。它实现直接，但会造成可见停顿；停顿来自状态复制、设备到主机传输、序列化、元数据操作和存储写入。

**异步保存**尝试将部分 staging 或持久化工作与训练计算重叠。它不等于“训练完全不受影响”。以 PyTorch DCP 为例，`async_save` 将状态先 staging 到缓冲区（默认 CPU 内存）后再异步写出；staging 本身、CPU 内存占用和额外线程可能影响训练。其 Future 区分 staging 与 upload 完成，调用方还要控制未完成请求的数量。（见 [Asynchronous Saving with DCP](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)）

设计异步保存时，要明确：

1. 训练状态在哪个边界形成一致 snapshot；
2. 原状态何时可以安全修改；
3. staging 占用的 CPU/pinned memory 和并发请求上限；
4. 写入失败后 Future 如何上报、重试或清理；
5. 哪个信号表示所有 shard 已持久化并通过校验；
6. 哪个信号把 checkpoint 登记为可恢复版本。

具体 API 对 staging、Future 和 collectives 的约束不同，应遵循所用框架文档。

## 21.4 分片保存与完整提交

大模型 checkpoint 通常由多个 rank/分片共同构成。平台可为每个保存版本登记 checkpoint ID、训练进度、格式版本、分片清单、校验结果和配置引用。

一个可恢复版本只有在所需分片都完成并通过适用校验后才应对恢复逻辑可见。对象存储不一定支持与本地文件系统相同的原子 rename；平台应根据后端语义实现“先写临时对象、验证完整性、再发布可见记录”的提交过程。失败写入留下的临时对象应可识别和清理。

不要把“目录存在”“部分 rank 写完”或“上传 Future 已创建”当成 checkpoint 完成。状态应区分 staging、writing、validated、committed 和 failed，具体阶段可按存储协议定义。

## 21.5 拓扑变化、格式迁移与兼容性

恢复能否跨 rank 数、并行布局、软件版本或模型实现变化，取决于 checkpoint 格式和训练框架。某些分布式 checkpoint 支持 resharding；其他格式可能要求原拓扑，或只支持通过专用工具转换部分状态。

恢复决策应包含：

- 训练框架、格式及其版本；
- 原保存拓扑与目标拓扑；
- 模型/optimizer/scheduler 等状态是否齐全；
- 数据游标和随机状态是否可恢复；
- 是否需要显式转换或 reshard；
- 转换过程是否成功、消耗多少资源，以及转换后有哪些状态被舍弃。

如果只导出模型权重，之后可以用作新训练的初始化，但不能据此宣称原训练精确续跑。转换工具也要按具体格式文档验证。

## 21.6 保留与生命周期策略

保留策略可按用途划分：

- 最近的 resume 版本，用于常规故障恢复；
- 有解释价值的训练里程碑；
- 与评估结果关联的权重；
- 被选中用于发布的导出产物；
- 尚未提交或失败的临时写入。

每类对象需要 owner、访问策略、成本预算、保留依据和删除条件。只保留“latest”可能失去比较和恢复选择；保留所有 checkpoint 则会让成本和索引负担持续增加。具体数量和期限应根据任务、恢复目标和治理政策确定。

对象存储生命周期操作和版本控制存在后端差异。以 S3 为例，非版本化桶中的过期动作可能永久删除对象；版本化桶还需要管理非当前版本。存储规则上线前应验证实际删除、版本保留和恢复语义。（见 [S3 Lifecycle configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)）

## 21.7 与抢占和终止流程联动

调度器抢占 Pod 时会给 victim 一个 graceful termination period；超过期限仍未退出，Pod 会被强制终止。这个窗口不是“checkpoint 一定能完成”的保证，也不必然等于训练框架收到的专用 preemption notice。（见 [Kubernetes Pod Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/)）

因此可抢占训练的基线是周期性创建已提交的恢复点。平台可以处理终止信号并尽力开始一次额外保存，但要评估 checkpoint staging/upload 是否能在宽限期内完成。宽限期、训练进度损失和调度延迟之间需要明确取舍；调度器若要按 checkpoint 新鲜度选择受影响任务，也必须由平台提供该状态，Kubernetes 不会自动理解训练 checkpoint。

## 21.8 评估、导出和恢复演练

评估任务应引用明确的权重版本、数据版本和评估配置，并把结果与 checkpoint ID 关联。评估失败通常是独立的执行状态，不应默认把训练 run 标记为失败。

发布导出要记录来源训练 checkpoint、转换工具和版本、转换参数、产物校验结果及评估证据。发布产物与 resume checkpoint 可有不同的序列化格式和保留策略。

保存成功并不等于恢复可用。恢复演练应覆盖：

- 从选定版本加载权重和训练状态；
- 对目标拓扑执行支持的 reshard/conversion；
- 验证进度、optimizer/scheduler 和数据位置；
- 检查恢复后的第一个训练 step 能否正确完成；
- 记录真实恢复耗时和丢失的进度。

训练恢复、仅模型权重加载和发布模型加载应分别做演练。

## 21.9 运行监控与失败定位

平台可以按 checkpoint ID/attempt 记录：

- snapshot 开始、staging 完成、上传完成、验证完成和提交时间；
- 各 shard 的写入、大小及校验失败；
- 未完成请求数量和缓冲区内存；
- 最近 committed checkpoint 对应的 step/token；
- 加载耗时、转换耗时和恢复演练结果；
- 清理失败和生命周期删除事件。

“距离最近保存多久”只有在任务正在运行、保存策略适用且进度持续推进时才有意义。告警阈值应根据任务的恢复目标、保存触发和后台积压动态解释，不能用一个全平台固定时长。

## 21.10 从保存到恢复的流程

1. 训练达到 step/time/milestone 触发条件，或平台处理终止请求。
2. 训练框架在一致边界形成所需状态并记录进度。
3. 各 worker 按具体框架 API 生成本地分片；异步路径完成 staging。
4. 存储后端写出分片和元数据，平台追踪每个写入请求。
5. 完成后对分片清单和必要校验做检查，并发布 committed checkpoint 标识。
6. 恢复服务选择已提交版本，检查权限、格式、软件和拓扑兼容性。
7. 训练框架加载状态；若进行转换或 reshard，记录过程和结果。
8. 平台新建或更新 attempt，写入恢复来源及实际恢复耗时。

## 21.11 常见问题

| 现象 | 需要检查 |
| --- | --- |
| 有 checkpoint 路径但无法恢复 | commit 状态、缺失 shard、清单、版本和存储权限 |
| 异步保存后显存/主机内存压力升高 | staging buffer、pinned memory、后台线程及未完成请求数量 |
| 抢占后丢失大量进度 | 最近 committed checkpoint 的 step/token、终止宽限期和上传积压 |
| 新拓扑无法加载 | 原/目标并行布局、格式是否支持 reshard、是否存在转换流程 |
| 发布产物不能续训 | 是否只导出了权重，optimizer/scheduler/数据游标是否包含 |
| 临时文件长期堆积 | 失败状态登记、生命周期规则、后台清理及版本控制行为 |

## 21.12 面试回答结构

回答“如何为大模型训练平台设计 checkpoint”时，可以按以下顺序说明：

1. 明确 resume、评估、发布和回滚各自要保存什么。
2. 用 step/token 或时间描述恢复目标，并解释实际损失以最新 committed snapshot 为准。
3. 说明同步/异步保存的状态边界、staging、资源占用和完成信号。
4. 说明分布式 shard、commit、校验和具体格式兼容性。
5. 说明抢占只提供有限终止窗口，周期保存是基线。
6. 说明按用途保留、恢复演练和成本/权限治理。

## 21.13 练习

1. 为一个长时间训练任务定义 step-based 和 time-based checkpoint 触发条件，并说明如何从运行数据调整。
2. 设计异步保存中的 snapshot、staging、upload、validation 和 commit 状态。
3. 比较可恢复训练状态、评估权重和发布导出产物的内容与验证方法。
4. 为给定训练框架设计同拓扑恢复和跨拓扑恢复两条流程，并说明哪些结论需版本测试。
5. Kubernetes 发出 Pod 终止信号时，画出可用时间窗、额外保存和强制终止之间的时序。

## 21.14 本章小结

Checkpoint 策略要按用途区分可恢复训练状态、评估权重和发布产物。保存间隔只是策略的一部分；实际 RPO 要看故障时最近的 committed snapshot，RTO 要通过真实恢复流程测量。

分布式异步保存涉及一致状态捕获、staging、资源开销、分片持久化、完整性验证和可见性提交。框架版本和 checkpoint 格式决定拓扑变化与状态恢复能力。抢占终止窗口有限，周期保存仍是可靠恢复的基础。下一章将讨论训练过程中的节点、通信和 OOM 故障。
