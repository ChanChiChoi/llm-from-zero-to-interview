# 第 45 章：训练故障定位：loss 异常、hang、OOM、通信慢和 I/O 慢

上一章建立了可观测性的共同语言。本章沿训练作业从排队到保存、恢复的生命周期，说明如何从异常现象逐步找出根因。训练问题可能同时涉及模型、数据、优化器、设备、通信、存储和平台状态；单条报错通常只显示了故障链的最后一环。

排查的核心动作是先保存现场，再按时间、rank、step 和版本缩小范围，最后用受控实验验证假设。训练容错和 checkpoint 的基础机制见第21、22章；这里关注出故障时怎样诊断和确认恢复状态。

## 45.0 本章范围：从训练症状到可验证的根因

常见症状包括 loss 波动或不下降、NaN/Inf、作业不再推进、显存或主机内存耗尽、通信异常、step 变慢、数据供给停顿，以及 checkpoint 保存或恢复失败。

同一症状可能由不同层引起。例如 GPU 利用率下降可能来自数据加载、通信等待、CPU preprocessing、同步或作业负载本身；NCCL timeout 也可能是另一个 rank 先退出后的后果。诊断先区分观察到的事实和对根因的解释，再设计验证动作。

## 45.1 建立故障时间线与证据基线

故障排查先定位“最后一次已知正常进展”。训练作业常有多个 rank、节点和 worker；它们的时钟、日志缓冲和报告延迟不一定一致。按事件时间和接收时间建立时间线，记录每个 rank 的最后 step、最后操作和最近心跳。

| 证据 | 排查时需要记录 |
| --- | --- |
| 作业身份 | job/run ID、提交时间、队列、重试序号和当前状态 |
| 运行版本 | 代码 commit、镜像/依赖、模型与数据版本、配置和启动参数 |
| 分布式布局 | world size、rank 到 node/GPU 的映射、并行策略和网络拓扑 |
| 进展 | 最后成功 step、样本或 token 计数、checkpoint 和恢复点 |
| 异常线索 | 各 rank 日志、节点/容器事件、资源水位、设备和存储错误 |
| 现场完整性 | 日志是否缓冲、指标是否采样、任务是否自动重启或清理 |

在重启、改环境变量或降低 batch 之前，先保存异常 step、各 rank 的最近日志、对应 batch 或数据引用、配置快照和平台事件。运行中现场可能在重试后消失；改动多个条件也会让后续结果难以归因。

还要检查测量口径是否变化。比如恢复到新代码后 loss 分母改成有效 token 数，或评估样本被替换，曲线变化不能直接解释为模型训练异常。

## 45.2 Loss spike 与训练质量退化

训练 loss 由模型、数据、目标函数、mask、优化器和统计口径共同决定。偶发 batch 波动和持续趋势退化所需证据不同。先确认异常发生在哪个 step、数据 shard、rank 和训练阶段，再比较相同配置下的前后曲线。

排查时依次核对：

1. loss 是按样本数、有效 token 数还是其他分母聚合？
2. 异常 batch 是否有空样本、超长样本、标签错位或异常 token？
3. 目标、attention mask、padding 和 ignore-index 是否与当前任务一致？
4. 学习率、有效 batch、优化器状态和训练阶段是否改变？
5. train loss 与 eval loss 是否采用相同的数据版本和计算流程？
6. 变化是否与 checkpoint 恢复、模型/词表版本或配置发布重合？

Loss 的短期起伏可能来自 batch 内容和随机采样。不要仅凭单个高点改变学习率或跳过 batch；先查异常 batch 的样本和 loss 分母。若 train loss 正常而 eval 变差，检查数据分布、评估器、样本版本和过拟合迹象；若两者一起变化，再检查更新链路和数值稳定性。

## 45.3 NaN/Inf 与数值异常

定位非有限值时，目标是找到第一个出现它的位置：输入、模型中间值、logits、loss、梯度，还是 optimizer 更新之后。只看最终的 loss=NaN 往往太晚，因为多个后续张量可能已经受到污染。

可以在可控的小范围复现中逐层加入 finite 检查，并保留异常 step 的输入和关键状态。需要同时查看精度模式、动态 loss scaling 的 scale 变化、梯度裁剪是否在正确位置执行、自定义算子和除法/对数等数值边界。

PyTorch 的 autograd anomaly detection 可在 backward 抛错时关联产生相应 backward function 的 forward traceback，并可对 backward 产生的 NaN 报错。官方提醒该功能会显著降低速度，应仅在调试阶段使用：[PyTorch anomaly detection](https://docs.pytorch.org/docs/stable/autograd.html)。

若使用 FP16 GradScaler，要记录 scale 和 optimizer step。PyTorch 文档说明，检测到 inf/NaN 梯度时 scaler 可以跳过该次 optimizer step；因此全局 step 增长不一定意味着参数实际更新。[PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)。

观察到 NaN 后不应只把异常 batch 跳过或持续压低学习率。先确认触发条件；若数值策略是暂时跳过更新，也要将跳过次数、scale 状态和样本记录下来，判断它是否改变了训练进程。

## 45.4 Loss 不下降与参数未更新

Loss 长时间不变时，先确认训练循环确实执行了预期更新。需要核对：

- 当前 batch 是否有有效监督 token，loss 是否被正确归一化；
- 预期训练的参数是否参与计算图，梯度是否存在且有限；
- optimizer 是否对这些参数执行 step，参数是否实际变化；
- 学习率与 scheduler 是否进入预期阶段；
- 冻结层、LoRA target、梯度清零和累积逻辑是否符合配置；
- checkpoint 是否恢复了 optimizer 和 scheduler 状态。

梯度为零可能是正确行为，例如参数被冻结或该 batch 没有有效标签。要结合参数分组和模型设置解释，不要把“每个参数都必须有非零梯度”作为通用条件。

小样本 overfit 测试可以验证数据、forward、loss 和更新路径是否存在明显错误。固定数据和配置后，如果仍无法降低 loss，再检查标签、mask、可训练参数和 optimizer 链路；如果小样本通过，生产训练仍停滞，就继续比较分布式行为、数据切片和大规模资源路径。这个测试用于缩小范围，不证明整套训练正确。

## 45.5 Hang、straggler 与最早异常 rank

Hang 表示作业状态仍在运行，但关键进度停止，例如 step、样本计数或 checkpoint 长时间不更新。先并排比较每个 rank 的最后 heartbeat、step、最近操作和节点状态：

| rank 状态 | 常见观察 | 下一步检查 |
| --- | --- | --- |
| 某 rank 先停止更新 | 心跳变旧、step 落后、无新日志 | 进程状态、GPU、CPU、worker、节点事件 |
| 多个 rank 等待 collective | 日志停在同一通信调用附近 | 各 rank collective 顺序、shape、是否有 rank 先退出 |
| 一个 rank 等数据，其他 rank 等待 | 该 rank 的数据队列耗尽或 worker 无响应 | 读取/转换日志、存储和共享内存状态 |
| 所有 rank 都在推进但很慢 | step 仍增长，耗时逐步变长 | 计算、通信、I/O 和资源竞争 |

最后打印 timeout 的 rank 往往只是报告者。故障原因可能更早出现在另一个 rank、data worker 或节点；日志时间戳也可能受缓冲影响。对齐 event time、step 和 heartbeat，再找最早无法继续的位置。

PyTorch Distributed 的 TORCH_DISTRIBUTED_DEBUG=DETAIL 可增加 collective 同步与一致性检查，在某些不匹配场景下报告 rank 或 tensor shape；详细检查可能影响性能，应在诊断窗口使用。实际行为依赖 PyTorch 版本和所用 process group。[PyTorch distributed debugging](https://docs.pytorch.org/docs/stable/distributed.html)。

## 45.6 OOM：先分内存域和发生阶段

收到 OOM 后先确认失败的是哪类内存：

- GPU device memory；
- CPU 主机内存或 pinned memory；
- 容器共享内存；
- dataloader worker 占用；
- checkpoint staging 或目标存储容量；
- 其他进程或外部库使用的设备内存。

再确定故障发生在 forward、backward、optimizer、评估、collective 或保存阶段。不同阶段的张量存活范围和临时缓冲不同，修复选择也不同。显存预算会受参数、梯度、优化器状态、激活和临时工作区影响；完整结构取决于精度、并行策略、算子和模型实现。

PyTorch 提供 allocator 指标和 memory snapshot 来分析受其管理的显存。需要注意，memory_allocated 与 memory_reserved 含义不同；nvidia-smi 展示的进程占用还可能包括 allocator 缓存。直接由 CUDA API、第三方库或 NCCL 分配的显存，也不一定出现在 PyTorch allocator snapshot 中。[PyTorch CUDA memory debugging](https://docs.pytorch.org/docs/stable/torch_cuda_memory)。

因此若 nvidia-smi 与 PyTorch snapshot 对不上，应继续查外部库、其他进程、NCCL、CUDA graph 或其他 allocator，而不是马上认定为 PyTorch 显存碎片。Snapshot 记录本身也要按调试工具的开销和文件大小管理。

修复前先绑定故障阶段和分配来源：调整 micro batch、序列长度、激活重算、分片策略或评估行为分别针对不同内存压力。改变 batch 也会改变梯度统计和有效学习率；若通过梯度累积维持总 batch，仍要确认训练循环和通信模式符合预期。针对 CPU、shared memory 或 checkpoint 存储的 OOM，则应从对应的 worker/容器/存储资源调查。

## 45.7 通信慢与 collective 故障

先区分“通信时间变长”和“collective 没有完成”。前者是性能问题，后者可能是 rank 失步、进程退出或网络/拓扑故障。检查同一 step 的 rank 时间、各 rank 是否进入相同 collective、操作类型和 tensor shape 是否一致，以及最早的进程或网络错误。

排查可以分层推进：

1. 对齐 rank、node、GPU、NIC 和 collective 序列。
2. 比较 rank 级 step 时间，确认是单个 straggler 还是普遍变慢。
3. 核对 GPU/NIC 拓扑、网卡选择、容器暴露的设备和驱动状态。
4. 查看 NCCL 和网络日志，确认是否有链路、重传、初始化或通信异常。
5. 在运行环境允许时，使用对应版本的 NCCL 诊断功能验证数据路径。
6. 基础状态确认后，再评估调优参数，并以相同拓扑和负载对照。

NCCL 2.32 用户指南把故障排查分为 diagnostics、GPU/topology、network、runtime/MPI、performance tuning、logging 和 RAS。指南建议先缩小系统问题范围，再考虑修改 NCCL 设置；不同版本的选项和诊断能力可能不同。[NCCL troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)。

通信耗时需要与计算重叠、同步点和 rank 进度一起解释。某个 collective 看起来耗时很长，可能是此前 kernel、数据等待或设备同步造成的排队。若测量方式强行同步设备，也会改变原有执行时间；应使用受控 profiler 窗口，并对照无 profiler 的作业级吞吐。

## 45.8 慢 step 与 GPU 利用率低

Step time 变长时，先查看一段对齐的执行时间线，而不是把不同来源的计时值直接相加。数据读取、CPU preprocessing、GPU kernel、通信和检查点保存可能互相重叠；某些计时包含等待，另一些只统计设备活动。

诊断时可观察：

- dataloader 下一批数据何时就绪；
- CPU 算子与 GPU kernel 的开始、结束和等待关系；
- 计算与 collective 是否重叠；
- 是否出现同步点、长尾 rank 或周期性评估/保存；
- profiler 记录期间吞吐是否与正常训练明显不同。

PyTorch Profiler 可以同时采集 CPU 与 CUDA activity，查看算子、设备 kernel、输入形状和执行 trace。开启 shape/stack 等细粒度信息会增加开销，应只覆盖代表性 step 并注明采集配置。[PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)。

GPU 利用率低只是资源状态线索。数据未就绪、CPU 调度受限、collective 等待、batch 变小或工作负载阶段切换都可能让 GPU 空闲；也可能是设备统计频率和采样口径造成表象。用 timeline 和 rank 对照确定空闲发生在哪个阶段，再决定需要调整数据、CPU、并行布局还是 kernel。

## 45.9 数据与 I/O 慢

数据管线可以细分为读取、解压/解码、tokenize/转换、collate、worker 排队和 host-to-device copy。只看 GPU 利用率或存储吞吐难以定位瓶颈；需要确认训练主进程具体在等哪一段，以及每个 rank 是否处理相同分布和工作量。

| 观察 | 候选原因 | 验证方式 |
| --- | --- | --- |
| 多个 rank 同时等 batch | 共享存储、远端数据或预处理资源 | 查看读取延迟、存储队列、网络和 CPU 使用 |
| 少数 rank 等得更久 | 数据分片不均、样本长度差异、局部 worker 问题 | 比较 rank 的 batch 大小、token 数和 worker 日志 |
| worker queue 经常变空 | 转换慢、worker 不足或数据突发 | 对齐 batch-ready 时间与 CPU 处理阶段 |
| shared memory 或主机内存增长 | 多 worker、prefetch 或样本缓存占用 | 观察容器内存、共享内存和进程数 |
| 读盘速度稳定但 GPU 仍空 | CPU decode/tokenize、同步拷贝或上游逻辑 | 分别计时 transformation 和设备传输 |

增加 DataLoader worker 只有在读取/转换能并行且 CPU/内存允许时才可能提升吞吐。PyTorch 官方教程指出 worker 数应根据 workload、CPU、GPU 和数据位置调优；共享内存和 worker 自身占用也需观察。[PyTorch Data Loading Optimization](https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html)。

如果使用对象存储或共享文件系统，比较文件大小分布、请求延迟、重试、缓存命中和每 rank 的数据量。小文件问题、解压 CPU 瓶颈和存储带宽不足需要不同处理；把所有数据慢都归为“存储不够快”会错过 CPU 与 worker 侧原因。

## 45.10 Checkpoint 与恢复后异常

保存异常时，要拆开状态生成、rank 写出、临时文件完成、校验、manifest/完成标记和持久化确认。目录里出现部分文件不代表 checkpoint 已可恢复。发生异步保存时，还需确认 stage 与上传两个阶段都已完成。

恢复异常时，核对：

- model 和 optimizer 状态；
- scheduler、global step、precision/loss scaler；
- RNG 状态、sampler 和数据游标；
- 并行策略、rank 布局、模型/数据/配置版本；
- checkpoint 的提交标记、校验结果和恢复日志。

恢复后 loss 不必与中断前最后一个 batch 完全相等，因为采样、dropout 和 batch 顺序可能不同。应验证状态是否按预期继续，例如 step/scheduler 进度、参数更新、数据游标和同版本验证集表现，而不是用一个 loss 跳变阈值判定正确性。

PyTorch Distributed Checkpoint 支持多 rank 保存/加载，也可以在特定实现中进行 resharding；其官方文档明确指出不同 PyTorch 版本之间不保证 state_dict 向后兼容。记录格式和软件版本，并按照实际训练框架验证恢复路径：[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)。本节与第21章的 checkpoint 策略和断点恢复机制配合阅读。

## 45.11 比较代码、配置、数据与环境

出现回归时，要和一个确实可比的正常 run 对照。比较项应包括代码 commit、镜像与依赖、模型和 tokenizer、数据版本与抽样策略、学习率与 batch、精度与并行策略、GPU/NIC 拓扑和 checkpoint 版本。

差异表至少注明差异、首次出现时间、影响对象和验证状态：

| 变化 | 可能影响 | 需要对齐的证据 |
| --- | --- | --- |
| 训练数据或 tokenizer | loss 分布、有效 token 数、样本长度 | 数据修订、batch 样本、token 统计 |
| 精度或优化器设置 | 数值稳定、更新步、显存 | scaler 状态、gradient、参数更新 |
| world size/并行策略 | 梯度聚合、通信量、显存分配 | rank 布局、collective、吞吐 |
| 镜像、驱动或库 | kernel、通信和设备行为 | 版本清单、节点分布、错误时间线 |
| checkpoint 格式/状态 | 恢复连续性与状态映射 | manifest、state schema、加载日志 |
| 评估代码或样本 | eval 曲线口径与分数 | evaluator、数据集和版本差异 |

先找“异常开始之前刚变化的内容”，再用受控试验验证。时间关联能排优先级，不能单独证明因果。若数据或评估定义也变化，应先恢复可比口径。

## 45.12 最小复现与受控实验

最小复现是逐步减少故障所需的条件，并保留能再次触发问题的证据。可以从完整作业缩到一个 step、一份 batch、少量 rank 或局部节点，但每一步都要记录删去了什么条件。

建议固定：

1. 代码、配置和依赖版本；
2. 异常 batch 或数据修订；
3. 随机状态与训练起点；
4. 并行布局和设备环境；
5. 故障出现的阶段、rank 和触发步骤。

每轮只改变一个可解释因素，比如先固定数据，再改变 worker 配置；或先复现单机，再扩大到多机。若问题只在多机出现，候选范围包括通信、资源竞争、拓扑和分布式时序；这并不能自动证明模型代码正确。若单机可以复现，也仍需确认生产环境的驱动、精度和数据是否相同。

## 45.13 贯穿场景：一个 rank 卡在数据供给，其他 rank 等待 collective

某个多机训练作业停止推进，之后出现 NCCL timeout。先保存各 rank 日志、作业事件和最后 step。事件时间线显示 rank 3 在读取一批远端数据后没有 heartbeat 更新；其他 rank 的日志显示它们后来进入梯度 collective 并等待。

| 证据 | 观察到的事实 | 诊断含义 |
| --- | --- | --- |
| Job 状态 | 平台仍报告 running，但 step 未推进 | 说明作业没有完成，不说明所有进程健康 |
| Rank heartbeat | rank 3 最早停止更新 | 优先检查其进程、worker 和节点状态 |
| 其他 rank 日志 | 停在 collective 等待 | 可能是上游 rank 未到达同一 collective |
| DataLoader/存储 | rank 3 有长时间未完成的读取 | 支持数据供给假设，仍需排除进程/网络问题 |
| NCCL 日志 | timeout 在后续阶段出现 | 可能是结果症状，不足以证明网络是根因 |

下一步检查 rank 3 的 worker 状态、数据请求和节点网络；若故障能被相同 shard 或挂载路径重现，再做受控重试或存储诊断。修复后验证所有 rank 能继续推进、checkpoint 状态一致且数据游标符合预期。不能仅凭更改网络参数后某次成功就认定网络是原因，因为重试也可能改变了数据和时序。

## 45.14 常见误区

- **把最后报错的 rank 当作根因。** 它可能只是最晚报告超时的参与者。
- **GPU 利用率低就增加 batch。** 数据等待、通信和 CPU 调度问题不会因此自动消失，显存压力还可能变大。
- **OOM 只需减小 batch。** 需要先区分内存域和发生阶段，再选择策略。
- **NCCL timeout 必然由网络造成。** rank 退出、collective 不一致和数据等待都可能让通信端最终超时。
- **单机训练通过就证明多机代码无误。** 分布式时序和拓扑问题需要对应规模的证据。
- **恢复后只看 loss 是否连续。** 随机 batch 可以改变 loss；更关键的是 optimizer、scheduler、数据游标和全局进度状态。
- **GPU memory snapshot 等于整卡显存账本。** PyTorch allocator 外的分配可能不可见。
- **为了诊断长期打开详细 profiler/anomaly/debug。** 这些工具会增加开销，可能改变现场。

## 45.15 面试讨论

给定一个多节点训练作业，出现 loss 突升、部分 rank 停止推进和 NCCL timeout。请说明：

1. 你会先保存哪些现场，怎样确定时间线？
2. 怎样判断 loss 变化与 hang 是否来自同一原因？
3. 如何找出最早停止推进的 rank？
4. 哪些证据可以区分 DataLoader 等待、进程退出与 collective 不匹配？
5. 如果观察到 OOM，怎样区分 PyTorch allocator、NCCL 和其他进程占用？
6. 恢复作业后如何验证训练状态确实连续？
7. 哪些调试工具可能改变运行性能？

回答先列事实和时间线，再提出可区分的假设，最后设计最小验证步骤。不要把某一条 error message 直接当作最终根因。

## 45.16 练习

1. 一次 loss spike 只出现在某个 step。列出要关联的 batch、有效 token 数、数据/模型版本、精度和梯度证据。
2. 一个 rank 的 heartbeat 过期，其他 rank 在 all-reduce 等待。画出要读取的时间线，说明怎样判断 rank 的最早异常。
3. nvidia-smi 显示的进程显存高于 PyTorch allocator snapshot。列出至少三类需要继续检查的分配来源。
4. 某作业增加 DataLoader worker 后更慢且 shared memory 上升。设计下一轮只改变一个因素的测试。
5. checkpoint 恢复后 loss 曲线不同。列出哪些状态需要验证，哪些差异可能来自随机 batch。
6. 为通信变慢设计对照实验，保持 GPU 数量、拓扑、数据和训练配置一致，并说明 profiler 如何影响测量。

## 45.17 小结

训练故障定位从保存现场开始：确认作业状态、版本、时间线和各 rank 的最后进展。之后按症状检查模型数值、优化更新、内存域、通信、计算时间线、数据供给和 checkpoint 状态，逐步缩小原因。

日志和工具输出能提供线索，不能自动判定根因。可信结论需要同一 step、rank、batch、版本和资源证据，并通过受控实验复核；恢复之后还要验证运行状态与数据位置。

## 本章面试题

**Q1：训练故障定位为什么要先划分阶段和影响范围？**
回答要点：训练链路长/多节点/多租户；先明确失败在提交/排队/启动/初始化/数据/训练步/checkpoint/结束，影响哪作业/租户/节点/GPU/数据/时间窗；缩小排查面并决定止损（暂停/隔离/恢复/通知），避免一上来改代码/重启/扩散。

**Q2：训练出现 hang/卡住但无报错，怎样查？**
回答要点：看作业/rank 状态、最后日志/step/时间/心跳/NCCL 通信、节点/GPU/网络/存储/数据/checkpoint/调度是否停滞；堆栈/进程/设备/端口/连接、collective 匹配、慢/坏 rank/节点、数据阻塞、锁/排队；用单机→多机/NCCL 测试/逐层隔离/超时转储，区分通信/计算/IO/调度。

**Q3：Loss 异常/NaN/尖刺应沿哪些线索排查？**
回答要点：首次异常 step/rank/layer/参数/梯度/数据样本/长度/标签、学习率/调度/精度/AMP scale/溢出、并行/通信/同步、模型配置/初始化/激活、梯度裁剪、checkpoint 恢复/数据顺序；保留异常批次/权重/日志复现，区分数据/数值/硬件/配置/优化器。

**Q4：训练 OOM 怎么定位是配置/数据/显存泄漏还是碎片？**
回答要点：看发生在启动/首步/某 batch/特定 rank/长序列/评估/保存、显存快照/分配/张量/激活/优化器/通信 buffer/临时/缓存/碎片/重算/offload；对照模型/配置/批/序列/卡数/并行/精度，隔离样本/泄漏/分配器，改并行/批/checkpoint/精度/碎片策略并验证。

**Q5：训练通信慢/扩展差怎样区分网络、计算与数据？**
回答要点：测 step/通信/计算/数据/checkpoint 分解、每卡/每节点/时间线、通信字节/collective/带宽/重传/拥塞/拓扑、NCCL 日志/环境/网卡/IB/RoCE、CPU/存储/数据等待、慢节点/rank；做单机/多机/少卡/拓扑/分区对照，改一个变量并复测，不能只看 GPU 利用率。

**Q6：训练 I/O/数据慢造成 GPU 空等，排查顺序是什么？**
回答要点：看每 step 数据等待/worker/队列/缓存/预取、CPU/内存/解码/预处理、存储带宽/延迟/IOPS/元数据/文件数/网络/挂载、坏样本/重试/恢复；对比内存缓存/本地盘/不同 worker/数据格式，查阶段分解/profiling；将数据管线与计算/通信/checkpoint 区分。

**Q7：训练故障如何取证与保留现场？**
回答要点：保留作业/attempt/配置/镜像/环境/数据版本、rank/节点/GPU/驱动/固件、日志/事件/指标/trace/错误/退出码/信号、堆栈/显存/NCCL 转储、checkpoint、最近改动/发布/调度/租户与时间线；脱敏/权限/保留，避免失败后只重启清证据/覆盖目录。

**Q8：训练故障的止损、恢复与复盘怎么做？**
回答要点：先止血（暂停/隔离坏节点/限流/回滚变更/停止重复作业/保护数据/通知受影）→定位第一处分歧/影响面→修复/换节点/恢复检查点/重试（防重复/Data 一致性）→验证训练 step/指标/产物→复盘根因类（硬件/网络/数据/配置/代码/调度）+行动/回归/演练；不能“重启好了”就结案。

**Q9：怎样设计训练故障的自动检测/报警/自愈？**
回答要点：心跳/step/rank/通信/数据/存储/GPU/节点/checkpoint 指标，超时/失步/错误/NaN/OOM/重启/慢节点；分级/去重/依赖/影响/值班；自动隔离/重试/恢复需幂等/checkpoint/锁/防循环，危险动作确认/回滚；记录自动决策/人工接管，避免误杀/雪崩。

**Q10：面试中怎样现场排查一次训练故障？**
回答要点：复述现象/影响/时间线→确认环境/版本/最近变更/数据→分层看作业/调度/容器/GPU/节点/网络/存储/数据/通信/checkpoint→找第一处偏离/证据/假设→最小隔离/对照→止损/恢复→根因/回归/预防；明确已确认/未知/下一步，不凭经验下结论。
