# 第 10 章 Checkpoint 存储、加载、恢复和生命周期管理

Checkpoint 用来在训练中断后恢复有意义的进度。它看起来像一组文件，但真正需要管理的是一个分布式程序状态：哪些参数和优化器状态已保存、各 rank 的分片如何对应、数据从哪里继续，以及何时这组文件才算一个完整版本。

**保存 API 返回成功，不等于作业一定能恢复。** 只有用目标框架加载并检查训练状态，才能证明这个 checkpoint 在对应条件下可用。

本章讲状态捕获、分布式写入、校验、提交、恢复与生命周期。文件系统和对象存储的通用语义见第9章。

## 10.0 范围与资料

PyTorch Distributed Checkpoint（DCP）提供多 rank 并行保存、加载和部分布局重分片能力；DeepSpeed 通过自己的 checkpoint API 保存分布式训练状态并接收应用传入的 client state。[PyTorch DCP 文档](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) [DeepSpeed checkpoint API](https://www.deepspeed.ai/getting-started/)

这些能力会随框架和版本变化。以下示例用于说明系统设计边界，不是所有 checkpoint 库都遵循的统一协议。详细来源与限制见 [book23-checkpoint-lifecycle-2026-12-01.md](../../research/book23-checkpoint-lifecycle-2026-12-01.md)。

## 10.1 三种不同的“Checkpoint”

| 类型 | 保存什么 | 典型用途 | 不能默认做到什么 |
|---|---|---|---|
| 模型权重导出 | 模型参数及推理所需配置、tokenizer 等 | 推理、评估、发布、模型 warm start | 不一定能继续原训练状态 |
| 训练状态 checkpoint | 续训所需的分布式模型状态和应用状态 | 中断恢复、抢占后继续训练 | 不一定能跨框架或跨版本直接加载 |
| Activation checkpointing | 训练前向/反向中的部分激活不保留，之后重算 | 在显存与计算之间取舍 | 不是写入存储、也不是故障恢复快照 |

DeepSpeed 的 ZeRO checkpoint 可以通过工具转换/汇总为模型权重供发布使用；这与按原训练状态恢复是不同的读取路径，转换还可能需要额外 CPU 内存。[DeepSpeed 模型 checkpoint 文档](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html) Activation checkpointing 则是另一种显存优化机制。[DeepSpeed Activation Checkpointing](https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html)

设计前先明确需要交付的是训练状态、模型权重，还是二者都要。不同用途的内容、访问权限和保留周期并不相同。

## 10.2 要恢复哪些状态

状态清单由训练程序和框架共同决定。一个训练作业可能需要保存：

- **模型状态**：参数、buffer，以及分片和布局 metadata。
- **优化器状态**：动量、方差、分片参数或 offload 状态。
- **训练进度**：global step、epoch、gradient accumulation 状态和 scheduler。
- **数值状态**：混合精度训练中的 scaler 等状态。
- **随机和数据状态**：各 rank 的 RNG、sampler/shuffle 状态、数据游标或可恢复的样本位置。
- **运行版本**：模型结构、配置、代码提交、数据集版本、框架和并行策略。
- **应用自定义状态**：任务进度、额外计数器或训练循环需要的其他状态。

PyTorch DCP 和 DeepSpeed 都允许框架对象参与状态保存；DeepSpeed 还提供 client state 传递应用自有状态。[PyTorch DCP 教程](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) [DeepSpeed checkpoint API](https://www.deepspeed.ai/getting-started/)

框架一般无法替应用推断数据游标、外部队列位置或所有随机数生成器的状态。训练代码要明确哪些状态用于“继续训练”，哪些只用于“尽可能复现”。

一个常见简化是只在完整 optimizer step 后保存，这样不必恢复半个梯度累积周期。若要在 step 中途保存，就必须定义累积梯度、micro-batch 位置和相关随机状态如何捕获与恢复。

## 10.3 分布式写入与分片

分布式训练中的状态可能分散在多个 rank 上。不同 rank 保存的数据不一定相同，因此不能把“所有训练 checkpoint 都由 rank 0 写一个模型文件”当成默认方案。

- PyTorch DCP 支持多个 rank 并行保存分布式 state dict，并在加载阶段对受支持的状态布局进行重分片；其 checkpoint 通常由多个文件组成。加载时要先建立目标模型/状态布局，让规划器知道目标分片方式。
- DeepSpeed 的 checkpoint API 会协调分布式训练状态；其官方示例要求所有相关进程调用保存方法，而非只调用 rank 0。
- 某些框架也能把分布式权重汇总成单个模型导出，但汇总过程的内存和通信需求与训练状态分片保存不同。

分片可让多个 rank 并行读写，但也增加了 manifest、对象数、目录/metadata 操作和恢复协调成本。分片布局应由目标存储、训练并行策略、单次 I/O 能力和恢复并发决定，不预设“每 rank 一个文件”或固定 shard 数。

## 10.4 同步与异步保存

同步保存通常要等待状态捕获和写入完成，因此可能在训练时间线上形成停顿。它的控制流较简单，适合先建立正确的恢复语义。

异步保存把部分工作放到训练更新之外，但仍包含多个阶段：

1. **捕获一致状态**：训练状态要对应一个确定的更新边界。
2. **Staging**：把待写内容复制或整理到不会被后续训练更新改变的缓冲区。
3. **后台上传**：从 staging 状态序列化并写入目标存储。
4. **等待完成并提交**：上传和校验完成后，才发布为可恢复 checkpoint。

以 PyTorch DCP async_save 为例，它先 staging state dict 再后台保存。默认 staging 会使用 CPU 内存；CPU 内存占用会增加，大模型的设备到主机复制也可能仍影响训练。PyTorch 教程建议管理返回的 future，避免无界排队多个未完成 checkpoint。[PyTorch DCP 异步保存教程](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)

因此“异步”不等于训练完全无停顿、无额外内存或可以忽略失败。系统要分别记录 staging 完成和上传完成；在快照已安全 staging 前不能覆盖其状态，在上传和校验完成前不能把它标记为可恢复。

## 10.5 Manifest、校验与提交

一个 checkpoint 可能包含多个权重分片和应用状态。Manifest 可以说明这些对象共同组成哪个状态快照，通常需要记录：

- checkpoint ID 和全局训练步；
- 状态格式、模型/代码/数据版本；
- 并行布局和必要的加载 metadata；
- 所需文件/对象的路径、大小和校验摘要；
- 保存发起时间、完成状态和使用的框架版本。

发布流程可以分成以下状态：

**writing → validating → committed**

任一 rank 写入失败、分片缺失或校验不匹配时，应将该版本留在未提交/失败状态，避免恢复系统误选。Committed 表示约定的数据集齐全并通过规定校验，不表示它能被任意框架或任意布局读取。

存储后端会影响 commit 方法。AWS S3 文档说明同一 key 的更新是原子的，但不支持多个 key 的原子更新；因此不能把分布式 checkpoint 的一组对象更新等同于一个文件系统原子 rename。[Amazon S3 一致性模型](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html) 在对象存储上可采用不可变 checkpoint 前缀，再由符合后端语义的 manifest、版本指针或 catalog commit 发布完整版本；在文件系统上也要确认所用 rename/同步语义适合目标部署。

校验和可以发现内容损坏或传输不完整，但不能证明训练状态本身语义正确。恢复演练仍然必要。

## 10.6 加载、warm start 与兼容性

恢复流程应先选定一个已提交版本，再核对格式和目标环境：

1. 读取 checkpoint manifest，确认状态类型和必需分片。
2. 核对框架、代码、模型结构、配置、数据版本和并行 metadata。
3. 创建目标模型、optimizer 和目标并行布局。
4. 按框架 API 读取各 rank 所需的状态并恢复应用自有状态。
5. 报告缺失键、不匹配状态和转换行为；不要静默忽略训练关键状态。
6. 进行小规模验证，确认 step、学习率、optimizer 和数据位置符合预期。

要区分三种操作：

- **模型 warm start**：只加载兼容的模型权重，明确初始化新的 optimizer、scheduler 和训练进度。
- **同布局 resume**：按匹配的框架、并行配置和状态格式恢复训练状态。
- **重分片/弹性 resume**：按明确支持的格式和工具，把保存时的布局重新映射到新的 world size 或并行布局。

PyTorch DCP 文档描述了它支持的 load-time reshard；这不等于所有训练状态和框架都能任意改变 GPU 数量恢复。DeepSpeed 的 ZeRO/Universal checkpoint 功能也有自己的版本与布局条件。PyTorch 2.15 DCP 文档还注明保存的 state_dict 不保证跨 PyTorch 版本向后兼容。升级框架时应检查格式支持并做实际加载测试。[PyTorch DCP 文档](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) [DeepSpeed checkpoint 文档](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)

## 10.7 恢复状态不等于逐位复现

保存 RNG、数据游标和训练配置有助于从合适的位置继续，但恢复正确不必然意味着每个后续浮点结果都逐位相同。

结果还受确定性算子、硬件、软件版本、通信顺序、并行布局和数据加载顺序影响。PyTorch 文档说明，即使要求使用 deterministic algorithms，这个开关本身也不足以保证整个应用可复现。[PyTorch deterministic algorithms 文档](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html)

因此要先明确验证目标：

- 如果目标是继续训练，检查状态完整、训练步和学习率正确，并观察恢复后的训练行为。
- 如果目标是比较复现实验，固定更多运行条件，并定义可接受的数值偏差和评估指标。
- 如果要求逐位复现，必须额外约束并验证整个执行栈，不能只靠保存一个 seed。

## 10.8 保存频率、抢占和恢复目标

保存间隔要结合三个问题决定：

1. 一次 checkpoint 的状态捕获、staging 和存储耗时是多少？
2. 发生故障或抢占时，最多能接受丢失多少已完成训练进度？
3. 保存带来的 I/O、CPU/GPU copy 和存储成本会不会影响作业吞吐？

保存更频繁通常减少中断后的重算量，但会增加写入和管理负担；保存较少则降低保存扰动，却增加可能丢失的工作。故障率、作业时长、恢复目标和存储服务都不同，不存在通用最优间隔公式。

对可抢占作业，调度系统如果提供终止通知和宽限时间，平台要把完成 staging、后台写入、校验和 commit 所需时间考虑在内。若通知时间不足以完成新 checkpoint，系统仍应保留上一份已提交版本。通知机制和终止时限取决于具体调度环境。

## 10.9 保留策略、成本与监控

保留策略需要按用途区分：

- 最近的训练状态版本用于恢复；
- 里程碑版本用于分析或回退；
- 最佳评估版本和最终发布权重用于模型交付；
- 未完成的临时写入需要清理，但不能与最近的已提交版本混淆；
- 完成训练后是否保留优化器状态，取决于后续是否还需要续训或审计。

保留数量和时间应由训练团队、数据治理和成本规则决定，不能用一个固定 N 或固定天数覆盖所有任务。清理程序要知道当前恢复指针、版本依赖和提交状态，删除前确保目标不是唯一可恢复版本。

建议观测：

- 最近一次已提交 checkpoint 的时间和对应训练步；
- 状态捕获、staging、上传、校验、加载和完整恢复耗时；
- 保存失败、加载失败、重试和部分分片数量；
- 正在进行的异步保存数、临时数据增长和存储请求/错误；
- 不同模型、团队和运行的存储占用与保留情况；
- 定期恢复演练的成功率、目标布局和框架版本。

最重要的恢复指标不是文件有多少，而是最近一个已提交版本是否能在计划使用的框架和并行布局中加载，并在目标时间内回到有效训练。

## 10.10 故障案例：写入成功但无法恢复

假设训练日志显示 checkpoint save API 返回成功，但任务重启后加载报错。排查时把“保存”拆为几个可观察阶段：

| 阶段 | 检查证据 | 可能发现 |
|---|---|---|
| rank 状态捕获 | rank 日志、step 和并行组 | 某个参与 rank 未参与或状态不完整 |
| shard 写入 | Manifest 中的对象清单、存储日志、对象大小 | 分片缺失、上传失败或前缀混用 |
| 校验与提交 | checksum、manifest 和 commit metadata | 提交早于校验，或 manifest 指向旧 shard |
| 框架加载 | 框架版本、模型键、optimizer 与并行布局 | 格式版本或 layout 不兼容 |
| 继续训练 | step、scheduler、数据游标和 optimizer 状态 | 只恢复了模型权重，训练循环状态未恢复 |

每个假设都用下一项证据验证。遇到缺片时不要静默跳过并继续训练；如需从模型权重 warm start，应明确重置哪些状态，并创建新的训练实验记录。

## 10.11 面试回答、常见误区与练习

回答“如何设计大模型训练 checkpoint 系统”时，可以按六步组织：

1. 先区分模型权重交付和完整训练恢复；
2. 定义要保存的分布式与应用状态；
3. 说明各 rank 如何协同生成 shard 和 manifest；
4. 解释快照、校验、后端适配的 commit 协议；
5. 说明恢复兼容矩阵、reshard 边界和实际演练；
6. 根据允许丢失进度、保存开销、抢占和成本设定频率与保留策略。

常见误区：

- **“Checkpoint 就是模型权重。”** 训练恢复还可能需要 optimizer、scheduler、数据位置和自定义运行状态。
- **“只让 rank 0 保存更安全。”** 分片状态需要按框架 API 协同保存；DeepSpeed 明确要求所有相关进程参与。
- **“异步保存没有训练开销。”** staging、设备到主机复制、CPU 内存和后台 I/O 仍会消耗资源。
- **“写入完成就能恢复。”** 还要确认分片、manifest、校验、提交状态和加载兼容性。
- **“保存 seed 就能逐位复现。”** 整个算子、硬件和执行顺序也要满足确定性条件。
- **“更换 GPU 数量总能恢复。”** 只有特定框架、checkpoint 格式和并行布局支持重分片时才可行。
- **“对象存储 rename 可以原子发布整个目录。”** 后端接口不同；S3 不提供跨多个 key 的原子更新。

练习：

1. 设计一个最小训练状态 manifest，列出恢复所需的状态格式、框架版本、并行布局、训练步、数据版本和分片校验信息。
2. 画出同步保存与 DCP 异步保存的捕获、staging、上传和提交阶段，标出何时训练可以安全修改参数。
3. 分析一份只包含模型权重的文件能支持哪些操作，哪些训练状态需要重新初始化。
4. 为一次 GPU 数量变化后的恢复设计兼容性检查清单，并区分文件可读取与训练语义正确。
5. 设计一项定期恢复演练，验证恢复后的 step、scheduler、optimizer 和数据位置，并说明如何处理浮点轨迹差异。

## 10.12 本章小结

Checkpoint 是按应用状态定义的分布式快照，不只是一个模型文件。分片需要 rank 协同，manifest 和校验用于确认组成关系，commit 协议需要匹配底层存储语义。异步保存会改变 staging 和上传的时序，但不消除内存、拷贝和 I/O 成本。跨布局恢复取决于框架和格式支持；随机状态恢复也不自动保证逐位复现。保存频率和保留策略应基于恢复目标与实测开销制定，最终通过恢复演练证明可用。下一章转向容器、镜像、驱动和 CUDA 依赖环境。
