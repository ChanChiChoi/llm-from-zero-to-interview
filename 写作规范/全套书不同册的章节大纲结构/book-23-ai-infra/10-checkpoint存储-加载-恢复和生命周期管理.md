# 第 10 章 Checkpoint 存储、加载、恢复和生命周期管理

## 章节契约

本章回答：分布式训练如何形成可验证的一致状态快照，怎样把分片保存到存储并只发布完整版本，以及中断后怎样恢复到兼容的并行布局并验证继续训练。核心是区分模型权重导出与训练状态恢复、状态捕获与后台 I/O、上传完成与版本提交、可恢复性与逐位可复现性。

读完后，读者应能：

1. 区分模型权重 checkpoint、训练状态 checkpoint 和 activation checkpointing。
2. 根据具体训练框架判断必须保存哪些 model/optimizer/runtime/application state，而不是把状态清单当作所有任务的固定格式。
3. 解释分布式 rank 协同、分片、manifest、校验、commit 和恢复验证各自解决的问题。
4. 说明异步保存可能仍发生 staging/数据拷贝、CPU 内存占用和 I/O 竞争，并处理 in-flight futures 与失败。
5. 制定恢复兼容策略，区分模型 warm start、同布局 resume 和框架支持的 reshard/elastic resume。
6. 在对象存储与文件系统上使用符合后端语义的发布流程，避免假定多对象更新和目录 rename 普遍原子。
7. 以允许丢失的训练进度、保存开销、恢复目标、故障记录和存储成本制定保存间隔及保留策略。
8. 通过定期恢复演练验证状态、版本和应用进度，而非只检查保存 API 返回成功。

不在本章展开：节点/容器运行环境修复（第11章），训练平台恢复调度实现（第22章），对象存储和文件系统总览（第9章），模型发布仓库（第38章）。本章把故障调度作为 checkpoint 生命周期的调用方，并把存储后端的通用语义留给第9章。

## 10.0 范围与资料

说明 checkpoint 对应分布式程序状态，不只是模型文件；引用当前 PyTorch Distributed Checkpoint、PyTorch DCP async recipe、DeepSpeed checkpoint API、AWS S3 对象一致性和 PyTorch 确定性文档。研究记录见 [book23-checkpoint-lifecycle-2026-12-01.md](../../../research/book23-checkpoint-lifecycle-2026-12-01.md)。框架能力按版本说明，不能推广成通用格式。

## 10.1 三种不同的“Checkpoint”

区分可发布/推理使用的模型权重、用于续训的训练状态快照，以及训练中为节省显存而重算激活的 activation checkpointing。说明训练状态可以导出模型权重，但权重文件通常不能单独还原完整 optimizer、学习率和数据游标状态。

## 10.2 要恢复哪些状态

介绍可接受丢失进度、恢复时间与保存开销的关系。列举可能需要保存的 model、optimizer、scheduler、step、precision scaler、RNG、sampler/data cursor、并行配置、代码/模型/数据版本；指出具体状态由应用和框架明确收集，库不会自动捕获所有训练进程状态。保存 RNG 也不等于逐位复现。

## 10.3 分布式写入与分片

说明多个 rank 可能持有不同 shard 或 optimizer state，保存 API 对 collective、参与 ranks 和 state dict 有框架特定约定。用 PyTorch DCP 与 DeepSpeed 作版本化实例，避免硬编码一个文件/rank 或要求 rank 0 单独写完整状态。解释分片可并行读写和重分片，但文件数、metadata、CPU/GPU 内存和写入并发都要测量。

## 10.4 同步与异步保存

同步保存在一致状态捕获、等待和 I/O 完成间有阻塞；异步保存须区分 staging/快照复制和后台上传。以 PyTorch DCP async_save 为实例，说明 CPU staging、D2H 开销、内存与多个 in-flight 请求管理，保存 future 完成前不能假设对象可恢复。不得用一个固定重叠比例公式推断可见保存时间。

## 10.5 Manifest、校验与提交

设计 manifest 中的必要元数据：checkpoint ID、全局 step、state schema、框架/代码版本、并行布局、数据位置、分片列表、校验摘要与完成状态。描述写入新版本空间、确认每个参与 rank 完成、校验内容、发布 manifest/commit pointer 的流程。文件系统和对象存储的原子性不同；以 S3 单对象更新原子、没有多 key 原子更新为例说明后端适配，不把 rename 当普遍提交协议。

## 10.6 加载、warm start 与兼容性

恢复前先读取标记/manifest、检查状态类型和框架版本，再验证模型结构、optimizer/scheduler、数据游标和并行布局。区分 model-only warm start、same-layout resume 与重分片恢复。以 PyTorch DCP 的 load-time reshard 能力和 DeepSpeed ZeRO/Universal Checkpoint 版本边界为例；任何跨 world size、parallelism、框架版本或模型变更都要按具体格式支持矩阵验证，不能静默吞掉关键状态缺失。

## 10.7 恢复状态不等于逐位复现

基于一次 checkpoint 的实测捕获/写入时长、任务故障与抢占记录、允许丢失的进度和存储压力选择间隔。说明越频繁通常增加 I/O 与管理负担，过稀则增加中断后的重算；不引入单一“最优间隔”公式。提及平台要给有序终止留出保存时间，但调度通知/宽限时间由执行环境决定。

## 10.8 保存频率、抢占和恢复目标

分层讨论最近恢复点、重要里程碑、最佳评估结果、发布权重、已完成作业和未完成临时对象。说明训练状态与发布权重生命周期不同；清理前确认可恢复版本和依赖关系。保留最近若干份只是可配置策略示例，不把 N 值或存储费用写成普遍最佳实践。

## 10.9 保留策略、成本与监控

监控最近一次成功 commit 的时间、保存/加载耗时分布、失败和重试、数据字节、分片/metadata 数、待处理异步请求、临时对象积压、恢复成功和恢复后的训练状态。演练覆盖正常恢复、缺片/校验失败、框架/布局变化和真实存储后端，并比较 step、学习率、数据游标及 optimizer state；逐位相同需额外满足确定性条件。

## 10.10 故障案例：写入成功但无法恢复

以保存结果出现但读取失败的案例说明“API 写入成功”“所有 shard 完成”“manifest 校验通过”“版本已提交”“目标框架可加载”是不同状态。按日志、对象清单、校验和、提交指针与恢复日志寻找断点；不给虚构生产数据或唯一根因。

## 10.11 面试回答、常见误区与练习

回答框架包括状态范围、并行写入协议、一致捕获、验证后提交、兼容性策略、恢复演练、RPO/RTO/成本取舍。纠正“只要 rank 0 保存”“权重文件就能续训”“异步代表训练完全不阻塞”“所有框架都能改 GPU 数恢复”“rename 在任何存储都原子”“保存种子保证逐位复现”等说法。练习包含 manifest、失败状态机、reshard 兼容边界和恢复演练设计。

## 10.12 本章小结

收束：checkpoint 是按应用状态定义的分布式快照；分片、manifest、校验与 commit 使版本可解释；异步保存有 staging 和内存成本；跨布局恢复需框架/格式支持；保存策略根据允许损失、测得开销和恢复目标制定；只有恢复演练能证明系统可恢复。衔接第11章容器、驱动和 CUDA 环境。

## 证据与教学边界

PyTorch DCP、async_save 和 DeepSpeed 示例只描述相应框架/版本。AWS S3 原子性只描述对象 key 级服务语义。分布式状态里包含哪些额外状态由训练代码负责定义；检查点格式兼容、重分片和确定性都不能靠术语本身保证。删除通用最优频率、带宽系数、成本数值、固定恢复门槛和审计覆盖率公式。
