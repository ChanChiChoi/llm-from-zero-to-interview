# 第 23 册第 9 章：存储体系研究记录

- 检索日期：2026-12-01
- 研究问题：本地 NVMe、共享/并行文件系统、对象存储和数据湖分别承担什么职责；文件 metadata、数据格式、缓存及 GPU—存储路径怎样影响大模型数据供给；版本和一致性应如何表达。
- 范围：S3 对象模型和一致性、Lustre/FSx 示例、NVIDIA GPUDirect Storage、Parquet 文件布局、Iceberg 表 metadata 和 snapshot。未比较具体云厂商价格、硬件带宽或持久性数字，也未给出通用 shard 大小。

## 主要发现

1. Amazon S3 使用 bucket、object key 和可选 version ID 标识对象。AWS 当前文档说明 S3 object PUT/DELETE 具有 read-after-write 强一致性，且同一个 key 的更新是原子的；该语义不提供跨多个 key 的原子事务，两个并发 PUT 到同一 key 也需要由应用处理并发写入风险。该服务行为不能推广到所有对象存储或所有兼容 API。
2. S3 以对象 API 管理 key/value 对象，而非 POSIX 目录树。控制台中的“文件夹”由 key prefix 呈现。对象接口、版本和服务级一致性需与文件系统挂载语义区分。
3. AWS FSx for Lustre 是当前管理型 Lustre 示例，定位于高性能文件访问工作负载。其文档说明该产品兼容 POSIX，并可连接 S3 data repository；FSx for Lustre 的性能文档将文件 metadata 放在 MDT、文件数据放在 OST，并分别描述 metadata IOPS 与 data throughput。该物理实现与服务指标是特定产品证据，不可泛化至所有 NFS、并行文件系统或 NAS。
4. NVIDIA GPUDirect Storage 文档将 GDS 描述为 GPU memory 与 storage 间的直接 DMA 数据路径，可减少 CPU system-memory bounce buffer。CPU 仍负责配置和控制路径；API 可能在不支持或不满足 direct IO 条件时回退到 compatibility path。文档指出潜在收益适用于 I/O 是瓶颈、数据路径适合 GPU first/last touch 等场景；不支持“启用 GDS 就自动绕过 CPU 且总能变快”。
5. Apache Parquet 文件由 row group、column chunk、page 和文件 metadata 构成；读者可先读 metadata，再选择需读取的 column chunks。该组织适合按列读取/分析的场景，但不自动代表对所有 LLM 训练方式最优；数据访问形状、读取引擎、解码和 shard 并行度需共同评估。
6. Apache Iceberg 将 table state 记录在 metadata 中；snapshot 表示特定时点的文件集合，manifest 记录 data/delete files 和对应统计信息。其当前规范说明 table commit 采用原子 metadata 更新，但底层原子提交机制依 table tracking/catalog 实现，规范并不统一指定。Iceberg 可使用对象存储文件操作，不意味着对象存储自身获得多对象事务。
7. 小文件会增加 open/stat/list/create 等 metadata 操作与对象请求数；增大 shard 又可能影响并行度、负载均衡和失败重读。不存在适用于所有对象存储、文件系统、worker 数和模型数据的固定文件大小门槛，应以服务和作业访问模式基准确定。
8. GPU 数据读取排障要区分存储 I/O、网络、文件 metadata、CPU 解析/tokenization、dataloader 排队与 H2D 拷贝。GPU 利用率偏低是观察信号，不是存储故障诊断结论；应以 GPU/worker timeline、I/O 与服务端观测在同一任务时段对齐验证。

## 来源与证据边界

### Amazon S3 — What is Amazon S3? and data consistency model

- URL：<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html>
- 支持：bucket/object/key/version 模型；当前 S3 服务对对象 PUT/DELETE 的强 read-after-write 一致性；单 key 原子更新；无跨 key 原子更新；服务访问控制概览。
- 边界：AWS S3 自己的语义，不是 S3-compatible 服务或对象存储产品的通用保证。桶配置与对象写入的一致性语义也须区分。

### Amazon FSx for Lustre User Guide

- 总览：<https://docs.aws.amazon.com/fsx/latest/LustreGuide/>
- 性能与 MDT/OST：<https://docs.aws.amazon.com/fsx/latest/LustreGuide/performance.html>
- 支持：FSx for Lustre 当前服务的 POSIX 文件接口、S3 data repository 集成、MDT metadata 与 OST file data 设计，以及分开的 metadata/data performance observability。
- 边界：一个管理型 Lustre 产品与服务版本示例；不要将其产品等级、性能数字、配置或元数据能力泛化到所有文件系统。

### NVIDIA GPUDirect Storage

- 总览指南：<https://docs.nvidia.com/gpudirect-storage/overview-guide/>
- 直接 I/O 条件：<https://docs.nvidia.com/gpudirect-storage/o-direct-guide/gpudirect-storage-requirements.html>
- 支持：GPU—存储 DMA 路径、CPU 控制面、cuFile 与文件系统支持条件、O_DIRECT 相关约束及兼容路径。
- 边界：NVIDIA GDS API、GPU/驱动/系统和 filesystem 支持矩阵；不是所有任务均适用，直接路径和性能须实测。

### Apache Parquet — File Format and Concepts

- 文件格式：<https://parquet.apache.org/docs/file-format/>
- concepts：<https://parquet.apache.org/docs/concepts/>
- 支持：列块和文件 metadata 组织；row group、column chunk 与 page 的层级语义。
- 边界：文件格式规范不规定某数据系统/训练任务的最佳 shard 尺寸或端到端训练吞吐。

### Apache Iceberg Specification

- URL：<https://iceberg.apache.org/spec/>
- 支持：metadata、snapshot、manifest、data file 之间关系；metadata 更新与并发提交的一般模型；catalog/表跟踪实现负责具体提交机制。
- 边界：Iceberg 规范随 format version 演进，字段和 manifest 细节依表格式版本变化；不要将其表级事务语义扩展成底层存储服务的任意多对象事务。

## 对章节修订的影响

- 将章节从“存储产品类型清单”改为工作负载、接口、访问形状、metadata、缓存与一致性的系统分层。
- 将 S3 的强一致语义限定到 AWS 当前对象 API，并指出单 key 与多 key 原子性不同。
- 用 FSx for Lustre 展示并行文件系统的 metadata/data 分离测量，删除对“共享文件系统”作无条件同一实现和性能判断。
- 解释 Parquet 的列式布局但不宣称其必然适合大模型训练；将小文件/分片调整写成需对照服务与 worker 并行度的实验。
- 区分 GDS 的 direct path、CPU control path 和 compatibility fallback；不承诺性能倍增。
- 删除 16 个硬编码失败样本、指标覆盖率门槛、任意吞吐/恢复时限、通用成本数字与伪精确公式；将 checkpoint 细节移交第10章。

## 2026-12-08 当前资料核验补充

### 新核实的事实与边界

1. NVIDIA 当前 GPUDirect Storage 文档把文件系统访问的 cuFile 与对象存储解决方案的 cuObject 分成不同接口入口。GDS 描述的是 storage 与 GPU memory 之间的 DMA 路径；支持条件、安装、实际路径和性能验证仍依具体文件系统或对象存储集成、驱动、平台和 API。路径条件不满足时，cuFile 可按兼容模式经过 CPU system-memory bounce buffer；“直接”不表示 CPU 控制工作消失，也不保证端到端训练必然加速。
2. PyTorch 2.15.0+cu132 的数据加载教程将多进程 worker、prefetch、pinned memory、worker 持久化和 H2D overlap 作为可分别评估的数据路径控制点；教程也说明 worker/预取会增加内存和共享内存使用，基准结果只对应其示例数据集与环境。可据此解释观测位置和测量方法，不能把示例 worker 数或 speedup 当作通用配置。
3. Svogor 等人的 2022 年技术报告研究 PyTorch 在高时延存储和大量图像文件访问下的数据加载问题。摘要报告其特定分类任务与 ConcurrentDataloader 的测试结果；这支持“loader 和文件访问模式可共同影响 GPU 等待”的问题判断，但不支持将其加速比例推广到其他模型、数据集、存储或训练栈。
4. 当前 AWS FSx for Lustre 性能文档仍将 metadata IOPS 与文件数据吞吐分开说明，并具体定义 MDT 存 metadata、OST 存文件内容。这是该服务当前的可观测模型，不是所有共享文件系统的通用内部结构。
5. AWS 当前 S3 用户指南明确：对象 PUT/DELETE 的 read-after-write 强一致性、单 key 更新原子、同时 PUT 同 key 的 last-writer-wins，以及跨 key 无原子更新均为 S3 自身语义；bucket 配置有不同的一致性模型。不能推广到所有对象存储或兼容 API。
6. Iceberg 当前 Reliability 文档说明其表提交以原子地切换当前 table metadata 为基础，支持快照一致读取和并发写入的乐观冲突处理。底层 catalog/表跟踪实现如何提供原子更新仍需按使用的实现核验；该表级协议不把底层对象存储变成通用多对象事务系统。
7. Parquet 文件格式文档说明 reader 先读文件 metadata 来定位所需 column chunks，随后读取对应列块。该事实支持解释列式读取和 metadata 的关系，但不决定某个训练 loader 的最佳文件格式或 shard 粒度。

### 来源与证据边界

#### NVIDIA GPUDirect Storage 当前文档

- GPUDirect Storage 文档入口：<https://docs.nvidia.com/gpudirect-storage/>
- Functional Overview：<https://docs.nvidia.com/gpudirect-storage/overview-guide/functional-overview.html>
- O_DIRECT Requirements：<https://docs.nvidia.com/gpudirect-storage/o-direct-guide/gpudirect-storage-requirements.html>
- 支持：当前文档的 cuFile / cuObject 分工、storage—GPU DMA 路径、兼容模式、文件系统和 I/O 条件。
- 边界：NVIDIA GDS 支持矩阵和当前 API；不代表任意对象服务自动支持 GDS，也不证明完整训练的端到端收益。

#### PyTorch 2.15 数据加载教程

- 标题：Data Loading Optimization in PyTorch
- URL：<https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html>
- 版本：PyTorch Tutorials 2.15.0+cu132。
- 支持：DataLoader worker、prefetch、共享内存、pinned memory 与 H2D overlap 的配置关系，以及教程样例中的内存/性能观察。
- 边界：教程 benchmark 使用其自己的 dataset、代码与环境；不用于给目标任务承诺 speedup 或通用 worker 数。

#### 高时延存储下的 PyTorch loader 技术报告

- 作者：Ivan Svogor、Christian Eichenberger、Markus Spanring、Moritz Neun、Michael Kopp。
- 标题：Profiling and Improving the PyTorch Dataloader for high-latency Storage: A Technical Report (2022)。
- URL：<https://arxiv.org/abs/2211.04908>
- 支持：作者摘要所描述的高时延存储、大量图像文件和数据加载管线问题；提供专项基准与并发加载器的研究线索。
- 边界：报告中的任务和实验结果限于作者声明的分类负载、数据和环境；不外推加速数字。

#### AWS 存储文档

- S3 对象模型和一致性：<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html>
- FSx for Lustre performance：<https://docs.aws.amazon.com/fsx/latest/LustreGuide/performance.html>
- 支持：AWS 当前服务对 key、PUT/DELETE、版本、MDT/OST、metadata IOPS 与数据指标的明确说明。
- 边界：仅为 AWS 产品语义和观测方式示例，不代表所有 S3-compatible 服务或并行文件系统。

#### Apache 格式与表可靠性文档

- Parquet File Format：<https://parquet.apache.org/docs/file-format/>
- Iceberg Reliability（当前文档为 1.12.0）：<https://iceberg.apache.org/docs/latest/reliability/>
- 支持：Parquet metadata 与 column chunk 读取关系；Iceberg table metadata 原子提交、snapshot 读取和冲突重试机制。
- 边界：具体提交行为依 Iceberg format version、catalog 和实现；Parquet 规范不决定训练系统的格式选型。
