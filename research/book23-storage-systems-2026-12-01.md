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
