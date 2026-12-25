# 第 23 册第 9 章交接：存储体系

- 日期：2026-12-01
- 状态：第 9 章正文、章节契约和研究记录已完成；下一步处理第 10 章。
- 范围：本地 NVMe、共享/并行文件系统、对象存储、数据湖与 catalog、Parquet 与 shard、GPU—存储路径、版本和端到端瓶颈定位。
- 依据：按用户要求未读取既有 progress；依据当前写作规范和已完整阅读的原章修订。未查看、生成或构建 PDF。

## 本次改动

- 正文：book-23-ai-infra/chapters/09-存储体系-本地盘-共享文件系统-对象存储和数据湖.md
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/09-存储体系-本地盘-共享文件系统-对象存储和数据湖.md
- 研究记录：research/book-23-ai-infra/book23-storage-systems-2026-12-01.md

## 修订要点

- 将介质/服务、访问接口、文件布局、表格式和数据治理拆分，避免把数据湖描述成单一存储类型。
- 将 AWS S3 对象模型与 PUT/DELETE read-after-write 语义限定在 AWS 文档，并说明单 key 原子与多 key 事务不是一回事。
- 以 FSx for Lustre 的 MDT/OST 观测说明 metadata 和数据路径可能分别成为瓶颈，不把单一实现推广至所有共享文件系统。
- 根据 Parquet 规范说明 row group 与 column chunk，按读取形状讨论格式和 shard；不指定普遍最优格式或文件大小。
- 根据 NVIDIA GDS 文档写明 direct path、CPU control path 和兼容回退条件；不承诺通用加速收益。
- 删除 16 个硬阈值坏样本、审计门槛、未证实吞吐/时限和伪精确公式；将 checkpoint 生命周期细节收回第10章。

## 研究来源与限制

来源和证据边界记于 research/book-23-ai-infra/book23-storage-systems-2026-12-01.md，包括 AWS S3、AWS FSx for Lustre、NVIDIA GPUDirect Storage、Apache Parquet 和 Apache Iceberg 官方文档。产品服务语义和性能数字不推广至其他服务；分片、缓存和直接 I/O 收益要求在目标任务中实测。

## 验收与下一步

- git diff --check 针对本章正文、契约和研究记录通过。
- 静态核对确认行尾空白、章节标题数、围栏配对及相对研究记录链接正常；正文含 7 个外部来源链接。
- 未运行测试、PDF 构建或 PDF 检查。
- 下一章：第 10 章《Checkpoint 存储、加载、恢复和生命周期管理》。
- 整体顺序：第 23 册全书（63 章、6 份 guide、简介与目录）完成后，才开始第 24 册。
