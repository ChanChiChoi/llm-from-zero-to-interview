# 第 23 册第 8 章交接：网络基础、RDMA 与集合通信

- 日期：2026-12-01
- 状态：第 8 章正文、章节契约和研究记录已完成；下一步处理第 9 章。
- 范围：网络与 fabric、RDMA/GPUDirect RDMA、InfiniBand、RoCE、Ethernet、集合通信语义与算法选择、并行策略通信模式、分层排障。
- 依据：按用户要求未读取既有 progress；依据当前写作规范和已完整阅读的原章修订。未查看、生成或构建 PDF。

## 本次改动

- 正文：book-23-ai-infra/chapters/08-网络基础-infiniband-roce-以太网和集合通信.md
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/08-网络基础-infiniband-roce-以太网和集合通信.md
- 研究记录：research/book-23-ai-infra/book23-network-collectives-2026-12-01.md

## 修订要点

- 区分网络/fabric、主机与 GPU 数据路径、collective 语义和应用关键路径。
- 将 Ethernet、RoCE 与 InfiniBand 的比较改为部署条件和验证项，移除“普通 Ethernet 天然不适合大规模训练”和一刀切的 RoCE lossless 断言。
- 解释 RDMA 和 GPUDirect RDMA 的数据路径、注册及同步限制，不再称其为 CPU 完全绕过或自动零拷贝。
- 按 NCCL 文档说明 AllReduce、AllGather、ReduceScatter、Broadcast；将 Ring/Tree 作为算法模型，说明 NCCL 的选择依拓扑、版本等变化。
- 加入 DP、FSDP/ZeRO、TP、PP、EP 的常见通信关系及框架版本边界；增加从 rank 关键路径到 NIC/fabric 的诊断表与证据化案例。
- 删除原章虚构的固定硬阈值审核演示、绝对网络优劣和未证实的算法性能结论。

## 研究来源与限制

来源和边界记于 research/book-23-ai-infra/book23-network-collectives-2026-12-01.md，包括 IBTA、NVIDIA NCCL 2.32.3、CUDA GPUDirect RDMA 13.5、NVIDIA Cumulus Linux RoCE 文档、Megatron Core 与 PyTorch FSDP 官方文档。带宽、配置和收益均要求目标集群实测；不得从单一产品文档推导所有供应商的配置规范。

## 验收与下一步

- git diff --check 针对本章正文、契约和研究记录通过。
- 未发现本章相关文件行尾空格；契约中的相对研究记录链接存在。
- 未运行测试、PDF 构建或 PDF 检查。
- 下一章：第 9 章《存储体系：本地盘、共享文件系统、对象存储和数据湖》。
- 整体顺序：第 23 册全书（63 章、6 份 guide、简介与目录）完成后，才开始第 24 册。
