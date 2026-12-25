# 第 23 册第 7 章交接：GPU 集群架构

- 日期：2026-12-01
- 状态：正文、章节契约与研究记录已完成。
- 修改文件：
  - 正文：`book-23-ai-infra/chapters/07-gpu集群架构-单机多卡-多机多卡和机柜级互联.md`
  - 章节契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/07-gpu集群架构-单机多卡-多机多卡和机柜级互联.md`
  - 研究记录：`research/book-23-ai-infra/book23-gpu-cluster-topology-2026-12-01.md`
- 修订重点：将重点收敛到 GPU/CPU/NUMA/NIC/存储路径、scale-up/scale-out 与 rack-scale 域、任务并行组放置、故障隔离和分层验证；区分拓扑盘点、设备 affinity、链路功能、NCCL 微基准和应用 trace 的证据范围。
- 清理内容：删除总 HBM 视为共享池、固定带宽通信公式、任意 oversubscription/故障阈值、16 项 hard gate 和虚构“1好+16坏”拓扑 demo；不再把 PCIe/NVSwitch 适用场景、物理资源池隔离或 tensor-parallel 同机放置写成绝对规则。
- 验收：复读正文、章节契约和研究记录；`git diff --check` 通过；未运行测试或构建，未读取仓库 PDF，也未读取已有 progress 记录。
- 研究来源与边界：见 `research/book-23-ai-infra/book23-gpu-cluster-topology-2026-12-01.md`。当前 NVIDIA 设备/框架文档和 rack-scale 数字按产品与版本限定；微基准不替代应用性能测量。
- 下一步：继续第 23 册第 8 章，完成全册全部 63 章、6 篇指南、简介与目录后再开始第 24 册。
