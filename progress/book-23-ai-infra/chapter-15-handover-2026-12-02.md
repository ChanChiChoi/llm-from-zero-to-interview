
# 第 15 章交接记录（2026-12-02）

- 章节：第 15 章《集群容量规划：GPU 数量、网络带宽、存储吞吐和利用率》
- 状态：正文与章节大纲已重写；本轮静态核对通过。
- 正文：`book-23-ai-infra/chapters/15-集群容量规划-gpu数量-网络带宽-存储吞吐和利用率.md`
- 章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/15-集群容量规划-gpu数量-网络带宽-存储吞吐和利用率.md`
- 研究记录：`research/book-23-ai-infra/book23-cluster-capacity-planning-2026-12-02.md`

## 本轮处理

- 重组容量规划闭环，区分安装、健康、可调度、分配和有效服务能力。
- 删除将任务类型 GPU-hours、平均利用率、峰值余量等机械相乘的伪精确公式、固定阈值、编造的16类失败样例及模拟验收脚本。
- 保留并重写有量纲的首轮估算：GPU-hours、SLO 下实测推理副本、网络平均传输下界、数据读取率、checkpoint 写入吞吐和保留容量；逐项写明其平均估算边界。
- 引入并发/任务形状、异构 GPU、目标 SLO、NCCL collective/rank、存储真实访问模式和故障场景验证。
- 依据 NVIDIA NCCL Tests、DCGM，MLPerf Training/Storage，PyTorch Distributed Checkpoint 和 Google SRE 容量实践记录来源。
- 未运行正文示例或构建 PDF。

## 核对与下一步

- 静态 Markdown 检查和 `git diff --check` 通过；章节链接指向官方资料。
- 章节标题与目录一致，无需改动目录。
- 下一步按顺序处理第 16 章，继续只处理第 23 册。
