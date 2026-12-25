# 第 23 册第 12 章交接

- 日期：2026-12-02
- 状态：第 12 章正文修订和对应章节大纲已完成。
- 本轮遵从用户要求，未读取既有 progress 文件，也未打开或构建 PDF。

## 文件

- 正文：book-23-ai-infra/chapters/12-kubernetes与gpu资源管理.md
- 章节大纲：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/12-kubernetes与gpu资源管理.md
- 研究证据：research/book-23-ai-infra/book23-kubernetes-gpu-resource-management-2026-12-02.md

## 修改摘要

- 重组为 GPU 资源从工作负载申请、准入、Pod 放置、节点设备分配、容器暴露到应用 ready 的完整路径。
- 将传统 Device Plugin/extended resource 与 Kubernetes DRA 分开说明，补入 DRA 核心 API 的当前稳定状态及 GPU 驱动差异。
- 更新 gang scheduling 的上游状态：Scheduling Group 为 v1.37 beta 且默认关闭，CompositePodGroup 为单独 alpha；区分 Kueue 准入与 PodGroup 调度。
- 解释 GPU Operator、MIG、time-slicing、MPS 的供应商实现边界和共享/隔离限制。
- 区分 kubelet Topology Manager 的节点内 NUMA 对齐与集群级 GPU/NIC/机柜 placement；补全 ResourceQuota、监控归因和分层排障。
- 删除无依据的碎片化比例、任意拓扑权重、固定阈值和16个合成坏样本审计 demo，替换为两个 worker 训练任务的状态跟踪。

## 依据与验收

- 事实依据见研究记录，采用 Kubernetes 官方 Device Plugin、DRA、Scheduling Group、ResourceQuota、Topology Manager 文档，以及 NVIDIA GPU Operator/device-plugin 和 Kueue 文档。
- 正文保留了 `目录.md` 中的章标题与章节链接，没有改动全册目录。
- 静态 Markdown 核对通过：代码围栏成对、内部研究链接有效、无行尾空格。
- git diff --check 通过。
- 本章不含数学公式，因此公式渲染验收不适用。YAML 片段作为说明性示例检查源码，未在集群应用或执行代码测试。
- 未读取或处理任何 PDF。

## 遗留边界与后续

- DRA 驱动、MIG/shared GPU、Scheduling Group 和 Kueue 联动依 Kubernetes、GPU Operator、设备驱动与 feature gate 版本；正文没有把它们描述成所有集群默认能力。
- 下一步按顺序修订第 13 章；完成第 23 册全部 63 章、配套指南、简介、目录及全册核对后，才开始第 24 册。
