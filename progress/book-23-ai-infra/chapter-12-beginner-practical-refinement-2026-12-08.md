# 第 23 册第 12 章精修记录（2026-12-08）

## 本次目标

面向零基础读者，以一项双 worker GPU 训练任务为线索，讲清 Kubernetes 从准入、Pod 放置、GPU 分配、容器启动到应用 ready 的路径；帮助读者用可观察证据区分 Pending、设备不可见和 worker 未就绪，并能与资深项目工程师讨论资源形状、拓扑、共享和版本边界。

## 修改文件

- 正文：`book-23-ai-infra/chapters/12-kubernetes与gpu资源管理.md`
- 研究证据：`research/book-23-ai-infra/book23-kubernetes-gpu-resource-management-2026-12-02.md`，更正 DRA 核心 API GA 版本并追加 2026-12-08 官方资料复核。

## 教学调整

- 按同一训练任务贯穿资源画像、传统 Device Plugin/DRA 申请、队列、gang、节点放置、kubelet 设备分配、容器运行与 worker readiness。
- 用“总空闲卡数够但每个节点形状不合适”解释 GPU 碎片；用不同故障状态说明排查组件。
- 区分 Kubernetes 核心机制、NVIDIA Operator/驱动能力和 Kueue 工作负载准入，标注版本、feature gate 与组合限制。
- 简化 GPU sharing、quota、拓扑、monitoring 等术语首次出现时的解释。
- 保留 02a 契约中的 12.0–12.19 锚点，在原章节文件直接替换正文。

## 研究依据与边界

2026-12-08 复核 Kubernetes v1.34 DRA GA、Device Plugin、ResourceQuota、Topology Manager、v1.37 Workload/PodGroup beta、Kueue all-or-nothing 与 Workload-Aware Scheduling 限制，以及 NVIDIA GPU Operator DRA、Device Plugin、MIG、time-slicing、MPS 的当前文档。未执行实际 GPU 集群调度、DRA claim、gang、共享或指标归因实验；正文不伪造集群事件或性能数据。

## 静态检查

- `git diff --check` 对正文和研究记录通过；未跟踪进度记录也单独检查了尾随空格和冲突标记。
- 正文 12.0–12.19 H2 与 02a 对应标题逐项一致；代码围栏成对，本地研究链接存在。
- 未运行测试套件、PDF 构建或集群实验。

## 后续

第 23 册后续章节仍待逐章审阅。本章完成不表示本册或书系精修完成。
