# 第 16 章主题思想不变重写记录（2026-12-08）

## 范围与诊断

- 直接重写 book-23-ai-infra/chapters/16-训练平台总览-从脚本训练到平台化训练.md 全章，未创建独立精修稿目录；保留有效 02a 的 16.0–16.18 标题、层级、顺序和知识范围。
- 诊断：旧稿已经列出主要组件与状态，但多个部分更像功能清单；提交、调度、launcher、失败重启、checkpoint、实验 run 和模型 artifact 之间的关系仍需读者自行拼接。
- 重写主线：以一项多 worker 微调任务贯穿提交、校验、准入、启动、训练、失败、恢复、实验记录和模型登记；每一阶段说明负责对象、动作和应留下的证据。
- 明确平台概念 TrainingJob 与 Kubernetes Job、Kubeflow Trainer API、launcher 和 experiment tracker 的边界；通过对象表和阶段表区分 Job、Attempt、worker 与 experiment run。
- 核心教学改动：区分容器重启、worker group 重启、新 attempt 和 checkpoint resume；说明前几种重启本身不保证训练状态恢复。补充 Kubernetes 可能重复启动的语义及幂等输出设计，强化 failure/retry 的工程判断。
- 增加提交/准入/运行期检查的分层、用户输入/平台决策/运行观察字段的分层，以及日志/事件/实验记录/artifact 的关联边界。流程示例标为教学流程，不伪造生产配置、日志或成功率。
- 保留第 17–24、38–41、50 章的章节分工，未把本章扩展为逐项操作手册。

## 研究依据

- 本轮联网核对 Kubernetes Job 当前文档、Kubeflow Trainer Overview 与 V2 migration、PyTorch torchrun 2.14、MLflow Tracking 与 Backend Stores 文档。
- 新事实、版本和证据边界记录在 research/book-23-ai-infra/book23-training-platform-overview-2026-12-02.md 的 2026-12-08 补充节。产品文档用于说明对应产品能力，不外推为通用平台 API。
- 修订后的正文分别引用 Kubernetes Job、Kubeflow Trainer、torchrun 与 MLflow 官方文档。
- 未声称平台在本地或目标集群执行过，也没有把任务版本记录写成 bitwise reproducibility 保证。

## 验收

- 对照 02a 检查 16.0–16.18 锚点与章节职责。
- 静态检查标题、表格/段落结构、文中 Markdown 链接、空白与 git diff --check。
- 本章未包含公式或承诺可执行代码；没有运行构建、测试或集群实验。在线产品 API 仍应以目标部署版本核对。
