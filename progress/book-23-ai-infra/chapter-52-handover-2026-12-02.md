# 第52章交接：设计一个大模型训练平台

## 状态

第52章正文、章节契约和研究证据记录已完成。按当前任务约束，没有查阅旧 progress，也没有检查或处理 PDF。

## 文件

- 正文：`book-23-ai-infra/chapters/52-设计一个大模型训练平台.md`
- 契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/52-设计一个大模型训练平台.md`
- 研究证据：`research/book-23-ai-infra/book23-training-platform-design-current-2026-12-02.md`

## 修订要点

- 将 TrainingJob 定义为平台领域契约，分出逻辑 Run 和具体 Attempt；不要求必须以自定义 CRD 实现。
- 区分 Kubernetes Job 的完成/重试语义、Kueue 准入、Pod 放置与 launcher worker group。
- 按当前 Kubeflow Trainer v2 文档描述 TrainJob 与可复用 Runtime，旧版 Operator v1 明确作为迁移路径。
- 说明 PyTorch torchrun 故障/成员变化可能重建 worker group、rank 不稳定；训练状态恢复依赖 checkpoint 和应用协议。
- 限定有效 batch 关系仅适用于简单数据并行，避免把 TP/PP/CP 进程数当成数据并行度。
- 移除固定 queue P95/成功率门槛、综合设计 gate 和大型 Python demo，改用状态、责任边界、故障路径与取舍说明。

## 校验

- 正文和契约的28个二级标题完全一致。
- 正文无代码围栏；7个外链均为 HTTPS；显示公式定界符成对。
- 正文、契约和研究记录未发现尾随空格；正文 `git diff --check` 通过。
- 未运行测试、模型、服务或基准；未检查或构建 PDF。

## 下一步

按书册顺序继续第53章；完成第23册全部63章和6篇指南及导航后，再开始第24册。
