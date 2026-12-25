
# 第 16 章交接记录（2026-12-02）

- 章节：第 16 章《训练平台总览：从脚本训练到平台化训练》
- 状态：正文与章节大纲已重写；静态 Markdown 核对通过。
- 正文：`book-23-ai-infra/chapters/16-训练平台总览-从脚本训练到平台化训练.md`
- 章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/16-训练平台总览-从脚本训练到平台化训练.md`
- 研究记录：`research/book-23-ai-infra/book23-training-platform-overview-2026-12-02.md`

## 本轮处理

- 将全文按控制面、执行面和证据面组织，明确 TrainingJob 是平台语义契约而非通用 K8s API。
- 区分 Kubernetes Job 的完成/重试、训练 operator 的工作负载 API、launcher 的 worker group、tracker 的 run/artifact 与 registry 的模型版本管理。
- 区分 Pod/worker 重启、Job retry 和 checkpoint resume；加入重复启动与幂等输出的边界。
- 删除原稿中的固定成熟度等级、16 个伪造 bad case、阈值、覆盖率公式和审计脚本。
- 依据 Kubernetes Job、Kubeflow Trainer、PyTorch torchrun 和 MLflow 官方文档记录当前语义与版本边界。
- 未执行代码示例或构建 PDF。

## 核对与下一步

- 静态 Markdown 检查和 `git diff --check` 通过；章节标题与目录一致。
- 下一步按顺序处理第 17 章，继续只处理第 23 册。
