# 第23册第56章交接记录

## 本次完成

- 按章节契约重写大模型评估与实验平台，覆盖目标和数据版本、Suite、Eval Run/Job、推理 runner、Metric Engine、judge、人评、样本级结果、切片、实验追踪、报告、release gate、在线实验、缓存、安全、成本和运行观测。
- 强调每个 run 固定被测版本、数据、代码/环境、运行参数、指标和 judge 配置；报告区分完整、部分完成、失败、重试和样本级结果。
- 更新 OpenAI Evals 产品状态：API/dashboard 于 2026-11-30 停服；保留资产可导出和评估工具可迁移原则。
- 删除旧稿中切片覆盖、污染率、加权总分、judge-human 一致率等公式拼成的统一平台门槛，以及大型 toy Python 审计器。

## 文件

- 正文：book-23-ai-infra/chapters/56-设计一个大模型评估与实验平台.md
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/56-设计一个大模型评估与实验平台.md
- 研究记录：research/book-23-ai-infra/book23-evaluation-experiment-platform-design-2026-12-02.md

## 研究依据与边界

- OpenAI 官方评估和 Agent workflow 指南：目标/代表性案例/持续评估，以及对 final output 与中间动作进行检查。
- MLflow GenAI 文档：评估数据集、trace 案例筛选和版本比较作为产品实例。
- HELM 与 MT-Bench 论文：多场景/多指标评估、LLM judge 的位置/长度/自偏好风险。
- Kubernetes Job：批执行、并行、重试和可能重复启动；批执行控制器不实现评估数据语义。
- Microsoft Research SRM 案例：实验流量/事件分配异常应先调查数据质量。
- OpenTelemetry GenAI 语义约定仍是 Development，样本内容采集需要显式管理。
- 未部署任何评估产品或线上实验系统；分布、样本量、指标阈值和数据权限由具体业务验证。

## 校验

- 正文与契约的 29 个二级标题逐项一致。
- 正文含 7 个 HTTPS 来源链接；无代码围栏、尾部空行或未闭合展示公式。
- 已运行 git diff --check -- book-23-ai-infra/chapters/56-设计一个大模型评估与实验平台.md，无输出。

## 下一步

继续第23册第57章模型仓库与发布系统；全部63章、6份指南、简介、目录和相关导航完成后，再开始第24册。
