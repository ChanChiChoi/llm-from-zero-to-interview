# 第 20 章交接（2026-12-02）

- 章节：日志、指标、事件和训练状态追踪。
- 处理：重写 logs/metrics/platform domain events/traces/profiles/experiment tracking 边界；补入 job/attempt/worker/rank/run 关联、Prometheus 类型与 cardinality 权衡、Kubernetes controller 与训练状态机差异、长任务 profiler 开销、告警和留存治理；移除虚构覆盖率、固定阈值、step 子项相加和坏样本审计 demo。
- 研究记录：`research/book-23-ai-infra/book23-training-observability-2026-12-02.md`；章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/20-日志-指标-事件和训练状态追踪.md`。
- 校验：静态检查 Markdown 围栏、链接和行尾空格；`git diff --check` 通过。未运行 profiler、训练或示例代码，未读取或构建 PDF。
- 后续：按顺序继续第 21 章；完成第 23 册前不开始第 24 册。
