# 第 22 章交接（2026-12-02）

- 章节：训练容错：节点失败、通信失败、OOM 和自动重试。
- 处理：重写多层重启/重试边界、节点/GPU 证据、NCCL 排障、CUDA 与 cgroup OOM 区分、数据/checkpoint/数值问题、跨层重试预算、恢复验证和诊断报告；移除固定错误清单、阈值、覆盖率/损失公式及审计 demo。
- 研究记录：`research/book-23-ai-infra/book23-training-fault-tolerance-2026-12-02.md`；章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/22-训练容错-节点失败-通信失败-oom和自动重试.md`。
- 校验：静态检查 Markdown 围栏、链接和行尾空格；`git diff --check` 通过。未运行故障注入、OOM、NCCL diagnostics 或集群示例，未读取或构建 PDF。
- 后续：按顺序继续第 23 章；完成第 23 册前不开始第 24 册。
