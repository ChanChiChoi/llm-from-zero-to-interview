# 第23册第29章交接：Continuous Batching、PagedAttention 和队列调度

日期：2026-12-02

## 完成内容

- 重写请求级与迭代级调度、Continuous Batching 生命周期、KV block 关系、每轮预算、队列公平、准入、取消和调度观测。
- 保留有限的 block 尾部空位算例，明确其不含共享前缀、保留缓存和 runtime 元数据。
- 区分论文机制和 vLLM、TensorRT-LLM、SGLang 的版本特定调度行为。
- 删除原稿固定阈值、覆盖率门禁、未说明口径的调度公式和大型玩具 scheduler/audit demo。
- 新建本章章节契约与研究证据记录；未修改目录标题、plan.md、PDF 或其他册。

## 依据

详见 [本章研究记录](../../research/book-23-ai-infra/book23-continuous-batching-scheduler-2026-12-02.md)，来源包括 ORCA 和 PagedAttention 论文、vLLM scheduler/preemption 文档、NVIDIA TensorRT-LLM backend 文档及 SGLang 官方调优说明。

## 验收

- 章节、契约、研究记录和本交接的静态 Markdown、链接、代码围栏检查通过。
- 定向 git diff --check 通过。
- 未运行测试、示例或 PDF 构建。
