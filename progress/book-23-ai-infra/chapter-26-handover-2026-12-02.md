# 第26章交接：推理平台总览

- 日期：2026-12-02
- 章节：book-23-ai-infra/chapters/26-推理平台总览-从单模型服务到多模型平台.md
- 状态：正文及配套章节契约、研究记录已修订；静态 Markdown、链接、代码围栏与 git diff --check 核对通过。
- 本册顺序：第1–26章已推进；下一项是第27章“模型服务运行时”。第23册共有63章，本记录不表示整册完成。

## 本章处理

- 将正文重组为从服务目标、对象模型、控制面/数据面到请求准入、runtime、扩缩容、发布、保护、观测和成本的在线请求生命周期。
- 区分 client TTFT、engine TTFT、TPOT、ITL、端到端与队列等待的测量边界。
- 区分传统动态 batching 与 LLM 生成式请求调度，说明扩缩容冷启动和流式部分响应后的重试语义。
- 移除固定 TTFT/TPOT、KV 使用率、成本和错误门槛，以及大段 toy audit code 和输出。
- 记录截至 2026-12-02 TGI 官方文档标注 maintenance mode，选型时需核对运行时维护状态。
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/26-推理平台总览-从单模型服务到多模型平台.md
- 研究记录：research/book-23-ai-infra/book23-inference-platform-overview-2026-12-02.md

## 来源

- vLLM architecture、metrics 和 benchmark 官方文档。
- NVIDIA Triton model configuration/metrics 文档。
- Hugging Face TGI 官方文档。
- OpenTelemetry Context Propagation 文档。

## 校验

- 章节内容已重写。
- 静态 Markdown/链接/代码围栏检查与 git diff --check 均通过。
- 未运行示例或测试；未读取或构建 PDF。
