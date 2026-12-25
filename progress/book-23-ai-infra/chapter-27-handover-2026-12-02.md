# 第27章交接：模型服务运行时

- 日期：2026-12-02
- 章节：book-23-ai-infra/chapters/27-模型服务运行时-triton-vllm-tgi-sglang与自研runtime.md
- 状态：正文及配套章节契约、研究记录已修订；静态 Markdown、链接、代码围栏与 git diff --check 核对通过。
- 本册顺序：第1–27章已推进；下一项是第28章“Prefill、Decode、KV Cache 与推理资源画像”。第23册共有63章，本记录不表示整册完成。

## 本章处理

- 删除旧稿的统一覆盖率/准入公式、基于虚构样本的 Python runtime 审计器和伪精确性能/成本输出。
- 用 capability table 比较 Triton、vLLM、TGI、SGLang、TensorRT-LLM 和自研，按模型、硬件、scheduler/KV、接口、指标、质量、运维和维护状态核对。
- 补充 Triton dynamic batching 与生成式 LLM request scheduling 的差异，以及 engine/client TTFT、TPOT/ITL 边界。
- 更新 TGI 官方 maintenance mode 状态并标注日期，说明 runtime 支持矩阵需要按部署版本复核。
- 增加模型兼容、API 语义、分布式、quantization、fair benchmark、平台集成与自研投入判断。
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/27-模型服务运行时-triton-vllm-tgi-sglang与自研runtime.md
- 研究记录：research/book-23-ai-infra/book23-model-serving-runtime-2026-12-02.md

## 来源

- NVIDIA Triton、TensorRT-LLM 官方文档。
- vLLM 官方架构与 metrics 文档。
- SGLang 官方文档。
- Hugging Face TGI 官方维护状态说明。
- 技术边界和未验证事项见本章研究记录。

## 校验

- 章节内容已重写。
- 静态 Markdown/链接/代码围栏检查与 git diff --check 均通过。
- 未运行示例或测试；未读取或构建 PDF。
