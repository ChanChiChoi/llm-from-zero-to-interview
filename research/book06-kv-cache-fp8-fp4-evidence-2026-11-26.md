# 第六册第十六章：低精度 KV Cache 证据核对（2026-11-26）

## 研究问题与范围

复核 FP8 KV 的数值与 serving 执行边界、当前 vLLM/SGLang 接口、以及 FP4 KV 仍处于何种实现阶段。检索日期为 2026-11-26；优先查看 OCP 格式规范、runtime 官方文档、vLLM 工程团队报告和作者预印本。章节开篇的 128K 排查案例是教学设定，不是生产事件。

## 核对结果

| 来源 | 来源支持的事实 | 证据边界 |
| --- | --- | --- |
| [OCP OFP8 v1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-06-20-pdf) | E4M3/E5M2 的编码、最大有限值、特殊值和转换规则。 | 规范不决定 runtime 的 scale 算法、attention kernel 或 cache page layout。 |
| [vLLM 当前 Quantized KV Cache 文档](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) | 访问当日文档公开 per-tensor 与 per-attention-head scale；per-head 限于 Flash Attention backend 并需要 llm-compressor 校准路径；默认 scale 为 1.0；支持按层号或 attention-layer 类型跳过量化。 | `latest` 为动态文档。部署前须固定实际 vLLM、backend、硬件与校准版本。 |
| [SGLang Quantized KV Cache 文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx) | 访问当日文档明确将 FP4 KV 标为 experimental；列出 `nvfp4` 的 16-value E2M1、E4M3 block scale 与 per-tensor global scale，以及与 OCP 1×32 MXFP4 不同的 `fp4_mx_block16` recipe；还给出 SM100 page/head-dimension 条件、SM120 XQA 路径、当前 scale 接口和初步准确率表。 | `main` 会变化；文档中的支持限制和初步 PR 结果都必须绑定提交、模型、backend 与任务。该文档列出的 FP8 E4M3 最大值 ±240 与 OCP OFP8 v1.0 的 ±448 不同，使用时不能只按 dtype 名称推断数值语义。 |
| [vLLM FP8 KV/attention 验证报告](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html) | 报告的 `--kv-cache-dtype fp8`/FlashAttention 3 路径也在 FP8 域执行 QK 和 score-value attention 计算；H100、Llama-3.1-8B、128K needle case 曾从 BF16 91% 降至 FP8 13%，两级累加修复后为 89%；报告还分别给出 ITL slope、intercept、break-even、吞吐和 TTFT 边界。 | 这不是“只改变 KV payload”的单因素实验；数字绑定报告版本、模型、硬件、backend、scale、shape 和并发。未校准 scale=1.0 的结果不能替代目标 workload 校准。 |
| [NVFP4-MLA，arXiv v1](https://arxiv.org/abs/2611.18972)、[BitDecoding-FP4，arXiv v1](https://arxiv.org/abs/2611.09825)、[AscMLA，arXiv v1](https://arxiv.org/abs/2611.26106) | 分别展示 MLA 中 FP4 cache 与 attention 联合设计、native FP4 KV decode 的算法/系统协同、以及 MLA 的非对称 K/V scale 与 scale 传输流水。 | 均为作者提交的预印本结果；硬件、模型、kernel 和评测负载特定，不能视为通用 serving runtime 的已交付能力。 |

## 使用边界

本轮没有在目标 GPU/runtime 上运行 kernel、章节代码或性能评测；没有执行 PDF 公式渲染，也没有进行读者试读。章节中所有合成数值用于教学推演，SGLang 与 vLLM 的数字保留各自配置条件。
