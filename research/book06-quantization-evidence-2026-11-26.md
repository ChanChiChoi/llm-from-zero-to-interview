# 第六册第七章：量化部署证据核对（2026-11-26）

## 研究问题与范围

核对本章量化部署讲解中的当前 runtime 支持边界，以及 KV Cache 压缩从存储节省到服务质量、延迟和吞吐的证据链。重点覆盖 Transformers/vLLM 的量化入口、TensorRT-LLM 的 active KV 与 cold-page 路径、TurboQuant 的服务级评测。检索日期为 2026-11-26；直接打开官方文档和作者/工程团队技术说明，并在页面内查找 `NVFP4`、`KVCM V2`、`SM100`、`4bit-nc`、`k3v4-nc` 与 `0.20.2` 等关键词。

## 核对结果

| 来源与核对项 | 来源支持的事实 | 证据边界 |
| --- | --- | --- |
| Transformers Quantization Overview | 当前文档区分加载完整精度 checkpoint 时量化、直接加载已有量化 checkpoint；方法支持与 checkpoint/config 关联。页面以 8B 模型说明 BF16 与低 bit 存储量级。 | 动态文档不代表所有模型都能用任一方法；估算值不是目标 artifact、runtime 显存或硬件性能保证。 |
| vLLM Quantization 与 LLM Compressor | 当前文档分别覆盖 serving 侧量化支持和量化/压缩流程入口；文档为动态页面，具体算法、artifact 与 backend 能力应绑定部署版本再确认。 | 本次打开的是当前页面，没有在目标模型/硬件上做兼容或性能实测。 |
| TensorRT-LLM KV Cache Compression | 文档将 active KV quantization、NVFP4 cold-page quantization 和 TriAttention token retention 作为不同路径；cold-page NVFP4 只在 Page 移至 Host/Disk 层时改变表示，回到 GPU 后恢复为 runtime KV 类型。当前说明的压缩路径要求 PyTorch backend、KVCM V2 和 SM100/103/107；NVFP4 cold-page 另要求 native C++ KVCM V2 及非零 Host 或 Disk cache。TriAttention 需要离线校准。 | 这些是 TensorRT-LLM 当前文档的特定接口与硬件约束，不是格式本身或其他 runtime 的通用要求；具体目标 release 仍需复核。 |
| vLLM TurboQuant 评测 | 技术说明报告使用 vLLM 0.20.2 commit `6ec9bbec3`；性能覆盖 Qwen3-30B-A3B-Instruct-2507（2×H100）与 Llama-3.3-70B-Instruct（4×H100）。该实现将 TurboQuant KV 以 3–4 bit 存储，并在 attention 前恢复为 BF16。文中报告 4bit-nc 在相应评测下可增加 KV 容量，但伴随延迟/吞吐代价；激进 3-bit 变体在部分超长检索、数学和代码任务出现明显质量下降。 | 这些结果来自作者指定的模型、版本、GPU、请求形状、benchmark 和配置；不能当成其他 workload 的排序或当前 runtime 的普遍收益。页面报告的 kernel/attention 结果也不能替代端到端 serving 压测。 |

## 来源

1. [Transformers Quantization Overview](https://huggingface.co/docs/transformers/en/quantization/overview)，官方文档，2026-11-26 访问。
2. [vLLM Quantization](https://docs.vllm.ai/en/stable/features/quantization/)；[vLLM LLM Compressor](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/)，官方文档，2026-11-26 访问。
3. [TensorRT-LLM Quantization](https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html)；[TensorRT-LLM KV Cache Compression](https://nvidia.github.io/TensorRT-LLM/features/kv-cache-compression.html)，官方文档，2026-11-26 访问。
4. Kurtić, Goin, Marques, [A First Comprehensive Study of TurboQuant: Accuracy and Performance](https://vllm.ai/blog/2026-05-11-turboquant), vLLM Blog, 2026-05-11；评测配置与结果按页面报告记录，2026-11-26 访问。
