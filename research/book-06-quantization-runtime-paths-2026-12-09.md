# 量化格式、执行路径与 KV 冷页边界（2026-12-09）

## 研究问题

核对量化 artifact 声明的 W/A 精度是否必然等于运行时实际 kernel 路径，并确认 TensorRT-LLM active KV quantization、cold-page compression 与 token retention 的差异及当前限制。

## 来源与证据

- [vLLM Quantization](https://docs.vllm.ai/en/latest/features/quantization/)（官方动态文档，2026-12-09 查阅）：若目标设备/部署没有请求的 activation quantization kernel，默认可回退到保留低精度权重、使用 16-bit activation 的 weight-only kernel（例如请求 W8A8 时按 W8A16 运行）；文档说明会记录 warning。`VLLM_STRICT_QUANT_SCHEME=1` 可阻止部分选择阶段的 fallback，但不能覆盖所选 kernel 内所有 shape/batch 运行时 fallback。文档同时提示硬件支持矩阵会变化。
- [TensorRT-LLM KV Cache Compression](https://nvidia.github.io/TensorRT-LLM/features/kv-cache-compression.html)（官方页面标注最后更新于 2026-12-01，2026-12-09 查阅）：区分 active KV quantization、NVFP4 cold-page quantization 和 TriAttention token retention；cold-page NVFP4 只压缩 Host/Disk 冷层 page，回到 GPU 前恢复 runtime KV dtype。该页列出的两种压缩方法都要求 PyTorch backend、KVCM V2 和 SM100/SM103/SM107 GPU；cold-page 另需 native C++ KVCM V2 与非零 Host/Disk cache，TriAttention 需要离线校准。

## 适用边界

这些是指定文档和动态 runtime 支持状态，不是所有版本或硬件的承诺。目标部署必须复核实际 release、模型/cache 结构、fallback 日志和 kernel，并实测质量、容量与端到端性能。
