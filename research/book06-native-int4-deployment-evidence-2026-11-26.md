# 第六册第17章：Native INT4 部署证据

记录日期：2026-11-26

本记录只保存本轮核对到的外部证据及其适用边界，不记录章节审阅状态。

## 性能示例

[PyTorch、Mobius Labs 与 SGLang 的 INT4 推理示例](https://pytorch.org/blog/accelerating-llm-inference/)报告了 Llama 3.1 8B、8 张 H100 上的 decode 结果。该文以 `torch.compile` BF16 为基线，INT4 weight-only 使用 group size 64：batch 1、TP 1 为 1.95 倍，batch 32、TP 1 为 1.16 倍，batch 32、TP 4 为 1.14 倍。文中列出的软件组合包括 GemLite 0.4.1、SGLang commit `feb2b76`、TorchAO nightly `0.8.0.dev20241223+cu124` 和 PyTorch 2.5.1。

这些数字只能说明该模型、机器、软件和 decode 负载下的结果。它们不构成其他 GPU、引擎、输入输出长度或服务流量的性能承诺；本章保留该示例，是为了说明 batch 与并行度会改变 INT4 相对 BF16 的收益。

## 执行兼容性文档

- [vLLM Kernel Backends](https://docs.vllm.ai/en/latest/features/quantization/kernels/)：文档列出的 WNA16 路径覆盖 GPTQ、AWQ、compressed-tensors 等权重量化形式，但实际内核取决于 GPU、层形状和布局；应以锁定版本的启动日志和目标负载测量确认执行路径。
- [TensorRT-LLM 1.2.0 Quantization](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/quantization.html)：列出 W4A16/W4A8 的 GPTQ、AWQ 等量化路径；具体支持仍受模型与硬件条件约束。
- [torchao 0.17 Quantized Inference](https://docs.pytorch.org/ao/stable/workflows/inference.html) 与 [Int4WeightOnlyConfig API](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Int4WeightOnlyConfig.html)：示例和 API 显示 group size、packing format 及配置版本等选择；PyTorch API 可配置不等于任意 serving runtime 能读取或高效执行该产物。

这些均为版本化或动态文档。部署结论应保留所用文档版本、模型 artifact、runtime、硬件和启动日志，不把不同项目的格式名称视为可互换契约。
