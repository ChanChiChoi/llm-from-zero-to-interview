# 第23册研究记录：模型服务运行时

- 日期：2026-12-02
- 范围：第27章修订中的 runtime 定位、调度/KV 指标、产品维护状态、集成和 benchmark 口径。
- 方法：核对相关项目官方文档；不记录本册审阅进度。

## 来源与发现

### NVIDIA Triton Inference Server

来源：[Model Configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html)、[Batchers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)和[Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)，于 2026-12-02 核对。

- Triton 模型配置关联 model repository、backend 与执行设置。
- dynamic batching 可以按模型启用/配置；指标区分 request、inference 和 execution 等计数。
- 正文把它称为通用 inference server，并明确这种动态 batch 语义不等同于生成式请求每轮调度。

### vLLM

来源：[Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/)和[Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)，于 2026-12-02 核对。

- scheduler 与 KV cache 管理共同决定请求调度；当不能分配 KV blocks 时，系统可按调度策略对请求进行 preemption/requeue。
- 文档暴露 TTFT、TPOT、ITL、waiting/running/swapped 请求及 KV cache 使用等指标。
- 这些是 vLLM 特定实现与版本指标，不推广为每种 runtime 的统一接口或语义。

### SGLang

来源：[SGLang official documentation](https://sgl-project.github.io/)与[NVIDIA SGLang overview](https://docs.nvidia.com/deeplearning/frameworks/sglang-release-notes/overview.html)，于 2026-12-02 核对。

- 官方资料将 SGLang描述为 serving runtime 与 structured-generation programming interface 的组合，介绍 RadixAttention、prefix caching、多 GPU serving 等能力。
- 正文使用“定位”语言，不声称每种模型和硬件都支持同一功能；选型仍需核对版本兼容矩阵。

### TensorRT-LLM 与 Triton

来源：[TensorRT-LLM User Guide in Triton](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/trtllm_user_guide.html)，于 2026-12-02 核对。

- 官方资料介绍 TensorRT-LLM 为 NVIDIA GPU 上优化 LLM 推理的开源 library，并提供与 Triton serving 的集成路径。
- 正文据此强调模型转换、硬件与版本绑定、运行时部署和质量验证，不给绝对性能保证。

### Hugging Face TGI

来源：[Text Generation Inference](https://huggingface.co/docs/text-generation-inference/index)，于 2026-12-02 核对。

- 官方文档注明 TGI 处于 maintenance mode，并说明后续主要接受轻量维护类改动。
- 正文分别处理存量服务维护和新项目候选评估，避免沿用旧选型结论。

## 采用的写作结论

- 运行时比较按模型/权重/tokenizer、硬件、runtime版本、生成语义、指标、运维与维护状态组织。
- 将平台调度与 runtime 内 scheduler/cache 管理拆开解释。
- 以 capability manifest 暴露不同 backend 的 unsupported 功能，避免 API façade 掩盖行为差异。
- benchmark 固定模型 revision、硬件、精度、长度和到达分布、并发、streaming、采样、cold start 和统计口径。
- 同时报 client TTFT、engine阶段、TPOT/ITL、端到端、吞吐、质量、资源、稳定和成本。
- 删除原文的大型 toy audit code 与伪通用 gate/阈值。

## 未验证边界

- 未对本仓库模型、GPU、驱动或线上提示分布运行 runtime benchmark。
- Triton/vLLM/SGLang/TensorRT-LLM 的支持范围及接口随版本变化，选型须核对部署版本文档与代码。
- TGI 的 maintenance mode 属于时变状态，应在实际采用时再次检查。
- 运行时性能、质量和成本取决于完整工作负载和硬件，不从框架名称推断。
