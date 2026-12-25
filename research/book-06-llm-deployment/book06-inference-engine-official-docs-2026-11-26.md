# 第六册第五章：推理引擎官方文档核对（2026-11-26）

本记录只保存本轮核对到的技术事实及其适用边界，不记录逐章修改进度。

## 核对结果

| 主题 | 官方来源确认的事实 | 适用边界 |
| --- | --- | --- |
| Transformers `serve` | 固定版本 v5.24.0 指南将其定位为本地/自托管、评估/实验和中等负载服务；列出 continuous batching，并建议大规模生产评估 vLLM 或 SGLang。 | 官方定位不是容量承诺；仍需按模型、设备、流量和平台职责验收。 |
| vLLM scheduler | 当前架构文档称 scheduler 每步按 `max_num_batched_tokens` 在运行中和等待中的请求间分配预算，统一处理 chunked prefill、prefix cache 和 speculative decoding。 | `latest` 是动态文档；部署判断应绑定具体 release。 |
| vLLM benchmark | v0.32.0 benchmark CLI 将 request rate、burstiness 与 max concurrency 作为独立的负载控制项；重复 prompt 可能命中 prefix cache。 | 基准请求模式与目标线上流量不同，结果不能直接代替生产容量。 |
| SGLang session-aware Radix Cache | 应用需在会话请求中重复传递 `session_id`；它只标记 KV 引用，不补全对话历史。引用是软保护，空间不足时仍可能回收；结束会话时应关闭引用。 | 该行为来自当前动态文档；目标 release、cache 类型和混合状态模型需单独核对。 |
| LMDeploy 支持矩阵 | 当前 stable 模型矩阵仍说明 TurboMind 不支持启用 `use_sliding_window` 的 window attention 模型；矩阵按 engine 和平台分列。 | 支持表会变化；不能把某模型系列的一个 backend 结果推广到其他 backend/device/dtype。 |
| TensorRT-LLM | 当前迁移指南和 PyTorch 架构页仍说明 PyTorch 是唯一执行 backend，旧 TensorRT engine build 和 checkpoint conversion 流程已移除。迁移页标注更新日期为 2026-10-26。 | `latest` 与 release notes 会变化；部署镜像可能仍使用旧版合同。 |
| llama.cpp server | 当前 `master` server 文档列出多用户并行解码、continuous batching 和 server slots；开发文档说明不同 LoRA 配置等兼容性差异会限制合批。 | `master` 参数和行为会变化；设备吞吐、并发和 API 语义需按固定构建回放。 |
| TGI 生命周期 | 官方文档仍标注 maintenance mode；托管 Inference Endpoints 迁移说明称自 2025-12-11 起只接受小型修复、文档和轻量维护，并建议评估 vLLM/SGLang。 | 维护状态是生命周期证据，不等于所有自托管实例必须立即迁移，也不证明替代引擎已兼容目标模型。 |

## 来源

1. [Transformers v5.24.0 Serve CLI](https://huggingface.co/docs/transformers/v5.24.0/serve-cli/serving)
2. [vLLM current architecture](https://docs.vllm.ai/en/latest/design/arch_overview/)；[v0.32.0 Benchmark CLI](https://docs.vllm.ai/en/v0.32.0/benchmarking/cli/)
3. [SGLang Session-Aware Radix Cache](https://docs.sglang.io/docs/advanced_features/session_radix_cache)；[Radix Cache Eviction Policies](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy)
4. [LMDeploy Supported Models](https://lmdeploy.readthedocs.io/en/stable/supported_models/supported_models.html)
5. [TensorRT-LLM backend-removal migration guide](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html)；[PyTorch backend architecture](https://nvidia.github.io/TensorRT-LLM/latest/torch/arch_overview.html)
6. [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)；[server developer README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README-dev.md)
7. [TGI official documentation](https://huggingface.co/docs/text-generation-inference/index)；[Inference Endpoints TGI migration notice](https://huggingface.co/docs/inference-endpoints/engines/tgi)
