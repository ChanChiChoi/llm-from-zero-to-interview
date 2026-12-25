# 第六册第八章：并行推理动态资料核对

核对日期：2026-11-26

本记录仅保存本次查阅到的技术事实及其适用边界；章节审阅判断与修改历史见 `progress/book-06-llm-deployment/book-06-chapter-08-review-2026-11-26.md`。

## 当前官方文档

- [NVIDIA NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)：查阅 collective 的调用语义，包括 all-reduce、all-gather、reduce-scatter 等通信操作。接口语义不能推出目标机器上的有效带宽、尾延迟或 serving 吞吐。
- [vLLM Parallelism and Scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)：当前文档给出单机/多机的并行部署建议，并涉及 KV cache 容量信息。推荐拓扑不是性能保证，需按目标模型、硬件、输入长度与请求到达过程测量。
- [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)：文档描述 EP rank/layout、不同通信 backend 的适用方向、混合 workload 边界、EPLB 与冗余 expert 的内存成本；具体性能和兼容性依赖 release 与目标配置。
- [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/)：当前文档仍将 disaggregated prefill 标为 experimental，并明确该功能本身不提高吞吐；它可用于控制 TTFT、ITL 和 tail ITL。文档列出支持 fully async send/recv 的 NixlConnector，但不能据此推断实际 KV 传输会被完全隐藏。
- [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)：当前文档涉及 Mooncake/NIXL 等传输路径、DP attention 的阶段负载不均和 KV 传输配置；具体预留、异步时序与 API 语义须以部署版本核实。
- [DeepEP](https://github.com/deepseek-ai/DeepEP)：项目仓库用于定位 MoE expert-parallel all-to-all 通信 kernel。仓库版本和硬件要求持续变化，本文仅把它作为实现入口，不据此声称目标服务的性能。

## 证据使用边界

官方文档适合确认公开接口、建议和当前限制；论文实验适合解释方案的设计动机和报告结果。二者都不能替代目标集群上的负载回放。TP/PP/EP 拓扑、P/D 解耦、KV 迁移与故障恢复应在相同到达 trace、模型质量门槛、SLO 与硬件条件下比较，并报告端到端 goodput、尾延迟、阶段资源占用及传输字节数。
