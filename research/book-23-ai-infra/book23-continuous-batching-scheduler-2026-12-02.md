# 第23册第29章研究记录：Continuous Batching、PagedAttention 和队列调度

核对日期：2026-12-02
范围：确认动态批处理与迭代级调度的基础机制、当前 runtime 配置示例，以及 KV Cache 不足时的平台可观察行为。

## 证据与可支持主张

| 来源 | 证据类型 | 本章采用内容 | 适用边界 |
| --- | --- | --- | --- |
| [ORCA: A Distributed Serving System (OSDI 2022)](https://www.usenix.org/system/files/osdi22-yu.pdf) | 同行评审系统论文 | 将生成服务调度单位从整条请求推进到模型迭代；每轮更新请求集合和完成状态 | 论文中的系统和实验并非当代所有 serving runtime 的实现或性能结论 |
| [PagedAttention 论文](https://arxiv.org/abs/2309.06180) | 原始研究论文 | 使用 KV blocks 管理按请求增长的状态，并支持更灵活的分配与共享；内存分页与迭代级调度是互补机制 | 论文实验范围和实现特性不外推到所有版本、模型和硬件 |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | 官方 runtime 架构文档 | 当前 vLLM scheduler 在 engine step 维护 token budget；文档描述 FCFS/priority 与 KV 缓存不足时的抢占/重算流程 | 属于 vLLM 当前架构语义，需按部署版本复核 |
| [vLLM Scheduler Config](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/) | 官方配置/API 文档 | 暴露每轮 batched token 上限、活跃序列上限、chunked prefill 等 scheduler 参数 | 参数默认值和含义会随版本变化；不当作统一抽象接口 |
| [vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) | 官方实现/运维文档 | KV Cache 不足时可能抢占请求并在资源可用后重算，且会影响端到端性能 | 只代表文档描述的 vLLM 行为 |
| [TensorRT-LLM Backend README](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/README.html) | 官方后端文档 | NVIDIA backend 提供 MAX_UTILIZATION 与 GUARANTEED_NO_EVICT 等 scheduler policy | 仅是此后端可选策略，名称不代表与其他 runtime 策略等价 |
| [TensorRT-LLM model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/model_config.html) | 官方配置文档 | 暴露 paged KV token 容量和 batch scheduler 相关配置 | 不保证任意组合都支持或改善性能 |
| [SGLang Hyperparameter Tuning](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx) | 官方项目文档 | SGLang 文档提供按队列、KV 使用、Prefix Cache 和具体调度选项调优的实例 | 文档中的阈值、示例数值和策略仅为项目/场景指南，不转写为通用默认值 |

## 关键推导与限制

- 对 token 长度为 T、每个 KV block 容纳 s 个 token 的独立请求，页数为 ceil(T/s)，最后一页的空位小于 s。
- 共享前缀、缓存保留和引用计数会使物理唯一 block 数不同于活跃请求页数之和。
- 每轮 token 数、活跃请求、缓存空间和队列/租户预算是互补调度约束；token 数不能准确代表全部 GPU 成本。
- FIFO、短工作优先、优先级、deadline 与 cache-aware 排序改变不同租户/长度类别的等待分布。
- 过载及 KV Cache 不足可能出现排队、抢占重算、卸载、拒绝或 OOM；平台必须以目标 runtime 版本验证，不构造统一处理假设。
- 高频请求取消和客户端断开要检查运行时结束执行、释放状态和发送缓冲的真实边界。

## 证据使用边界

未采用不同 runtime 的固定吞吐数字、GPU 利用率门槛、固定最大队列/活跃请求数、统一 KV 水位或公平性比例。所有配置和 benchmark 结论都须绑定模型、runtime 版本、硬件、精度、流量分布和测量边界。
