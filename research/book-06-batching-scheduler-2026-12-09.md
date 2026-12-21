# 批处理与调度：官方参数语义（2026-12-09）

## 研究问题

第六章的初学者调度示例需要准确地区分活动请求数、本轮 token 工作量和真实状态容量，避免把一个 batch 参数讲成统一的“并发数”。

## 来源与证据

- [vLLM v0.32.0 serving 参数](https://docs.vllm.ai/en/v0.32.0/cli/serve/)（官方版本文档，2026-12-09 查阅）：分别定义单轮 `max-num-batched-tokens`、单轮 `max-num-seqs`、进入 RUNNING 的 `max-num-active-seqs`；说明启用 chunked prefill 时可按剩余 token budget 分块安排 prompt。
- [vLLM current Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)（官方动态文档，2026-12-09 查阅）：描述当前 token-budget scheduler 每轮在 running/waiting 请求间分配 token；动态页面只代表当前文档状态，部署仍需绑定实际 release。

## 适用边界

这些文档支持章节中“请求数、单轮 token 预算和活动请求准入是不同控制项”的说明，不证明其它 runtime 使用相同语义，也不提供生产容量或延迟结论。章节的简化 Python 轨迹只演示迭代边界上的队列变化，未模拟 GPU、chunked prefill 或物理 KV allocator。
