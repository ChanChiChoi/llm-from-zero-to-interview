# Book 24：Continuous Batching 与 iteration-level scheduling 研究记录

研究日期：2026-12-08

## Orca 的调度粒度

- 来源：Yu 等，*Orca: A Distributed Serving System for Transformer-Based Generative Models*，USENIX OSDI 2022，https://www.usenix.org/system/files/osdi22-yu.pdf
- 证据等级：一手系统论文。
- 可支持的事实：Orca 将执行调度粒度从 request 缩小到 model iteration；每次引擎返回一轮结果后，调度器检查请求是否完成，因此已完成请求可以退出，新到请求可在下一轮被考虑。论文另提出 selective batching 处理不同请求位置下的批处理问题。
- 适用边界：论文的架构、模型、硬件和性能实验属于 2022 年的研究系统，不能作为当前框架的默认行为或性能承诺。正文只借用其调度粒度问题定义，不把论文的完整系统设计纳入本章。

## vLLM v0.32.0 调度参数

- 来源：[CLI 参数文档](https://docs.vllm.ai/en/v0.32.0/cli/preload/)与[serve 参数文档](https://docs.vllm.ai/en/v0.32.0/cli/serve/)，版本 v0.32.0。
- 证据等级：一手框架文档。
- 可支持的事实：`max_num_batched_tokens` 描述单轮可处理 token 数上限；启用 chunked prefill 后，prefill 可以基于剩余 token 预算切块；文档还分别描述单轮序列上限、运行请求上限和队列约束。
- 适用边界：这是 v0.32.0 文档对应的配置语义，不代表所有推理服务都采用这些参数，也不说明跨版本默认值相同。正文不展开生产 scheduler 内部策略。

## 教学解释与未验证边界

- 本章用 A/B/C 请求流转解释请求生命周期与单轮执行集合的区别；用 block size 4、token budget 5 的账本展示 token 预算和 KV 容量是两类独立约束。账本是教学假设，按增量 KV 长度申请 block，不代表 vLLM 或其他系统的实际预留方式。
- decode 优先、prefill 优先、FIFO 和分块 prefill 作为策略倾向对照，用于解释延迟影响方向；这些内容不构成任何框架默认策略的描述，也没有针对特定模型或硬件作性能测量。
- 本章未运行示例代码、测试、推理、压测或构建；没有新增实验结果。
