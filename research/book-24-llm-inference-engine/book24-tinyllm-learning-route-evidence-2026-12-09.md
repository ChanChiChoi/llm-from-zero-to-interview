# tiny-llm 学习路线：研究证据记录

检索日期：2026-12-09。课程目录和实现处于持续演进中，以下结论依据检索日看到的官方 README、课程书和章节页面。读者开始实践时应固定仓库 commit，并检查课程页面上的状态标记。

## 1. 官方课程定位与当前四周路线

- 来源：[tiny-llm 官方 README](https://github.com/skyzh/tiny-llm/blob/main/README.md)；[课程序言](https://skyzh.github.io/tiny-llm/preface.html)。
- 证据：README 将 tiny-llm 定位为面向系统工程师、从端到端学习 LLM inference 的动手课程，基于 MLX 数组和扩展运行时，并要求课程任务自行实现被教学的算子。当前路线为 Week 1 “From Matmul to Text”、Week 2 “A Faster Single Request”、Week 3 “Build a Mini vLLM”、Week 4 “Build a Coding Agent”。
- 边界：课程序言说明路线和 Week 2 任务顺序经过演进；Week 3 页面带有“under review”标记，内容可能变更。不能继续沿用旧版三周目录或据课程名推断当前实现顺序。
- 本章用途：纠正旧课程周次，按当前能力依赖安排阅读，并提醒学习者核对课程页面和自己的 commit。

## 2. Week 1：模型算子到文本生成

- 来源：[Week 1 官方课程页](https://skyzh.github.io/tiny-llm/week1-overview.html)。
- 证据：Week 1 从数组/矩阵操作实现 Qwen3 使用的 attention、RoPE、GQA、RMSNorm、MLP，组装模型、加载权重、实现生成循环与 sampling。课程页说明目标环境、模型和精度设置与平台相关。
- 边界：页面中的具体模型尺寸、dtype 和命令属于课程当前 checkpoint，不应外推为其他硬件或模型的最佳配置。
- 本章用途：说明为什么先读模型组件和一次生成，再讨论 serving 系统。

## 3. Week 2：单请求性能路径与 KV Cache

- 来源：[Week 2 官方概览](https://skyzh.github.io/tiny-llm/week2-overview.html)；[Week 2 Day 1: KV Cache](https://skyzh.github.io/tiny-llm/week2-01-kv-cache.html)。
- 证据：当前 Week 2 从单请求路径出发，先增加 request-owned dense KV Cache，再依次处理 packed weights、quantized matvec、SIMD prefill、融合算子和 tiled prefill。KV cache 页面说明 Prefill 计算 prompt 后保留每层 K/V，Decode 只输入新 token，并强调 offset 要与 cache 长度一致。
- 边界：Week 2 的天数和优化顺序与旧版路线不同；性能收益取决于平台、模型、prompt 和测量方法。
- 本章用途：区分生成算法变化、权重量化、单请求 kernel 优化和 serving 调度，避免把它们混为同一类“加速”。

## 4. Week 3：Mini vLLM、分页和调度

- 来源：[Week 3 官方概览](https://skyzh.github.io/tiny-llm/week3-overview.html)。
- 证据：页面明确标记 under review。当前路径依次包括 continuous batching、chunked prefill、paged KV cache、直接读取页的 paged attention、paged FlashAttention；MoE 与 speculative decoding 列为后续可选主题。页面特别区分“先验证 page bookkeeping 的 gather 路径”和“直接读页的 attention kernel”。
- 边界：周内顺序和 API 可能变动。该课程是教学实现，不等同于完整 vLLM runtime，也不保证生产工作负载上的性能收益。
- 本章用途：为学习者解释从缓存语义正确到分页布局、再到直接分页 kernel 的渐进路线。

## 5. Week 4：Coding Agent 的边界

- 来源：[Week 4 官方概览与仓库页面](https://github.com/skyzh/tiny-llm/blob/main/book/src/week4-overview.md)；[Tiny-LLM 课程序言](https://skyzh.github.io/tiny-llm/preface.html)。
- 证据：Week 4 在 Week 1–3 的模型、tokenizer 和 KV cache 能力之上构建本地 coding-agent 教学流程，包含工具调用、状态、证据、分支和上下文管理等机制。
- 边界：课程说明它面向可信操作员和临时 workspace，不是生产 serving runtime、分布式调度器或安全沙箱。Agent 应用编排不能替代前面 serving 机制的学习。
- 本章用途：说明 Week 4 是从推理服务走向应用系统的扩展主题，并明确其边界。

## 6. 本章表述约束

1. 按检索日期所见的四周路线说明课程，不沿用旧版三周路线。
2. 不把 Qwen3、MLX、Apple Silicon 的课程样例外推到所有运行时和硬件。
3. 区分权重量化、KV Cache、FlashAttention、continuous batching 和 paged KV 管理的作用。
4. 不把单次课程 benchmark 当成生产性能保证；实验必须写明模型、设备、输入输出分布和对照条件。
5. Week 3 若仍标记为 under review，读者应重新检查课程页面后再按当前版本实施。
