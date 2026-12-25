# 第二十四册：从生成 API 到 Serving Engine 的机制证据

## 研究问题与范围

- 研究日期：2026-12-01。
- 问题：如何区分一次生成 API 与多请求 serving engine，准确描述 KV cache、请求调度和当前 vLLM 调度器，同时保留教学模型的适用边界。
- 范围：Hugging Face Transformers 的生成与 cache 文档、vLLM 当前架构文档、服务请求教学路径。此记录支撑第2章的概念桥接，不代替后续代码、缓存、调度专题的逐章研究。
- 检索入口：Transformers GenerationMixin、KV cache strategies、vLLM Architecture Overview、SGLang 当前项目文档、serving stack/request lifecycle 教学材料。

## 主要发现与边界

1. **generate API 本身并不等于单请求、无缓存或无流式能力。** [Transformers GenerationMixin 文档](https://huggingface.co/docs/transformers/main_classes/text_generation)列出 greedy、采样、beam search、assisted decoding 等生成方式，并提供 streamer 参数；输入也可带 batch 维度。章节应把“单次调用”的例子当作教学起点，不应把其所有框架 API 概括为只能处理一个请求。
2. **生成 API 已能处理 KV cache。** [Transformers cache strategies](https://huggingface.co/docs/transformers/main/kv_cache)说明 cache 用于复用历史 key/value 计算，并列出 dynamic、static、offloaded 等策略。用户无需在每个 generate 调用中手写 cache；serving engine 另需在并发场景协调请求的 cache 容量、分配、释放和抢占等资源生命周期。
3. **请求级 online serving 带来 API 调用之外的系统职责。** [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)将 API server、engine core、scheduler、KV 管理和 GPU workers 描述为当前 V1 的组件边界；其中 scheduler 每步按 token budget 安排 running 与 waiting 请求，处理 chunked prefill、prefix caching 和 speculative decoding。该文档具体描述 vLLM 当前实现，不是所有 engine 的永久架构。
4. **prefill/decode 是理解生成过程的有效概念划分，但调度实现可以组合或切分它们。** 当前 vLLM 文档明确写其 token-budget 调度没有独立的 prefill/decode 调度阶段，并可处理 chunked prefill。正文应保留“prompt 处理”与“后续 token 生成”的计算差异，同时避免将两个阶段画成不可交错的普遍运行模型。
5. **教学模拟只适合揭示状态和因果。** 以固定 token 预算、计步代替毫秒或虚构 throughput 的 toy engine，不能证明真实吞吐、TTFT、TPOT、KV 容量或公平性结果。第2章处于全景导读部分，应把实现任务留给第7章及其后的实现章节，并把指标的正式口径留给专章核对。
6. **请求生命周期是合适的整体讲法。** vLLM 当前架构资料及公开 serving-stack 教学资料都可把入口、tokenize、排队/调度、模型执行、输出和收尾连成一次请求路径。此为组织讲解的材料证据，不证明本书章节编排具有已测量的普遍教学效果。

## 正文可支持的判断

- generate 是模型生成接口；一次简单调用可以隐藏前处理、生成循环、缓存和停止条件。具体接口功能取决于框架和版本。
- 在线 engine 需要在多请求之间管理队列、执行时机、cache 资源、流式输出和请求终止等协调问题；gateway、跨副本路由和集群扩缩可能位于 engine 外。
- 自回归生成需要基于历史上下文产生后续 token；KV cache 复用历史 K/V 结果。缓存布局、准入和调度策略是实现选择。
- 可用逻辑请求路径解释整体职责；具体状态机和运行时调度细节应在后续章节与固定版本资料中展开。

## 未验证或不可外推

- 本轮未运行 Transformers、vLLM 或 SGLang；不声称代码可执行或性能可复现。
- vLLM latest 文档可能随实现更新；正文中的调度细节必须明确标作当前 V1 文档实例。
- 未比较各框架的吞吐、延迟或资源开销；不从架构图推断性能排名。
- 本轮仅支撑第2章的概念桥接，不构成第二十四册所有代码章的实现审阅或指标定义依据。

## 来源索引

| 来源 | 作者/机构与版本 | 阅读位置 | 用途与边界 |
| --- | --- | --- | --- |
| [Generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | Hugging Face Transformers；main 文档，访问于 2026-12-01 | GenerationMixin / generate | 生成策略、输入和 streamer API；不是在线多租户 serving 架构 |
| [Cache strategies](https://huggingface.co/docs/transformers/main/kv_cache) | Hugging Face Transformers；main 文档，访问于 2026-12-01 | KV cache reuse / Dynamic and Static Cache | 缓存机制与策略实例；缓存行为依赖模型和版本 |
| [Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM 项目；latest V1 设计文档，访问于 2026-12-01 | Process architecture / Scheduler | 当前 vLLM 组件与 token-budget 调度实例；不代表全行业通用实现 |
| [Welcome to SGLang](https://docs.sglang.io/) | SGLang 项目；当前在线文档，访问于 2026-12-01 | Project overview | 项目当前定位；未用于推断内部模块细节 |
| [The serving stack and the life of a request](https://mseyfi.github.io/llm-vlm/inference/the-serving-stack-and-life-of.html) | LLM and VLM course；在线课程笔记，访问于 2026-12-01 | Request lifecycle | 教学组织与请求路径线索；实现事实仍须官方资料核验 |
