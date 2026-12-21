# 第二十四册第五十四章：异步 serving 架构证据记录

检索日期：2026-12-09

## 研究问题与范围

本轮核对异步 serving 的组件边界、异步调度与 I/O 异步的区别、有界队列语义、admission control、streaming 批量发送及取消传播。重点是防止把教学版单 owner 结构、框架具体进程图或 asyncio queue 行为误写成所有 runtime 的普遍架构。

正文聚焦在线生成服务的请求生命周期，不实现具体 HTTP 服务、RPC、生产队列或多进程运行时代码。本轮没有在本地运行框架或进行吞吐测试。

## 主要发现与证据边界

1. **异步组件划分与异步调度是不同层次。** 当前 vLLM V1 架构文档描述 API server、Engine Core、GPU workers 的职责边界；其 async scheduling 则具体把 CPU 对下一 step 的调度准备与 GPU 当前 step 执行重叠，并使用尚未返回的 token placeholder。这会带来 in-flight 输出、状态 epoch 和提交时序问题；仅给 API 函数加 async 不能获得同样行为。
2. **具体运行时采用不同进程和所有权结构。** vLLM 当前架构让 API 层处理 HTTP/输入和输出，Engine Core 持有 scheduler 与 KV 管理，GPU worker 执行 forward；SGLang 当前代码与文档采用 TokenizerManager、Scheduler、DetokenizerManager 等消息链路。它们支持“按状态域定义 owner、跨域传消息”的设计，不证明必须拆成相同进程数。
3. **有界队列会传播背压，而不会自动隔离背压。** Python asyncio Queue 的 maxsize 为正时，队列满后 await put 会等待空位；maxsize 非正数是无限队列。该队列不支持线程安全共享。因此各边界要明确定义等待、拒绝、超时、取消或消息合并策略；engine 执行路径不应意外等待慢客户端的网络写入。
4. **Admission control 可以按不同资源设边界。** 当前 vLLM AsyncLLM 文档提供 unfinished request 数和 prefill prompt token 数的队列限制，拒绝超限请求。这说明入口保护可按请求数或 token 工作量设计，实际值与状态估计应结合目标延迟和 runtime 版本确认。
5. **输出合并有延迟与主机开销取舍。** 当前 vLLM engine 参数文档将 stream interval 描述为输出缓冲 token 数：更小的间隔更及时，更大的间隔可以减少主机发送开销。正文只把它作为策略取舍，不给普遍最优值。
6. **取消是跨组件事件。** 当前 vLLM AsyncLLM 的 abort 会同时处理 OutputProcessor 和 EngineCore；API 连接结束、输出处理中和 GPU step 在途时可能并发发生。请求 ID、生命周期代次、终态幂等与设备安全释放是通用的教学检查点，精确清理顺序必须查目标版本实现。

## 来源及实际支持范围

| 来源 | 版本/类型与阅读日期 | 支持内容 | 不支持的推断 |
| --- | --- | --- | --- |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | 官方 rolling documentation；2026-12-09 | V1 API/Engine Core/GPU worker 职责；scheduler 状态位置；async scheduling 的 CPU/GPU overlap 和 in-flight token placeholder | 其他框架采用同一进程拓扑；拆服务必定增加吞吐 |
| [vLLM Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/) | 官方 rolling documentation；2026-12-09 | async scheduling depth 与 host/GPU overlap；stream interval 的输出缓冲取舍 | 通用最佳 stream interval、最佳 depth 或具体延迟收益 |
| [vLLM AsyncLLM API](https://docs.vllm.ai/en/latest/api/vllm/v1/engine/async_llm/) | 官方 rolling API reference；2026-12-09 | admission queue 限制、abort 处理范围及异步输出 handler | 所有版本使用相同 API 名、拒绝码或队列估计方法 |
| [Python asyncio queues](https://docs.python.org/3/library/asyncio-queue.html) | Python 3.15 官方文档；2026-12-09 | 有界队列满时 put 等待、默认无限队列、非线程安全 | asyncio queue 可以跨线程或跨进程直接使用 |
| [SGLang HTTP server source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) | SGLang main branch source；2026-12-09 | 公开源码中 tokenizer manager、scheduler、detokenizer 的启动和进程分工 | 未固定 commit 的拓扑在未来版本不变 |

## 检索与未验证事项

检索词包括：vLLM V1 async scheduling CPU GPU overlap；AsyncLLM queue admission abort；Python asyncio bounded queue maxsize thread safe；SGLang TokenizerManager scheduler detokenizer process architecture。

未验证 async scheduling 对具体模型、batch、硬件或 speculative decoding 的收益；未测试 event loop 阻塞、线程/进程 tokenization、IPC 序列化、client disconnect、stream queue 满、GPU in-flight cancellation、状态 epoch、worker crash 和 shutdown。文中的队列策略和状态所有权是教学设计原则，不作为任何框架源码顺序的断言。
