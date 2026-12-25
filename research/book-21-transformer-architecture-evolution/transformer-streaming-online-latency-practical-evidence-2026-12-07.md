# Transformer 流式、在线与低延迟：实战讲解证据

**检索日期：** 2026-12-07
**用途：** 支持第 15 章对输入/输出流、TTFT/ITL/TPOT、prefill/decode、自回归依赖和在线调度的实战解释。
**证据范围：** 以原论文、会议论文和官方 benchmark 文档为一手来源；benchmark 数值仅在相应模型、硬件、软件和负载下成立。

## 研究发现

| 主题 | 一手来源与版本 | 来源支持的内容 | 证据等级与边界 |
| --- | --- | --- | --- |
| 自回归 decoder 与位置机制 | Vaswani et al., *Attention Is All You Need*, arXiv:1706.03762，https://arxiv.org/abs/1706.03762 | Transformer decoder 以此前已生成符号为条件继续生成；位置编码作为 attention 架构的补充。 | **高：** 原始论文。章节用它说明逐 token 依赖，不声称所有 Transformer 部署都有相同接口或性能。 |
| 输入未完成时开始输出 | Elbayad et al., *Efficient Wait-k Models for Simultaneous Machine Translation*, arXiv:2005.08595，https://arxiv.org/abs/2005.08595 | wait-k 先读取 k 个源 token，之后交替生成目标 token 和读取新源 token；论文针对同步机器翻译。 | **高：** 原始研究论文。策略和质量取舍依赖翻译数据、模型和延迟定义，不作为通用聊天默认策略。 |
| 长时间流式语音翻译 | Ma et al., *Streaming Simultaneous Speech Translation with Augmented Memory Transformer*, arXiv:2011.00033，https://arxiv.org/abs/2011.00033 | 研究部分输入翻译与长时间连续输入，评估分段、上下文和 memory 大小；提醒只看算法延迟而不计实际计算时间可能得出不可部署结论。 | **高：** 原始研究论文。适用范围是论文中的语音翻译任务；正文将其作为读写策略案例。 |
| TTFT、ITL、请求延迟统计 | NVIDIA Triton GenAI-Perf 指标文档，https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html | 文档为 TTFT、ITL、请求延迟、输出 token 吞吐列出各自的计时定义与聚合方式。 | **高：** 厂商官方 benchmark 规范。其他 benchmark 和服务接口可以采用不同起止点、片段解析和分母；比较数字前必须对齐口径。 |
| 迭代级服务调度 | Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, USENIX OSDI 2022，https://www.usenix.org/conference/osdi22/presentation/yu | Orca 按生成迭代而不是整条请求调度，以便逐轮变更请求批次；论文报告其指定 GPT-3 175B 实验中的延迟和吞吐结果。 | **高：** 同行评审系统论文。报告的收益依赖当时实现、基线、模型、硬件和负载，章节不外推成所有 runtime 的统一收益。 |
| 分块 prefill 与生成停顿 | Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, USENIX OSDI 2024，https://www.usenix.org/conference/osdi24/presentation/agrawal | 将 prefill 切成 chunk，并安排其与 decode 共批次执行，旨在缓和长 prompt 对生成过程的停顿；论文在具体 GPU 和模型上报告 serving capacity。 | **高：** 同行评审系统论文。具体加速、capacity 和尾延迟结果不适用于不同软硬件负载的默认估计。 |

## 对正文表述的约束

1. TTFT 不是纯模型计算时间，除非 benchmark 明确定义，否则它可能包含排队、客户端、网络、分词、prefill 和首片段传输。
2. ITL、TPOT、token/s 等指标名称不能替代计时协议；首个响应片段可能包含零个或多个 token，聚合方式需对齐。
3. 固定 prompt、单请求的实验不足以代表生产服务；建议覆盖 prompt/output 长度组合、并发、突发、取消和尾部分位数。
4. 迭代级调度和 chunked prefill 能改变批次等待和设备利用，不改变普通 autoregressive decode 对前一 token 的条件依赖。
5. 在线输入要单独设计 chunk 边界、读写决策、位置编号、mask、缓存复用和输出修订行为；不要把流式 API 等同于实时理解能力。
6. vLLM 或其他 runtime 的 chunk 大小、调度策略和默认参数会随版本变化；正文不硬编码旧版本参数，部署决策应核对目标版本官方文档并重测。
