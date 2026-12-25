# 第六册第六章：批处理与调度证据核对（2026-11-26）

本记录保存本轮核对到的调度接口和研究结果，供章节中的版本声明及证据边界使用。

## 技术事实

| 来源 | 核对结果 | 边界 |
| --- | --- | --- |
| vLLM v0.32.0 `serve` CLI | `max_num_batched_tokens` 限制单轮 token 工作量；`max_num_seqs` 限制单轮 sequence 并参与 runner/graph 容量；`max_num_active_seqs` 限制进入 RUNNING 的请求；queued requests 和 queued prompt tokens 在 API server 侧提供准入上限。queued token 统计对 chunked prefill 和 prefix-cache 命中采取保守计数。 | 各参数作用层不同，不能互换或直接映射到其他 runtime；vLLM 后续版本参数可能变化。 |
| SGLang Server Arguments | 默认排队策略为 FCFS；priority 需要显式开启，默认较大的整数先处理，也可配置较小整数优先。priority 抢占阈值与 KV 满时 retraction policy 是不同参数。 | 动态文档会变化；目标 release 必须单独核验，不能只比较参数名。 |
| P-PAS（arXiv v2） | 预印本称 token scheduling budget 的收益随 prefill/decode 调度压力改变：低压力时较大预算可能受益，高压力时较小预算可能降低干扰；v2 报告 mixed-shape 测试的具体结果。 | 这是作者在指定模型、请求形状和 GPU 上的实验，不构成通用预算值，也不能直接推广为其他调度器策略。 |
| PPD（arXiv v2，ICML 2026） | 多轮 workload 中 append-prefill 可复用 KV；论文报告 Turn 2+ TTFT 约降低 68%，并称 TPOT 保持 competitive。 | 收益与缓存状态、传输拥塞、SLO 和作者配置相关；不是所有 P/D 系统的默认行为。 |
| LAPS（arXiv v1） | 提出长/短 prefill 双队列与短请求长度感知 batching，并比较单实例时间分离和多实例空间分离。 | 预印本结果绑定模型、workload、GPU 和系统配置。 |
| FastServe（NSDI 2026） | USENIX 正式会议页描述 token 粒度抢占、skip-join MLFQ、输入长度相关的入队层级及 GPU/主存状态换入换出；页面报告最高 6.1× throughput。 | 该倍率只对应论文设置，不能和其他论文倍率组成排行榜。 |

## 来源

1. [vLLM v0.32.0 `serve` CLI](https://docs.vllm.ai/en/v0.32.0/cli/serve/)
2. [SGLang Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)
3. [P-PAS, arXiv v2](https://arxiv.org/abs/2608.15171)
4. [PPD, arXiv v2](https://arxiv.org/abs/2603.13358)
5. [LAPS, arXiv](https://arxiv.org/abs/2601.11589)
6. [FastServe, USENIX NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/wu-bingyang)
