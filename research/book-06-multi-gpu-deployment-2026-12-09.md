# 第六册多 GPU 部署与 P/D 预留研究（2026-12-09）

## 面向正文的研究结论

- 一个 8×80 GiB GPU 的容量演算可先独立核对权重和活动 KV：假设 70B 参数、每参数 2 bytes，FP16/BF16 权重约 130.39 GiB；再按 80 层、8 个 KV head、head dimension 128、BF16 K/V、每请求 4,096 token 计算，每条请求 KV 约 1.25 GiB，24 条约 30 GiB。该账本不包含实际 runtime workspace、rank 不均衡、模型未切分部分和显存碎片，不能作为 GPU 启动保证。
- vLLM 当前 stable 并行建议按模型是否能放进单卡和单机逐步选择：单卡可容纳时先用单卡；模型超过单卡但能放进单机多卡时使用 TP；模型超过单机时可组合 TP 与 PP。该文档提供的是起始布局建议，不证明某个布局在指定请求分布下更快。
- vLLM 当前 Disaggregated Prefilling 文档仍将 P/D 解耦标为 experimental，并明确说明该功能本身不提高吞吐；文档列出 NixlConnector 的 fully async send/recv 能力。connector 的异步接口不等于目标部署一定把传输延迟隐藏在关键路径之外，仍须测 transfer 与 Prefill/Decode 的时间重叠。
- SGLang 当前 PD 文档说明，默认在 Prefill 完成前为 Decode 端预留请求的 KV slots；`prefill_complete` 策略把目标 KV 预留延迟到 Prefill 完成之后。后者可能减少长 Prefill 持续占用 Decode 资源的情况，但会让 KV 在 Prefill 侧保留更久，并减少 chunked prefill 与传输的重叠；官方材料明确它不是通用吞吐优化。当前文档还为该初版实现列出后端、bootstrap registry 和并行度约束，具体适用条件应按目标版本复核。

## 来源与证据边界

1. [vLLM Parallelism and Scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)：官方 stable 文档，访问于 2026-12-09。支持公开的单卡/单机 TP/多机 TP+PP 起始建议及 KV cache 容量日志说明；不支持目标模型和目标拓扑的吞吐、延迟或稳定性结论。
2. [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/)：官方动态文档，访问于 2026-12-09。当前页面标题标记 experimental，页面说明 P/D 解耦本身不提高吞吐，并列出 NixlConnector fully async send/recv 示例；文档动态更新，接口与兼容性需按固定 release 复核。
3. [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)：官方 `main` 分支文档，访问于 2026-12-09。说明默认 KV 预留和 `prefill_complete` 时机、代价及当前实现约束；分支内容不是固定 release 合同，目标部署必须复核实际代码版本和配置。

## 未验证事项

- 本章 §13 toy Python 账本只作静态阅读，未运行；数值由公式手算，未用 GPU runtime、模型权重或服务 trace 复现。
- 本章中的并行布局、P/D 排队和故障域结论是容量/机制分析，不是性能保证。实测应使用相同的目标请求 trace、硬件拓扑、runtime 版本和 SLO，记录每 rank 显存、collective、KV transfer、预留峰值、TTFT、TPOT、P99、goodput 及故障后的剩余容量。
- `prefill_complete` 所需后端和并行配置随 SGLang 实现演进；不能由当前 `main` 文档推断任意历史或未来版本的可用性。
