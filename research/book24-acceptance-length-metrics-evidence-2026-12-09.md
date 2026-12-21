# 第 65 章 Acceptance Length 统计口径研究记录

检索日期：2026-12-09。重点核对 vLLM 当前 per-request speculative metrics 和 benchmark 延迟定义；它们是具体实现口径，不是跨 runtime 通用标准。

## 主要发现

1. vLLM 当前 per-request metrics 区分 draft-only 接受率与 mean acceptance length：`draft_acceptance_rate` 使用接受 draft 数除以 draft 提议数；`acceptance_histogram` 统计每轮接受的 draft token 数且不含额外 token；文档中的 `mean_acceptance_length` 则按每轮额外计一个 target token 计算。参数 `--per-request-spec-decode-metrics` 的形状标注为 experimental，且 per-request 口径仅针对单序列请求；流式请求的指标随最终 usage chunk 返回。
2. 因此，接受 draft token 的均值、草稿接受率、包含 target extra token 的 mean acceptance length、实际已提交 token 数是不同值，比较前应写清名字、分子和分母。
3. vLLM 0.29.0 有一条仍处于 open 状态的上游问题报告：终止 EOS 落在已经接受的 draft 前缀中时，文档公式中的“接受 draft 数 + 一个 token”可能高于实际 EOS 截断后提交的 token 数。当前 `main` 的公开统计文档仍描述 bonus-token convention；不要把某一版本/指标定义等同于实际 emitted/committed 数，应针对固定版本检查实现，并用 EOS/stop case 对照。
4. vLLM benchmark 文档把 TTFT 定义为请求发出到首个流式输出；ITL 统计相邻流式输出事件间隔；TPOT 按请求除以输出 token 数（排除首 token）后再聚合。推测解码的一次流式输出可以包含多个 token，因此 ITL 和 TPOT 的采样单位不同。其他 benchmark 工具可能另有口径。
5. 接受长度是解释候选路径的一项中间指标。它不独立说明分布保持、输出质量或请求级时延/吞吐；需结合同 workload 的正确性、draft/verify、队列、端到端时延、尾延迟、内存和回退。

## 来源与边界

| 来源 | 检索内容 | 可支持的结论 | 边界 |
| --- | --- | --- | --- |
| [vLLM Per-Request Acceptance Metrics](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/acceptance_metrics.md) | 分子、分母、直方图、mean acceptance length 与实验性字段 | vLLM 当前文档中的字段口径 | `main` 会变化；绑定 vLLM release |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) | TTFT、ITL、TPOT 与多 token stream | vLLM 当前 benchmark 的客户端测量定义 | 其他工具可能使用不同名称/分母 |
| [vLLM issue #56101](https://github.com/vllm-project/vllm/issues/56101) | v0.29.0 EOS 终止时 mean acceptance length 与实际提交数差异 | 一个具体版本的 metric edge case 报告 | issue 本身不是规范；应检查目标版本是否已修复 |
| [vLLM main `stats.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/stats.py) | 当前主线 per-request accumulator | 主线保存 draft-only 提议/接受数与字段定义 | 主分支代码，不代表所有已发布 wheel |

## 未验证边界

- 未启动本机 vLLM 或其他推理 runtime；未从 Prometheus/response 实测指标。
- 未在本地 benchmark 复现 EOS/stop edge case。
- 未给 acceptance length 换算成 speedup；服务收益必须由固定工作负载的端到端测量给出。
