# 第 65 章 Acceptance Length：推测解码到底省了多少成本

## 65.0 本章范围与证据

线上看板上写着“acceptance rate 提高了”，这是不是说明服务一定变快？还不能下结论。先问清它统计的是 draft 提议里的多少 token 被接受、每轮平均推进多少 token，还是实际提交给用户多少 token。三个指标名字很像，分子和分母可能不同。

本章先从一轮候选的数字例子入手，再把接受统计和延迟、吞吐、显存及请求分布连起来。vLLM 文档是一个具体实现样例，不是跨 runtime 的统一定义；详细来源与版本边界见[研究记录](../../research/book24-acceptance-length-metrics-evidence-2026-12-09.md)。

## 65.1 先定义候选与接受长度

假设 draft 一轮提出 4 个 token：`甲、乙、丙、丁`。target 核验后确认 `甲、乙`，在 `丙` 处改选了另一个 token。此时本章记：

- 候选数 K = 4。
- 接受的 draft token 数 A = 2。
- 这一轮 draft-token acceptance rate = 2 / 4 = 50%。
- “平均每轮接受多少 draft token”在这一个例子里是 2，不包含 target 后续产生的 token。

很多 serving 路径还会在该轮由 target 产生一个新的 token，因此文档可能另报“每轮推进长度”，并把这个额外 token 计入。比如 vLLM 的 `draft_acceptance_rate` 只用接受的 draft token 除以 draft token 提议数；它的 `mean_acceptance_length` 则按每轮额外计一个 token，接受直方图仍然只数 draft token。[vLLM per-request 指标定义](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/acceptance_metrics.md)。

| 指标 | 这个例子里的数值 | target 额外 token 是否计入 |
| --- | ---: | --- |
| 每轮提出的 draft 数 K | 4 | 否 |
| 每轮接受的 draft 数 A | 2 | 否 |
| draft-token acceptance rate | 50% | 否 |
| 常见的每轮推进长度 | 3 | 是；EOS/stop 截断时实际提交数可能更少 |

不同 runtime 可能改用树节点、有效候选数、bonus token 或 target replacement token 作口径。vLLM 的 per-request 字段还是 experimental，且该接口只对单序列请求提供逐请求统计；依赖它时应固定版本。[当前字段与限制](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/acceptance_metrics.md)。

## 65.2 期望推进量与条件

在线性候选路径中，target 接受 A 个 draft token 后，通常还会再产生一个 target token。于是非终止的普通一轮里，用户可见输出常比接受的 draft 多一个 token。这个“多一个”减少了下一轮 target decode 的需要，是推测解码可能省时间的来源之一。

但要把“可能”说完整：

1. 候选先花了 draft 计算。
2. target 还要运行验证。
3. 通过的 draft 前缀才进入正式序列。
4. EOS、stop string 或 `max_tokens` 可能截断本轮结果。

所以 `A + 1` 是常见轮次统计方式，不保证每轮都实际提交这么多 token。比如 EOS 出现在已接受前缀中，后续 draft 和额外 token 都不会给用户；vLLM 0.29.0 曾有相关指标问题报告。对目标版本应同时核对 accepted draft 数与实际 emitted/committed 数，不把统计字段直接当用户输出长度。[vLLM issue #56101](https://github.com/vllm-project/vllm/issues/56101)。

## 65.3 成本模型

用一个 100-token 回答粗略想象两条路径：target-only 大致逐 token 做约 100 次 decode 前向；推测路径把若干候选放进一轮，由 target 批量核验。推测路径可能少做几轮 target decode，但每轮增加 draft、验证、状态管理和调度开销。

| 请求成本项 | target-only | speculative decode |
| --- | --- | --- |
| 排队和 prefill | 有 | 通常仍有；还可能受额外资源影响 |
| 生成计算 | target 逐步生成 | draft 提候选，target 验证并产生正式 token |
| 状态管理 | 正式 KV 更新 | 多出临时 KV、拒绝后回滚和候选清理 |
| 失败处理 | 常规 decode 错误 | 还要考虑候选拒绝、临时状态和 fallback |

真实请求还要算网络、客户端流式处理和 fallback。只看到 `target calls` 下降，并不表示总成本下降；只有相同请求负载下，端到端时延或每个成功请求的成本改善，才算服务真正受益。

## 65.4 分布比均值更能解释服务行为

看两个各有 4 轮验证的请求组：

| 组别 | 每轮接受 draft token 数 | 平均接受 draft token 数 | 可能的服务差异 |
| --- | --- | ---: | --- |
| A | 2、2、2、2 | 2 | 每轮较稳定，资源预测容易 |
| B | 0、0、4、4 | 2 | 一半轮次没有推进 draft，另一半推进很多，尾部和调度波动可能更大 |

两组平均值相同，不能据此认为服务行为相同。报告时还要看接受长度的直方图或分位数、每个候选位置的接受情况、零接受比例，以及不同请求类别的结果。

## 65.5 Workload 如何影响接受长度

接受统计总是“某个模型与请求条件下”的测量值。下表中的变化都可能让候选更容易或更难通过：

| 条件 | 为什么要分开看 |
| --- | --- |
| target/draft 版本、tokenizer、消息编码 | 模型或 token 边界变化会改变候选匹配情况 |
| 语言、代码、数字、JSON、工具参数 | 输出结构和词汇分布不同，候选连续性也不同 |
| temperature、top-p、top-k | 采样分布会影响 target 对 draft 候选的接受 |
| grammar/schema 和 stop 条件 | 有些候选会被结构约束过滤或被终止条件截断 |
| prompt 长度、生成位置、并发 | 上下文状态和调度资源都会改变结果 |

因此某个模型在代码任务上的平均接受长度，不是它在开放聊天、工具调用或另一套采样参数下的默认值。升级 target、draft 或 runtime 后，应使用代表性请求重新回放。

## 65.6 接受长度不是质量指标

更高 acceptance 表示更多候选被 verifier 接受，它本身不代表回答更正确，也不单独证明随机采样分布保持。正确性要依赖具体算法的验证与采样机制；上线前还要对比输出质量、协议和用户可见行为。

结构化输出要检查完整 schema、stop reason 和拒绝位置；流式输出要确认未验证 token 没有提前发出；工具任务要确认候选未确认前不产生外部动作。随机采样算法应验证其要求的分布语义，而不是简单要求两次随机输出逐 token 完全相同。

## 65.7 端到端服务指标

平均接受长度是服务路径中的中间指标。还要从客户端视角测时延：

| 指标 | 白话解释 | speculative decode 下的注意点 |
| --- | --- | --- |
| TTFT | 发出请求到收到第一个流式输出 | 受排队和 prefill 影响，候选路径不一定改善它 |
| ITL | 相邻两次流式输出事件之间隔了多久 | 一次事件可能带多个 token，只统计事件间隔 |
| TPOT | 一个请求生成每个输出 token 平均花多久，通常排除首 token | 把请求解码时间摊到 token 上，和 ITL 的样本单位不同 |
| p50/p95/p99、吞吐 | 典型和长尾体验、整体处理能力 | 需要同并发、同请求混合比较 |
| 峰值显存、错误、fallback | 资源与稳定性 | 接受率高也可能同时带来更高临时显存或回退成本 |

vLLM benchmark 文档明确区分 TTFT、ITL 和 TPOT；推测解码的一次流式输出可以包含多个 token，因此 ITL 与 TPOT 可能给出不同结论。[vLLM benchmark 指标口径](https://docs.vllm.ai/en/latest/benchmarking/cli/)。其他 benchmark 工具可能使用同名但不同分母的指标，比较前先确认测量点和计算方式。

## 65.8 动态窗口调整

如果要动态改变候选窗口，先按请求类型统计近期接受长度、验证耗时、排队压力和显存余量。代码请求适合较大窗口，并不表示开放聊天也适合；高并发时，即使平均接受率不错，验证工作也可能堵住 target 批次。

控制器应设置最低样本数、候选窗口上下限和切换冷却时间，避免一次短请求就触发全局调整。接受分布变差可做性能调参；cache 回滚错误、grammar 越界、rejected token 泄漏和工具状态未知属于正确性故障，应按策略直接关闭候选路径。

## 65.9 实验设计

做对照时，把模型和流量条件固定下来，再改变推测策略：

| 组别 | 用途 |
| --- | --- |
| target-only | 建立不使用候选的正确性与服务基线 |
| 固定候选窗口 | 看固定 draft/verify 路径的增量收益和开销 |
| 动态窗口 | 看调度是否改善并发或长尾 |
| fallback/关闭组 | 验证故障时是否能恢复到安全路径 |

同一组测试固定 target/draft revision、模板、采样参数、硬件、并发以及输入/输出长度分布。逐请求保留 K、A、实际提交数、draft/verify 时间、TTFT、TPOT、p99、显存、错误、任务质量和 fallback 原因。先做 token replay 与协议回归，再测并发负载。

如果使用 vLLM per-request speculative 指标，还要查看是否启用了该统计、请求是否为 `n=1`，以及统计结果是否来自目标 release；再与服务聚合计数及实际完成 token 数对照。单条调试请求与整台服务的汇总指标不能直接混为同一分母。

## 65.10 什么时候收益可能为负

候选接受少、输出太短、draft 本身耗时高、验证增加批次等待、临时状态挤压 KV、回退频繁，都可能让 speculative 请求更慢或更贵。即使某个请求桶的 TPOT 改善，其他请求桶的 p99 也可能恶化。

出现这种情况先拆出 draft、verify、排队和内存成本，再考虑缩短窗口、按请求分桶或关闭低收益路径。容量决策要看每个成功请求的端到端成本和 SLO，不只看平均 acceptance。

## 65.11 面试回答与练习

回答“如何判断 speculative decode 是否有收益”时，可以这样说：

> 我先把统计口径说清：K 是每轮提出的 draft 数，A 是 target 连续接受的 draft 数；draft 接受率是接受数除以提议数，而有些 runtime 的 mean acceptance length 会把 target 的额外 token 也计入。然后我不会用它直接推 speedup，而是看接受分布、draft/verify 时间、KV 和排队成本，再用同版本、同采样、同负载的 target-only 对照测 TTFT、TPOT、p99、吞吐和正确性。最后按任务类型分桶，保留低收益或正确性故障时的 fallback。

练习：

1. 用 `甲乙丙丁` 的例子分别算 draft acceptance rate、每轮接受 draft 数和包含额外 target token 的推进长度。
2. 设计一个 EOS 落在已接受 draft 前缀中的回放，比较接受统计、实际提交数和 usage。
3. 构造两个平均 A 相同但分布不同的请求组，说明它们可能怎样影响 p99、临时显存和请求公平性。

## 65.12 本章小结

Acceptance length 是说明候选路径如何推进请求的中间指标。先定义 K、A、bonus/target token 和实际提交数的口径，再结合接受分布、draft/verify 成本、队列、尾延迟、显存、正确性和 fallback 做同负载对照。指标能帮助解释性能，最终是否受益仍要看真实请求的端到端结果。
