# 第 63 章 NEXTN：多 token 候选接口的 serving 契约

## 63.0 本章范围与证据

你看到两个服务启动参数都写着 `NEXTN`，能不能把同一个模型和配置从一个 runtime 搬到另一个？不能先这么假设。工程上要先确认：这个名字指模型自带的 MTP head、一个候选宽度参数，还是 runtime 用来选择算法的别名；再看实际加载了什么模块、候选是否经过 target 验证、最终哪些状态被提交。

本章沿着“读配置—确认运行路径—检查候选契约—评估和回退”讲解。DeepInfer 和 SGLang 的例子都绑定到各自仓库或文档版本；当前实现与来源边界见[研究记录](../../research/book24-nextn-serving-contract-evidence-2026-12-09.md)。

## 63.1 NEXTN 名称的歧义

先把三个层次分开，读配置时就不容易把名字当成算法标准：

| 看到的位置 | 可能表示什么 | 需要继续确认什么 |
| --- | --- | --- |
| 模型配置或权重 | 模型训练时带有 MTP 等辅助预测 head | 这个 checkpoint 是否包含对应权重，runtime 是否支持这类模型 |
| runtime 环境变量 | 控制某实现一次提出多少候选或启用候选路径 | 参数单位、默认值、上下限和关闭方式 |
| 启动命令里的算法字符串 | 选择某个 worker，也可能只是另一个算法名的别名 | 参数解析后实际落到哪个 worker、模型架构分支和验证实现 |

`NEXTN`、MTP、EAGLE、独立 draft 有时都出现在“先提出 token，再让 target 核验”的请求路径里，但候选的来源、形状和配置接口并不相同。排查问题时，记录“仓库或 runtime + 版本/commit + 参数原名 + 实际解析结果”，不要只记 `NEXTN=true`。

## 63.2 DeepInfer 中的 NEXTN 实例

以 DeepInfer 当前仓库为例，`DEEPINFER_USE_NEXTN_DECODE` 是它自己的 MTP/候选路径控制项。检索日的 `main` 中将它定义为整数，默认值为 5，并说明设为 0 可关闭；仓库示例说明可以通过环境变量覆盖。源码注释还给这个宽度标出了配置上限，因此排查时要连同部署 commit 和当前模型配置一起看。这个“5”是 DeepInfer 当前实现的默认设置，不是其他引擎的 NEXTN 默认值。[环境变量定义](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/environ.py)；[DeepInfer 示例配置](https://github.com/deepseek-ai/DeepInfer/blob/main/examples/README.md)。

在真实部署中先进入正在运行的 DeepInfer checkout，记录 commit，再查参数定义和模型加载路径：

~~~bash
git rev-parse HEAD
rg -n 'DEEPINFER_USE_NEXTN_DECODE|DEEPINFER_ENABLE_MTP_VARLEN' deepinfer/environ.py
~~~

如果要做 target-only 对照，仓库定义明确允许将该变量设为 `0` 关闭这条路径。跑对照前仍要核对服务启动日志，确认配置被当前进程读取；只改了 shell 环境、实际服务却没重启，不算有效对照。

## 63.3 SGLang 中同名参数的语境

SGLang 文档把 `NEXTN` 列为推测解码的算法选择项；文档中的平台配置会把它和原生 MTP head 联系起来。当前 SGLang `main` 的参数解析代码又展示了一个重要细节：`NEXTN` 会被解析为 `EAGLE`；识别到特定 Gemma 4 assistant draft 时，会解析到 `FROZEN_KV_MTP`。因此，命令行里原样写着 `NEXTN`，并不能证明最后运行的是同一个 worker。[SGLang 推测解码文档](https://docs.sglang.ai/advanced_features/speculative_decoding.html)；[当前参数解析代码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/speculative_hook.py)。

| 排查项 | 需要回答的问题 |
| --- | --- |
| 模型 | MTP 权重在 target checkpoint 内，还是通过独立 draft 路径加载？模型架构是否被当前版本识别？ |
| runtime | 文档对应哪个 release？启动参数解析后选中了哪个 speculative worker？ |
| 硬件与后端 | 这个模型、验证模式、attention/KV backend 是否在当前平台支持？ |
| 生效证据 | 启动日志、worker 初始化信息和请求 trace 能否证明候选路径真的启用？ |

同名配置可以是方便用户的别名，但别名只说明命令入口，不自动保证权重布局、采样行为、支持矩阵或性能相同。

## 63.4 候选到提交的通用流程

把候选看成“尚未写入正式账本的草稿”。一次请求可以按下面的顺序检查：

~~~text
已提交的 request prefix
  -> candidate module 提出若干 token
  -> runtime 检查 request、位置、版本和约束
  -> target 按请求的采样规则核验
  -> 只提交 target 确认的连续前缀
  -> 释放其余候选并恢复临时状态
~~~

`draft` 可以来自模型自带的 MTP head、EAGLE worker 或别的候选模块。不同实现可能生成一条线或一棵树，也可能把不同工作放在不同执行阶段；公共的服务端问题是：谁拥有候选、target 如何确认、从哪里提交、拒绝后丢弃哪些临时状态。具体 forward 次数和候选结构以实现为准。

## 63.5 候选对象应绑定什么

适配层要能判断一批候选是不是属于“当前这个请求、当前这个模型状态”。下面是设计检查单，不是声称所有 runtime 都有同名 API 字段：

| 信息 | 用途 | 缺失时的典型风险 |
| --- | --- | --- |
| request id、取消/重试代次 | 识别迟到的候选是否已属于旧请求 | 取消后的结果被追加到新请求 |
| target revision、候选模块 revision、runtime 版本 | 确认权重和代码属于兼容组合 | draft/target 接口或词表错配 |
| tokenizer、chat template、采样参数和随机种子 | 让候选与 target 的 token 和采样语义一致 | token id 对应不同文本，随机采样结果偏离 |
| parent position、候选 token ids、分支关系 | 找到候选从哪个已提交位置开始 | 将兄弟分支或旧位置误当成当前序列 |
| 临时 KV/feature/grammar 句柄 | 核验后提交正确状态，拒绝后释放临时状态 | cache 泄漏、grammar 解析位置跳错 |

运行中若请求切换 target revision、采样策略或 tokenizer，旧候选应被丢弃或重新生成。排查时还要看临时缓存由哪个 worker 创建、谁负责释放，以及超时和取消路径是否都能回收它。

## 63.6 Target 验证、grammar 与工具调用

看一个容易出事故的例子：模型正在输出工具调用，candidate 提前写出了 `{"name":"refund","amount":500}`。target 在第二个字段位置改选了另一个 token，那么后面的候选字符串就不能进入正式输出，更不能提前触发退款工具。

| 状态 | 可以随候选试算吗 | 何时成为正式状态 |
| --- | --- | --- |
| draft KV、临时 feature、候选 grammar 分支 | 可以，必须能定位并回滚 | target 确认对应前缀后再提交 |
| 正式 KV 与序列位置 | 不可越过最后一个已确认 token | 按 target 确认的连续前缀前进 |
| 用户可见 stream 与 usage | 不可把未确认文本发给客户端或计入最终 usage | 与正式 token 提交保持同一边界 |
| 工具 executor 和外部副作用 | 不允许因候选文本直接执行 | 完整输出经 parser、schema 和宿主权限校验后再执行 |

测试时至少覆盖 JSON 中途拒绝、转义字符、stop token、客户端取消和工具候选被拒绝。Grammar parser 可以在临时分支上提前检查语法，但必须能恢复到已提交位置；实际工具动作要等 target 确认和宿主授权都通过。

## 63.7 Scheduler 的候选资源

候选路径消耗的不是“免费 token”。除了 draft 计算，target 还要验证候选；engine 还要准备额外 KV、feature buffer、attention workspace 和调度时间。请求并发升高时，这些临时资源可能挤压普通 decode 或长 prompt prefill。

| 成本 | 观察点 | 服务端处理方式 |
| --- | --- | --- |
| draft 计算 | draft 时间、设备利用率、候选数 | 与 target-only 的同负载结果比较 |
| target 验证 | verify 时间、批次大小、每轮提交长度 | 检查额外验证是否抵消少跑的 decode 轮次 |
| KV/临时 buffer | 峰值显存、临时块占用、回收延迟 | 纳入 admission 和显存预算，检查拒绝/取消后的回收 |
| 排队机会成本 | 短请求 TTFT、p95/p99、队列等待 | 压测混合请求，避免只看单请求低延迟 |

调度器应把候选请求与普通 prefill/decode 一起做资源决策。若某一类请求候选很少被接受，或高并发时验证工作形成热点，可先缩短窗口、降低候选频率或回到 target-only，再按请求类型分别评估。

## 63.8 动态窗口与接受长度

不要一看到接受率下降就立刻改一个全局阈值。先按请求类型、输入长度、并发和采样方式分桶，确认下降来自内容变化、资源拥塞还是配置没有生效，再选一个旋钮做对照。

| 观测到的情况 | 可尝试的动作 | 保护措施 |
| --- | --- | --- |
| 某类短回答接受长度稳定、draft 成本低 | 小步增加候选窗口做 A/B | 给窗口设上限，观察 p95/p99 和峰值显存 |
| 长回答或高随机性任务拒绝较多 | 缩短该桶的候选窗口，或单独走 target-only | 不把短任务收益外推到其它任务 |
| 并发升高后 verify 时间和排队一起增加 | 减少 draft 资源或关闭拥塞时的候选 | 检查短请求排队和整体 tokens/s |
| KV、grammar、stream 出现状态不一致 | 立即关闭问题路径并回到 target-only | 这是正确性故障，不能靠调接受阈值处理 |

动态控制至少要有最少观测样本、窗口上下限和冷却时间，避免短期抖动造成频繁切换。接受长度用于性能决策；cache 状态错乱、重复 stream 或工具副作用错误要走独立的正确性熔断。

## 63.9 能力协商与显式降级

把部署配置写成一张可审核的 manifest，启动时核对模型与 runtime 的实际组合。一个最小例子如下：

~~~yaml
runtime:
  name: sglang
  version_or_commit: <固定版本或commit>
  resolved_algorithm: <从启动日志确认>
target:
  model_revision: <固定revision>
  tokenizer_and_template: <固定revision>
candidate:
  requested_name: NEXTN
  source: <内置MTP或独立draft>
  draft_revision: <固定revision或builtin>
request_modes:
  sampling: <greedy与随机采样分别验证>
  grammar: <支持范围>
  streaming: <支持范围>
  tools: <确认后才执行外部动作>
cache:
  position_and_rollback: <兼容检查记录>
~~~

每项能力标为“当前版本原生支持”“经已验证 adapter 支持”或“不支持”。上线前用代表性请求验证 sampling、grammar、streaming、cancel、tool call 和 cache rollback；不支持的组合要启动时拒绝、路由到已验证实例，或明确切换 target-only。不要让 `speculative=true` 这种单一布尔值掩盖实际路径。

## 63.10 Benchmark 与回放

先回答“有没有把路径跑起来”和“结果是否正确”，再问“是否更快”。DeepInfer 和 SGLang 的参数、执行方式不同，不能拿一个仓库的示例数值作为另一个服务的预期值。SGLang 的平台调优文档也要求在启用推测解码后检查准确性，并提醒高并发时验证开销可能抵消收益。[SGLang 平台调优说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx)。

| 阶段 | 做什么 | 必须记录 |
| --- | --- | --- |
| 离线正确性 | 固定请求、模型、采样和 grammar；对照 target-only 与候选路径输出 | token 差异、结构化输出、取消/拒绝结果 |
| 单请求 profile | 确认候选确实产生且 target 确认；拆分 draft 与 verify | 每轮候选数、确认 token 数、draft/verify 时间、临时 KV |
| 并发压测 | 固定请求混合、硬件和并发，逐步增加负载 | TTFT、TPOT/ITL、p50/p95/p99、tokens/s、错误和显存 |
| 小流量 canary | 对真实请求分桶比较，保留 target-only 回退 | 按任务分桶的接受长度、fallback 原因、正确性和 SLO |

树形候选可能在一个位置提出多个互斥 token，所以“接受率”必须写清分子、分母和按位置还是按轮统计。最终选型看同一目标负载下的端到端时延、吞吐、资源和正确性，不凭最高接受率或某个 demo 的速度作结论。

## 63.11 面试回答与练习

回答“NEXTN 是什么”可以按这个顺序说：

> NEXTN 不是跨 runtime 的统一算法名。我会先问它来自哪个模型、仓库和版本，再确认它是内置 MTP 控制项还是命令行算法别名。请求路径上候选仍要由 target 按实际采样规则核验；只有确认的连续前缀能推进正式 KV、grammar、usage 和 stream。部署时我会检查模型与 tokenizer 兼容、候选状态回滚、grammar/tool 安全和资源预算，然后用 target-only 对照测 TTFT、TPOT、p99、吞吐和显存，并保留明确 fallback。

练习：

1. 查你使用的 DeepInfer commit 和 SGLang release，分别确认 NEXTN 的环境变量或 CLI 参数、默认值、关闭方式及实际解析 worker。
2. 画一个工具 JSON 在第二个候选 token 被拒绝的状态图，标出正式 KV、临时 KV、parser、stream、usage 和 executor 分别应做什么。
3. 设计 target-only 与 NEXTN 的压测矩阵，按请求类型统计候选数、确认 token 数和 draft/verify 时间，并写出何种正确性故障会立即触发回退。

## 63.12 本章小结

NEXTN 要连同模型、runtime、版本和参数语境一起读。服务端真正要守住的是候选归属、target 验证、前缀提交、临时状态回收、资源调度和明确降级。先确认实际运行路径，再做正确性回放和同负载 benchmark，才能判断它是否适合自己的请求与硬件。
