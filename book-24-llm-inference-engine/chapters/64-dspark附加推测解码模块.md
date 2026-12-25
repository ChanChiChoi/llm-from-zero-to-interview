# 第 64 章：DSpark：附加推测模块如何接入 Serving

## 64.0 本章范围与证据

设想你拿到一个 DSpark checkpoint，准备接到现有推理服务。第一步不是把模型名贴进启动命令，而是回答三个问题：哪个模型负责最终决定输出？DSpark artifact 和它如何配对？当前 engine 是否支持这组模型、硬件和采样模式？

本章按接入顺序讲 artifact 身份、target 核验、状态管理、启动检查、性能评估和回退。DSpark 论文、训练仓库和模型卡分别回答方法、训练/评估入口和特定 artifact 使用方式，不能互相替代。[来源与适用边界见研究记录](../../research/book-24-llm-inference-engine/book24-dspark-serving-evidence-2026-12-09.md)。

## 64.1 区分 base model、DSpark 与 engine

把一次推理看成三方协作：

| 部件 | 在请求中负责什么 | 常见误解 |
| --- | --- | --- |
| base target | 按请求采样规则核验候选，并决定正式输出 token | 以为装上 DSpark 后就不需要 target |
| DSpark 附加模块 | 提出候选，并提供置信度等调度信息 | 以为它是能独立回答用户的新基础模型 |
| serving engine | 执行 draft/verify，调度批次，管理 KV、stream、usage 和回退 | 以为模型文件能加载就代表整条服务路径可用 |

DeepSeek-V4-Flash-DSpark 模型卡说明，该发布物是在相同 target checkpoint 上附加 speculative decoding 模块；正式回复仍须经过推理引擎的验证与状态提交路径。[模型卡说明](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)。

## 64.2 已公开证据能说明什么

DSpark 的核心可以先用一句话理解：draft 尽量并行提出一批候选，再用轻量的顺序模块补充 token 之间的依赖；confidence head 估计候选位置被接受的可能性，调度器按当前负载和目标验证能力裁剪低收益后缀。[DSpark 原论文](https://arxiv.org/abs/2607.05147)。

上线前把证据分层，避免拿一个来源替另一个来源背书：

| 资料 | 可以用来回答 | 不能单独证明 |
| --- | --- | --- |
| DSpark 论文 | 方法如何设计；作者在哪些任务和服务条件下评测 | 你的 GPU、engine、prompt 和并发也会有相同收益 |
| DeepSpec 仓库 | draft 的数据准备、训练和 benchmark 入口 | 某个训练 checkpoint 已在你的 serving runtime 正确运行 |
| 模型卡 | 某个已发布 artifact 的身份和推荐启动方式 | 任意 target、任意采样方式都兼容 |

论文报告：在 DeepSeek-V4 serving 的线上流量、与旧 MTP-1 baseline 的匹配吞吐比较中，用户生成速度提高 60%–85%。这个数字绑定作者的模型、engine、流量和 SLA；它是“该系统测得了什么”，不是新服务的容量承诺。DeepSpec 也注明其公开 checkpoint 按对应 target 的 non-thinking 数据配置训练，面向 thinking 或特定业务域时需要重新评估 draft 质量。[DeepSpec 训练与 checkpoint 说明](https://github.com/deepseek-ai/DeepSpec)。

## 64.3 请求处理路径

一次请求可以按下面这条线排查。关键是候选在 target 确认前仍是临时结果：

~~~text
target + DSpark artifact
  -> DSpark 提出候选和置信度
  -> engine 选择本轮要核验的候选前缀
  -> target 按请求采样规则验证
  -> 提交确认的连续前缀
  -> 丢弃拒绝后缀并回收临时状态
  -> 将已提交 token 发送给客户端
~~~

如果模块异常，未验证候选可以丢弃，已提交 token 仍需保留。普通 target-only decode 是一种回退模式，但能否在请求中途无损切换取决于 engine 是否能保存并恢复 committed prefix；不能只改一个开关就假设状态自然兼容。

## 64.4 Artifact 与兼容清单

部署单里要把“两个文件能一起加载”升级成“整个请求路径经过验证”。至少固定这些信息：

| 记录项 | 为什么需要 |
| --- | --- |
| target 模型名与 revision/commit | 确认 verifier 的权重身份 |
| DSpark 模块 revision、checksum 和配置 | 确认 draft 与 confidence 部件的身份 |
| tokenizer、消息编码或 template revision | 确认模型输入和 token id 解释一致 |
| dtype、量化配置、position/cache schema | 确认中间状态形状和语义可对接 |
| engine release/commit、启动参数 | 确认该 release 实现了目标 worker 和验证方式 |
| GPU 型号、并行布局与 attention/KV backend | 对照实际后端支持矩阵和内存预算 |

Checksum 只能证明文件没被换掉，不能证明模块适配了这个 target。DeepSeek-V4-Flash-DSpark 模型卡给出 vLLM 的一个 DSpark 配置示例；复制时要一并固定模型卡 revision 和 vLLM release，不把这组参数外推到其他 target。[模型卡的 vLLM 启动示例](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)。

## 64.5 状态事务与外部副作用

把 speculative round 当作一笔可提交或可撤销的事务：target 确认前，候选只写在临时状态里；target 确认后，engine 才推进正式序列。

| 对象 | target 接受前 | target 接受后 | 拒绝或取消时 |
| --- | --- | --- | --- |
| 候选 token 与临时 KV | 暂存 | 对应确认前缀转为正式状态 | 删除未确认后缀并释放临时块 |
| grammar/parser 位置 | 可在分支副本上试算 | 推进到确认前缀末端 | 恢复到最近的正式位置 |
| stream 和 usage | 不发送、不计为正式输出 | 与确认 token 一起更新 | 不得留下已拒绝 token 或重复 delta |
| 工具调用与外部动作 | 不执行 | 完整结果通过解析和授权后执行 | 不允许候选触发外部副作用 |

若工具动作已执行但响应丢失，应该按幂等键查明动作状态；不要把整段未确认候选重新执行。临时 KV、parser state、stream 和工具状态分别由谁创建、提交和释放，都要在故障回放里核对。

## 64.6 健康检查与启动条件

启动检查分两层。第一层确认配置确实被 runtime 识别：模型与模块 revision、dtype/shape、tokenizer/编码、position/cache schema、engine ABI 和硬件组合。第二层发一组短请求，检查普通文本、结构化 JSON、停止条件、拒绝回滚、客户端取消和资源回收。

例如，模型卡的 vLLM 配置使用 `method=dspark`，并给出候选数量和 draft 采样方式：

~~~bash
vllm serve deepseek-ai/DeepSeek-V4-Flash-DSpark \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
~~~

这只是模型卡中当前示例的配置片段；完整部署还需按模型卡的硬件 recipe 配好并行、KV 和 attention 参数，并确认所用 vLLM release 支持该 artifact。[具体 recipe](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)。其他 runtime 的参数名和限制不同。比如 TensorRT-LLM 当前 DeepSeek-V4 示例对 confidence scheduling 列出 target、PP/CP 和不兼容功能等前置条件；启动时应按自己选用的后端核对支持矩阵。[TensorRT-LLM 限制说明](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/models/core/deepseek_v4/README.md)。

文件加载成功只说明模型入口通过了部分检查，不代表生成正确、工具安全或并发性能合格。健康检查还要确认实际 worker 已启用，而不是配置被忽略后静默退回其他路径。

## 64.7 成本模型与正确分母

用一个 100-token 回答想象成本：普通 decode 大致要逐 token 往前走；启用 DSpark 后，每轮先花 draft 时间，再花 target 验证时间，最后提交确认前缀。轮数可能减少，但队列等待、prefill、网络、临时 KV 和回退成本仍然存在。若候选质量低，或高并发下验证抢占了 target 计算，用户仍可能等得更久。

文中的 `R` 指实际候选轮数。测量时要把它拆开记录：draft 时间、每轮核验候选数、已接受 token 数、target verify 时间、commit/清理时间和 fallback 次数。只报“少调用了几次 target”，会漏掉 draft、验证和资源竞争；只报平均 TPOT，也会漏掉长尾延迟。

## 64.8 评测与性能报告

对照 target-only 时，固定 target revision、输入模板、采样参数、硬件、并行配置、请求混合、并发和输出长度。按请求类型分别报告，否则代码、聊天、JSON 和工具请求的候选质量差异会被平均数掩盖。

| 观察层 | 需要记录的指标 |
| --- | --- |
| 正确性 | token/结构化输出差异、拒绝位置、stop reason、工具结果、取消后的状态 |
| 候选路径 | 候选长度与接受长度分布、target calls、draft/verify 时间、每轮资源 |
| 用户体验 | TTFT、TPOT/ITL、端到端时延及 p50/p95/p99 |
| 容量与稳定性 | 输出 tokens/s、并发、峰值显存、错误率、fallback 和任务成功成本 |

离线结果先验证语义，单请求 profile 用来定位成本，混合负载压测用来判断调度影响。论文与模型卡数据要写明发布方测试条件；性能报告还要写清统计分母，以及是否在匹配吞吐或匹配延迟条件下比较。

## 64.9 灰度、关闭与回滚

建议顺序是离线 replay、shadow、低比例 canary、逐步扩大。Shadow 只计算并比较，不发送正式 stream，也不执行工具副作用。Canary 同时保留 target-only 实例和已知可用的 target/module 配对。

出现候选 token 泄漏、cache 状态错乱、协议输出错误、工具状态未知或显存持续越界时，先关掉 DSpark 路径。回滚前确认运行中请求如何排空，或如何从最后一个 committed prefix 恢复；切换到另一个 endpoint 不能替代临时状态清理。

## 64.10 常见误区

- 把 DSpark 当成新 base model，或者只把模块文件加载成功当作完成接入。
- 把论文/模型卡的速度提升直接当成自有环境的容量承诺。
- 用 target calls 或平均 TPOT 单独下结论，漏掉 draft/verify、p99、峰值显存和回退。
- 在 target 确认前发送候选 token，或让候选里的工具 JSON 触发外部动作。
- 在不同模型、runtime、硬件或并发条件下直接比较性能数字。

## 64.11 面试回答与练习

回答“如何把一个附加推测模块接入生产 serving”时，可以这样组织：

> 我先锁定 target、draft artifact 和 engine release，再确认 tokenizer、cache/position schema、硬件和采样模式兼容。接入后检查候选由 target 按正式采样规则核验，只有确认前缀能推进 KV、grammar、usage 和 stream，未确认工具候选不能产生副作用。评测分离正确性、单请求 draft/verify profile 和混合并发压测，再用 target-only 作对照，报告 p95/p99、吞吐、显存和 fallback。最后通过 replay、shadow 和 canary 灰度，明确从 committed prefix 回退的方式。

练习：

1. 用论文、DeepSpec 仓库和模型卡各写一条“能证明/不能证明”的证据，说明它们为何不能互相代替。
2. 设计候选在第三个 token 被拒绝、请求同时取消时的回放，核对 KV、stream、usage、grammar 和工具状态。
3. 做 target-only 与 DSpark 的相同负载报告模板，列出输入长度、请求类型、并发、R、接受长度、draft/verify 时间、p99 和峰值显存。

## 64.12 本章小结

接入 DSpark 要分别确认 base target、附加候选模块和 serving engine 的身份与兼容性。候选必须经过 target 核验，状态只按确认前缀提交，外部动作要等待完整解析和授权。论文、代码仓库、模型卡和 runtime 配置各自提供不同证据；最终性能只能在固定硬件、版本与真实请求分布下，用同条件对照和可回退灰度确认。

## 本章面试题

**Q1：DSpark 是什么类型的模块，在 serving 中解决什么问题？**
回答要点：从本册/相关公开材料看，DSpark 被描述为附加的推测/草稿/多 token 候选模块（可能是扩散草稿/并行候选/附加头，具体机制/论文/模型版本以公开资料为准），用于生成候选并由目标模型验证以减少 decode 步/提升吞吐；接入 serving 需协议/接口/KV/批/验证/回退/资源，不把它当目标模型/质量保证。

**Q2：DSpark 附加模块怎样接入 serving 流程？**
回答要点：目标模型/权重+模块/配置/版本/加载/显存；请求/输入→DSpark 生成候选（并行/扩散/多头/树?）→目标验证/接受/拒绝/修正/采样→KV/位置/流式/停止/usage→回退/错误/取消；与调度/批/continuous/prefix/资源/内核/并行/API 交互；具体接口/协议/模型/版本依实际文档/代码/论文。

**Q3：DSpark 与 MTP/EAGLE/独立 draft 的接入差异？**
回答要点：DSpark 可能是附加模块/并行扩散/独立加载/候选生成/目标验证；MTP 共享头/训练目标；EAGLE 特征头；独立 draft 小模型；训练/权重/特征/资源/显存/接口/延迟/接受/质量/部署/兼容/版本各不同；不能按“都是投机”同等比较/互换。

**Q4：DSpark 在 serving 中需要哪些资源/状态/接口？**
回答要点：模型/模块/权重/版本/配置/显存/设备/加载/缓存；请求/候选/位置/偏移/概率/预算/验证/接受/回退/KV/块/状态/批/流/停止/取消/超时/错误/usage；调度/批/并行/内核/通信/显存/KV/容量/隔离/权限/观测/协议；字段/契约/兼容/版本/迁移/回滚/测试。

**Q5：DSpark 候选生成/验证/接受/回退怎样保证正确？**
回答要点：候选/目标模型/验证算法/采样参数/温度/top-k-p/接受/拒绝/修正/重采样/分布保持/质量/安全；位置/KV/掩码/序列/树/批/长度/停止/流式/取消/错误/超时/重复/乱序；验证失败/回退/重算/资源释放/状态一致/幂等/协议；不能只追求接受长度/忽略目标分布/质量/安全/边界。

**Q6：DSpark 的收益/成本/风险怎样评估？**
回答要点：固定目标/模块/权重/版本/硬件/框架/模型/任务/长度/温度/采样/批/并发，测候选/接受长度/每步 token/吞吐/TTFT/TPOT/尾/显存/KV/成本/失败/回退/质量/安全/约束/协议；资源/显存/内核/延迟/批/小/大/长/短/故障；对照无/其他 draft；灰度/回滚/监控/许可/版本/证据。

**Q7：DSpark 附加模块与目标模型版本/精度/量化/并行怎样匹配？**
回答要点：目标权重/revision/架构/tokenizer/模板/位置/头/隐藏/精度/量化/kernel/并行 TP/PP/EP/引擎/模块训练/版本/配置/兼容/许可；版本/量化/并行/内核/硬件/框架变化可能破坏候选/接受/质量/显存/接口；需固定版本/测试/加载/回退/发布/灰度/文档/升级。

**Q8：DSpark 对 API/流式/用量/错误处理的影响？**
回答要点：候选/验证/接受/回退在内部还是暴露/透明；流式 chunk/顺序/结束/usage/计费/请求 ID/错误/取消/超时/重试/幂等/协议兼容/客户端；内部模块失败/延迟/资源不足/降级/回退正常；不把内部 draft token 当可见输出/重复计费/破坏流式/兼容；文档/测试/灰度/审计。

**Q9：怎样把 DSpark 做成可运维/可观测的 serving 组件？**
回答要点：指标（候选/接受/长度/拒绝/回退/吞吐/延迟/显存/KV/失败/重试/成本/模块/版本/任务/租户）、日志/trace/span/请求/候选/验证/资源、告警/健康/加载/卸载/升级/灰度/回滚/配置/版本/权限/安全/隔离/容量；排障/压测/故障演练/成本/回归/审计/文档/runbook。

**Q10：面试中怎样回答 DSpark/附加推测模块？**
回答要点：先说明它是附加候选/草稿/推测模块（具体机制/来源/版本/不确定）；候选→目标验证/接受/回退/质量→serving 接口/KV/批/流/资源/错误→收益/成本/风险/评测→与其他 draft/MTP/EAGLE 区别→部署/版本/回滚/边界；不把名字/宣传当机制证明/不编内部实现。
