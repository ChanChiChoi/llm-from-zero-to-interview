# 第四章：大模型推理平台工程

推理平台把模型执行、请求调度、协议、工具、版本、容量与运行治理接成一条服务路径。本章聚焦服务平台必须兑现的请求状态和验收契约；推理 runtime 内部的 kernel、batch scheduler 与 KV allocator 由第二十四册深入。

## 4.1 从模型调用到在线服务

在线服务除模型执行外，还要处理鉴权、租户配额、变长 prompt、流式输出、取消、模型路由、工具、超时、故障与成本。可先画出请求路径：

~~~text
请求 -> gateway/auth -> tokenizer/template -> route/admission
     -> queue/scheduler -> prefill/decode -> tool/verify
     -> stream -> usage/trace/billing
~~~

沿途每个边界都可能改变行为。例如模板变化会改变输入 token；请求数相同不代表资源需求相同；工具调用失败后盲目重试可能重复副作用。

## 4.2 延迟指标要对应用户看到的阶段

交互生成至少观察 TTFT、后续 token 间隔（TPOT/ITL）和端到端完成时间。可以将端到端延迟按排队、输入处理、首 token、剩余生成、工具与后处理分解：

$$
T_{\mathrm{e2e}}
=T_{\mathrm{queue}}+T_{\mathrm{prefill}}+T_{\mathrm{decode}}
+T_{\mathrm{tool}}+T_{\mathrm{postprocess}}.
$$

实际阶段可能重叠，公式用于分类归因，不能机械相加重叠 span。按任务类别、模型版本、输入/输出长度、流式与否报告 p50/p95/p99；总 tokens/s 无法单独说明用户何时看到第一个有效结果。

## 4.3 请求状态与三个运行预算

服务端要区分 waiting、admitted、prefill、decoding、waiting-for-tool、verifying、streaming、completed、cancelled 和 failed 等状态。每个状态记录 owner、model revision、deadline、逻辑 token 位置、状态句柄、已提交事件和重试次数。

Admission 同时检查：

- **token/计算预算**：模板展开后的输入、输出上限、reasoning 与工具往返；
- **KV/state 预算**：活跃请求的保留状态、候选状态和可复用 cache；
- **队列预算**：等待时长、优先级、租户份额和 deadline。

对标准显式 K/V 的教学估算为 $M_{KV}\approx2BLTH_{kv}d_hb$。它不适用于所有 MLA、滑动窗口、SSM 或混合布局，详细边界见[第28章](28-prefill-decode-kv-cache与推理资源画像.md)和[第62章](62-kv-state-resource-model.md)。

## 4.4 调度、批处理与公平

调度器按 workload、token 预算、状态容量、优先级和服务目标选择接纳、排队、切块、抢占、降级或拒绝。短交互请求与长上下文请求混在同一队列时，吞吐和尾延迟会冲突；分池可以隔离 SLO，也会减少共享容量。

用短输入/短输出、长输入/短输出、短输入/长输出、长输入/长输出组合测量 TTFT、TPOT、queue wait、状态占用、batch 行为和 p99。对于目标 runtime，要以其当前文档和 profile 核对调度策略，不能把一种引擎的 token budget 机制推广为平台标准。[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)

## 4.5 路由、缓存与版本契约

路由可考虑质量、延迟、成本、上下文、模态、工具能力、租户和隐私要求。路由记录实际模型快照、tokenizer/template、adapter、量化、runtime、策略版本与降级原因，才能解释线上差异。

缓存类型要分开：prefix/KV cache 复用计算状态；语义或结果缓存复用内容，必须重新确认时效、权限和个性化边界。具体 prefix cache 命中粒度与模型状态受 runtime 实现限制；不要仅凭文本前缀相同就跨模型 revision 或租户共享。vLLM 文档说明其自动 prefix cache 只复用匹配前缀的相应 block，且该机制优化输入处理，不减少新输出 token 的 decode 工作。[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

## 4.6 流式协议、取消与工具副作用

流式接口定义事件顺序、item/工具参数的完成标记、usage、错误、取消和最终 finish reason。已经提交给客户端的内容不能靠服务端撤回；候选 token 或工具 proposal 在校验/授权前要与正式提交事件区分。

工具请求需经 schema、身份权限、参数和风险验证后交给 executor。超时未必表示写操作没发生；重试前按执行协议查状态或使用幂等键。客户端断流后，模型生成、只读工具、外部写操作和用户可见响应可能处于不同阶段，恢复策略应逐一明确。

## 4.7 容量估算 Worked example

假设教学负载为每秒20个请求，平均输入4K token、输出500 token。忽略缓存、工具、重试和长度波动时，输入需求约80K token/s，输出需求约10K token/s。若 reasoning 与任务要求使平均生成量增至2K token，则输出需求约40K token/s。

这些数只估计需求，不推出 GPU 数或服务 SLO。目标容量还需加入长度长尾、并发驻留、状态布局、batch、缓存命中、请求取消、故障余量和路由比例，并用目标模型/硬件/runtime 的混合负载压测验证。

## 4.8 发布、灰度与回滚

release manifest 绑定模型权重、配置、tokenizer、模板、adapter、量化、runtime、工具 schema、安全策略和评估报告。发布先检查加载与协议，再检查任务质量、安全、资源与延迟；灰度期间对比固定 workload 的分桶结果。

回滚还要处理在途请求、旧/新 cache、模型预热和并行副本。权重回滚成功不代表请求状态和缓存可跨 revision 复用；不兼容时排空、重算或拒绝，并在容量计划中计入双版本窗口。

## 4.9 故障排查与回放

TTFT 上升时分解队列、长 prompt、prefill 与 gateway；TPOT 上升时看 decode、状态带宽、抢占和 batch；OOM 时看实际 state/block 预算与临时分配；格式错误时看 tokenizer、template、grammar 和 stream event。

回放要覆盖请求卡在工具已完成但响应未发、候选未验证、worker 重启、客户端断流、策略超时、状态迁移、版本滚动与 cache 不兼容等边界。检查用户看到的事件、外部副作用、恢复状态和计费记录。GPU 利用率高不是服务健康的充分条件。

## 4.10 Worked example：长文档与只读工具

用户提交一份长文档并要求流式返回有来源支持的结论。gateway 先验证租户与文档权限，再按目标 tokenizer/template 统计输入长度；admission 预留输出预算和请求状态。若模型需要查数据库，executor 校验 proposal 和只读权限，返回带数据版本的结果后再继续生成。

如果客户端中途断开，服务端分别记录模型状态、工具执行状态和已提交的输出。只读查询结果可按策略复用；若操作是写入，则必须查询状态或补偿，不能把请求取消当作副作用回滚。这个流程将协议、资源、权限和成本连到同一个 request trace。

## 4.11 上线验收与复习

发布前用相同任务集验证结构化输出、引用、工具权限、usage、TTFT/TPOT、尾延迟、状态回收、取消、断流、重试、N+1、容量和回滚。单个平均值不应覆盖任务质量或危险副作用。

练习：为工具调用请求画出状态转移；计算一组短长请求的 token/state/queue 预算；设计模型切换时的 cache 与在途请求处理；列出一条 TTFT 回归 trace 的诊断顺序。

## 4.12 来源与实现边界

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)和[Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)用于说明特定 runtime 的调度、block 命中和性能范围；具体版本与配置可能变化。
- [vLLM Security](https://docs.vllm.ai/en/stable/usage/security/)说明共享 server process 不构成租户隔离，cache salt 仅缓解特定风险；这是 vLLM 的实现边界，不是所有引擎共有的安全模型。
- [NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)仅用于核对多 GPU collective 的参与语义，不能代替 serving benchmark。

本章面向服务平台，不承诺特定模型支持的最大上下文、吞吐或定价。容量结论绑定模型、硬件、runtime、流量和 SLO；引擎内部细节见第二十四册。

## 本章面试题

**Q1：从模型调用到在线服务要经过哪些阶段？**
回答要点：客户端/协议/认证/限流→接入/网关/路由→模型/版本选择→队列/调度/批→tokenizer/模板→prefill/decode/KV→工具/检索/安全→流式/取消/计费→观测/日志/trace；阶段有延迟/错误/资源/容量，需分段测量/排查/SLO，不只看模型计算。

**Q2：延迟指标怎样对应用户看到的阶段？**
回答要点：TTFT/首 token 对应用户开始看到输出（含认证/排队/路由/prefill/首 token）；TPOT/ITL 对应逐 token 间隔；端到端含完整输出/工具/网络；p50/p95/p99 与长度/流式/取消；定义起止/分母/是否含工具/队列/网络，比较要同口径。

**Q3：请求状态与三个运行预算是什么？**
回答要点：请求状态：排队/运行/等待工具/流式/取消/完成/错误；预算：时间/截止、token/上下文/输出、资源/并发/KV/成本/工具/副作用；运行中跟踪剩余预算/取消传播/优先级/降级/拒绝；状态与预算需在接入/路由/engine/工具间一致传递，避免超时/泄漏/外部副作用。

**Q4：调度、批处理与公平怎样设计？**
回答要点：队列/优先级/租户公平/配额/抢占/continuous batching/chunked prefill/P-D/批/KV/长度；长短/突发/流式/取消/重试；SLO/TTFT/TPOT/尾延迟/避免饥饿/noisy neighbor；监控队列/批/KV/公平/拒绝；不能只追吞吐。

**Q5：路由、缓存与版本契约怎样配合？**
回答要点：模型目录/能力/版本/地域/租户/健康/成本路由；前缀/KV/语义/结果缓存键含模型/版本/模板/位置/租户/权限/索引；灰度/AB/回滚需版本/缓存/会话/兼容/失效/隔离；路由/缓存不能绕过权限/审计/成本。

**Q6：流式协议、取消与工具副作用怎么处理？**
回答要点：SSE/流式块/事件/序号/结束/错误/心跳/断连/重连；取消传播停止生成/释放 KV/停止工具/超时/计费；工具副作用独立授权/幂等/确认/查询，超时未知不能重放；状态/预算/幂等贯穿；防客户端断开后继续占资源/副作用。

**Q7：容量估算 Worked example 怎样做？**
回答要点：给模型/GPU/精度/上下文/输入输出/并发/缓存/SLO/批/引擎效率→算权重/KV/显存、prefill/decode 时间、每副本吞吐/并发、副本/峰值/冗余/成本；说明假设/公式/简化/瓶颈（KV/带宽/CPU/网络/存储），用压测校准并给悲观/乐观。

**Q8：发布、灰度与回滚怎样结合质量/延迟/成本？**
回答要点：模型/权重/模板/量化/引擎/工具/路由/配置 manifest；影子/小流量/AB/金丝雀、指标/分桶/样本/时长/停止条件/自动回滚；回滚需清理缓存/会话/KV/路由/状态/兼容、通知/审计；灰度样本/偏差/长尾验证。

**Q9：故障排查与回放怎样做？**
回答要点：按请求/阶段/模型/版本/租户/长度/队列/KV/显存/GPU/网络/依赖/工具查 trace/指标/日志/事件/变更；回放记录/请求（脱敏/授权）复现延迟/错误/取消/路由/缓存；区分客户端/平台/模型/依赖/容量/配置；恢复/回滚/回归/复盘。

**Q10：上线验收与复习清单是什么？**
回答要点：需求/模型/负载/SLO/预算/容量/架构/调度/缓存/路由/扩缩/发布/回滚/安全/成本/观测/告警/runbook/故障/压测/灰度/验收指标/未验证；接口/版本/文档/值班/审计/合规；能讲一条请求端到端路径和失败/恢复。
