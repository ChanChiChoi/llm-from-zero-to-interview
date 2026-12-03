# 第 28 章 Prefill、Decode、KV Cache 与推理资源画像

上一章介绍模型服务运行时的职责。本章从平台工程角度看一次生成请求的资源路径：输入处理和 Prefill 影响请求何时开始返回，Decode 决定后续输出节奏，KV Cache 保存生成所需的历史状态。理解这些关系，才能用工作负载和阶段指标做容量规划，而不是只看 QPS 或 GPU 利用率。

本章只建立分析推理资源的模型。运行时内部的分页算法、连续批处理和队列策略会在后续章节展开。

## 28.0 学习目标与资料边界

读完本章，你应该能够：

1. 说明一次生成请求中 Prefill、Decode 和 KV Cache 的关系。
2. 解释 TTFT、ITL、TPOT 与端到端延迟的测量口径。
3. 粗估传统注意力模型的 KV Cache 容量，并说明公式的适用边界。
4. 根据输入、输出、并发和缓存命中画像判断资源压力。
5. 为长上下文、多租户和 Prefill/Decode 分离设计可验证的容量与观测方案。

本章核对资料的日期为 2026-12-02。指标名称、缓存格式和运行时行为可能随版本变化，部署时应查阅目标版本文档。

- [vLLM 生产指标](https://docs.vllm.ai/en/stable/usage/metrics/)：请求延迟、队列、Prefill、Decode、TTFT、ITL 和 KV Cache 指标。
- [vLLM 基准测试中的延迟定义](https://docs.vllm.ai/en/latest/benchmarking/cli/)：客户端测量边界，以及 TTFT、ITL 和 TPOT 的区分。
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180)：KV Cache 分块管理和共享的设计动机。
- [vLLM 自动 Prefix Cache](https://docs.vllm.ai/en/stable/design/prefix_caching/)：前缀匹配、缓存块生命周期和隔离选项。
- [vLLM Prefill/Decode 分离文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/)：当前实现仍标为实验性，并明确指出分离本身不提升吞吐。
- [TensorRT-LLM Backend 配置](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/model_config.html)：KV Cache 复用、主机内存卸载等后端配置。
- [SGLang 官方文档](https://sgl-project.github.io/)：RadixAttention、Prefix Caching 与多 GPU serving 的实现定位。
- [vLLM KV Offloading 使用指南](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)：将已完成的缓存块卸载到更大但更慢的存储层。

这些资料说明的是具体项目的设计和当前接口，不构成所有引擎共用的实现规范或性能结论。

## 28.1 一次生成请求经过哪些阶段

以一个 decoder-only 模型请求为例，平台收到的输入可能由系统提示、对话历史、检索片段和本轮问题组成。模板和 tokenizer 把输入转成 token 后，运行时处理输入，再逐步生成输出，最后释放或保留可复用的状态。

~~~mermaid
flowchart LR
    A[客户端请求] --> B[网关与准入]
    B --> C[队列与运行时调度]
    C --> D[Prefix Cache 查询]
    D --> E[Prefill：处理未命中的输入]
    E --> F[Decode：逐步生成]
    F --> G[流式响应]
    F <--> H[KV Cache 与模型状态]
~~~

图中是概念路径。真实运行时可能把 tokenizer、scheduler、模型 worker 和流式服务放在不同进程中；缓存命中、分块 Prefill、多模态编码或推测解码也会增加阶段。平台应记录这些边界，而不是假定所有请求都走同一条固定路径。

## 28.2 Prefill：模型处理输入上下文

Prefill 阶段处理尚未由可复用缓存覆盖的输入 token。对标准自回归 Transformer，模型要计算输入表示，并为后续生成准备各层的注意力状态。它完成后，运行时可以采样并返回第一个输出 token。

输入越长，通常需要处理的内容越多，因此长 prompt 可能增加首 token 等待时间。这里的“Prefill”描述的是逻辑阶段：引擎可能一次处理，也可能分块处理；命中 Prefix Cache 时，共享前缀对应的部分可以跳过重算。

Prefill 的实际耗时还受模型结构、attention kernel、硬件、批处理、缓存命中和并发影响。因此，“输入 token 数增加一倍，Prefill 时间也增加一倍”不能当作通用规律，容量规划应使用目标模型和负载测量。

## 28.3 Decode：模型逐步生成输出

在标准自回归生成中，模型根据已有上下文预测下一个 token。新 token 加入上下文后，模型继续预测下一枚，直到停止条件、输出上限或取消请求。

运行时不会为了每个新 token 从头重算全部历史 K/V；它读取已有的 KV Cache 并追加新状态。不过每一步仍需执行模型计算并访问历史状态。输出越长，请求占用运行时和缓存的时间通常越久。

Decode 常用来解释生成节奏，但不同硬件和负载的瓶颈并不相同：权重读取、KV 访问、计算、batch 形态、采样和通信都可能成为限制。不能把“Prefill 一定计算受限、Decode 一定带宽受限”当作固定规律。

| 请求画像 | 常见资源压力 | 应观测的现象 |
| --- | --- | --- |
| 输入长、输出短 | Prefill 工作量和首 token 等待 | 输入 token 分布、Prefill 时间、TTFT |
| 输入短、输出长 | Decode 步数和缓存持有时间 | 输出 token 数、ITL/TPOT、活跃序列 |
| 输入与输出都长 | 延迟、KV 容量和持续服务能力 | 上下文长度、阶段时间、缓存压力 |
| 多请求共享长前缀 | 重复 Prefill 与缓存命中 | 命中 token 数、节省的 Prefill、隔离边界 |

## 28.4 TTFT、ITL 与 TPOT 是不同指标

指标必须带着测量起点、终点和计数单位一起解释。vLLM 的基准测试定义以客户端发送和接收的流式输出为边界，并将请求级 TPOT 与相邻输出事件之间的 ITL 分开；其他工具的命名和计算方式可能不同。

- **TTFT（Time To First Token）**：客户端发出请求到收到首个流式输出事件的时间。它可能包括网络、网关、队列、输入处理、Prefill 和首次采样。
- **ITL（Inter-Token Latency）**：连续两个流式输出事件之间的时间间隔。若一次事件携带多个 token，ITL 就不等于逐 token 的生成间隔。
- **TPOT（Time Per Output Token）**：一种常见的请求级平均口径。对输出 token 数大于 1 的请求，可写为：

~~~math
T_{\mathrm{TPOT}}=
\frac{T_{\mathrm{e2e}}-T_{\mathrm{TTFT}}}{N_{\mathrm{out}}-1}
~~~

在该定义下，首 token 之后的平均生成时间近似为：

~~~math
T_{\mathrm{e2e}}\approx
T_{\mathrm{TTFT}}+(N_{\mathrm{out}}-1)T_{\mathrm{TPOT}}
~~~

输出为 0 或 1 个 token 时，这个 TPOT 公式没有通常意义；不同工具可能记为空值、零值，或在统计中排除。Speculative decoding 也可能在一个输出事件中交付多枚 token，所以 ITL 和 TPOT 的聚合结果可能明显不同。

服务端的 Prefill 时间或 Decode 时间也不等于客户端 TTFT/TPOT：前者通常只覆盖引擎内阶段，未必包含队列、网关和网络。vLLM 文档列出了这些不同的请求级指标，部署时仍要按目标版本确认定义。[vLLM 指标文档](https://docs.vllm.ai/en/stable/usage/metrics/)；[延迟定义](https://docs.vllm.ai/en/latest/benchmarking/cli/)。

比较 p95 或 p99 时，应直接计算端到端请求分布。不能简单把各阶段的 p95 相加，便称为端到端 p95，因为各阶段的长尾可能出现在不同请求上。

## 28.5 KV Cache 保存什么，容量如何估算

在标准注意力层中，模型为历史 token 计算 Key 和 Value。生成后续 token 时，过去位置的 K/V 可以直接复用，避免重新计算；但注意力仍要读取需要参与计算的历史状态。

对使用常规 MHA/GQA 表示的模型，单请求 KV Cache 可以先用下面的数量级公式估算：

~~~math
M_{\mathrm{KV,request}}
\approx
2L_{\mathrm{attn}}T H_{\mathrm{KV}}d_h b
~~~

其中：

- **L_attn** 是缓存 K/V 的注意力层数。
- **T** 是当前缓存 token 数。
- **H_KV** 是 Key/Value head 数；GQA/MQA 的 KV head 数可能少于 query head 数。
- **d_h** 是每个 KV head 的维度。
- **b** 是每个缓存元素占用的字节数。
- 前面的 2 表示 Key 和 Value 两份数据。

举一个可复算的容量例子：若有 32 个注意力层、8 个 KV head、每个 head 维度为 128，K/V 用 2 字节表示，那么每 token 的理论 KV 数据量约为：

~~~math
2\times32\times8\times128\times2
=131072\ \mathrm{bytes}
=128\ \mathrm{KiB}
~~~

一个 4096-token 请求对应约 512 MiB 的 K/V 数据；8 个同样长度且没有共享前缀的活跃请求，理论上约为 4 GiB。这个例子只计算 K/V 张量，不是任何 GPU 或运行时的实测容量。

真实设备上的容量还取决于张量并行如何切分或复制 KV head、缓存 block 对齐、模型注意力结构、缓存精度、共享前缀，以及运行时为权重、激活、通信和临时 workspace 保留的空间。不要默认把单卡公式直接除以 GPU 数；有些 KV head 会复制，有些模型根本不使用这种常规 K/V 布局。

平台做容量规划时，应区分：

1. **理论状态量**：由模型结构和当前上下文长度估算。
2. **运行时缓存池**：引擎实际分配或可使用的缓存额度。
3. **设备总显存**：还要容纳权重、workspace、通信 buffer 和其他进程。

运行时可预分配缓存池，因此空闲请求时看到的显存占用不一定等于当前有效 KV token 数。

## 28.6 分块管理与 Prefix Cache

KV Cache 随请求增长和释放。若为每个请求预留最大上下文长度，短请求可能浪费空间；若要求每个序列占连续的大块区域，则变长请求会增加分配和碎片管理难度。

PagedAttention 的思路是把逻辑序列映射到固定大小的物理 KV blocks，让序列增长时按需取得 block，并允许兼容的前缀在请求间共享。它主要改变缓存的分配和访问组织方式，并没有消除注意力计算，也不意味着所有实现的缓存开销为零。[PagedAttention 论文](https://arxiv.org/abs/2309.06180)。

Prefix Cache 则尝试复用先前请求已计算的共享前缀。例如多个请求使用同一系统提示或同一长文档时，后续请求可能跳过这段前缀的 Prefill。它减少的是重复输入计算，不会让本次新生成的输出 token 消失；若请求没有匹配前缀，也不会得到这项收益。[vLLM 自动 Prefix Cache 文档](https://docs.vllm.ai/en/stable/design/prefix_caching/)。

缓存复用必须与模型 revision、adapter、tokenizer/template 和权限边界保持一致。共享键如何构造、缓存何时驱逐、不同租户是否能够共享，都依赖运行时和平台配置。vLLM 文档提供了 per-request cache salt 等隔离选项；平台应把隔离域由可信身份策略确定，不能把用户可随意填写的字符串当成完整的授权机制。

## 28.7 为什么 QPS 不能描述推理负载

相同 QPS 下，请求长度可能相差很大。下面是纯算术示例，不是性能测试，也没有考虑缓存命中：

| 负载 | 请求速率 | 每请求输入 / 输出 | 输入 token 速率 | 输出 token 速率 |
| --- | ---: | ---: | ---: | ---: |
| A | 25 请求/秒 | 512 / 64 token | 12,800 token/秒 | 1,600 token/秒 |
| B | 25 请求/秒 | 8,192 / 512 token | 204,800 token/秒 | 12,800 token/秒 |

仅看 QPS 会把这两种负载视为相同。实际比较至少要同时描述：

- 请求到达模式、并发和活跃序列数。
- 输入与输出 token 的分布，而不只是平均值。
- 当前总上下文长度和最大长度。
- Prefix Cache 命中率与命中 token 数。
- TTFT、ITL/TPOT、端到端延迟和错误率。
- KV Cache 容量、分配失败、抢占或卸载状态。
- 模型、runtime、精度、硬件和并行配置。

输入 token 速率、输出 token 速率和 QPS 各自描述不同方面，不能单独替代延迟分布和缓存压力。

## 28.8 建立平台可用的资源画像

资源画像应让运维人员能回答：哪些输入类型消耗了 Prefill，哪些请求持续占用 Decode 和缓存，服务变慢发生在哪一段，负载变化是否来自模型、配置或流量。

| 画像维度 | 记录或聚合内容 | 用途 |
| --- | --- | --- |
| 工作负载 | 输入/输出 token 分布、上下文长度、到达与并发 | 区分长输入、长输出和突发负载 |
| 阶段时间 | 队列、输入处理、Prefill、Decode、传输、端到端 | 定位等待发生的位置 |
| 缓存 | 活跃 token 或 block、命中 token、驱逐、抢占、卸载 | 估算容量并解释复算或等待 |
| 设备 | GPU 显存、计算/带宽观测、通信与 worker 状态 | 区分设备资源和调度问题 |
| 业务结果 | 超时、取消、错误、成功输出 token、SLO | 判断性能变化是否影响用户 |

指标名称、单位和阶段定义必须随 runtime 版本记录。以 vLLM 为例，官方文档区分请求 Prefill 时间、Decode 时间、队列时间、TTFT、ITL、请求级 TPOT 和 KV Cache 使用率；其他运行时的同名指标未必采用相同定义。

度量也要控制标签基数和数据敏感性。Prometheus 指标适合记录有界类别和聚合量，不应直接附带原始 prompt、文档内容或无限增长的请求 ID。若排查需要单请求追踪，应通过受控 trace/log 保存必要标识，并遵守数据保留和访问策略。

## 28.9 长上下文和多租户的容量治理

长上下文会增加 Prefill 工作量，也会延长 KV Cache 状态的生命周期。长输出请求则逐 token 执行，在完成前持续占用调度和缓存资源。两种压力可能叠加，使短请求的排队和尾延迟变差。

平台可将下列措施作为候选，再按用户体验和业务目标验证：

- 对最大输入、最大输出和总上下文长度设置明确的产品配额。
- 按输入长度或服务等级划分队列，避免长请求无界阻塞短请求。
- 根据 token 预算、KV 容量或运行时 admission 结果控制并发，而不只限制请求数。
- 明确缓存复用的信任域、模型版本和租户隔离方式。
- 为取消、超时、缓存满、抢占和卸载定义可观察的状态与用户侧行为。
- 监测长请求对短请求 p95/p99 的影响，不用整体吞吐掩盖公平性问题。

没有对所有平台都适用的上下文阈值、缓存水位或租户配额。它们应来自目标负载的质量、延迟、容量和公平性评估。

## 28.10 不同模型与缓存方案会改变画像

前述容量公式只适用于常规显式 K/V 张量。实际模型可能采用滑动窗口 attention、MLA 压缩 latent、线性/递归状态或混合结构；它们保存的状态、共享粒度和增长方式不同。即使产品都叫 KV Cache，也要按模型和 runtime 的实际布局计算。

此外，量化缓存或将缓存卸载到 CPU/存储可以改变容量和传输开销，但需要权衡精度、读写延迟、带宽、元数据和并发。TensorRT-LLM 配置公开了缓存复用和主机内存卸载选项；vLLM 也提供分层 KV Offloading 接口，且明确支持范围依赖设备和配置。[TensorRT-LLM 配置](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/model_config.html)；[vLLM KV Offloading 指南](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/)。

因此，资源表至少要记录模型架构、缓存类型、缓存精度和缓存所在层级；不要把理论节省的字节数直接写成吞吐提升或成本下降。

## 28.11 Prefill/Decode 分离的收益与代价

一种部署方式是使用不同实例承载 Prefill 和 Decode，再把 Prefill 得到的 KV 状态传给 Decode 实例。它让平台有机会分别配置两个资源池，并隔离某些 Prefill 对 Decode 输出间隔的影响。

这不是免费的优化。平台需要承担 KV 传输、额外网络流量、调度协调、实例配对和跨池故障处理。具体效果取决于输入输出分布、设备拓扑和传输带宽。vLLM 当前文档将该能力标为 experimental，并明确说明 disaggregated prefill 本身不提升吞吐；它讨论的目标包括分别调节 TTFT 与 ITL，以及控制长尾 ITL。[vLLM Prefill/Decode 分离文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/)。

先用阶段指标验证干扰来源，再比较分块 Prefill、分队列或分离资源池。只有代表性流量测试显示收益覆盖复杂度和传输成本时，才应采用分离部署。

## 28.12 按症状定位“模型很慢”

排查时先确认客户端和服务端的测量边界，再沿请求阶段查看证据。不要仅凭 GPU 利用率低就增加设备，也不要仅凭缓存使用率高就认定缓存是唯一瓶颈。

| 症状 | 优先检查 | 可能的原因与下一步 |
| --- | --- | --- |
| TTFT 上升 | 客户端 TTFT、网关/队列时间、输入长度、Prefill、Prefix Cache 命中 | 判断是路由排队、输入变长、缓存未命中还是 Prefill 变慢 |
| ITL 或 TPOT 上升 | 活跃 Decode 请求、并发 Prefill、上下文长度、KV 状态和设备阶段指标 | 检查 Decode 资源竞争、缓存压力、设备带宽或采样路径 |
| 端到端延迟升高但 TTFT 正常 | 输出 token 数、流式事件、客户端读取和 backpressure | 长输出会增加服务时间；慢客户端可能拖长流式完成 |
| 长请求开始等待或被抢占 | 缓存池、活动上下文总量、分配失败、抢占/卸载计数 | 检查 admission、长度配额、缓存策略和可用资源 |
| 仅冷请求变慢 | Prefix Cache 命中和传输/加载记录 | 分离冷启动、缓存未命中与热缓存服务表现 |

实际运行时可能无法提供表中所有阶段。缺失的观测应成为平台集成缺口，不能用猜测填补。一次性能变化也可能同时由输入分布、模型版本、缓存策略和到达并发变化造成，应对照版本和请求画像排除混杂因素。

## 28.13 如何做可复查的容量评估

容量评估的目标是回答：指定模型和服务目标下，系统能承载哪类请求分布，何时排队、拒绝、抢占或扩容。建议按以下步骤记录证据：

1. **确定工作负载**：取合规的输入/输出长度、到达和并发分布；若只能用合成负载，说明它代表什么以及未覆盖什么。
2. **锁定环境**：记录模型与 tokenizer revision、runtime 版本、精度、硬件拓扑、并行策略和缓存配置。
3. **拆分测量**：同时记录客户端 TTFT/ITL/端到端，以及可获得的服务端队列、Prefill、Decode 和 KV 指标。
4. **比较状态**：分别测冷缓存、热缓存、不同长度组合、并发变化、取消和超时；共享前缀要单独记录命中 token 数。
5. **找容量边界**：观察延迟、错误、排队、缓存分配和抢占如何随负载变化，而不是只保留峰值 tokens/s。
6. **验证平台行为**：确认过载时的排队/拒绝/扩容、用户可见错误、租户公平性和缓存隔离都符合预期。
7. **保留可追溯记录**：保存配置摘要、负载描述、统计口径和结果版本，确保模型或 runtime 升级后能够复测。

容量结论应针对“模型 + runtime + 硬件 + 精度 + 负载分布 + SLO”这一组合。单次 benchmark、单一平均值或供应商给出的理论 token 速率，不能直接变成生产容量承诺。

## 28.14 面试回答框架

被问到“如何分析大模型推理资源”时，可以这样组织回答：

~~~text
我先把请求按输入 token、输出 token、上下文长度、到达并发和共享前缀分类。输入主要进入 Prefill，输出逐 token 进入 Decode，KV Cache 保存继续生成需要的历史状态。

然后说明指标口径：客户端 TTFT 到首个流式事件，ITL 是相邻输出事件间隔，TPOT 是请求级平均生成时间；服务端 Prefill/Decode 时间不能直接替代客户端延迟。

容量方面，我会按目标模型的注意力层数、KV head、head dimension、缓存精度和当前上下文估算常规 KV 张量，再用实际 runtime 的缓存分配、并行布局和代表性负载校准。遇到 MLA、滑动窗口或递归状态时，不套用常规公式。

最后按冷/热缓存、长度组合和并发进行测试，同时观察排队、TTFT、ITL/TPOT、端到端、缓存压力、抢占、错误和成本。多租户场景还要验证缓存复用的权限边界和长短请求公平性。Prefill/Decode 分离需要把 KV 传输成本和额外故障面纳入比较。
~~~

## 28.15 常见误区

**误区一：Prefill 永远是计算瓶颈，Decode 永远是显存带宽瓶颈。**

实际瓶颈随模型、硬件、上下文、批处理、缓存和通信改变，应以阶段测量为准。

**误区二：TTFT 就是 Prefill 时间。**

客户端 TTFT 还可能包含网络、网关、队列、tokenizer、cache miss 和首次采样；服务端 Prefill 指标边界通常不同。

**误区三：ITL 和 TPOT 可以互换。**

ITL 通常按相邻流式事件统计，TPOT 是请求级平均；多 token event、推测解码和统计权重都会造成差异。

**误区四：PagedAttention 让 KV Cache 不再受显存限制。**

分页改善了分配、碎片和共享方式，但缓存数据仍需占据某种内存层级，且注意力读取和缓存管理仍有成本。

**误区五：缓存命中率高就代表用户延迟和成本一定下降。**

应看命中 token 数、节省的 Prefill、缓存加载/迁移时间、Decode 占比和隔离开销；命中率本身不说明节省量。

**误区六：相同 QPS 表示相同推理负载。**

输入/输出 token 分布、并发上下文和缓存命中可能完全不同，QPS 不能替代 token 和延迟画像。

**误区七：拆分 Prefill 与 Decode 一定提高吞吐。**

拆分可能帮助阶段隔离和尾延迟控制，但会引入 KV 传输及调度成本。当前 vLLM 文档也明确说明分离本身不提升吞吐。

## 28.16 面试题与练习

### 面试题一：为什么长 prompt 会让首 token 等待变长？

模型需要处理更多未缓存输入并准备后续生成状态，Prefill 通常会增加；但实际变化还取决于缓存命中、模型和硬件。

### 面试题二：为什么同样的 QPS 可能对应完全不同的 GPU 负载？

因为每个请求的输入/输出 token、上下文长度、并发和缓存命中不同。应一起比较 token 速率、延迟、活跃序列和 KV Cache。

### 面试题三：普通 KV Cache 容量估算在哪些情况下不可靠？

遇到 KV head 跨卡复制/切分、MLA 或递归状态、滑动窗口、缓存量化、block 对齐和共享前缀时，简单张量公式不能直接代表设备实际占用。

### 面试题四：怎样判断是否需要 Prefill/Decode 分离？

先确定 ITL/TTFT 问题来自哪个阶段，再评估分池能否带来目标收益；同时测 KV 传输和网络成本、故障恢复与部署复杂度，并与分块 Prefill 等方案比较。

### 练习

1. 对一个常规 GQA 模型，给定注意力层数、KV head、head dimension、缓存精度和序列长度，计算单请求 KV 张量数量级，并列出哪些因素会改变单卡结果。
2. 构造两个 QPS 相同但输入/输出长度不同的工作负载，算出 input/output token 速率并解释为什么容量不能只按请求数规划。
3. 为客户端 TTFT、服务端 Prefill 时间、ITL 和 TPOT 分别写出测量起点、终点和计数单位。
4. 设计一个长短请求混合测试，记录队列、阶段延迟、缓存状态、抢占、错误和 p99。
5. 为多租户 Prefix Cache 写出缓存键必须绑定的模型、模板和权限信息，并说明跨租户复用的风险。
6. 判断当前服务是否适合 Prefill/Decode 分离；列出需要测量的传输、延迟和容量证据。

## 28.17 本章小结

Prefill 处理未命中的输入上下文，Decode 逐步生成输出，KV Cache 保存继续生成所需的历史状态。三者分别关联首 token 等待、输出节奏和并发容量，但真实瓶颈必须根据目标模型、运行时、硬件和请求分布测量。

常规 KV Cache 公式可以用于建立容量数量级，不能代替实际运行时缓存布局。PagedAttention 和 Prefix Cache 改善状态分配或复用，但不会消除显存、读取、传输与权限管理成本。QPS 也不能代替输入/输出 token 速率、延迟分布和活跃上下文画像。

可靠的推理容量评估要固定模型与系统版本，明确客户端和服务端指标边界，覆盖冷/热缓存、长度组合、并发、取消与过载，并观察阶段延迟、KV 状态、错误、公平性和成本。Prefill/Decode 分离是需要用目标负载证明价值的架构选择。

下一章继续讨论 Continuous Batching、PagedAttention 与队列调度，进一步展开运行时如何管理并发请求和缓存资源。
