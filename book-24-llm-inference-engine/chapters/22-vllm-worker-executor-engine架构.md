# 第 22 章：vLLM worker、executor 和 engine 架构

## 22.0 本讲范围与资料

上一章沿着一条请求，看了显存和 KV Cache 如何管理。本章再往执行侧走一步：scheduler 已经选好本轮工作后，谁把它交给 GPU？谁负责每张 GPU 上的模型？结果又怎么回到 engine，变成用户能看到的 token？

本章讲职责如何衔接，不把每个职责都画成独立进程。vLLM v0.32.0 的架构文档里，`LLMEngine` 可以涵盖输入处理、调度、模型执行和输出处理；V1 的架构文档则把 API server、engine core 和 GPU worker 拆开说明。Executor 文档也允许单设备或多设备执行。[vLLM v0.32.0 Architecture Overview](https://docs.vllm.ai/en/v0.32.0/design/arch_overview/) · [vLLM v0.32.0 Executor API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/executor/)

我们不展开某个版本的 RPC、ZMQ、Ray 或 multiprocessing 源码，不讲 CUDA Graph 内部格式、attention backend 的 kernel 细节、NCCL 参数、OpenAI server 全部参数或特定 GPU 型号。真实部署要以目标版本的文档和拓扑为准。

## 22.1 本章目标

读完后，你应该能区分四个问题：谁决定本轮跑哪些请求，谁负责把任务送到执行设备，谁控制设备，谁把输入准备成模型能执行的形式。

你还应该能讲清单 GPU 与多 GPU 的请求路径为什么不同、TP/PP/DP 如何改变执行关系、CPU 为什么会影响 GPU 是否有活干，以及一个 worker 或执行组出错时为什么不能把局部结果当成完整响应。

本章目标不是背 vLLM 内部类名，而是能画出一个 step 的控制/执行/状态边界：scheduler 决定请求、批、KV 块和预算；executor 把工作组织到 worker；worker 负责模型、kernel、KV 读写与采样；engine 负责请求生命周期、输出与指标。读实现时先找这些责任和 IPC/同步/错误点，再对照具体版本。

## 22.2 先看整体进程图

先看一条概念路径：请求入口整理输入；engine 持有请求状态并调用 scheduler；scheduler 选出本轮工作；executor 把这份工作交给一个或多个 worker；worker 内的 model runner 准备模型执行；结果再返回 engine 和输出路径。

可以记成一行：

**API / Python 入口 → engine 与 scheduler → executor → worker / model runner / model → 结果返回与请求状态更新。**

单 GPU 部署中，部分职责可能由同一个进程或对象承担。多 GPU 部署需要把执行工作分发到多张卡，也可能额外有协调进程。vLLM V1 文档中的进程图是一个版本化例子：API server 处理入口，engine core 调度并管理 KV，GPU worker 执行模型。[vLLM V1 Process Architecture](https://docs.vllm.ai/en/v0.32.0/design/arch_overview/)

## 22.3 各模块职责一句话版

| 职责模块 | 一句话说明 | 面试时要避免的混淆 |
| --- | --- | --- |
| API server / Python 入口 | 接收外部请求，整理输入并把结果交还调用方 | 入口不一定直接控制 GPU |
| LLMEngine / engine 接口 | 把请求接入推理引擎并提供生成接口 | 名称与边界随 vLLM 版本变化 |
| Engine Core | 维护请求状态，运行调度循环并协调 KV 与执行 | 它负责决定本轮执行什么，不等同于模型本身 |
| Scheduler | 根据请求状态和资源限制选择本轮工作 | 它回答“谁跑”，不负责具体在哪张卡上执行 |
| Executor | 把执行计划交给一个或多个 worker 并收集结果 | 它回答“如何派发”，不应替代业务调度策略 |
| Worker | 控制设备上的模型执行和本地资源 | 某些 vLLM 版本通常按设备创建 worker，但不是所有框架的硬规则 |
| Model Runner | 在 worker 内准备输入、KV/attention 元数据并运行模型 | 它把请求级计划转换成模型级工作 |
| Model | 实际计算 transformer 或其他网络 | model runner 负责运行它，不负责请求排队 |

一个版本可以把若干职责合在同一对象里；另一个版本可以把它们放进不同进程。先讲清职责，再讲版本实现，面试答案就不容易被类名变化带偏。

## 22.4 为什么要拆成这些层

因为一条生成请求同时包含几类不同工作：HTTP 或 Python 接入、tokenization 和排队由 CPU 侧完成；模型前向计算主要在 GPU 上完成；多 GPU 模型还要协调多个执行 rank。把请求处理、调度和计算混成一个入口，容易让多个请求直接争抢设备，也难以统一处理 KV Cache 和取消。

分层后，排查可以按问题定位：

- 请求没到引擎：看入口和输入处理。
- 请求在等：看 engine queue 和 scheduler。
- 计划已生成但设备没执行：看 executor 和 worker 通信。
- 模型执行但结果不对：看 model runner 输入、KV 映射和模型路径。
- 模型结果有了但客户端没收到：看输出处理和流式通道。

这些边界让系统更容易扩展和诊断，也带来成本：进程间传递、协调和状态同步本身需要资源，增加层数不自动意味着更快。

## 22.5 Engine Core：调度中枢

把 Engine Core 想成这一轮工作的现场负责人。它知道哪些请求在等待、哪些已经运行，调用 scheduler 选本轮工作，确认 KV 状态，再把执行计划交给 executor。模型结果回来后，它更新请求进度，决定请求继续运行还是进入终态。

这里最重要的边界是：Engine Core 负责“请求该怎样推进”，但本身通常不承担 GPU 上每一层模型计算。具体系统可以把 Engine Core 和其他职责放在同一进程；vLLM V1 的进程文档把它单独列出，并将 scheduler、KV 管理和协调 worker 归在这一侧。

Engine Core 还要处理取消、执行失败、资源不足和输出完成等事件。只要请求状态没有正确更新，后续调度就可能重复执行已经结束的请求，或丢失仍在运行请求的上下文。

## 22.6 Executor：执行派发层

Scheduler 选出“请求 B 做 decode、请求 C 做 prefill”之后，还需要有人把这份计划交给执行设备。Executor 就是这条边界：单设备时可以把模型执行交给一个 worker；多设备时，可能需要让一组 worker 按并行策略共同完成这一轮。

Executor 的职责不是重新选择业务上哪个请求优先。它主要负责调用 worker、等待或收集执行结果，并向 engine 暴露一致的执行接口。vLLM v0.32.0 的 Executor API 把它定义为可在单设备执行，也可在多个设备上分布式执行的抽象，并提供对 worker 的控制和健康检查接口。[vLLM v0.32.0 Executor API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/executor/)

这个抽象让 engine 不必把每一种启动方式都写进 scheduler。不过多设备执行会增加协调和通信成本；小模型在多卡上未必更快，是否拆分要结合模型大小、GPU 互联和实际负载评估。

## 22.7 Worker：一张 GPU 的控制者

Worker 负责设备侧的模型运行：使用指定设备，加载或持有模型相关资源，初始化 KV Cache，并调用 model runner 执行前向计算。它不是 HTTP 请求处理器，也不应决定哪个业务请求排在队列前面。

在 vLLM v0.32.0 的架构示例中，worker 通常是控制一个 accelerator 的进程；`rank` 表示它在并行执行组里的全局位置，`local_rank` 常用于定位本机设备。这个“一设备一个 worker”的方式是该实现中的常见组织方法，其他 engine 或运行模式可能不同。[vLLM v0.32.0 Worker 文档](https://docs.vllm.ai/en/v0.32.0/design/arch_overview/)

排查多卡问题时，核对本机设备编号与分布式 rank 是否匹配。映射错了，可能导致 worker 把模型权重或 cache 放到错误设备，或在需要集体执行时无法与其他 rank 对齐。

## 22.8 Model Runner：worker 内部的执行大脑

Worker 知道自己控制哪张设备；Model Runner 负责把本轮工作准备成模型可以执行的输入。它需要根据本轮请求和阶段整理 token、位置、attention 元数据以及 KV Cache 的读写关联，然后调用模型前向和采样路径。

vLLM v0.32.0 文档把准备输入 tensors 和 cudagraph 相关工作列为 Model Runner 的职责；本章只用它说明角色，不展开内部格式。[vLLM v0.32.0 Model Runner 文档](https://docs.vllm.ai/en/v0.32.0/design/arch_overview/)

从请求视角看，scheduler 说“B 继续 decode”；从模型视角看，Model Runner 必须知道 B 本轮读哪些历史 KV、把新 KV 写到哪里、用哪个位置，以及结果回来后属于哪个 request ID。两层之间的映射必须保持一致。

## 22.9 Model Runner 为什么复杂

如果只有一次固定形状的模型调用，执行路径可以很简单。但在线生成会不断变化：新请求进入、旧请求结束，prefill 一次处理多个 prompt token，decode 逐步处理新 token；不同请求的上下文长度也不同。

Model Runner 因此需要协调几件事：

1. 把变长请求整理成当前模型后端接受的输入形式。
2. 区分 prompt prefill 与生成 decode 的工作位置。
3. 让 attention 能从 paged KV Cache 读取正确的历史状态。
4. 把采样结果重新映射回对应请求。
5. 根据设备、模型和版本使用合适的计算路径。

CUDA Graph、compile 和 attention backend 是执行优化的一部分，但它们不改变前面的职责关系。优化可以降低运行开销，也可能增加启动准备和兼容性要求；本章不展开内部细节。

## 22.10 从 Scheduler Output 到 Worker Input

沿着一个具体轮次看转换过程。假设 scheduler 选了 B 做 decode，C 做一段 prefill：

1. **Scheduler 先产生计划。** 计划说明 B、C 本轮要做什么，并包含执行侧需要的请求与资源关联。
2. **Engine / executor 交接计划。** Executor 根据当前执行方式，把本轮工作派给单个 worker 或一组 workers。
3. **Worker 侧准备输入。** Model Runner 将请求级工作整理成模型输入，并确保 token、位置和 KV 读写位置相互对应。
4. **执行模型并返回结果。** 每个参与的 worker 按当前并行方式运行；执行结果按请求 ID 和并行规则送回 engine。
5. **Engine 更新状态。** B 继续生成，C 更新 prefill 进度；终止请求和资源变化进入下一轮状态处理。

执行前要检查的不是某个固定字段名单，而是关联关系：这份输入属于哪个请求？KV 位置能否安全读写？参与的 worker 是否都收到了同一轮有效工作？结果是否能按该执行组的规则组成完整输出？发现 rank 缺失或执行错误时，不能把部分 worker 结果当成完整模型响应。

## 22.11 多 GPU 下的执行方式

多 GPU 不是简单把同一批请求平均切开。并行方式回答的是模型计算如何分布：

| 并行方式 | 类比 | 对 worker 的要求 | 主要成本 |
| --- | --- | --- | --- |
| Tensor Parallel（TP） | 多张卡一起算同一层的不同部分 | 同一执行组要在本轮协同，并组合中间结果 | 层内通信和同步 |
| Pipeline Parallel（PP） | 不同卡负责连续的模型层，结果逐段传递 | 前一段的输出要交给后一段继续计算 | 阶段间传递和流水空隙 |
| Data Parallel（DP） | 多份模型副本各接不同请求 | 不同副本独立处理请求批次，入口需做路由 | 权重副本占用和负载均衡 |

vLLM v0.32.0 支持 tensor parallel 与 pipeline parallel 的多 GPU 执行，并允许在单节点使用 multiprocessing、跨节点使用 Ray 等执行后端；具体支持和默认值应查目标版本。[vLLM v0.32.0 Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)

多加 GPU 不一定会加快每个请求。若模型本来放得下单卡，跨卡通信可能抵消并行收益；若模型放不进单卡，拆分才可能是必须条件。工程上要一起看每卡计算、通信等待、worker 利用率和请求吞吐。

## 22.12 Engine Core 与 Worker 的通信内容

Engine 与 worker 之间传递的是执行相关信息，不是原始 HTTP 对话。Engine 交给 worker 的是本轮工作和必要的请求/资源关联；worker 返回的是模型执行结果、状态或错误。最终文本、stop 检查和 streaming 通常在输出处理路径完成，实际位置依版本和入口变化。

可以把交互分成两类：

- **控制信息**：初始化模型、执行本轮、检查健康、清理或关闭 worker。
- **执行数据**：模型实际处理的 token、KV 状态关联、中间激活或输出结果。

vLLM v0.32.0 的 Executor API 文档建议 worker RPC 主要承载控制消息，执行数据使用相应的数据通路。这是该项目的设计提示，不代表所有系统使用相同的通信协议。

## 22.13 为什么 API Server 不直接控制 GPU

入口层处理的是外部请求，worker 处理的是设备计算。中间需要调度与执行协调层，统一管理并发请求、KV Cache 和多卡参与者。

若每个 API 请求都自行调用 GPU，就很难让多个请求共享 continuous batching，也容易让请求取消、队列优先级和 KV 分配分散在不同入口。Engine Core 把请求状态和调度集中起来，Executor 再把每轮工作派发到执行侧。

这是职责划分，不代表 API 和 GPU worker 永远是两个独立进程。离线 Python API、单进程执行和不同版本都可能把一些职责组合起来；判断时要看真实运行模式。

## 22.14 CPU 资源为什么也重要

GPU 前向计算之外，还有大量 CPU 工作：HTTP 处理、输入整理、tokenization、调度、worker 控制、结果处理和 streaming。若这些工作拿不到 CPU 时间，GPU 可能等输入或等下一轮调度，表现为利用率有空洞、吞吐下降或输出间隔抖动。

作为具体版本参考，vLLM v0.32.0 的 GPU 部署指南把单 API server、engine core 和每 GPU 一个 worker 作为基本进程结构，并给出至少 `2 + N` 个物理 CPU 核的起步估算（N 为 GPU 数）；多 API server、data parallel 和后台线程还会增加需求。[vLLM v0.32.0 CPU Resources](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

这个估算不是所有部署的通用容量公式。实际需要看 CPU 线程、输入长度、多模态预处理、并行方式、操作系统调度和服务目标。排查 GPU 吃不满时，CPU contention 应和 GPU kernel 一起查。

## 22.15 CUDA context、初始化和 warmup

服务启动并不只是“加载权重”。执行侧通常还要选择设备、建立并行关系、初始化 worker 和 KV Cache、准备 attention 后端，并进行必要的模型 warmup 或 compile。部分配置还会在启动阶段捕获 CUDA Graph。

这解释了几个常见现象：模型第一次启动比后续请求慢；增加并行 worker 会增加初始化协调；更激进的 compile/capture 可能延长 ready 时间。上线时应等所有必需 worker 初始化并通过健康检查，再让入口接流量。

具体初始化顺序由版本和执行后端决定。若只有一个 rank 未完成初始化，不要只凭 API server 已监听端口判断整组模型已经能正确处理请求。

## 22.16 故障路径：worker 挂了怎么办

多 GPU 的一次模型执行可能依赖多个 worker。若某个 rank 退出、超时或通信失败，剩余 worker 的局部结果通常不足以组成完整请求结果。Engine 或执行协调层应把受影响执行标记为失败，停止把该组当成健康副本接收新请求，并按部署策略报错、重启或摘流。

故障处理时要同时核对：

1. 哪些请求正在等待或运行于该执行组。
2. 哪些请求需要返回失败，哪些可以由上层重试。
3. KV Cache 和 worker 状态是否还能安全复用。
4. 入口是否已经停止把新请求路由到不健康的组。
5. 重启后的 rank/device 映射和模型状态是否一致。

恢复策略属于具体 serving 部署。训练有素的工程回答应说清“检测、隔离、请求处理、状态清理、恢复验证”，而不是只说“把进程拉起来”。

## 22.17 和前几章的关系

把本章前后的职责连起来看：

- [第 19 章](19-continuous-batching与iteration-level-scheduling.md)：每轮如何重新考虑请求集合。
- [第 20 章](20-vllm请求调度流程.md)：请求从接入、等待到输出和结束的完整路径。
- [第 21 章](21-vllm-memory-management.md)：KV Cache 和显存如何影响准入、复用与抢占。
- **本章**：Scheduler 选出的工作如何经过 executor 和 worker 落到设备执行。

把它们放在一起，可以得到一个完整心智模型：请求状态决定调度机会，KV 管理提供执行所需的缓存，executor 组织设备执行，model runner 调用模型，结果再返回请求和输出路径。

## 22.18 常见工程坑

- **把 Scheduler 和 Executor 当成一个角色。** Scheduler 决定本轮做什么，Executor 负责怎样派发到执行设备。
- **把职责框图当成固定进程图。** 同一版本、不同入口或部署模式可能合并职责或拆分进程。
- **套用旧版本的 worker 数量公式。** worker 数取决于并行方式、DP 组织和执行后端；查目标版本拓扑。
- **输入计划和设备执行不一致。** 要让请求 ID、token 位置、KV 状态和返回结果保持关联。
- **把 TP 组中的局部结果当作完整输出。** 一次执行需要的 rank 未全部完成时，应按错误路径处理。
- **只给 GPU 配资源。** API、engine、worker 控制和 streaming 也需要 CPU 时间。
- **健康检查只探测 API 端口。** 还要确认所需 worker、模型和 KV 初始化已就绪。
- **worker 错误后继续复用旧状态。** 清理或重建 KV 与请求状态前，先确认执行组和设备处于可用状态。
- **过度调优初始化而忽略服务质量。** compile、warmup 和 CUDA Graph 可能缩短稳态执行，也可能增加启动时间和资源需求。

## 22.19 面试官会怎么问

**问：Engine Core、Executor、Worker 分别做什么？**

Engine Core 维护请求和调度，Executor 把本轮计划交给单个或多个执行设备并收集结果，Worker 控制设备执行模型。再补 Model Runner 如何把本轮工作准备成模型输入。

**问：Scheduler 和 Executor 有什么区别？**

Scheduler 决定“谁在本轮运行、运行什么”；Executor 决定“这个计划由哪个执行后端、哪些 worker 去完成”。

**问：为什么一个 worker 出错可能影响整个 TP 执行组？**

因为多个 rank 可能共同完成同一轮模型计算，结果需要按并行策略组合。缺少一个参与者时，其他 rank 的局部结果不一定能独立作为完整输出。

**问：GPU 利用率低，为什么还要看 CPU？**

因为输入处理、engine 调度、worker 控制和 streaming 都需要 CPU。CPU contention 可能让 GPU 等待下一轮输入或派发。

## 22.20 标准回答模板

> vLLM-like 推理系统可以按职责理解为入口、调度、执行派发和设备计算几层。入口接收请求并整理输入；engine 或 engine core 持有请求状态并调用 scheduler，决定本轮要处理哪些请求；executor 把执行计划交给单设备或分布式 worker；worker 控制设备，内部的 model runner 准备模型输入、KV/attention 关联并调用模型。
>
> 单 GPU 时这条链路可以很短；多 GPU 时，TP 可能让多张卡协同计算同一层，PP 把不同层放在不同阶段，DP 则用多个副本处理不同请求。Executor 隐藏部分派发差异，但通信和同步仍有成本。组件名称和进程边界会随 vLLM 版本、入口和执行后端变化，所以我会先说明讨论的版本，再沿“谁决定、谁派发、谁执行、结果如何返回”讲清楚。

回答后可用一轮请求验证：scheduler 选了 B 和 C，executor 如何交接，worker/model runner 需要准备什么，缺少一个多卡参与者时结果如何处理。

## 22.21 小练习

1. **画职责图。** 画出入口、engine、scheduler、executor、worker、model runner 和 model，并标出哪些是职责而非固定进程。
2. **追踪一轮计划。** Scheduler 选了一个 decode 请求和一个 prefill 请求，按顺序写出计划从 Engine Core 到 GPU 执行、再回到请求状态的路径。
3. **比较并行方式。** 用三句话说明 TP、PP、DP 分别把什么分开，以及每种方式最主要的通信或内存代价。
4. **做故障推演。** TP=4 的执行组有一个 worker 超时，列出入口、engine、executor 和运维侧需要核对的动作。
5. **排查 GPU 空洞。** 模型本身无执行错误但 GPU 利用率低，列出 CPU 输入处理、engine 调度、executor 等待和 worker 侧的检查顺序。

## 22.22 本章总结

Engine Core 负责请求状态和调度，Scheduler 决定本轮工作，Executor 把计划交给执行设备，Worker 控制设备，Model Runner 把请求级工作准备成模型输入并调用模型。入口与输出也属于这条链路，但在不同版本中可能与其他职责合并或拆开。

多 GPU 会把执行拆到多个参与者之间，需要处理通信、同步、健康状态和局部失败；CPU 也决定输入、调度和输出能否及时推进。面试时把“谁决定、谁派发、谁执行、结果怎样返回”讲清，再说明版本边界和故障处理，就能从架构名词走到真实服务的运行过程。

## 本章面试题

**Q1：vLLM 的 worker、executor 和 engine 各负责什么？**
回答要点：Engine 管请求/调度/状态/迭代/输出/API 集成；Executor 管理 worker 组执行 step/模型/KV/采样/并行/通信/结果汇总；Worker 执行模型 forward/kernel/KV/采样/设备/显存/权重/指令；版本实现不同但控制/执行/设备依赖分层。

**Q2：为什么要把控制面/调度层和 GPU 执行层分开？**
回答要点：调度/请求/配置/指标在 CPU/进程层，模型/KV/kernel/权重在 GPU worker；分离便于多卡/多进程/远程/并行/故障恢复/版本/资源隔离/扩展/压测；但增加 IPC/序列化/同步/状态/错误/延迟/调试复杂度，接口需明确。

**Q3：vLLM executor 如何组织多 GPU/TP/PP/EP？**
回答要点：Worker 组（每 GPU/rank）/ray/mp/单进程；模型并行切分/层/头/专家、进程组/通信/collective/权重加载/输入/输出; scheduler 决定 step/batch→executor 广播/执行/收集 logits/KV/统计→engine；拓扑/网络/核/版本/错误恢复。

**Q4：Engine step/iteration 怎样驱动 worker？**
回答要点：Engine 调度得本轮请求/阶段/prefill/decode/块/预算→构造 model inputs (token/pos/KV slot/mask/seq/块表/采样参数)→executor/worker forward→logits/KV/采样结果/状态→更新请求/输出/stream/完成→下一步；异步/批/流水/错误/状态一致/步指标。

**Q5：Worker 怎样管理模型加载/KV/采样/设备？**
回答要点：加载权重/精度/量化/分片/设备/显存/初始化；KV 块池/读写/块表/CPU swap/offload；执行 prefill/decode/kernel/attention/mask/位置/采样/约束；报告显存/错误/健康/版本/step；worker 与 engine/executor 协议/状态同步/失败处理。

**Q6：多模型/多 worker/多副本/异步 engine 的边界是什么？**
回答要点：每 worker 可一模型/分片；engine 管理一个模型/实例或更多；executor/ray/mp；平台/路由管多副本/模型；异步/多线程/队列/回调/stream；KV/缓存/prefix 跨 worker 需要迁移/共享/路由/一致性；健康/扩缩/故障/资源/版本。

**Q7：vLLM worker/executor 架构的常见故障点？**
回答要点：worker 初始化/加载/OOM/驱动/版本/设备可见；NCCL/TP/PP 通信/死锁/慢 rank；IPC/序列化/队列/超时；KV/块/释放/内存泄漏；scheduler-worker 状态不一致/幽灵请求/重试；streaming/取消/错误；无健康/日志/trace 难诊断。

**Q8：异步/流水线/overlap 怎样影响 engine 架构？**
回答要点：CPU 调度/预处理/tokenize/sample/stream 与 GPU forward/KV/kernel 重叠减少气泡；多流/CUDA graph/异步 copy/prefill-decode overlap；需状态/版本/资源/依赖/同步/队满/反压/延迟/吞吐/错误；不是加线程/async 就免费，可能有竞态/监控复杂。

**Q9：怎样评估 engine/worker 架构的性能？**
回答要点：按阶段/CPU/GPU/通信/KV/调度/采样/streaming/排队测；单/多卡/TP/PP/批/长度/并发/模型/精度；GPU 利用率/CPU/显存/IPC/网络/同步/wait；对照单 worker/多 worker/异步；找出瓶颈在调度/执行/通信/内存/序列化/IO。

**Q10：面试中怎样画 vLLM engine 架构？**
回答要点：客户端→API/Engine(请求/调度/块/状态/指标)→Executor→Worker(模型/KV/kernel/采样)→GPU/NVLink/网络→KV/存储；标控制/数据/状态/通信/请求 ID/失败/取消/流式/多卡/并行；解释为什么分层及一次 step/请求走查，不背内部类名/版本。
