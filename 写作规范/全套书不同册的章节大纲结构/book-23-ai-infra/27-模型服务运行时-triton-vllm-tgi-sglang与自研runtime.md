# 第 27 章 模型服务运行时：Triton、vLLM、TGI、SGLang 与自研 runtime

## 章节定位

本章是第23册第四部分模型服务运行时专题，对比 Triton、vLLM、TGI、SGLang、TensorRT-LLM 与自研 runtime 的定位和边界。目标不是按名气排名，而是教读者用模型/硬件兼容、API、scheduler/cache、指标、基准测试、质量和维护责任选型。

## 核心问题

- runtime 和推理平台分别负责什么？
- 通用 inference server 与 LLM generation runtime 的调度目标有何差异？
- 模型、权重、tokenizer、硬件和 runtime 版本如何一起验证？
- benchmark 如何固定负载和 measurement boundaries？
- 当前项目维护状态、质量和 on-call 责任如何改变选型？
- 哪些有证据的差异足以支持自研？

## 学习结果

读者能够描述 runtime 内外请求流，使用 capability matrix 比较候选；区分 Triton dynamic batching 与生成式 continuous scheduling；说明 engine/client TTFT、TPOT/ITL 和端到端指标的定义；设计多维 benchmark 与质量评估，并为自研决策列出收益与持续责任。

## 结构与知识范围

### 27.0 学习目标与资料边界

上一章从平台视角介绍推理请求生命周期。本章聚焦运行时：它如何加载模型、调度请求、使用加速器并返回结果。

### 27.1 什么是推理运行时

不同产品的切分方式不同：有的 runtime 自带 API server、模型调度和 worker 管理；有的负责底层模型执行，由外层服务提供 API、路由和发布。比较时要确认讨论的是整套服务还是单独的执行引擎。

### 27.2 运行时与平台层的边界

边界不是要求每个产品都严格按表分层。关键是平台不能假设每个 runtime 都有相同的管理接口；也不能把鉴权、租户隔离和产物授权仅交给模型执行进程。

### 27.3 运行时内部路径与能力

一条生成请求通常经过 API 解析、tokenize/processor、队列、scheduler、cache 分配、模型执行、采样和流式返回。运行时可能将这些步骤放在不同进程或 GPU/CPU worker 中。

### 27.4 几类 runtime 的定位

这张表是建立候选清单的起点，不是性能结论。Triton 的动态 batching 面向可批处理模型请求并由模型配置控制；LLM generation runtime 还需管理逐请求生成进度和 cache 状态。

### 27.5 模型与运行时兼容性

模型产物需要绑定不可变版本或 digest。配置应记录 runtime 版本、镜像 digest、权重版本、tokenizer/processor 和相关配置摘要，避免同一个 endpoint 名称在运行中悄然指向不同内容。

### 27.6 Scheduler、batching 与 KV cache

不同 runtime 的 scheduler 策略会影响排队、吞吐、公平性和请求恢复。静态批处理、Triton 的 dynamic batching、生成模型中的 continuous/iteration-level batching 面向不同执行语义，不能用“支持 batching”概括所有差异。

### 27.7 API、流式输出和客户端语义

平台适配器不应静默丢弃不支持的参数。对不兼容功能应返回明确错误或走显式 fallback，并记录实际调用的 runtime 与模型版本。

### 27.8 分布式推理与硬件

模型规模、延迟目标和设备显存可能要求多 GPU 或多节点推理。候选 runtime 对 tensor/pipeline/expert parallel、数据并行副本、prefill/decode 分离和多模态路径的支持各不相同。

### 27.9 Runtime 与平台集成

统一契约不应该抹掉模型特定能力。平台可以发现 runtime capability，再决定哪些路由和功能可用。

### 27.10 指标、健康状态与稳定性

指标名称、统计单位和起止点要与 runtime 文档一致。例如 vLLM 同时报告请求 TTFT、TPOT、ITL、waiting/running 状态与 KV cache usage；不同版本或不同引擎的同名指标仍需核对定义。

### 27.11 量化和质量验证

运行时的量化能力会影响显存、吞吐、精度和兼容性，但收益取决于模型、硬件、kernel 和负载。不能只根据权重位宽推断实际服务效果。

### 27.12 如何公平地比较 runtime

Benchmark 的目的不是挑一个赢家数字，而是判断候选 runtime 在目标 SLO 和运维约束下是否合适。

### 27.13 什么时候自研 Runtime

自研会把大量责任带进团队：模型适配、scheduler、KV 管理、kernel/编译、分布式通信、指标、安全、升级兼容和 on-call。即使核心代码能运行，长期维护多个模型与硬件版本的兼容矩阵也会持续消耗人力。

### 27.14 面试回答框架

本节围绕本章核心机制组织回答要点，要求把问题目标、系统职责、证据和工程取舍联系起来。

### 27.15 常见误区

**误区一：某个 runtime 在一篇 benchmark 中最快，所以它适合所有模型。**

### 27.16 面试题

本节将题 1：Triton 和 vLLM 的定位有什么不同？、题 2：为什么 OpenAI-compatible API 不能证明 runtime 可替换？、题 3：为什么做 runtime benchmark 要固定输入分布？、题 4：怎样把 TGI 维护状态纳入新部署决策？放在“面试题”这一共同问题下组织，说明各方面的作用和相互影响，并界定它们与相邻主题的分工。

#### 题 1：Triton 和 vLLM 的定位有什么不同？

Triton 是通用 inference server，可管理多模型和后端并配置模型调度；vLLM 聚焦生成式 LLM runtime，包含面向请求的 scheduler 与 KV cache 管理。具体功能应按版本和 backend 验证。

#### 题 2：为什么 OpenAI-compatible API 不能证明 runtime 可替换？

兼容接口不保证模型支持、生成参数语义、streaming 事件、错误分类、batching/cache 行为、性能和质量相同。平台需要对 capability 和差异做显式适配。

#### 题 3：为什么做 runtime benchmark 要固定输入分布？

prompt 长度、输出长度和到达并发会改变 prefill、decode、排队和 KV 状态；如果分布不同，性能结果就不说明 runtime 本身优劣。

#### 题 4：怎样把 TGI 维护状态纳入新部署决策？

先区分现有部署的风险维护与新项目的候选评估，核对安全补丁、模型/硬件兼容和内部维护责任，再根据收益与迁移成本制定路线。

#### 题 5：什么条件下值得自研 runtime？

有量化的现有能力缺口与足够收益；团队具备 GPU/分布式系统工程、质量基准、版本适配和 on-call 能力；同时有明确 fallback 和长期维护预算。

### 27.17 练习

本节用具体工作负载检查读者能否应用本章机制，并说明前提、证据和适用边界。

### 27.18 本章小结

Runtime 选择要先确定模型、硬件、输入分布、服务目标和运维责任，再比较功能和实测结果。Triton、vLLM、SGLang 与 TensorRT-LLM 的定位并不相同；TGI 的维护状态会影响新项目路线；自研则会把模型兼容、scheduler、KV、kernel 和 on-call 责任交给团队。

## 关键结论边界

- TGI 官方文档截至 2026-12-02 标注 maintenance mode；记录日期并要求每次选型复核。
- Triton dynamic batching 与 LLM 生成中的请求状态调度不等价。
- vLLM、SGLang 与 TensorRT-LLM 各自支持范围随模型、硬件、版本变化。
- 统一 API 不能证明采样、流式、错误、cache、性能和质量语义一致。
- benchmark 结果依赖模型、权重、tokenizer、硬件、精度、到达/长度分布、并发和指标边界。
- 自研 runtime 需要持续承担模型适配、GPU/内核、分布式、稳定、升级和 on-call 成本。
- 不提供通用 benchmark 排名、单位成本或硬编码能力评分。

## 资料依据

- NVIDIA Triton model configuration、batchers 和 metrics。
- vLLM architecture、scheduler/KV cache 与 production metrics。
- Hugging Face TGI 官方项目文档。
- SGLang 官方 serving/structured-generation 文档。
- NVIDIA TensorRT-LLM with Triton user guide。

## 验收条件

- 运行时比较使用可验证的定位和官方来源，避开营销式绝对结论。
- 指标测量边界明确，benchmark 可复查。
- TGI maintenance mode 的日期/来源在正文和研究记录可追溯。
- 删除不可靠的统一 gate 公式、任意指标阈值和长篇玩具审计器。
- 标题和本册目录一致；不涉及 PDF。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-model-serving-runtime-2026-12-02.md)。
