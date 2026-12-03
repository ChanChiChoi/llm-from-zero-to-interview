# 第 6 章 推理框架、推理平台和 AI Infra 的边界

前五章讲的是 LLM serving engine 内部：请求生命周期、prefill、decode、KV Cache、streaming 和性能指标。本章把视角拉高，讲清三个容易混在一起的概念：推理框架、推理平台和 AI Infra。

很多团队讨论大模型推理时，会把 vLLM、Kubernetes、模型发布、灰度、监控、GPU 调度、限流、API 网关都混在一起说。这样会导致系统边界不清，设计时不知道问题应该在哪一层解决。

一句话概括：

> 推理框架负责把模型高效执行起来，推理平台负责把模型服务稳定运营起来，AI Infra 负责提供算力、存储、网络、调度和治理等基础能力。

## 6.0 本讲范围与资料

本章划分 Serving Engine、推理平台和 AI Infra 的责任边界。vLLM 文档用于观察 engine 与 worker 的当前公开分层；Triton 文档用于通用 model repository、scheduler 和 backend 示例；Kubernetes 文档用于资源与 Pod 管理；SRE 资料用于 SLO 和运营职责。它们是不同证据层，不能拼成一个跨产品的标准架构。

本章的学习重点是：

1. 用职责表说明请求执行、租户治理和资源供给分别归属哪一层。
2. 对 TTFT 变差、容量不足和节点故障等问题沿层次定位责任。
3. 定义平台、engine 与 infra 交换请求、指标、健康状态和控制动作的接口。

本章结构图用于组织职责讨论，不以职责覆盖率或单一公式判定架构是否正确。

## 6.1 为什么边界重要

边界不清会带来很多工程问题。

例如，线上 TTFT 变差，可能原因很多：

1. engine scheduler 策略有问题。
2. KV Cache 不足导致请求等待。
3. 平台限流或网关排队。
4. Kubernetes 调度导致实例不足。
5. GPU 节点性能异常。
6. 上游请求突然变长。

如果不区分层次，就会出现错误修复方向：明明是平台扩容慢，却去调 vLLM 参数；明明是 engine KV Cache 不够，却去改 API 网关；明明是模型路由不合理，却去升级 GPU 驱动。

系统边界能帮助我们明确：

1. 谁负责模型执行。
2. 谁负责服务治理。
3. 谁负责资源供给。
4. 谁负责观测和排障。
5. 谁负责成本和容量。

## 6.2 三层结构总览

可以把大模型在线推理系统简化成三层：

```text
业务应用 / 产品
        |
推理平台 Inference Platform
        |
推理框架 Serving Engine
        |
AI Infra / GPU Infrastructure
```

更具体一些：

```text
Inference Platform:
  API gateway, auth, quota, routing, rollout, billing, observability

Serving Engine:
  request queue, scheduler, prefill/decode, KV cache, sampling, streaming

AI Infra:
  GPU cluster, Kubernetes, network, storage, image, driver, monitoring
```

三者不是完全隔离的。平台需要读取 engine 指标，engine 依赖 infra 提供 GPU，infra 的资源约束会影响 engine 调度。但职责边界要清楚。

## 6.3 推理框架负责什么

推理框架，也就是 serving engine，负责模型执行路径。

它的核心职责包括：

1. 加载模型权重。
2. 管理 tokenizer 和模型配置。
3. 接收内部格式的生成请求。
4. 维护 waiting queue 和 running set。
5. 执行 prefill 和 decode。
6. 管理 KV Cache。
7. 实现 continuous batching。
8. 执行 sampling。
9. 支持 token streaming。
10. 暴露性能指标。

典型项目包括 vLLM、SGLang、TGI，以及一些基于 TensorRT-LLM、Triton、自研 runtime 的 engine。

推理框架关注的问题是：

1. 如何提高 tokens/s。
2. 如何降低 TTFT 和 TPOT。
3. 如何减少 KV Cache 碎片。
4. 如何支持长上下文。
5. 如何实现高效 sampling 和 structured generation。
6. 如何让 GPU 在多请求下保持高效执行。

## 6.4 推理框架不应该负责什么

推理框架不应该承担所有平台治理能力。

例如：

1. 全局租户计费。
2. 跨集群容量规划。
3. 复杂灰度发布策略。
4. 多模型业务路由。
5. 企业权限系统。
6. 长期审计日志留存。
7. GPU 集群资源采购和配额。

这些能力放进 engine 会让 engine 变得臃肿，也会让执行路径不稳定。

好的 engine 应该把关键指标和控制接口暴露出来，让平台层使用，而不是自己变成一个完整业务平台。

当然，一些开源 engine 会内置 HTTP server、OpenAI-compatible API、基础 metrics。这些是为了易用性，不代表它应该承担全部平台职责。

## 6.5 推理平台负责什么

推理平台负责把模型服务稳定地对外提供。

它通常位于业务应用和 serving engine 之间。

核心职责包括：

1. API 入口和协议适配。
2. 鉴权、租户、配额和限流。
3. 模型注册和版本管理。
4. 模型路由和负载均衡。
5. 灰度发布、回滚和 A/B 实验。
6. 多模型、多实例、多区域管理。
7. 统一日志、metrics 和 trace。
8. 成本统计和计费。
9. SLO 管理和告警。
10. 降级、熔断和重试策略。

如果说 engine 关注“一个模型实例怎么跑得快”，平台关注的是“一组模型服务怎么稳定、可控、可治理地对外提供”。

## 6.6 推理平台和 engine 的接口

平台和 engine 之间通常通过几个接口协作。

请求接口：

```text
platform -> engine: generate / chat / embeddings / rerank
```

指标接口：

```text
engine -> platform: TTFT, TPOT, tokens/s, queue length, KV cache usage, errors
```

控制接口：

```text
platform -> engine: drain, reload, pause admission, update config
```

健康检查接口：

```text
platform -> engine: readiness, liveness, warmup status
```

这些接口决定了平台能否正确治理 engine。

例如，平台做扩缩容时，如果只看 GPU 利用率，可能不够；还需要看 queue length、KV Cache 使用率、TTFT p95、TPOT p95。平台做灰度发布时，需要 engine 支持优雅下线，避免正在 decode 的请求被直接杀掉。

## 6.7 AI Infra 负责什么

AI Infra 是更底层的基础设施层，负责算力、存储、网络、调度和运行环境。

核心职责包括：

1. GPU 节点管理。
2. Kubernetes 或其他集群调度。
3. 容器镜像和运行时。
4. NVIDIA driver、CUDA、NCCL 等依赖。
5. 模型权重存储和分发。
6. 网络和负载均衡基础能力。
7. 分布式存储、对象存储和缓存。
8. 节点监控和硬件故障处理。
9. 多租户资源隔离。
10. 成本、配额和容量规划。

AI Infra 更关心：GPU 有没有、放在哪里、怎么调度、怎么隔离、怎么监控、坏了怎么恢复、成本怎么控制。

第二十三册已经系统讲过 AI Infra。本书只在 serving engine 需要时引用它。

## 6.8 三层各自的指标

不同层关注的指标不同。

Serving Engine 指标：

1. TTFT。
2. TPOT。
3. prefill latency。
4. decode iteration latency。
5. tokens/s。
6. active sequences。
7. KV Cache usage。
8. scheduler queue length。

Inference Platform 指标：

1. 请求成功率。
2. p95/p99 端到端延迟。
3. 每模型 QPS 和 tokens/s。
4. 租户配额使用。
5. 路由命中率。
6. 灰度版本错误率。
7. 限流和降级次数。
8. 每百万 token 成本。

AI Infra 指标：

1. GPU 利用率。
2. GPU 显存使用率。
3. 节点健康状态。
4. 网络带宽和丢包。
5. 存储读取延迟。
6. Pod 调度等待时间。
7. 镜像拉取时间。
8. 集群资源碎片率。

排障时，要把指标放回对应层次，而不是混在一起。

## 6.9 一个例子：TTFT 变差怎么分层排查

假设线上 TTFT p99 从 2 秒变成 15 秒。

先看平台层：

1. 请求量是否突增。
2. 输入 token 长度是否变长。
3. 是否有某个租户打满配额。
4. 路由是否集中到少数实例。
5. 是否刚做灰度发布。

再看 engine 层：

1. waiting queue 是否变长。
2. prefill latency 是否升高。
3. KV Cache 是否接近满。
4. scheduler 是否过度优先 decode。
5. prefix cache 命中率是否下降。

最后看 infra 层：

1. GPU 是否降频或异常。
2. 节点是否有硬件错误。
3. 网络是否拥塞。
4. Pod 是否频繁重启。
5. 是否扩容失败或调度等待过长。

这样排查比“感觉 vLLM 慢了”有效得多。

## 6.10 一个例子：成本过高怎么分层优化

假设业务反馈每百万 token 成本太高。

平台层可以做：

1. 模型路由，把简单请求路由到小模型。
2. 结果缓存或语义缓存。
3. 限制不合理的超长输出。
4. 按租户和业务做成本报表。
5. 非实时请求转批处理或低优先级队列。

Engine 层可以做：

1. continuous batching 参数调优。
2. KV Cache block size 调优。
3. prefix cache。
4. 量化推理。
5. speculative decoding。
6. 更高效 kernel。

Infra 层可以做：

1. 选择更合适的 GPU 型号。
2. 提升资源利用率。
3. 混部低优先级任务。
4. 优化镜像和模型加载时间。
5. 做容量规划和弹性伸缩。

成本优化通常不是单层能解决的，需要平台、engine 和 infra 协同。

## 6.11 常见架构反模式

反模式一：把所有治理能力塞进 engine。

结果是 engine 越来越复杂，执行路径变重，升级困难。

反模式二：平台完全不理解 engine 指标。

结果是扩缩容、路由和限流都只能看粗粒度 QPS，无法针对 LLM serving 的真实瓶颈做决策。

反模式三：Infra 只提供 GPU，不关心模型服务特征。

结果是调度和容量规划不适配长上下文、KV Cache、模型加载和多租户隔离。

反模式四：用普通 HTTP 服务思路设计 LLM serving。

结果是忽略 token 长度、流式输出、KV Cache、动态 batch 和长尾延迟。

反模式五：所有模型共用一套固定参数。

不同模型大小、上下文长度、业务 SLO 和流量分布不同，engine 参数和平台策略也应该不同。

## 6.12 面试中如何讲边界

如果面试官让你“设计一个大模型推理服务平台”，不要一上来只说 vLLM 部署。

可以按三层回答：

1. Serving Engine：负责模型执行，包括 prefill、decode、KV Cache、scheduler、streaming、metrics。
2. Inference Platform：负责接入、鉴权、路由、限流、灰度、观测、成本和 SLO。
3. AI Infra：负责 GPU 集群、容器、调度、存储、网络、驱动和资源隔离。

然后说明三层接口：

1. 请求接口。
2. 指标接口。
3. 控制接口。
4. 健康检查接口。

最后给出排障和优化例子，例如 TTFT 变差如何分层排查，成本过高如何分层优化。

这样的回答能体现你不仅懂框架，还懂生产系统边界。

## 6.13 三层能力如何逐步连接

本书的重点是 serving engine，但会和平台、infra 有交叉。

从 0 实现最小推理框架，主要建立 engine 层的请求、调度和执行闭环。

学习 vLLM 时，重点转向 engine 的调度、KV Cache 和 executor，以及这些模块如何承受在线 workload。

学习 SGLang 时，重点转向 runtime、prefix sharing、structured generation 和 agent serving，观察程序化请求如何改变 engine 的状态管理。

PD 分离同时跨越 engine 和 infra：它把资源池、KV Cache 迁移和网络传输放进同一个请求路径。

教学项目源码路线则把这些抽象落到可运行模块，帮助读者从小框架过渡到真实 engine 的设计问题。

系统设计、debug 和面试部分再把 engine、platform 和 infra 的交界面连起来，要求读者同时解释状态、资源、指标和故障恢复。

## 6.14 常见误区

误区一：会部署 vLLM 就等于懂推理平台。

部署只是开始。平台还要处理路由、灰度、限流、观测、成本、SLO 和多租户。

误区二：推理框架负责所有线上稳定性。

engine 负责执行稳定性，但平台治理和 infra 稳定性同样关键。

误区三：AI Infra 只要给 GPU 就行。

LLM serving 对显存、网络、模型加载、驱动、调度和隔离都有特殊要求。

误区四：平台层不需要理解 prefill 和 decode。

平台如果不理解这些指标，就无法做精细扩缩容、路由和 SLO 管理。

误区五：边界越清楚，系统越割裂。

正确做法是职责清楚、接口清楚、指标打通，而不是各层互不理解。

## 6.15 面试追问

1. 推理框架、推理平台和 AI Infra 分别负责什么？
2. vLLM 属于哪一层？Kubernetes 属于哪一层？模型路由属于哪一层？
3. 为什么平台扩缩容不能只看 QPS？
4. Engine 应该向平台暴露哪些指标？
5. TTFT 变差时如何分层排查？
6. 成本过高时 engine、platform、infra 分别能做什么？
7. 为什么不建议把所有治理逻辑都塞进 serving engine？
8. 如何设计 engine 和平台之间的控制接口？

参考回答思路：

1. 先给三层定义：engine 执行模型，platform 治理服务，infra 提供资源。
2. 再列各层核心模块和指标。
3. 然后说明接口：请求、指标、控制、健康检查。
4. 最后用 TTFT 或成本例子展示分层排查和优化能力。

## 6.16 小练习

1. 画一张三层架构图，标出 engine、platform 和 infra 的职责。
2. 给 vLLM、API Gateway、Kubernetes、GPU driver、灰度发布、KV Cache Manager 分别归层。
3. 设计 engine 暴露给平台的 10 个关键指标。
4. 假设 TPOT p99 变差，分别从 engine、platform、infra 三层列出可能原因。
5. 假设要做多租户限流，哪些逻辑应该在平台层，哪些指标需要 engine 提供？
6. 扩展 `MiniServingBoundaryAudit`，新增一个“平台只看 QPS、不看 token 长度”的 bad case，并说明应该补哪些 engine 指标。

## 6.17 本章小结

本章讲清了推理框架、推理平台和 AI Infra 的边界。

推理框架负责模型执行，包括 scheduler、prefill、decode、KV Cache、sampling 和 streaming。推理平台负责服务治理，包括接入、鉴权、路由、限流、灰度、观测、成本和 SLO。AI Infra 负责底层资源，包括 GPU 集群、容器、调度、存储、网络、驱动和隔离。

边界清楚不是为了割裂系统，而是为了让职责、接口、指标和排障路径更清楚。下一章开始进入第二部分，我们会从 0 实现最小 tokenizer、model wrapper 和 generate loop，正式开始动手搭一个迷你推理框架。
