# 第 59 章 AI Infra 面试高频问题与标准回答

本章将第23册的系统设计和运维知识压缩为面试可用的回答框架。每道题给出回答主线、关键边界和可能追问，不把工具名清单当作标准答案，也不要求候选人背诵固定话术。回答应结合自己的实际经验；没有做过的项目要明确说是设计推演或学习实践。

本章承接第1—58章，不替代详细章节。会引用 Kubernetes、PyTorch、vLLM、OpenTelemetry 等当前文档解释容易变化的实现事实；产品/版本状态要明确标注，接口和指标不能泛化为所有平台标准。

## 59.0 本章范围与使用方法

说明面试压缩版的目标、读者如何映射到前置章节以及版本敏感信息如何查证。将答题训练定位为组织推理和证据表达，不做唯一标准答案或统一分数门槛。

## 59.1 开放题的回答结构

建立“澄清目标与负载—边界与对象—主链路—关键机制—故障与治理—取舍与验证”的通用结构。提醒先回答问题再补细节，明示假设，用一个故障场景验证设计。

## 59.2 什么是 AI Infra？

回答 AI Infra 与 MLOps/LLMOps 的关系，覆盖基础设施、训练/推理、数据/评估、模型资产、应用工作流和治理。避免给学科下绝对边界或只报产品名字。

## 59.3 大模型训练平台怎么设计？

组织 TrainingJob 从提交、鉴权/配额、调度、launcher、执行观测、checkpoint、实验记录到产物注册的生命周期回答。区分平台职责与训练框架/作业代码职责。

## 59.4 TrainingJob 和 Kubernetes Job 有什么不同？为什么需要 gang scheduling？

说明通用批处理控制器和训练语义的差异；解释分布式任务何时需要 gang/minCount、拓扑和整体中断策略。更新 Kubernetes v1.37 gang scheduling Beta 与 feature gate 状态，并区分 Workload/PodGroup 核心功能和 Job 集成成熟度。

## 59.5 多租户 GPU 调度怎么设计？

按队列、配额/准入、放置、拓扑/碎片、公平性、抢占与恢复组织回答。指出公平策略和配额单位依负载定义，调度器要观察等待、碎片、占用与任务完成，而非只看平均 GPU 利用率。

## 59.6 GPU 利用率低、训练 Hang 或 Loss NaN 怎么排查？

给出有顺序的诊断：确定影响范围与首次异常；区分数据、计算、通信、存储、调度和 checkpoint；使用 rank/worker 时间线和最早错误定位。提及 PyTorch distributed debug/collective mismatch 工具时说明诊断开销与环境安全边界。

## 59.7 高并发推理平台怎么设计？

按请求入口、认证/配额、路由、准入/队列、runtime、模型资产、流式响应、扩缩和回滚组织答案。区分平台控制面与引擎执行层，解释调度和模型服务之间的接口。

## 59.8 为什么只看 QPS 不够？

用输入/输出 token、长度分布、并发序列、队列、缓存和服务目标解释请求成本差异。指标命名/计量遵从具体 runtime 与统计窗口，不把 token 作为唯一负载单位。

## 59.9 TTFT、TPOT 和 inter-token latency 有什么区别？

定义请求首 token 延迟、请求级输出 token 间隔和相邻流式 chunk 间隔的差异；用 vLLM 官方 metrics 当前定义作为实现例子。说明入口、排队、prefill、decode 与客户端网络边界会改变数字，不把不同 runtime 同名指标直接比较。

## 59.10 KV Cache、Continuous Batching 和前缀缓存分别解决什么？

说明 KV cache 对解码计算和显存容量的作用、请求长度/并发的影响、continuous batching 如何动态组成运行批次。指出 prefix caching 需 token-identical shared prefix；在当前 vLLM 文档中它减少 prefill 重算，不直接加速 decode，且是否收益取决于 workload。

## 59.11 模型路由和自动扩缩容怎么设计？

区分等价实例的负载均衡与跨能力/成本/区域/模型版本的路由；结合队列、token 吞吐、TTFT/TPOT、KV 状态和冷启动决定 admission/autoscaling。说明缓存、降级、warm pool 与缩容 draining 的取舍。

## 59.12 企业 RAG 平台怎么设计？

按文档 ingest/解析与索引版本、用户身份、检索权限过滤、rerank、上下文组装、引用和 trace 组织回答。重点强调权限过滤应在检索路径生效；向量库只是组件之一。

## 59.13 Agent 平台怎么设计？

涵盖 Agent definition、工具目录和权限、运行状态、预算/超时、审批、人类确认、trace/评估和副作用管理。区分模型提出动作与平台实际执行动作，说明工具调用需要授权、幂等和审计。

## 59.14 模型仓库和发布系统怎么设计？

用 ModelVersion、ArtifactSet、Evidence、Release Manifest、Deployment/Alias 说明不可变版本、可变别名、评估/审批、灰度和回滚。区分 SLSA provenance/签名、checksum 与模型质量判断。

## 59.15 大模型评估平台怎么设计？

组织数据集/suite、模型和配置版本、runner、metric/judge、人评、样本与切片、统计边界、报告和发布 gate。说明 judge 不是事实裁判，在线实验需要数据分配和数据质量检查。

## 59.16 AI Infra 可观测性怎么设计？

从 signals、领域实体 ID、指标契约、trace/log 关联、高基数、敏感数据和 telemetry pipeline 自身健康回答。区分运行健康、模型质量、审计和成本账本。

## 59.17 AI Infra 成本治理怎么做？

说明资源和账单采集、tenant/team/project/job/model/endpoint 归因、单位成本和优化闭环。比较量化、缓存、批处理、路由、扩缩、存储留存等策略，并说明质量/SLO 回归检查。

## 59.18 安全与多租户隔离包括什么？

按工作负载身份、数据/模型授权、GPU/队列资源、网络与缓存、RAG/Agent、日志/trace、供应链、secret 和审计给出纵深隔离。说明 safetensors、签名或 checksum 的风险边界，以及高风险工具的确认/审批。

## 59.19 SLO 和错误预算怎么回答？

先定义 good event、分母、时间窗口和用户/作业目标，再讨论预算消耗、告警、发布速度和恢复。训练批任务不应照搬在线请求的可用性公式；不能用固定的示例目标代表普遍承诺。

## 59.20 推理 p99 突然升高怎么排查？

用影响范围、负载切片、时间线/发布、排队与阶段、trace/log、容量和回滚走读。区分相关性与根因证明，并给出中止放量、恢复旧 Release 和验证恢复的步骤。

## 59.21 常用公式与适用条件

保留少数能在面试中做数量级估算的公式：全局 batch 的假设、dense Transformer 训练 FLOPs 粗估、KV cache 显存近似、请求级 TPOT 定义、event-based 错误预算和按总 token 的单位成本。逐项解释变量、假设和遗漏项；不要求套公式证明平台准备度。

## 59.22 跨题取舍与追问

总结延迟/吞吐/成本、资源利用率/公平性、质量/安全/自主度、中心治理/团队自治、完整遥测/隐私成本等常见取舍。提供追问方向，要求候选人说明输入变化时的设计响应。

## 59.23 回答自检

采用定性清单检查是否回应题目、讲清对象与链路、指出关键状态/故障、说明验证证据和限制、比较至少一个取舍。不得用虚构权重/分数/覆盖率阈值作为面试通过门槛。

## 59.24 模拟练习

给出按训练、调度、推理、RAG/Agent、评估发布、可观测性、安全成本分类的口头练习，并要求候选人用假设、故障场景和经验边界重写答案。

## 59.25 常见弱回答及修复

列出只报工具名、只看 QPS/GPU 利用率、忽略状态/数据/权限/恢复、把 canary 当 A/B、把签名当安全、只讲 happy path 等弱点，并给出应补的具体推理维度。

## 59.26 本章小结

强调面试回答不是背诵组件，而是把目标、对象、数据路径、故障、安全、成本、验证证据和取舍连起来。所有产品功能和接口要注明版本与适用范围。

## 研究来源与边界

- Kubernetes Gang Scheduling 与 Job workload integration 文档用于核对 v1.37 Beta/feature-gate 状态：<https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/>、<https://kubernetes.io/docs/concepts/workloads/controllers/job/>。
- PyTorch `torch.distributed` 文档用于核对 collective mismatch 与 distributed debug 能力：<https://docs.pytorch.org/docs/stable/distributed.html>。
- vLLM Production Metrics、metrics design 和 Automatic Prefix Caching 文档用于核对 TTFT、请求 TPOT、inter-token latency、KV/队列指标和前缀缓存边界：<https://docs.vllm.ai/en/stable/usage/metrics/>、<https://docs.vllm.ai/en/latest/design/metrics/>、<https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/>。
- 面试题中的系统设计主线结合本书第23册相关章节和其研究记录；公式仅作带假设的数量级估算，不作为生产测量替代品。

当前产品文档会变化；本章明确引用时点和功能状态，读者应在真实面试或实施前核对目标版本。文中的回答示例是组织思路，不证明读者具有相关生产经验。

- Hoffmann et al. 的 `6ND` 训练计算近似与 PagedAttention 的 KV-block 内存管理，用于限定公式卡的估算范围：<https://arxiv.org/abs/2203.15556>、<https://arxiv.org/abs/2309.06180>。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-interview-guide-2026-12-02.md)。
