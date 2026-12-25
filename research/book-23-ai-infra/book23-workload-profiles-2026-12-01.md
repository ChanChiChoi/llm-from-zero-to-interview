# 第 23 册第 6 章：大模型任务画像研究记录

- 检索日期：2026-12-01
- 研究问题：如何将预训练、SFT、偏好优化/RLHF、评估、推理、RAG、Agent 和多模态工作负载转换成基础设施可用的资源、调度、观测、可靠性与成本需求；哪些指标需要按任务或工具版本解释。
- 范围：工作负载阶段及其差异、关键路径、常见系统指标和可比性边界。重点使用原始论文、官方项目文档与基准规则；不从论文个别实验推导通用资源阈值，也不比较具体厂商产品。

## 主要发现

1. Megatron-LM 的大规模训练研究分别分析数据、张量、流水并行和 microbatch 的吞吐、通信与流水空泡取舍。它支持按模型大小、拓扑、通信和计算拆解训练画像；论文中的模型、A100 集群和结果属于特定实验，不可直接转成当前集群的配额或性能目标。
2. InstructGPT 展示了 SFT、偏好/奖励模型和 PPO 优化的训练路线；Constitutional AI 展示了 AI feedback 可替换或补充人工偏好数据的一个具体路线。这些论文说明对齐工作流可能由多阶段、不同模型和不同数据组成，并不意味着每个 RLHF/RLAIF 方案都必须常驻同一组四模型或采用 PPO。
3. 当前 Hugging Face TRL 文档覆盖 SFT、DPO、GRPO、奖励建模等不同 trainer；其 2026 文档还说明 AsyncGRPOTrainer 可将 rollout generation 与 trainer 更新解耦，并由 vLLM 服务生成样本。这是一个具体实现，说明生成和优化可形成独立可扩缩的阶段；其他框架的队列、权重同步和策略滞后语义需单独确认。
4. vLLM 当前指标文档区分 request-level TTFT、request-level TPOT、streamed-output 间隔 ITL、排队/运行/交换请求和 KV cache 使用量。其 benchmarking 文档还指出工具之间的指标术语和统计点不统一；对外比较应说明公式、客户端/服务端边界、输出 token 规则、并发和负载，而不能只写一个指标名称。
5. MLPerf Inference 的当前规则把系统定义为一组硬件与软件资源，并要求完整运行包括数据前后处理、延迟约束和质量约束。它支持“质量与端到端场景一起报告”的方法；其基准场景不能代表所有生产请求分布。
6. OpenAI Evals 是 LLM 与 LLM 系统评估框架和 benchmark registry 的官方项目例子。评估作业应保存模型、数据集/benchmark、提示或模板、judge/评分方法和样本级结果等复现信息；自动评估框架本身不保证 benchmark 有效或能代表线上质量。
7. RAG 原始论文将检索组件与生成组件结合用于知识密集型任务。生产任务画像还需按摄取/索引构建和在线检索/重排/生成两条路径分析，并记录新鲜度、权限过滤、引用和检索质量；论文实验并不规定具体数据库或服务拓扑。
8. Anthropic 的 agentic systems 指南区分固定 workflow 与更动态的 agent，并讨论 routing、parallelization、orchestrator-worker 等流程模式。不同模式对应不同的调用数量、并行度和尾延迟；这是工程经验文档，应用时仍应在目标任务上测量成功率、成本和失败恢复。
9. 预训练吞吐、在线首 token 延迟、RAG 端到端 grounded answer、Agent 成功任务是不同工作单位。成本比较应先固定业务输出和质量/延迟边界，再以成功工作单位归一化；费用分摊周期、闲置容量和数据/索引构建摊销须显式声明。
10. 数据预处理、embedding/索引刷新、评估和多模态解码等子系统可能是 CPU、存储、网络或专用服务的瓶颈。应先从端到端 wall-clock 与阶段 trace 识别关键路径；异步重叠的 span duration 不可不加区分地求和。

## 来源与证据边界

### Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (SC 2021)

- URL：<https://arxiv.org/abs/2104.04473>
- 支持：数据/张量/流水并行、microbatch、通信、流水空泡和模型规模会改变吞吐与分布式训练取舍。
- 边界：基于论文所用模型与 A100 集群实验；不提供适用于所有模型或 2026 硬件的配置阈值。

### Training Language Models to Follow Instructions with Human Feedback (InstructGPT, 2022)

- URL：<https://arxiv.org/abs/2203.02155>
- 支持：该研究里的 SFT、比较数据/奖励模型和 PPO 三阶段流程，以及人类偏好评估。
- 边界：是一个具体 RLHF 流程，不代表所有 post-training 都采用 PPO、相同模型驻留策略或相同数据采集方式。

### Constitutional AI: Harmlessness from AI Feedback (2022)

- URL：<https://arxiv.org/abs/2212.08073>
- 支持：该工作以 AI-generated preference feedback 训练 preference model 并做 RLAIF 的流程示例。
- 边界：特定研究目标和实验；不意味着 AI feedback 能免除质量、安全评估或人工治理。

### Hugging Face TRL documentation (current docs, accessed 2026-12-01)

- URL：<https://huggingface.co/docs/trl/index>
- Trainer guide：<https://huggingface.co/docs/trl/main/trainer>
- GRPO guide：<https://huggingface.co/docs/trl/grpo_trainer>
- AsyncGRPO guide：<https://huggingface.co/docs/trl/main/async_grpo_trainer>
- 支持：当前文档中 SFT、DPO、GRPO、reward modeling 等 trainer 并存；2026 年文档说明 AsyncGRPO 可把 rollout generation 与训练更新解耦，并由 vLLM 服务生成。
- 边界：TRL 的 API 和生命周期持续变化；此处只用来展示多种 post-training 工作流和一种异步架构，不作为所有平台的默认实现。

### vLLM documentation (current docs, accessed 2026-12-01)

- Metrics：<https://docs.vllm.ai/en/latest/design/metrics/>
- Benchmarking：<https://docs.vllm.ai/en/latest/benchmarking/cli/>
- PagedAttention paper：<https://arxiv.org/abs/2309.06180>
- 支持：KV cache、请求调度、TTFT、TPOT、ITL、队列与 KV 使用量是不同观测面；vLLM 文档明确工具间指标词语和测量边界可能不同。
- 边界：具体指标名与公式是 vLLM 版本/实现口径；应按运行版本的文档复核。PagedAttention 论文的性能结果来自其论文工作负载与实现。

### MLPerf Inference: Datacenter V6.1 and official inference rules

- Landing page：<https://mlcommons.org/benchmarks/inference-datacenter/>
- Rules：<https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc>
- 支持：基准需在规定场景下同时满足延迟和质量规则；一次测量是完整系统执行，含数据前后处理；硬件、软件和测量配置影响结果。
- 边界：标准化 benchmark 用于可控比较，不代表任一生产系统的真实流量或所有服务目标。

### OpenAI Evals

- URL：<https://github.com/openai/evals>
- 支持：LLM/LLM 系统评估框架、公开 eval registry 和自定义评估的实现示例。
- 边界：工具和数据版本可复现不等于评估本身有效；judge 偏差、样本覆盖与训练数据污染仍须单独考虑。

### Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2020)

- URL：<https://arxiv.org/abs/2005.11401>
- 支持：把非参数化检索记忆与生成模型结合的原始 RAG 研究框架。
- 边界：原始实验不定义现代企业知识库的 ACL、数据新鲜度、向量数据库、reranker 或生产 SLO。

### Building Effective Agents, Anthropic (engineering guide)

- URL：<https://www.anthropic.com/research/building-effective-agents>
- 支持：区分预定义 workflow 与 agent，并整理 routing、parallelization 等编排模式及适用情形。
- 边界：第一方工程经验，不是跨业务负载的性能基准；Agent 成功率、并发、权限和人工接管需以目标系统测量。

## 对章节修订的影响

- 将“任务画像”定义为带阶段、输入/输出分布、时延/吞吐目标、质量、资源、关键路径、容错与治理要求的负载说明，而不是固定资源标签。
- RLHF/RLAIF 分开说明典型阶段与可选路径，补充离线偏好优化和异步 rollout 的实现差异，不将四模型并存或 PPO 当作必选项。
- 推理部分按 prefill/decode、请求长度分布、队列、TTFT、request TPOT/ITL、KV cache 与错误/质量指标拆解，并强调指标公式和采样边界。
- RAG 区分离线索引摄取与在线问答链路；Agent 区分 workflow/agent，把工具调用、并发、循环、状态、trace、权限和预算纳入画像。
- 调度策略用“可能适合/需验证”表达，按作业生命周期与 SLO 说明 gang、批量、弹性和在线资源保护的取舍。
- 删除无依据的 16 项覆盖率门槛、虚构混合 workload 样本与 hard blocker 评分；删除组件可重叠时直接相加的总耗时公式。改用端到端工作单位和阶段 trace 练习。
- 费用按完成且满足质量/时延边界的工作单位表达，并声明容量摊销、失败重试、工具/API、数据和人工成本的归属；不设通用阈值。

## 2026-12-08 正文精修补充核验

本轮对任务工作单、评估复现、Agent 状态和端到端观测的讲解补充了当前文档与工程经验核验。

1. [Hugging Face TRL AsyncGRPOTrainer (main docs)](https://huggingface.co/docs/trl/main/async_grpo_trainer) 将 rollout generation 与 trainer updates 解耦作为当前实现示例，并记录 `rollout/queue_size`、`sample/time_in_queue_s`、`perf/rollout_wait_s`、`rollout/backpressure_s`、并发上限与 `max_staleness`。这些名称、限流/调节方式属于该实现与版本，不能视为所有训练框架的通用语义。
2. [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/) 说明 request-level TPOT 与相邻流式输出的 ITL 是不同统计：输出事件打包多个 token、或聚合时权重不同，结果可能不相等。正文据此要求比较时注明公式和客户端/服务端边界。
3. [OpenTelemetry Trace Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/) 把 span 父子关系用于表达因果；子 span 可能超过父 span，兄弟 span 可能重叠。根 span 适合观察完整逻辑操作，不能将 span duration 直接相加得出墙钟总时长。
4. [MLCommons Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) 定义了受测系统与一次完整 run，并将前后处理、延迟和质量约束纳入特定 scenario。它支持“基准按完整条件比较”的原则，不代表企业线上流量分布或 SLO。
5. [Anthropic, How we built our multi-agent research system (2025)](https://www.anthropic.com/research/multi-agent-research-system) 报告了其长期有状态 Agent 的可恢复执行、重试、checkpoint 和 tracing 实践；文章所述 multi-agent token 成本约 15 倍普通聊天是该系统的观察，不可推广成通用倍数。
6. [Anthropic, Demystifying evals for AI agents (2026)](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) 区分 task、trial、grader、transcript、outcome 与 evaluation harness，并说明多轮 Agent 评估要检查环境状态与过程记录；这是工程指南，不是固定的评测规范。
7. [Google Cloud Well-Architected AI/ML Perspective](https://docs.cloud.google.com/architecture/framework/perspectives/ai-ml) 于 2026-10-29 复核，按运营、可靠性、安全、成本和性能等支柱给出 AI/ML 架构建议。正文只将其视为供应商框架示例，不外推成通用标准。
8. [vLLM Multimodal Inputs v0.32](https://docs.vllm.ai/en/v0.32.0/features/multimodal_inputs/) 展示该版本接收图片/视频等多模态数据的输入形式，并建议限制可访问的媒体域以降低任意 URL 访问带来的 SSRF 风险。具体接口与保护参数随运行时版本复核。

边界：企业知识助手与其 workload cards、trace 和诊断分支是教学设定，不是生产性能观察。行业实践只按来源明确报告的系统和范围描述；本轮未在目标集群运行负载测试或复现工具行为。
