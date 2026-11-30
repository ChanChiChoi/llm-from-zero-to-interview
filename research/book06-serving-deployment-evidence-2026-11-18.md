# 第六册部署与推理工程：外部证据补充（更新至 2026-11-26）

本记录只保存联网核查到的主题事实、来源、证据类型和适用边界，不记录本册审阅进度或章节取舍。第 1—6 节保留 2026-11-18 的核查日期；第 7—18 节为 2026-11-25 新增或复核内容；第 19—21 节于 2026-11-26 新增或复核。动态网页按对应访问日理解；公开论文中的结果均绑定作者的模型、硬件、软件、数据集和测量定义。

## 1. 教学组织与服务系统主题

### 1.1 课程公开结构

- Stanford CS349D《AI Inference Infrastructure》（Spring 2026）将课程设计为研究研讨和逐步推进的 mini serving engine 项目。公开里程碑包括数据并行/张量并行、continuous batching 与 PagedAttention、context caching 与 chunked prefill，再从 speculative decoding、hierarchical cache、prefill/decode disaggregation 等高级方向中选择扩展。页面标注这些安排可能调整。
  - 来源：[Stanford CS349D](https://web.stanford.edu/class/cs349d/)
  - 证据类型：课程主页和项目里程碑；可作为主题依赖关系与实践项目设计的例子，不能证明所有课程或书籍必须采用相同顺序。
- CMU《Large Language Model Systems》2026 课程公开大纲包含生成基础、GPU 加速、serving、调度与 speculative decoding、量化等系统主题；CMU 11968 的样例大纲还列有请求调度器、continuous batching、KV/radix-tree/cache-aware load balancing、speculative decoding 和 LMCache。
  - 来源：[CMU 11-868 Spring 2026 syllabus](https://llmsystem.github.io/llmsystem2026spring/docs/Syllabus/)、[CMU 11-868 Fall 2026 syllabus](https://llmsystem.github.io/llmsystem2026fall/docs/Syllabus/)、[CMU 11968 sample syllabus](https://www.cmu.edu/online/welcome/pdfs/11968-llm-systems-syllabus-f25.pdf)
  - 证据类型：课程大纲；展示概念、执行机制和系统专题可逐层连接，不提供唯一的章节数量或适用于所有读者的课程顺序。

### 1.2 Serving 研究所覆盖的机制层次

- Orca 把生成式模型服务的调度粒度推进到模型 iteration；PagedAttention 讨论 KV 状态的分页分配和共享；Sarathi-Serve 研究 chunked prefill 与 decode 调度；DistServe、Splitwise 研究 prefill 与 decode 的资源池拆分。它们处理调度、状态管理、阶段干扰和资源组织等不同问题，论文结果各自绑定系统和测试负载。
  - 来源：[Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)、[PagedAttention](https://arxiv.org/abs/2309.06180)、[Sarathi-Serve](https://arxiv.org/abs/2403.02310)、[DistServe, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)、[Splitwise, ISCA 2024](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf)
  - 证据类型：同行评审论文；用来划分机制问题，不可直接据论文峰值推算当前 runtime 的生产性能。
- Mooncake 的 FAST 2025 论文研究面向 KV cache 的分层内存和传输系统；其报告的成本、吞吐与延迟结果绑定论文实现、硬件和工作负载。
  - 来源：[Mooncake, FAST 2025 proceedings](https://www.usenix.org/system/files/fast25_full_proceedings_interior.pdf)
  - 证据类型：会议论文；适合作为 KV 管理从单卡分配延伸到集群传输/存储的例子。

## 2. 性能指标与压测证据

- vLLM 当前动态 Metrics 文档分别定义 streamed-output 事件间隔 `inter_token_latency_seconds` 和 request-level `request_time_per_output_token_seconds`。后者按 `(end-to-end latency - TTFT) / (output_tokens - 1)` 每请求记录一次；前者每个流式输出事件记录一次。一次输出携带多个 token（如 speculative decoding）或聚合权重不同时，两者不同。单 token 或零 token 请求的 Prometheus TPOT 记录规则与 `vllm bench serve` 的排除规则也可能造成差异。
  - 来源：[vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)
  - 证据类型：当前框架实现文档（2026-11-18 访问）；必须固定部署 release，不能视为跨引擎标准。
- vLLM 当前 Benchmark CLI 文档把客户端 TTFT 定义为发送请求至收到首个 streamed output；server queue time 和 server TTFT 与客户端 TTFT 之间还包含 tokenizer/chat template、多模态预处理、detokenization 与网络传输等前端开销。启用 per-request metrics 会增加 server CPU 开销，文档建议把此模式用于诊断。重复压测可能因 prefix cache 复用而高估吞吐。
  - 来源：[vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)
  - 证据类型：当前框架 benchmark 文档（2026-11-18 访问）；计时边界与 cache reset 应和被测 workload 一起记录。
- OpenTelemetry GenAI metrics 约定目前标注为 Development。它给 server request duration、request-level time-to-first-token 和成功响应的 time-per-output-token 提供建议性语义；其 TTFT/TPOT 服务端边界不能自动替代客户端体验指标，也不能被当作已冻结的跨产品合同。
  - 来源：[OpenTelemetry GenAI metrics](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)
  - 证据类型：持续演进的语义约定（2026-11-18 访问）。
- MLPerf Inference 规则区分 Single Stream、Server、Offline、MultiStream 等场景，并规定数据集、质量门槛、延迟/吞吐计量及整条系统流程的规则；它说明 benchmark 结果依场景和完整测量合同而异。
  - 来源：[MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
  - 证据类型：公开 benchmark 规则；适用于理解标准化比较的组成，不意味着内部压测必须采用 MLPerf 场景。

## 3. 推理平台扩缩容和请求路由

- KServe 0.20 Workload Variant Autoscaler（WVA）文档给 LLMInferenceService 提供基于 KV cache 利用率、队列深度和请求饱和度的扩缩容路径，可由 HPA 或 KEDA 执行动作；对于 disaggregated prefill/decode 部署，prefill 与 decode 可分别设伸缩范围，但两者必须使用相同 actuator 后端。其文档还列出模型加载初始 cooldown、idle scale-down、指标故障 fallback 等配置差异。
  - 来源：[KServe 0.20 LLMInferenceService autoscaling](https://kserve.github.io/website/docs/0.20/model-serving/generative-inference/llmisvc/autoscaling/llmisvc-autoscaling)
  - 证据类型：特定 KServe 版本实现文档（2026-11-18 访问）；不是所有 Kubernetes/serving stack 的默认行为。
- Kubernetes Gateway API Inference Extension 的 InferencePool API 自 v1.0.0 标为 GA；其 Endpoint Picker Extension 可跟踪模型服务的 KV-cache 利用率、待处理队列和活跃 LoRA adapter 等信息，并据此选择模型服务副本。Pod 需要提供该项目定义的 model-server protocol。
  - 来源：[InferencePool API](https://gateway-api-inference-extension.sigs.k8s.io/api-types/inferencepool/)
  - 证据类型：当前项目 API 文档（2026-11-18 访问）；路由能力依实现和协议接入，不能据此推定任何 InferencePool 都能作 KV-aware routing。

## 4. 多模态输入的 CPU、显存与安全边界

- vLLM 当前多模态输入文档说明，`pyav` 逐帧 Python generator 在并发解码时可能受 Python/C 调用与 GIL 争用影响；`torchcodec` 单次处理完整 stream 并释放 GIL。`auto` 的具体 fallback 受 CUDA、CPU、XPU、ROCm/TPU 构建和系统 FFmpeg 等环境影响。
  - 来源：[vLLM Multimodal Inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)
  - 证据类型：动态框架文档（2026-11-18 访问）；应在目标部署平台上测解码 backend、CPU 利用率和端到端时延。
- vLLM 当前 Security 文档列出远程媒体下载、解码尺寸、图像像素数、单请求解码总字节、音频文件大小/时长/PCM bytes 和 dense embedding bytes 等输入限制，用于降低压缩媒体或稀疏 embedding 展开造成的资源耗尽风险；将相应限制设为 0 会停用保护。
  - 来源：[vLLM Security](https://docs.vllm.ai/en/latest/usage/security/)
  - 证据类型：动态框架默认配置文档（2026-11-18 访问）；这些是 vLLM 参数与默认值，其他 runtime 需要检查各自的解码和资源限制。

## 5. FP4 KV Cache：动态实现与前沿结果

- SGLang 当前 `quantized_kv_cache` 文档把 FP4 KV 明确标为 experimental，列出 NVFP4 和 `fp4_mx_block16` 两种 E2M1 配置；后者与 OCP MXFP4 block-size-32 格式不同。页面记录了特定架构/数据集的精度差异：例如 GPT-OSS-120B 的 AIME25 样例中 BF16、FP8 E4M3、FP4 E2M1 分别为 0.7533、0.7667、0.3533；GPQA Diamond 分别为 0.5081、0.5434、0.3202。文档提醒复杂任务和长上下文需自行评估。
  - 来源：[SGLang Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)
  - 证据类型：动态主分支实现和初步评测文档（2026-11-18 访问）；版本、硬件、模型与数据集绑定，不能将“支持 dtype”当作生产成熟度或质量保证。
- NVFP4-MLA 预印本（2026-11-13 提交）提出面向 MLA 的 FP4 KV 存储与 attention kernel 联合设计。作者报告在 DeepSeek-R1/Kimi-K3 的九个 benchmark 上平均精度匹配 BF16 MLA、KV 相对 BF16 压缩约 3.20x/3.05x；Rubin 上的 kernel、p90 TTFT 和 per-GPU throughput 结果仍是作者自己的模型/硬件/系统设置。
  - 来源：[NVFP4-MLA, arXiv:2611.18972](https://arxiv.org/abs/2611.18972)
  - 证据类型：未同行评审预印本；摘要结果不能推导一般模型兼容、生产可用或独立复现。
- BitDecoding-FP4 预印本（2026-11-06 提交）报告其 NVFP4/MXFP4 KV 精度与 BF16 KV 的差距、以及 NVIDIA B300 上 Qwen3 模型 serving throughput；作者将结果绑定其量化算法、kernel、模型和平台。
  - 来源：[BitDecoding-FP4, arXiv:2611.09825](https://arxiv.org/abs/2611.09825)
  - 证据类型：未同行评审预印本；作者报告的数据不代表其他 runtime、GPU 或任务。

## 6. GPT-6.2 Astra 当前公开 API 合同（核对日：2026-11-18）

- 模型页公开 `gpt-6.2-astra` 的 1,050,000 context window、922,000 max input、128,000 max output，知识截止日期 May 18, 2026；接受文本和图像输入、返回文本；音频和视频不支持。页面列出 Responses 与 Chat Completions 等 endpoint，并说明模型页所列内建工具在 Responses API 下支持。模型拒绝 `reasoning.effort=none`。
  - 来源：[GPT-6.2 Astra model page](https://developers.openai.com/api/docs/models/gpt-6.2-astra)
- 迁移指南要求工具调用使用 Responses API，即使模型也支持 Chat Completions；迁移时应省略部分不支持参数，并按模型与请求分别核对数据驻留、prompt cache、存储和处理档位合同。
  - 来源：[Using GPT-6.2](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra)
- 短上下文 Standard 公布价为每百万 input $8、output $40、cached input $0.40、30 分钟 cache write $10、12 小时 write $20。超过 272K input token 时，整次请求 input/cache rate 倍增、output rate 为短上下文 Standard 的 1.5 倍；具体账单仍需看费率页、服务档位、区域和账户合同。Batch 为 Standard 的一半、Fast 为两倍；GPT-6.2 Ultrafast 至 2027-02-28 按 Standard 三倍，自 2027-03-01（Pacific time）起按六倍。eligible background completion window 对 GPT-6.2 Astra 的模型 token 费率在 2 小时窗口低 30%、8 小时窗口低 40%。
  - 来源：[OpenAI API pricing](https://developers.openai.com/api/docs/pricing)、[GPT-6.2 Astra model page](https://developers.openai.com/api/docs/models/gpt-6.2-astra)
  - 证据类型：官方动态费率页面（2026-11-18 访问）；地区、时间和合同可能影响实际账单，教学算例以 Standard global short-context rates 为准。
- Reasoning 指南公开 standard/pro reasoning mode 与 `reasoning.effort` 是不同维度；支持的 GPT-6 模型可在 standard、single-agent 对话中用 `configuration_update` 更新后续 effort。配置更新可与 `context_management` 自动 compaction 同用，服务端会在 compaction item 后发出最新设置；显式 `compaction_trigger` 后要补一条更新。自动 truncation 和独立 `/responses/compact` 不接受含更新项的历史；独立 compact 流程需先保存最新设置、从送入的历史中移除更新项、再在返回窗口中恢复设置。手工 replay 时还要留意 GPT-6.2 对前缀编辑、model、user/safety identifier 和 organization 变化的 reasoning-item 清除规则。
  - 来源：[Reasoning models](https://developers.openai.com/api/docs/guides/reasoning)、[GPT-6.2 migration guide](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-6.2-astra)、[Compaction](https://developers.openai.com/api/docs/guides/compaction)
- Async tool calling 由应用执行 function/custom tools，要求应用保存 call/task 状态并回传结果。Steering 的 `accepted` 事件只代表输入已排队，后续 successor `response.created` 是该输入进入续接响应的提交点；若响应停在应用侧工具结果或审批，父响应完成后会收到 `response.steer.pending` 和 `required_input`，应用应填入已保存的结果/审批，并沿同一 WebSocket lane 对每个父响应显式续接一次，不能重跑工具或重发 steering。Background Responses、Async tool jobs 与 standalone compaction 管理不同状态；GPT-6.2 的 Responses tool calling、公共 beta background windows 与当前模型 ID/资格需分别核对。
  - 来源：[Async tool calling](https://developers.openai.com/api/docs/guides/async-tool-calling)、[Steering](https://developers.openai.com/api/docs/guides/steering)、[Responses WebSocket events](https://developers.openai.com/api/reference/resources/responses/websocket-events)、[Background mode](https://developers.openai.com/api/docs/guides/background)、[Compaction](https://developers.openai.com/api/docs/guides/compaction)
  - 证据类型：官方 API 文档（2026-11-18 访问）；文档示例不替代目标 organization、endpoint 与 model ID 的实时可用性确认。

## 7. 新手解释中的模型输入格式与服务负载

- Transformers 的 chat template 负责把 role/content 消息和工具定义等内容转换为模型预期的输入格式；官方指南说明，对话模板应匹配模型训练时使用的格式，不同模型的特殊 token 与具体布局并不通用。该来源支持部署前核对 tokenizer/processor 随附模板的建议，不支持对模板不匹配造成的质量损失给出固定数值。
  - 来源：[Hugging Face Transformers: Chat templates](https://huggingface.co/docs/transformers/en/chat_templating)、[Writing a chat template](https://huggingface.co/docs/transformers/en/chat_templating_writing)
  - 证据类型：官方 Transformers 文档（2026-11-25 访问）；具体行为需以指定模型、processor/tokenizer 和 Transformers 版本核验。
- vLLM 的 `vllm bench serve` 用于在线 serving 吞吐压测，公开参数支持随机输入/输出长度以及不同请求数据集入口。合成负载适合控制变量和初步诊断，不能代替真实请求分布；压测结果仍绑定模型、硬件、引擎版本、请求长度、到达方式和测量指标。
  - 来源：[vLLM CLI: `vllm bench serve`](https://docs.vllm.ai/en/stable/cli/bench/serve/)
  - 证据类型：vLLM 当前动态 CLI 文档（2026-11-25 访问）；参数和行为需固定到被测 release。

## 8. 推理基础的逐步解释、指标和负载测试

- Transformers 的 KV cache 教程从“每次预测一个 token，下一步仍依赖先前上下文”说明为什么保存历史 K/V 可以避免重复计算，并用对话记忆作类比。可借鉴其从逐步生成进入缓存的顺序；类比之后仍要回到真实 K/V 状态和 runtime 实现，不能把不同 cache 类型说成同一种布局。
  - 来源：[Hugging Face Transformers: How caching works](https://huggingface.co/docs/transformers/main/cache_explanation)、[Cache strategies](https://huggingface.co/docs/transformers/en/kv_cache)
  - 证据类型：官方框架教程和 API 文档（2026-11-25 访问）；所述接口与类型属于 Transformers，不能直接推广到其他引擎。
- vLLM 当前 Benchmark CLI 明确把 `request-rate`、`burstiness` 和 `max-concurrency` 作为不同负载控制项：固定请求率、到达间隔波动和并发上限分别影响怎样构造压力；无限请求率会在开始时发送有限请求组，不能代表稳态生产到达。当前文档还区分 client TTFT、ITL 事件间隔与 request-level TPOT，且同一词名在不同工具中未必等义。
  - 来源：[vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)、[vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
  - 证据类型：vLLM 当前动态文档（2026-11-25 访问）；必须固定 release、客户端/服务端边界和实际聚合口径。
- Nsight Compute 的 Roofline 指南把算术强度、设备峰值计算能力、显存带宽和 ridge point 放在 kernel 级图中，并提示 profiler 采集可能引入运行时间开销。它支持用 Roofline 形成第一层瓶颈假设，但不支持仅凭模型公式推断端到端服务瓶颈或实测延迟。
  - 来源：[NVIDIA Nsight Compute Profiling Guide: Roofline Charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
  - 证据类型：官方 profiler 文档（2026-11-25 访问）；分析需匹配 kernel、精度和实际内存层级。

## 9. KV Cache 状态、分页与版本化复用

- Hugging Face 的 KV cache 教程按“每次预测一个 token、下一步继续使用历史上下文”的顺序解释 cache：在 decoder-only 生成中，历史 key/value 可被保留并供后续 attention 使用。这个讲解顺序有助建立状态直觉；实际 tensor layout 和可复用边界仍由模型与 runtime 决定。
  - 来源：[Transformers cache explanation](https://huggingface.co/docs/transformers/main/cache_explanation)、[Transformers cache strategies](https://huggingface.co/docs/transformers/en/kv_cache)
  - 证据类型：官方框架教程与 API 文档（2026-11-25 访问）；不可把 Transformers 的 cache class 当成所有 serving runtime 的统一实现。
- vLLM 当前 Paged Attention 设计文档把 KV 数据分为固定 token 数的 block，并说明 kernel 通过 block index 读取分散的物理 block；其文档还明确区分 KV cache block 与 CUDA thread block。基础容量公式可以解释载荷大小，但实际读写布局和 kernel 成本要由目标版本确认。
  - 来源：[vLLM Paged Attention](https://docs.vllm.ai/en/latest/design/paged_attention/)
  - 证据类型：官方 kernel/design 文档（2026-11-25 访问）；页面按具体实现解释，不能据此推出所有引擎都使用同样的 block table 或 layout。
- vLLM 当前 `prefix_match_unit` 配置允许在兼容 cache group 的条件下，把前缀匹配边界设为小于物理 KV block 的粒度；该配置改变查找命中边界，不等于状态保存频率或所有模型都能在任意 token 处复用。
  - 来源：[vLLM Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/)
  - 证据类型：动态官方配置文档（2026-11-25 访问）；参数约束随 runtime release 和模型 cache groups 变化。
- TensorRT-LLM 当前 KV Cache 文档描述 radix-tree prefix reuse、优先级 LRU 和按配置使用 host/disk tier；该文档还说明 V2 manager 为默认，V1 自 1.4（2026-11）进入弃用期，同时提到 leaf-only eviction 限制，但限制段落未将其绑定到具体 manager/release。
  - 来源：[TensorRT-LLM KV Cache System](https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html)
  - 证据类型：动态官方 runtime 文档（2026-11-25 访问）；在部署中需核对实际 manager、release、有限窗口模型支持、数据迁移和冷层命中延迟，不能把单段 caveat 外推到全部模式。

## 10. 解码控制、结构化输出与推理预算

- Transformers 的生成策略指南将 greedy、sampling 和 beam search 按“下一 token 怎样选择”介绍，并提供可视化入口；可用于把术语、选择动作和最小使用示例放在一起讲。该指南对不同文本任务的质量描述属于框架文档建议，不能当作跨模型的效果证明。
  - 来源：[Hugging Face Generation strategies](https://huggingface.co/docs/transformers/generation_strategies)（2026-11-25 访问）
  - 证据类型：官方教学/框架指南；支持解释顺序和接口入口，不支持普遍质量结论。
- Stanford CS224N 2020 年机器翻译课件把 beam search 展开为宽度为 k 的候选树，逐步展示每条路线的累计 log probability、候选扩展、剪枝和完成条件。它适合作为“整体控制流 + 小规模轨迹”的教学组织参考；课件的词级翻译示例不是当前 decoder-only runtime 的实现合同，也不证明该讲法对所有初学者都有同等效果。
  - 来源：[CS224N 2020 Lecture 08: Translation, Seq2Seq, Attention](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1204/slides/cs224n-2020-lecture08-nmt.pdf)，第 28–42 页；2026-11-25 访问。
  - 证据类型：大学课程讲义；支持 beam 搜索的概念讲解与步骤示例，不支持框架版本行为或生产性能主张。

- vLLM 当前 `SamplingParams` 文档把 `temperature=0` 定义为 greedy sampling，并区分 string stop 与 token-id stop 的返回文本语义；同时列出 top-k、top-p、min-p、penalty、seed 和结构化输出参数。相同名称在其他 runtime 中不代表相同默认值、processor 顺序或 stop 终态。
  - 来源：[vLLM SamplingParams](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)
  - 证据类型：动态官方 runtime API 文档（2026-11-25 访问）；应将具体参数、返回语义和默认值绑定实际 release 与接口。
- OpenAI 当前 Structured Outputs 文档称，完成且非拒答的模型输出会受支持 JSON Schema 约束；拒答、不完整响应和 API 错误仍须由应用处理，Schema 未表达的业务规则也须另行验证。当前 Function calling 文档说明 strict mode 的 `additionalProperties: false` 与 required 字段要求；Responses 可在未指定 strict 时尝试规范化，不兼容时回退到 best-effort 并返回解析后的 strict 状态。
  - 来源：[OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)、[OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)
  - 证据类型：官方 API 文档（2026-11-25 访问）；只适用于相应 OpenAI API 模式、模型和 schema 子集，不能把 schema adherence 扩写成业务真实性、授权或工具执行保证。
- Google 当前 Gemini thinking 文档说明，`max_output_tokens` 包含 thought tokens，并作为硬截断上限；`thinking_level` 的档位、默认值与效果按模型/API revision 核验。该公开合同支持把内部预算与可见文本分开记账，但不能从输出长度反推模型实际分配的 thought tokens。
  - 来源：[Gemini thinking guide](https://ai.google.dev/gemini-api/docs/thinking)（页面于 2026-11-25 跳转到 Google AI Studio 文档）
  - 证据类型：动态官方 API 文档（2026-11-25 访问）；模型选项、token 计数及计费随模型和 revision 变化。
- Transformers 当前生成 API 文档除常见 top-k/top-p/min-p/typical 外，还列出 `top_h` 熵预算过滤；当前 assisted decoding 文档区分独立 draft、prompt lookup、self-speculative 和 MTP，并写明方法支持条件随模型和 batch 能力变化。这些参数与策略不断更新，核心机制教学不必穷举每个接口选项。
  - 来源：[Transformers current Generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)、[Assisted decoding](https://huggingface.co/docs/transformers/assisted_decoding)
  - 证据类型：官方 Transformers 动态/主分支文档（2026-11-25 访问）；main 会演进，实际部署需要查看 pinned release 与目标 checkpoint 支持矩阵。

## 11. 推理引擎请求路径与当前维护状态

- vLLM 当前 stable 架构文档将 Scheduler 放在 Engine Core 内，说明它按 token budget 在等待和运行中的请求之间安排每一步；页面明确写明当前调度循环不设互斥的 prefill/decode 固定阶段，并可在同一循环处理 chunked prefill、prefix caching 和 speculative decoding。讲单条请求时可以按“处理输入—生成输出”解释语义工作，但不能据此暗示调度器先完整处理一批 prefill、再处理一批 decode。stable 页面会变化，具体版本仍须复核。
  - 来源：[vLLM Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/)（2026-11-25 访问）
  - 证据类型：动态官方架构文档；支持当前公开调度行为，不替代固定 release 的 API、源码和目标 trace。
- Hugging Face 当前 TGI 文档仍声明 maintenance mode，并称后续接受轻量维护类变更，文档将生态方向指向 vLLM、SGLang 及本地引擎等路线。该事实可用于判断新项目的维护支持预期，不能单独推出所有既有自托管服务都必须立即迁移。
  - 来源：[Text Generation Inference documentation](https://huggingface.co/docs/text-generation-inference/en/index)（2026-11-25 访问）
  - 证据类型：官方项目生命周期说明；维护状态和托管产品迁移建议应区分。
- TensorRT-LLM 当前迁移说明继续标明 PyTorch 是唯一执行 backend，原 TensorRT engine backend 已移除；LMDeploy stable 安装文档仍列出 TurboMind Engine 与 PyTorch Engine 两类路线。品牌或服务 API 相似不意味着 backend 可互换，支持条件与迁移要求应按具体版本、模型和设备核验。
  - 来源：[TensorRT-LLM backend migration](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html)、[LMDeploy Installation](https://lmdeploy.readthedocs.io/en/stable/get_started/installation.html)（2026-11-25 访问）
  - 证据类型：动态官方迁移与安装文档；页面显示的是当前文档状态，不能替代部署环境中的固定版本清单。

## 12. 批处理与调度的当前公开接口

- vLLM 当前 stable 架构文档将 scheduler 放在 Engine Core 内，按每轮 token budget 在等待与运行请求之间安排工作；文档描述的是一个同时处理 prompt 进度、decode、chunked prefill 和 prefix cache 的调度循环，而非固定的“先整批 prefill、再整批 decode”两个阶段。KV block 不足时，调度器会按策略抢占运行请求、释放其 block，并在重新准入时重算进度；具体路径随 release 和连接器配置而异。
  - 来源：[vLLM Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/)（2026-11-25 访问）
  - 证据类型：动态官方架构文档；用于说明当前公开调度边界，不可替代 pinned release、源码和目标 trace。
- SGLang 当前 Server Arguments 文档默认 `fcfs`，列出包括 `priority`、`lpm`、`random`、`dfs-weight`、`lof`、`routing-key` 与 `uniboost` 等 scheduler policy。启用 priority scheduling 后，默认较大的整数值优先；`--schedule-low-priority-values-first` 可以反转方向，`--priority-scheduling-preemption-threshold` 则单独约束新请求抢占运行中请求所需的优先级差。页面还公开 shortest-prefill aging/budget、chunked prefill、retraction 等设置。
  - 来源：[SGLang Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)（2026-11-25 访问）
  - 证据类型：动态官方参数文档；优先级和默认策略需与实际版本核对，参数出现不代表其所有公平性或服务等级性质自动成立。

## 13. 量化方法与 KV 压缩的讲解及部署边界

- Transformers 当前量化总览把“加载浮点 checkpoint 时执行量化”和“读取已量化 checkpoint”区分开；部分算法只支持加载预量化 artifact，部分路线可以在加载时用数据校准。支持的方法、量化配置和后端会随 Transformers 版本变化，因此正文用它确认框架边界，不把该表当成各 serving runtime 的共同能力矩阵。
  - 来源：[Transformers Quantization Overview](https://huggingface.co/docs/transformers/en/quantization/overview)（2026-11-25 访问）
  - 证据类型：官方 Transformers 动态文档；结论只适用于对应框架版本和 checkpoint/backend 组合。
- vLLM 文档区分多种现成量化模型的加载路径与 LLM Compressor 的离线压缩流程；方法名被文档列出，不代表任意模型、GPU 或 vLLM release 都能直接加载并调用优化 kernel。线上方案仍需用 pinned release 核对 artifact、模型模块覆盖、硬件条件和实测 kernel。
  - 来源：[vLLM Quantization](https://docs.vllm.ai/en/stable/features/quantization/)、[vLLM LLM Compressor](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/)（2026-11-25 访问）
  - 证据类型：动态官方 serving 文档；stable/latest 页面不能替代目标 release 的兼容性检查。
- TensorRT-LLM 当前 KV 压缩文档把 GPU 前向中的 active KV dtype、Sparse Attention 的 token 选择/淘汰，与 KV compression framework 的生命周期集成分开。后者包含 generation iteration 间运行的 TriAttention，以及 KV Page 迁移到 Host/Disk 时运行的 cold-page NVFP4；cold-page 返回 GPU 前恢复为模型 runtime KV type。该页面注明当前两种压缩方法需要 PyTorch backend、KVCM V2 和 SM100/SM103/SM107 GPU，cold-page NVFP4 另需要 native C++ KVCM V2 backend 及非零 Host/Disk cache，TriAttention 需模型专用离线校准。页面最后更新于 2026-11-16，属于 TensorRT-LLM 当前实现约束。
  - 来源：[TensorRT-LLM KV Cache Compression](https://nvidia.github.io/TensorRT-LLM/features/kv-cache-compression.html)（2026-11-25 访问）
  - 证据类型：官方动态实现文档；硬件、backend、manager、模型结构和校准要求均须绑定当前版本，不能外推至 KV 格式本身或其他 runtime。
- TurboQuant 原论文区分向量 MSE 失真和内积失真目标：随机正交旋转后逐坐标量化用于 MSE 路线；内积优化路线以少一位的 MSE 量化开始，再对残差应用一位 QJL，以获得期望无偏的内积估计。论文报告的 3.5 bit/channel 绝对质量中性和 2.5 bit/channel 轻微退化属于其 KV-cache 实验条件。Google Research 对 attention-logit kernel 的最高约 8×结果不能等同于 serving 延迟/吞吐。
  - 来源：[TurboQuant 论文](https://arxiv.org/abs/2504.19874)、[Google Research 技术说明](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)（2026-11-25 访问）
  - 证据类型：原始论文与作者团队技术说明；分别支持算法目标、理论和其自身 kernel 实验，不能相互替代或作为当前 runtime 保证。
- vLLM 0.20.2 的工程评测把长上下文检索、推理/代码任务、单次延迟、离线吞吐和在线 burst serving 分开测量。Qwen3-30B-A3B-Instruct-2507 在 MRCR 最长 256k 的 BF16 AUC 为 45.8，`3bit-nc` 为 31.2；Qwen3-30B-A3B-Thinking-2507 的激进 3-bit 数学/代码表现最高下降约 20 个百分点；Llama-3.3-70B 在 burst 下因 BF16 KV 饱和而出现约 17 秒 P99 TTFT，TurboQuant 变体低于 3.5 秒，FP8 约 1.3 秒。不同数字来自不同模型、长度与指标，适合用作“分开读质量、TPOT、吞吐和准入”的教学案例，不是量化路线的通用排名。
  - 来源：[vLLM TurboQuant accuracy/performance study](https://vllm.ai/blog/2026-05-11-turboquant)（2026-11-25 访问）
  - 证据类型：版本固定的框架团队工程评测（vLLM 0.20.2，commit `6ec9bbec3`，2×/4×H100）；结果绑定文中模型、基准、请求形状和压测条件。

## 14. 并行推理与多 GPU 服务的讲解与当前实现边界

- vLLM 当前 stable 的并行与扩展文档建议：模型能放进单卡时优先单卡；单机多卡无法放下时可先试同机 TP；跨节点常见组合为每节点 TP 与节点间 PP。该文档还指出，GPU 数量不均或缺少 NVLink 时可评估 PP，并要求用启动日志中的 KV token 总量和指定上下文长度下的并发估算核容量；跨节点 TP 需要高速网络。这些是选型起点，不是跨 workload 的性能保证。
  - 来源：[vLLM Parallelism and Scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)（2026-11-25 访问）
  - 证据类型：动态官方 serving 文档；配置与建议须按目标 release、GPU 拓扑和模型复核。
- vLLM 当前 stable EP 文档列出不同 all-to-all backend 的定位：DeepEP high-throughput 用于多节点 prefill，low-latency 用于多节点 decode；同一文档提醒两类优化 kernel 可能在混合 workload 上表现较差。它也说明 EP 组如何与 TP、DP 组合，EPLB 依据 forward 负载统计周期性重平衡，冗余 expert 需要额外 GPU 显存。由此不能把某个 kernel 的名称或建议直接当成目标服务的端到端结论。
  - 来源：[vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)（2026-11-25 访问）
  - 证据类型：动态官方实现文档；backend、依赖、模型兼容和混合负载结果以固定版本实测为准。
- vLLM 当前 disaggregated prefill 文档将该路径标为 experimental，用途包括分别调整 TTFT 与 ITL、缓和 tail ITL，并明确指出 disaggregation 本身不提高吞吐；当前 connector 列表中的 NixlConnector 支持 fully async send/recv，但这属于 connector 和版本能力，不能推断传输会在目标 workload 中完全被隐藏。适当 chunk size 的 chunked prefill 也可处理阶段干扰。SGLang 当前 P/D 文档指出统一调度可能遇到 prefill interruption 与 DP attention phase imbalance，并列出 Mooncake、NIXL transfer engine。两类材料支持“比较共置、chunked prefill 与分池”的问题框架，不支持把解耦说成普遍最优。
  - 来源：[vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/)（2026-11-25 访问）；[SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)（2026-11-25 访问）
  - 证据类型：动态官方文档；实验状态、connector、预留时序和参数语义按具体版本复核。
- NCCL collective 文档要求同一 collective 的各 rank 以相同 count 和 datatype 参与；不匹配可导致 hang、crash 或数据错误。AllReduce 将归约结果交给每个 rank，AllGather 收集各 rank 的分片，AlltoAll 则按目标 rank 交换不同数据块。该调用语义能帮助解释 TP 与 EP 的通信，但不提供特定拓扑下的有效带宽和尾延迟。
  - 来源：[NVIDIA NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)（2026-11-25 访问）
  - 证据类型：官方通信接口文档；具体传输轮次、融合与性能由 NCCL 版本、算法、消息形状和拓扑决定。
- Berkeley EECS Spring 2026 的 parallelism lecture 用相同矩阵的行/列切片、rank 局部输出、AllReduce/AllGather 和 MoE token dispatch 展示并行方式的输入输出关系；其课程形式适合作为教学组织参考。讲义中的训练策略、容量因子示例或硬件表现不自动适用于在线 serving。
  - 来源：[Scalable AI: Parallelism Strategies, Lecture 4](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture4.pdf)（2026-11-25 访问）
  - 证据类型：大学课程讲义；支持其展示的教学解释与定义，不支持普遍学习效果或生产性能主张。

## 15. RAG 与 Agent 部署的当前 API 和安全证据

- OpenAI Function Calling 当前指南把工具调用定义成应用与模型之间的多步往返：应用提供可用工具，模型返回调用提案，应用侧执行函数并把结果关联到原 `call_id`，之后模型可能继续调用工具或返回最终消息。模型返回函数调用本身不代表应用已经执行，更不代表外部业务事务已经提交。
  - 来源：[OpenAI Function Calling Guide](https://developers.openai.com/api/docs/guides/function-calling)（2026-11-25 访问）
  - 证据类型：官方动态 API 文档；Responses、Chat Completions 与 Agents API 的接口和状态字段依集成方式而异。
- OpenAI Programmatic Tool Calling 当前文档说明，Responses API 通过配置 `programmatic_tool_calling` 并按工具设置 `allowed_callers`，决定函数可由模型直接调用、由程序调用或两者均可；生成的 JavaScript 在一次性隔离的 V8 runtime 执行，官方列出的限制包括无 Node.js、包安装、直接网络、通用文件系统、子进程与跨程序持久状态。该程序只编排工具，不改变函数工具仍由应用侧执行的事实。文档建议对控制流可预测、结果能被代码筛选/聚合的阶段评估程序化编排；写操作和需要审批的任务默认优先保留直接授权边界。Agents API 运行于托管 harness，配置默认行为与 Responses API 不完全相同。
  - 来源：[OpenAI Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)（2026-11-25 访问）
  - 证据类型：官方动态产品/API 文档；具体能力要绑定目标模型、API 路径、工具类型和当前版本，不能当成通用 Agent 协议或安全保证。
- USENIX Security 2026 论文《Overcoming the Retrieval Barrier》把间接提示注入分为促进召回的 trigger fragment 和承载攻击目标的 attack fragment。作者报告在其 11 个 benchmark、8 种 embedding 模型上接近 100% 恶意片段召回；在特定的自然邮件摘要、多 Agent 与 GPT-4o 配置中，单封投毒邮件导致 SSH key 外泄的成功率超过 80%。这些数字绑定论文中的数据、攻击配置和威胁模型；它们不能解释为任意企业 RAG/Agent 的通用攻击成功率，但支持检索阶段也属于安全边界这一部署结论。
  - 来源：[Overcoming the Retrieval Barrier: Indirect Prompt Injection in the Wild for LLM Systems](https://www.usenix.org/conference/usenixsecurity26/presentation/chang-hongyan)（USENIX Security 2026）
  - 证据类型：同行评审安全研究；复现实验和风险外推需按完整论文威胁模型、语料、embedding、Agent 工具与数据出口条件限定。

## 16. 多模态输入、流式处理与服务安全边界

- vLLM 当前多模态输入文档说明，音频解码的 auto 路径会优先使用 TorchCodec，并在可用条件不足时回退；文档所述 PyAV 路径通过逐帧 Python generator 调用 FFmpeg，可能受 Python GIL 并发影响，而 TorchCodec 单次调用会释放 GIL。CUDA、CPU 和 XPU 构建包含 TorchCodec；其他平台或缺少系统 FFmpeg 时的实际路径要按安装版本确认。正文据此要求记录实际 backend 并按并发 trace 验证，不把配置名当作运行时事实。
  - 来源：[vLLM Multimodal Inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)（2026-11-25 访问）
  - 证据类型：官方动态实现文档；解码后端、构建依赖及 fallback 绑定文档版本、设备和安装条件。
- vLLM 当前多模态文档把视频 token pruning 放在 vision encoder 之后；video-pruning-rate 表示剪除比例，EVS 和 VidCom2 是文档列出的实现路线，VidCom2 当前支持范围与 EVS 不同。该路径可能因保留 token 数由输入决定而关闭 vision encoder CUDA graphs。由此正文区分“编码前抽帧”与“编码后剪枝”，并要求把 encoder 成本、runtime 限制和目标质量分开测量。
  - 来源：[vLLM Multimodal Inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)（2026-11-25 访问）
  - 证据类型：官方动态 runtime 文档；具体 pruning 方法、模型覆盖、开关与图捕获行为按目标 release 复核。
- vLLM 当前安全文档列出媒体下载与解码的默认保护值：单个远程响应最多 256 MB、单请求累计下载最多 256 MB、图片最多约 178,956,970 像素；单音频文件最多 25 MB、时长 600 秒，单请求解码媒体的聚合内存上限约 683 MiB。文档也提醒远程 URL 的域名 allowlist 可能被重定向绕过，并提供 VLLM_MEDIA_URL_ALLOW_REDIRECTS=0 控制项。正文将这些数字表述为 vLLM 当前可配置默认值，要求业务按 worker 内存和风险另设输入边界；它们不构成通用安全上限。
  - 来源：[vLLM Security](https://docs.vllm.ai/en/latest/usage/security/)（2026-11-25 访问）
  - 证据类型：官方动态安全文档；默认值和配置语义绑定 vLLM 版本，不代替网络出口控制、隔离和业务策略。
- NVIDIA Riva Conformer 流式配置给出低延迟示例 chunk_size=0.16s、padding_size=1.92s，以及高吞吐示例 chunk_size=0.8s、padding_size=1.6s；每个模型窗口可按 chunk 加两侧 padding 估算。文档指出扩大上下文可能改善准确率，也会扩大单次输入和降低可并发流数。正文将由此计算的 4 秒窗口和窗口重叠率标记为示例工作量，不等同于 GPU FLOPs 或任何服务的实测吞吐。
  - 来源：[Riva ASR Pipeline Configuration](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/public/asr/asr-pipeline-configuration.html)（2026-11-25 访问）
  - 证据类型：官方产品配置文档；数值是该配置示例，不是其他模型的推荐参数。
- OpenAI 图像输入文档说明，部分模型按图像 patch 和模型专属的缩放/尺寸预算处理高分辨率图片；patch 尺寸、detail 选择、最大尺寸和超限处理依模型/API 路径而异。正文使用通用 patch 网格做容量直觉，并明确要求读取目标 processor 输出，不能把供应商计费规则泛化到本地模型。
  - 来源：[OpenAI Images and Vision Guide](https://developers.openai.com/api/docs/guides/images-vision)（2026-11-25 访问）
  - 证据类型：官方动态 API 文档；规则绑定文档访问日、接口和模型版本。

## 17. 监控、评估与安全指标的当前定义

- OpenTelemetry GenAI span 约定当前状态为 Development。span 表示调用方观察到的一次逻辑操作，通常覆盖请求发起到完整收到响应，或错误/取消终止；自动重试应包含在该逻辑操作跨度中。当前约定默认不采集内容，内容捕获须显式配置；外部内容存储引用本身没有定义应用的授权、保留期或链接保护。
  - 来源：[OpenTelemetry GenAI span conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)（2026-11-25 访问）
  - 证据类型：持续演进的语义约定；接入时核对版本、SDK instrumentation 和应用自身的敏感数据策略。
- OpenTelemetry GenAI metrics 约定当前状态为 Development。其 server TTFT 是请求级 histogram，描述服务端排队及 prefill 等阶段直至首 token 的耗时，并仅对成功响应定义相应样本；server TPOT 同样限定成功响应。该命名和口径可用于对齐讨论，不能推定所有 runtime 已实现同一计时点。
  - 来源：[OpenTelemetry GenAI metrics conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)（2026-11-25 访问）
  - 证据类型：持续演进的语义约定；使用前分别确认 client/server 边界、失败请求分母和实际 instrumentation。
- vLLM 当前 metrics 文档区分服务级指标与请求级 histogram，并将前者定位为解释请求指标的背景。当前 V1 指标页说明 request-level TPOT 的分母是输出 token 数减一；请求输出不超过一个 token 时 Prometheus TPOT 记为 0，而 vLLM benchmark TPOT 统计会排除这类请求。benchmark 文档把 client TTFT 定义为从发出请求到收到首个流式输出，并说明 server queue、server TTFT 与前端/网络耗时是不同分段；逐请求指标会产生额外服务端 CPU 开销。
  - 来源：[vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)、[vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)（2026-11-25 访问）
  - 证据类型：动态 runtime 与 benchmark 文档；这些行为绑定 vLLM V1 和具体 release，不能当作通用跨框架约定。
- OWASP 2026 LLM01 将 prompt injection 描述为输入改变模型非预期行为，并区分 direct 与 indirect 输入路径；其中 jailbreak 是 direct prompt injection 的子集，特指攻击者以使模型违反安全协议为目标。OWASP glossary 从目标行为说明 jailbreak，并指出 prompt injection 和 jailbreak 经常组合。两者术语有重叠，使用时应标明所依分类和样本标注规则。
  - 来源：[OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)、[OWASP Jailbreak Prompt glossary](https://genai.owasp.org/glossary/jailbreak-prompt/)（2026-11-25 访问）
  - 证据类型：OWASP 当前安全分类与术语资料；该分类支持相应威胁建模，不代表防护或攻击成功率。

## 18. LLM 成本优化、缓存与弹性伸缩的当前证据（核对日：2026-11-25）

- OpenAI 当前 Prompt Caching 指南说明：缓存复用按已渲染请求中的完全匹配前缀判断；缓存统计可在 usage 中查看，读取、写入的计费类别和保留行为依模型/API 政策而变。缓存输入仍可能受 token rate limit 约束。由此将“避免重复 prefill”“供应商账单上的 cached input 分类”和“本地 KV Cache 占用”分开描述，不把一类缓存的收益或价格套到另一类。
  - 来源：[OpenAI Prompt Caching Guide](https://developers.openai.com/api/docs/guides/prompt-caching)（2026-11-25 访问）
  - 证据类型：官方动态 API 文档；匹配门槛、断点、保留期、费率和支持模型需按实际 model ID、endpoint、账户合同复核。
- OpenAI 当前 token-counting 与 reasoning 文档说明，某些模型的输出 usage 可能包含用户看不到的 reasoning 或格式控制 token；相关 reasoning token 按该模型合同记在 output usage 中。可见答案字数因此不能代替账单 token 数，但这一口径是 provider/model-specific。
  - 来源：[OpenAI Token Counting](https://developers.openai.com/api/docs/guides/token-counting)、[OpenAI Reasoning Models](https://developers.openai.com/api/docs/guides/reasoning)（2026-11-25 访问）
  - 证据类型：官方动态 API 文档；具体 usage 字段、可见性和费率需按模型与接口核对，不能外推到其他 provider。
- vLLM Automatic Prefix Caching 复用相同前缀对应的 KV 状态，从而跳过重复的共享前缀计算；它不减少必须生成的 decode token。没有可复用前缀或主要耗时在 decode 时，收益可能有限。vLLM speculative decoding 文档将适用场景指向中低 QPS 的 memory-bound workload，并提示收益受模型、流量、硬件和算法配置影响；文档将 FLy verifier 标为有损路径。
  - 来源：[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)、[vLLM Speculative Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/)（2026-11-25 访问）
  - 证据类型：官方动态 runtime 文档；收益须在目标版本、模型、采样方式和真实 workload 上测量，有损 verifier 不应与分布保持的标准 speculative sampling 混为一谈。
- Kubernetes HPA 的 autoscaling/v2 支持多指标建议，控制器分别计算所需副本数后采用最高建议值；自定义指标 API 的稳定状态与 Kubernetes 版本有关。KServe 0.20 的 LLMInferenceService WVA 示例可使用 KV Cache 利用率、队列深度、请求饱和度等信号，并由 HPA 或 KEDA 执行扩缩容。
  - 来源：[Kubernetes Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)、[KServe 0.20 WVA Autoscaling](https://kserve.github.io/website/docs/0.20/model-serving/generative-inference/llmisvc/autoscaling/llmisvc-autoscaling)（2026-11-25 访问）
  - 证据类型：官方平台文档；指标适配、冷启动、预热、滞回和执行器行为仍绑定 Kubernetes/KServe 版本及集群配置。
- Anthropic 的成本与智能优化指南按其模型/API 介绍模型选择、prompt、缓存和批处理等成本建议；Databricks 的工程文章讨论在线推理中 batching、长短请求干扰、延迟和吞吐，以及 Agent/model 的成本归因。它们提供厂商或实践团队的工程视角，不是跨模型、跨硬件的独立比较或普遍收益承诺。
  - 来源：[Anthropic cost and intelligence optimization](https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence)、[Databricks enterprise-grade LLM inference](https://www.databricks.com/blog/fast-secure-and-reliable-enterprise-grade-llm-inference)、[Databricks AI Cost Management](https://www.databricks.com/blog/ai-cost-management)（2026-11-25 访问）
  - 证据类型：厂商文档与工程实践文章；建议和测量结果仅说明其上下文，目标任务仍须固定 workload 做回放。
- Minitron 论文报告从 Nemotron-4 15B 派生 8B/4B 模型时，单个派生模型相对论文设定的从头训练基线最多减少 40 倍训练 token；15B/8B/4B 模型族按作者的同 token 基线报告约 1.8 倍训练 FLOPs 收益。Dynamic LLM Routers arXiv v1 报告的商业 router 评估限于其单轮英语 benchmark、数据来源和成本基线。
  - 来源：[Minitron, arXiv:2407.14679](https://arxiv.org/abs/2407.14679)、[Dynamic LLM Routers are Often Misguided, arXiv:2610.02762v1](https://arxiv.org/abs/2610.02762v1)
  - 证据类型：Minitron 为论文作者报告的特定模型族训练结果；Router 研究为未同行评审预印本。两者均不支持脱离各自实验条件作普遍部署或采购结论。

## 19. 生产系统设计章节的教学与工程证据复核（核对日：2026-11-26）

- Google SRE 将 SLI 作为对用户服务表现的明确测量，将 SLO 作为该测量值要达到的目标；服务目标要先限定请求范围、测量事件和时间窗口。Error budget 可用于团队调节发布节奏，不是质量或安全风险可以任意消耗的配额。正文因此先用一批同步请求的完成时间说明目标，再给出测量式。
  - 来源：[Google SRE: Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)、[Google SRE: Production Services Best Practices](https://sre.google/sre-book/service-best-practices/)（2026-11-26 访问）
  - 证据类型：Google SRE 官方书籍；其目标数值和组织发布政策不应直接复制到其他业务。
- Google SRE Workbook 把 canary 描述为有期限的部分部署，并以接收变更的 canary 和未接收变更的 control 做对照。正文用 5% 流量例子说明全局错误率如何掩盖候选组回归，再要求按请求类型、租户和长度等切片比较。
  - 来源：[Google SRE Workbook: Canarying Releases](https://sre.google/workbook/canarying-releases/)（2026-11-26 访问）
  - 证据类型：Google SRE 官方工程实践；具体样本量、观测时长和发布 gate 应由目标服务的流量与风险决定。
- OpenTelemetry GenAI metrics 约定当前状态为 Development。server TTFT 是服务端到首 token 的请求级测量，包含队列和 prefill 等阶段；server TPOT 统计首 token 之后的输出 token 间隔。当前定义的这些直方图针对成功响应，部署仍需核对实际 exporter 计时点与失败请求口径。正文据此区分端到端请求分解与运行时 TTFT/TPOT，并提醒不要将同一阶段重复相加。
  - 来源：[OpenTelemetry GenAI Metrics](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)（2026-11-26 访问）
  - 证据类型：持续演进的官方语义约定；字段和稳定性状态会变化，不能假设所有 runtime 都实现同一口径。
- Prometheus 文档说明每个唯一 label key-value 组合都会生成一个新的 time series，user ID、email 等高基数或无界取值不适合作为标签。正文沿用有限 workload/model/status 维度，把单次请求上下文放到有访问控制的 trace/log。
  - 来源：[Prometheus Metric and Label Naming](https://prometheus.io/docs/practices/naming/)（2026-11-26 访问）
  - 证据类型：Prometheus 官方最佳实践；标签集和存储代价需结合具体指标系统核算。
- Kubernetes Gateway API Inference Extension 的 `InferencePool` 资源自扩展 v1.0.0 起进入 GA；配套 Endpoint Picker 可跟踪模型服务副本的 KV cache 利用率、待处理队列和活跃 LoRA adapter，并据此选择副本。此能力依赖扩展组件和兼容的 model server protocol，不代表普通 Kubernetes Service 自动具备 LLM 感知路由。
  - 来源：[Gateway API Inference Extension: InferencePool](https://gateway-api-inference-extension.sigs.k8s.io/api-types/inferencepool/)（2026-11-26 访问）
  - 证据类型：项目官方 API 文档；稳定性状态和字段依赖当前扩展版本。
- Kubernetes HPA 的 autoscaling/v2 可读取多个指标，并选取其中最高的副本建议；自定义或外部指标仍须接入对应 Metrics API。KServe 0.20 的 LLMInferenceService WVA 文档展示了以 KV 使用率、队列深度、请求饱和度等 serving 指标形成期望副本数，再由 HPA 或 KEDA 执行的路径；prefill/decode 分池扩缩需要具体部署配置。扩容结果受指标采集延迟、模型加载和预热时间影响，不能仅凭控制器配置证明服务及时扩容。
  - 来源：[Kubernetes Horizontal Pod Autoscaler](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)、[KServe 0.20 WVA Autoscaling](https://kserve.github.io/website/docs/0.20/model-serving/generative-inference/llmisvc/autoscaling/llmisvc-autoscaling)（2026-11-26 访问）
  - 证据类型：官方平台文档；信号、API 和稳定状态绑定 Kubernetes/KServe 版本及集群配置。
- AWS Builders' Library 说明超时、重试、退避和 jitter 各自处理的故障问题；过载时重试可能继续增加下游压力，超时也不表示副作用未提交。写操作需采用幂等键或状态查询等业务契约。正文先用请求状态表讲清何时重试、何时查账，再呈现退避公式。
  - 来源：[AWS Builders' Library: Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)、[AWS Builders' Library: Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)（2026-11-26 访问）
  - 证据类型：AWS 第一方分布式系统工程实践；重试阈值、幂等键范围和副作用处理仍依赖具体业务接口。

## 20. 部署方案推导与故障复盘的机制证据（核对日：2026-11-26）

- PagedAttention 将请求的逻辑 KV block 映射到不要求连续的物理 block，按需分配和回收状态；论文报告其测试 workload 中降低 KV 浪费并提高 serving 吞吐。具体收益与作者模型、GPU、请求长度分布、baseline 和 runtime 实现相关，不能从论文 benchmark 推出目标服务的容量倍数。
  - 来源：[Efficient Memory Management for Large Language Model Serving with PagedAttention（SOSP 2023）](https://doi.org/10.1145/3600006.3613165)、[arXiv 页面](https://arxiv.org/abs/2309.06180)
  - 证据类型：同行评审系统论文；支持分页映射机制及作者评测结果，不证明所有分页实现或工作负载都有相同收益。
- vAttention 保留 KV 的连续虚拟地址布局，使用 CUDA 虚拟内存管理按需映射物理显存页，目标是降低显式 block table 对 attention kernel 的适配影响。ASPLOS 2025 论文在 Yi-6B（1 张 A100）、Llama-3-8B 和 Yi-34B（各 2 张 A100）等配置下，报告 FA2_vAttention 的 decode 吞吐相对 vLLM 最高 1.99 倍；长上下文离线请求中，相对 FA2_Paged 和 FI_Paged 的最高提升分别为 1.18 倍和 1.23 倍。Microsoft Research 项目页的摘要写“up to 1.97x”，与正式论文中的 1.99x 不同；正文采用会议论文数据并保留对照条件，不把二者泛化成跨硬件、kernel 或长度分布的保证。
  - 来源：[vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention（ASPLOS 2025）](https://doi.org/10.1145/3669940.3707256)、[Microsoft Research 项目页](https://www.microsoft.com/en-us/research/publication/vattention-dynamic-memory-management-for-serving-llms-without-pagedattention/)
  - 证据类型：同行评审系统论文及研究团队项目页；机制和测量条件可核对，目标部署仍须固定版本与 workload 比较。
- KIVI 将权重和 KV Cache 区分开，提出对 key 按 channel、value 按 token 分组的低 bit 量化，并用局部残差状态处理近期 token。它支持“量化对象和粒度不同会改变算法及误差路径”的判断，不支持将其 KV 压缩收益当成权重 INT4 的性能结论。
  - 来源：[KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
  - 证据类型：原始研究预印本；结论以作者模型、量化设置和任务评测为限，部署需核对 runtime、kernel 和目标任务质量。
- GPTQ 使用近似二阶信息进行后训练权重量化；AWQ 根据激活统计保护显著通道；SmoothQuant 通过等价缩放把一部分 activation 量化难度转移到权重，以支持 W8A8 路径。三者量化对象、校准方式和 kernel 需求不同，不能仅按 bit 数比较速度或准确度。
  - 来源：[GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)、[SmoothQuant](https://arxiv.org/abs/2211.10438)
  - 证据类型：原始方法论文；支持各方法机制和作者实验，目标模型的质量、吞吐与内存收益仍须在同一 workload 下测量。
- Google SRE 的复盘实践聚焦系统促成因素、可执行改进和后续跟踪，避免把事故解释止于个人归责；NIST SP 800-61 Rev. 3 于 2025 年发布，将网络安全事件响应纳入 CSF 2.0 风险管理框架并取代 Rev. 2。它们支持本章区分性能可用性复盘与安全事件响应职责，具体处置仍按组织政策和业务边界制定。
  - 来源：[Google SRE: Postmortem Culture](https://sre.google/sre-book/postmortem-culture/)、[NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  - 证据类型：Google SRE 工程实践与 NIST 官方标准；分别支持事故复盘原则和安全事件响应框架，不是本章合成案例的外部事实证据。

## 21. FP4、MXFP4 与 NVFP4 的格式及部署证据（核对日：2026-11-26）

- OCP MX v1.0 定义了 MXFP4 的 E2M1 元素、每 32 个元素共享一个 E8M0 scale，并规定了相应的二进制格式和基本运算；规范没有规定具体应用必须怎样计算 block scale，也没有给出每个软件实现的 checkpoint packing 或 kernel layout。
  - 来源：[OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
  - 证据类型：开放格式规范；用于定义 OCP 格式语义，不覆盖实现选择和目标运行时行为。
- NVIDIA Transformer Engine 2.21.0 文档描述 NVFP4 的 E2M1 payload、每 16 个元素一个 E4M3 block scale 和每 tensor 一个 FP32 scale；默认 recipe 对权重使用 2D scaling、对激活和梯度使用 1D scaling。其硬件矩阵将完整 recipe 标为 compute capability 10.x 支持，将 12.0 标为部分支持；12.0 的适用限制要按当前页面说明核对。
  - 来源：[Transformer Engine NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)、[Transformer Engine datatype and hardware support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)（2026-11-26 访问）
  - 证据类型：第一方动态软件文档；这些是 Transformer Engine recipe 和硬件支持边界，不可推导其他 runtime 的兼容性。
- NVIDIA Model Optimizer 当前 Linux feature matrix 列出 per-block FP4 权重与激活、Blackwell 及以后 GPU，以及 PyTorch 到 TensorRT/TensorRT-LLM 的部署路径。该页面注明的是 Model Optimizer 公开能力类别；具体模型、形状、层和 fallback 仍要按已选版本和 engine 检查。
  - 来源：[Model Optimizer Support Matrix](https://nvidia.github.io/Model-Optimizer/guides/0_support_matrix.html)（2026-11-26 访问）
  - 证据类型：第一方滚动更新的软件兼容文档；不能替代目标 workload 的 kernel dispatch、性能或质量测量。
- Four Over Six（4/6）在每个 NVFP4 1×16 block 上比较把最大值映射到 4 或 6 的候选，再按选定误差准则保留较低误差者。Transformer Engine 2.21.0 的当前环境变量文档将 4/6 默认设为关闭，候选比较默认 MAE，默认对 4/6 使用 256 的 E4M3 global-scale 上界；文档所述当前适用场景为 RL 与后训练，结合 RHT 的预训练路径尚未实现。
  - 来源：[Four Over Six（arXiv:2512.02010v1）](https://arxiv.org/abs/2512.02010v1)、[Transformer Engine 2.21.0 Environment Variables](https://docs.nvidia.com/deeplearning/transformer-engine/envvars.html)（2026-11-26 访问）
  - 证据类型：原始研究预印本与第一方动态 API 文档；论文中的误差/质量结果和库当前默认值分别理解。
- ICML 2026 的 OAS/MBS 工作研究增强版 MXFP4：在 NVFP4 硬件 pipeline 上采用 1×16 局部计算组，同时把局部 scale 限制为 2 的幂；OAS 处理 power-of-two scale 下的有效动态范围，MBS 为 1×128 macro block 增加高精度 mantissa。该变体与 OCP 原生 MXFP4 的 1×32 block 格式不同。作者在多个模型/任务上报告平均精度差距及特定 kernel overhead，数字绑定其实现、模型、测量条件。
  - 来源：[ICML 2026 paper](https://proceedings.mlr.press/v306/chhugani26a.html)、[arXiv v1 full text](https://arxiv.org/html/2603.08713v1)
  - 证据类型：同行评审论文及作者预印本；用于核对方法细节和作者结果，不证明通用格式互换、其他 runtime 支持或生产收益。
- MR-GPTQ 将块内 Hadamard rotation、GPTQ 误差补偿和格式专属 scale search 结合起来，针对 microscaling FP4 调整后训练量化；论文被 ICLR 2026 接收。论文报告的准确率和 QuTLASS kernel 结果绑定其模型、任务、shape、B200/RTX 5090 和 baseline。
  - 来源：[Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization（ICLR 2026）](https://openreview.net/pdf/44d8f9365b7c909c526e086f48b9087d4d2e68b6.pdf)、[arXiv 页面](https://arxiv.org/abs/2509.23202)
  - 证据类型：同行评审研究；支持格式专属量化方法的动机及作者实验，不保证目标模型效果。
- NVFP4 大模型预训练报告的 12B/10T-token 结果依赖二维权重 scaling、随机 Hadamard 变换、stochastic rounding 和选择性高精度路径等联合 recipe；它讨论的是特定训练方案，不是通用 PTQ 的质量承诺。
  - 来源：[Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)
  - 证据类型：原始研究预印本；只支持作者训练配置与评测中的结论。
- NVIDIA Model Optimizer 的 scale-learning 说明区分冻结权重只训练 scales 与联合更新权重和 scales；其当前实现范围限定 NVFP4 per-block weight scales，所列 benchmark 是 Nemotron 3.5 Lightning 上的发布方结果。
  - 来源：[Scale Learning: Training NVFP4 Block Scales to Recover Accuracy](https://nvidia.github.io/Model-Optimizer/announcements/20260916-scale-learning.html)（2026-11-26 访问）
  - 证据类型：第一方工具团队技术说明；算法训练成本和 benchmark 数字不应外推至任意模型。

## 22. 第六册第16章 FP8 KV 与 FP4 KV 的运行时边界（核对日：2026-11-26）

- vLLM 当前 Quantized KV Cache 文档区分 per-tensor 与 per-attention-head scale。per-head 目前只对 FlashAttention backend 开放，并要求 llm-compressor 校准路径；当前文档还提供按 layer index 或 attention layer 类型跳过 KV 量化的选项。未校准路径的 scale 默认值为 1.0。上述能力属于滚动更新文档；生产结论必须按锁定的 vLLM release、backend 和硬件复核。
  - 来源：[vLLM Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)（2026-11-26 访问）、[vLLM v0.32.0 Quantized KV Cache](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/)
  - 证据类型：官方 runtime 文档；支持特定文档版本公开的选项与限制，不代表其他 runtime 的配置或行为。
- SGLang 当前 Quantized KV Cache 文档将 FP4 标为 experimental，并列出 E2M1 NVFP4（16 值 block、E4M3 block scale、per-tensor global scale）及 `fp4_mx_block16` 兼容 recipe；后者与 OCP MXFP4 的 32 值 block 格式不同。SM100 native NVFP4 prefill 要求 page size 可被 4 整除且 head dimension 可被 64 整除；该路径不支持 PD disaggregation、hierarchical KV cache 和 LMCache。SM120 XQA 使用不同的线性 scale layout 及 BF16 query/output 路径。页面同时警告若 dequantization 未与 attention 融合，性能可能显著退化。文档随 main 分支更新，部署应锁定 commit。
  - 来源：[SGLang Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)（2026-11-26 访问）
  - 证据类型：项目第一方动态 runtime 文档；仅支持当前文档描述的实现路径，不能证明任意 SGLang release、backend 或硬件组合可用。
- SGLang 当前页面的 FP8 表将 E4M3 最大绝对值列为 240；OCP OFP8 v1.0 对 E4M3 最大有限值为 448。正文只记录两份来源的数值差异，不对其原因作推断；部署验收应确认实际 dtype variant、scale/cast 路径和 kernel 行为。
  - 来源：[SGLang Quantized KV Cache](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/quantized_kv_cache.mdx)、[OCP OFP8 v1.0](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-06-20-pdf)
  - 证据类型：项目 runtime 文档与开放格式规范；命名相同不能替代对实际实现类型的检查。
- Transformer Engine 2.21.0 FP8 Current Scaling 使用每 tensor FP32 scale，按 amax、缩放至 FP8 范围、round-to-nearest-even cast 的顺序量化。该 current-scaling recipe 需要两次 tensor read（一遍求 amax，一遍缩放和 cast），因此可作为动态 scale 流量成本的例子；它不等同于 serving KV cache manager。
  - 来源：[Transformer Engine 2.21.0 FP8 Current Scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html)
  - 证据类型：NVIDIA 第一方动态库文档；仅描述 TE 当前 recipe，不证明其他 serving runtime 采用相同 scale 路径。
- AscMLA arXiv v1（2026-11-19）提出 MLA 场景下 K/V 非对称 scale 与流水化 scale 传输。作者报告相对 BF16 少 38.2% cache、相对其 TRT-LLM FP8 和 CAKE NVFP4 MLA 对照分别取得几何平均 1.35× 与 1.26× speedup，并在 Kimi-K2.6 特定最高评估负载下报告 18.8% 端到端吞吐提升。数字绑定论文实现、对照、模型、硬件和负载，是预印本结果，不代表通用 runtime 能力。
  - 来源：[AscMLA: Asymmetric Scaling for Efficient FP4 KV Cache in MLA](https://arxiv.org/abs/2611.26106)（arXiv v1，2026-11-19）
  - 证据类型：原始研究预印本；支持作者方法和实验报告，不提供独立生产验证。


## 23. 第六册第17章 Native INT4 的当前执行路径与教学示例（核对日：2026-11-26）

- TensorRT-LLM 1.2.0 量化文档将 W4A16/W4A8 GPTQ 与 AWQ 列为公开量化路径，并按模型和硬件列出支持矩阵。该表说明该版本文档宣称的覆盖面，不证明任意模型结构、shape 或 engine build 都能命中相同 kernel。
  - 来源：[TensorRT-LLM 1.2.0 Quantization](https://nvidia.github.io/TensorRT-LLM/1.2.0/features/quantization.html)（2026-11-26 访问）
  - 证据类型：第一方版本化 runtime 文档；用于确认配置入口和文档声明的支持矩阵，仍需目标版本启动及 profiler 核对。

- vLLM 当前 stable 量化文档列出 GPTQ/AWQ 等格式与硬件兼容入口，并提醒 quantization method 可被接受但未必在特定设备上有相应 kernel；其兼容表会随版本变化。
  - 来源：[vLLM Quantization](https://docs.vllm.ai/en/stable/features/quantization/)（2026-11-26 访问）
  - 证据类型：第一方滚动更新文档；不替代锁定 release 的模型、shape、batch 和 kernel 验证。

- vLLM 当前 kernel backend 文档把 GPTQ、AWQ、compressed-tensors W4A16/W4A8 等列为 WNA16；backend 可用仍取决于设备、依赖库、矩阵 shape 和 scale layout。auto 模式会挑选能实现该层的 kernel，多数量化类型在启动日志记录所选 kernel；明确 backend 若没有对应量化类型的 kernel，会记警告并继续自动选择，若存在该类型 kernel 但无法服务当前设备/层则启动失败。
  - 来源：[vLLM Kernel Backends](https://docs.vllm.ai/en/latest/features/quantization/kernels/)（2026-11-26 访问；页面标注 2026-11-25）
  - 证据类型：第一方动态工程文档；用于解释 vLLM 当前选择与启动边界，不能泛化为其他 serving runtime 的 fallback 行为。

- torchao 0.17 的 Int4WeightOnlyConfig 只支持 groupwise 配置，列出 group size 256、128、64、32，并区分实现版本与 packing format。该信息可用于讲解 group size 和 packing 属于 artifact ABI 的一部分；它不意味着另一个 runtime 能直接加载相同序列化布局。
  - 来源：[torchao 0.17 Inference Workflow](https://docs.pytorch.org/ao/stable/workflows/inference.html)、[Int4WeightOnlyConfig API](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Int4WeightOnlyConfig.html)（2026-11-26 访问）
  - 证据类型：第一方 API 文档；公开配置和实现字段以该版本为限，具体 kernel 与目标模型仍需运行时确认。

- PyTorch/GemLite/TorchAO/SGLang 工程文章报告 Llama 3.1 8B、8×H100 decode 对照：BF16 torch.compile baseline 在 batch 1 为 131 tokens/s，INT4 weight-only group size 64 为 255 tokens/s；batch 32 为 2799 与 3241 tokens/s。按报告值约为 1.95× 和 1.16×，表明单一 INT4 配置的收益会随 batch 和计算瓶颈变化。
  - 来源：[Accelerating LLM Inference with GemLite, TorchAO and SGLang](https://pytorch.org/blog/accelerating-llm-inference/)（2026-11-26 访问；页面标注 2025-01-21/2025-05-05）
  - 证据类型：第一方工程团队联合实测与复现说明；数值绑定文中模型、H100、软件栈、decode 设置和 baseline，不能作为其他部署的性能承诺。

- GPTQ、AWQ 和 MARLIN 所处层次不同：GPTQ/AWQ 生成低比特权重，MARLIN 研究 W4A16 执行 kernel。方法论文中的困惑度和吞吐数字使用各自的模型、校准集、硬件及 batch，不宜直接横向排名；本章改用“先确认质量问题，再确认运行 kernel”组织选型解释。
  - 来源：[GPTQ](https://arxiv.org/abs/2210.17323)、[AWQ](https://arxiv.org/abs/2306.00978)、[MARLIN](https://arxiv.org/abs/2408.11743)
  - 证据类型：原始研究论文；支持算法/执行机制及作者实验条件，不替代企业业务切片和目标硬件测试。

- 第17章的 400 GiB BF16 权重、15 GiB 量化 metadata、合成质量分和分类器漏判率均为教学假设，不是外部研究事实，也不是生产实测。代码 demo 只做容量与门禁分支静态说明；没有执行模型、CUDA kernel 或真实任务评测。
  - 来源：第六册第17章教学示例及代码。
  - 证据类型：明确标记的合成推演；只能说明计算步骤，读者应替换为目标 manifest、profiler 和同一请求 cohort 的评测数据。

## 24. 第六册第18章 GPT-6.2 Astra API 合同与状态边界（核对日：2026-11-26）

- GPT-6.2 Astra 官方模型页列出 1,050,000 context window、922,000 最大输入、128,000 最大输出；接受文本和图片输入，不支持音频与视频；API 拒绝 `reasoning.effort="none"`。公开的标准短上下文价格为输入 $8/M、缓存读取 $0.40/M、30 分钟缓存写入 $10/M、12 小时缓存写入 $20/M、输出 $40/M。输入超过 272K 时，输入和缓存费率对整次请求翻倍，输出费率为短上下文的 1.5 倍。
  - 来源：[GPT-6.2 Astra Model](https://developers.openai.com/api/docs/models/gpt-6.2-astra)（2026-11-26 访问）
  - 证据类型：第一方动态模型文档；只支持所列 API 合同与核对日期，后续上线需重新确认。
- 当前定价页列出 Batch 为 Standard 的 50%、Fast 为 2 倍；GPT-6.2 Astra 的 Ultrafast 至 2027-02-28（太平洋时间）为 3 倍、2027-03-01 起 6 倍。符合条件的 Astra 后台响应在 2 小时窗口比 Standard 费率低 30%、8 小时窗口低 40%；后台运行会为处理和取回结果临时加密保存响应数据，包括 `store=false` 或 ZDR 场景。GPT-6.2 Astra 不提供 Flex processing。
  - 来源：[API Pricing](https://developers.openai.com/api/docs/pricing)、[Background mode](https://developers.openai.com/api/docs/guides/background)（2026-11-26 访问）
  - 证据类型：第一方动态价格页和 API 运行指南；资格、层级叠加规则和数据处理要求须按实际端点与合同复核。
- Reasoning 指南称在支持的 GPT-6+ 模型 standard 单代理模式中，可用 `configuration_update` 更新 reasoning effort 或输出格式；更新需在回放时保留。`context_management` 自动 compaction 可输出最新更新，显式 `compaction_trigger` 后须补发更新；自动截断和独立 `/responses/compact` 不接受含更新的历史。
  - 来源：[Reasoning models](https://developers.openai.com/api/docs/guides/reasoning)（2026-11-26 访问）
  - 证据类型：第一方动态 API 指南；只支持相应的公开会话协议，不推导其他 endpoint 行为。
- 异步工具调用适用于应用执行的 function/custom tool，不适用于托管内置工具；要求 `task_handle` 在对话内唯一（包括已经完成的任务），并使用原 `call_id` 关联工具结果。Mid-turn steering 可用于 GPT-6 系列的 Responses WebSocket；`response.steer.accepted` 说明输入已排队，无法撤回已发送内容或已开始的工具。等待输入的 steering 通过同连接的 `response.create` 及原 response ID 继续。
  - 来源：[Async tool calling](https://developers.openai.com/api/docs/guides/async-tool-calling)、[Mid-turn steering](https://developers.openai.com/api/docs/guides/steering)（2026-11-26 访问）
  - 证据类型：第一方动态 API 指南；状态事件含义与兼容性须按当前协议处理。
- 独立 compaction 返回的不透明 item 不面向人类解读；`/responses/compact` 返回的完整 context window 应原样用于后续请求。显式触发 compaction 时需重新提供所需的 `additional_tools`。Misalignment monitoring 对使用持久化 reasoning、WebSockets 或 OpenAI compaction 的 Responses 请求具备可阻止后续执行的监控；其他 Responses 请求可发 webhook 告警但不会自动停止，Chat Completions 不受此监控覆盖。流式阻断可能在部分输出送达后发生，应用需停止后续自动动作并检查已产生的外部副作用。
  - 来源：[Compaction](https://developers.openai.com/api/docs/guides/compaction)、[Misalignment monitoring](https://developers.openai.com/api/docs/guides/safety-checks/misalignment-monitoring)（2026-11-26 访问）
  - 证据类型：第一方动态 API 指南；描述平台会话与监控行为，不替代应用的授权、验收和事务恢复。
- 当前价格页公开列出的 Web search 费用为 $10/1,000 次调用，搜索内容 token 按模型费率计；Hosted Shell / Code Interpreter 按容器内存与 20 分钟 session 计费。此价格属于动态产品费率，应将其与自建 executor、验证器、重试和人工处理成本分开记录。
  - 来源：[API Pricing—Tools](https://developers.openai.com/api/docs/pricing)（2026-11-26 访问）
  - 证据类型：第一方动态价格页；示例任务预算若采用合成数值，不应将其误读为该页面的工具报价。
