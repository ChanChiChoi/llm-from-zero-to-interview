# 第二十四册：最小 Serving Engine 与测量口径证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 2–15 章；支持 generate API、请求状态、最小执行路径、采样、KV cache、batching、队列、streaming、HTTP 接口和指标定义。
- 证据边界：本轮查阅官方文档和公开基准工具说明，没有在目标 GPU 上执行代码或 benchmark。教学模拟中的 step、token budget 和 toy 模型只说明状态变化，不代表真实毫秒、吞吐、显存容量或线上 SLO。

## 可支持的正文判断

1. `generate()` 是模型库提供的生成 API，不等于“只支持单请求”的服务接口。Transformers 文档包含 batch 输入、多个生成策略、assistant generation 和 streamer；KV cache 也由生成 API 按所选策略管理。在线 engine 的额外职责是跨请求管理调度、资源准入、取消、流式连接和观测。
2. TTFT、TPOT、ITL 和端到端延迟必须写明观测点与分母。vLLM benchmark 文档按客户端首个流事件定义 TTFT，并区分相邻输出事件间隔 ITL 与按输出 token 数计算的 TPOT；一个流事件若包含多个 token，两个指标不会相同。其他工具对同名指标可能有不同口径。
3. `memory_allocated()` 与 `memory_reserved()` 是不同观测量；缓存分配器保留的内存不等于当前活跃张量占用。报告显存时应注明采样接口、设备和统计时点。
4. NVIDIA GenAI-Perf 文档可用于识别 request latency、TTFT、inter-token latency、输入/输出长度与吞吐等报告项；工具输出本身不替代匹配模型、硬件、负载、并发、缓存状态和客户端测量点的实验设计。

## 来源与用途

| 来源 | 版本/机构 | 支持范围 | 不支持的外推 |
| --- | --- | --- | --- |
| [Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | Hugging Face，main 文档，检索于 2026-12-02 | `generate()` 参数、生成策略、batch 与 streamer API | 不说明多租户在线服务的调度、部署或 SLO |
| [Transformers KV cache strategies](https://huggingface.co/docs/transformers/main/kv_cache) | Hugging Face，main 文档，检索于 2026-12-02 | cache 的复用与策略实例 | main 文档不是固定 release 的接口保证 |
| [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM，latest V1 设计文档 | API server、engine core、worker、scheduler 和 KV 协同实例 | 不代表所有引擎或未来 vLLM 版本的固定进程结构 |
| [vLLM benchmark metrics](https://docs.vllm.ai/en/latest/benchmarking/cli/) | vLLM，latest 文档 | TTFT、ITL、TPOT 的客户端测量口径 | 不保证其他 benchmark 工具使用相同口径 |
| [vLLM metrics design](https://docs.vllm.ai/en/latest/design/metrics/) | vLLM，latest 文档 | 队列、prefill/decode 和运行时观测指标实例 | 指标名、类型和实现随版本改变 |
| [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) | PyTorch stable 文档 | allocated 与 reserved memory 的区别 | 不给出特定 serving engine 的 KV 预算 |
| [NVIDIA GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_benchmark/genai_perf.html) | NVIDIA Triton 文档 | 生成式负载基准报告指标 | 单次工具输出不能构成跨系统性能排名 |

## 未验证事项

- 没有运行本书教学代码，因此不将任何伪代码或示例数字描述为可执行结果。
- 没有真实 GPU、模型权重、稳定到达负载或客户端采样实验；性能结论必须在目标环境重测。
- API、metrics 和 cache 行为需要按具体 Transformers/vLLM release 核实，不从 `main`/`latest` 推断旧版本。

## 2026-12-08 检索补充：从 generate 到 serving engine

### 可支持的事实

1. Transformers 当前主线 Generation 文档仍提供模型生成入口，并将 continuous batching 作为受支持模型可用的 API 能力列出；其 Streamer 文档描述了将解码文本交给调用方迭代读取的方式。因此，正文应按模型、库版本和调用路径描述能力，不能笼统地把 `generate()` 说成只支持单请求或不支持流式/缓存。生成库提供某项能力也不等于它自动承担身份校验、跨请求准入、过载、服务错误语义和线上观测。
2. Transformers v4.57.0 Cache 说明指出，迭代 `forward` 时需要将新 token 与既有 cache 正确衔接，并保持 attention mask、cache position 与已缓存/新输入的位置一致；常规 `generate()` 会处理其中不少步骤。手写生成循环的伪代码须标为教学骨架，不能当作可运行模型接口。
3. Transformers 当前 Streamer 文档把解码后文本放入队列，供调用者迭代读取。模型 token 与用户可见文本片段不是同一概念；生产服务还要自行处理客户端断开、输出缓冲、错误结束和资源清理。
4. vLLM 当前 stable V1 架构文档将 scheduler 描述为统一 token-budget 调度：每轮可考虑运行和等待请求，并列出 cache 不足时释放被暂缓请求 KV 块、之后重新计算的实现行为。vLLM Paged Attention 文档说明当前 cache block table 由 scheduler 的 KV cache manager 建立，同时明确早期文档中的 attention kernel 步骤不再代表当前代码实现。正文只把按块管理和重算作为 vLLM 当前实例，不外推为跨框架规范。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers Generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | Hugging Face Transformers 主线文档，检索于 2026-12-08 | 支持 generation 能力和当前 continuous batching API 的范围；不能据此推断所有模型或部署都有相同能力 |
| [Transformers Cache explanation](https://huggingface.co/docs/transformers/v4.57.0/cache_explanation) | Hugging Face Transformers v4.57.0 | cache 更新、attention mask 和 cache position 的机制；不构成任意模型的通用可运行 forward 示例 |
| [Transformers generation utilities](https://huggingface.co/docs/transformers/main/internal/generation_utils) | Hugging Face Transformers 主线文档，检索于 2026-12-08 | Streamer 的队列和增量文本接口说明；不描述完整在线服务的连接与取消策略 |
| [vLLM V1 Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/) | vLLM stable 文档，检索于 2026-12-08 | 当前 scheduler、token budget 与 cache 资源策略实例；不代表其他引擎或未来版本 |
| [vLLM Paged Attention](https://docs.vllm.ai/en/stable/design/paged_attention/) | vLLM stable 设计文档，检索于 2026-12-08 | 当前 block table 与 cache manager 的关系；页面中的旧 kernel 教学段落已标注为历史实现，不用于描述当前 attention kernel |

### 未验证边界

- 本轮未执行 Transformers、vLLM 或 SGLang 代码，也未在目标 GPU 上测量吞吐、首 token 等待、显存容量或请求公平性。
- 主线和 stable 文档可能随版本变化；接口名和具体调度策略需按项目锁定版本核对。
- 连续批处理、分块 Prefill、取消和 cache 策略的效果取决于请求到达方式、输入/输出长度、模型与硬件；文档事实不证明某策略在特定生产负载下更优。

## 2026-12-08 检索补充：推理请求生命周期

### 可支持的事实

1. Transformers 当前 tokenizer 文档说明，`apply_chat_template` 可按模型对应模板把对话消息整理为模型输入 token；`add_generation_prompt` 是否有效取决于所用 template。正文据此强调应在最终模板化输入上核对 token 数，并按模型、tokenizer 与 template 版本管理输入构造；不把某个模板格式说成通用协议。
2. vLLM stable EngineClient 文档列出 `check_admission`，说明该检查可在响应开始前拒绝超出队列限制的请求；同接口还提供按 request ID 中止请求的异步 `abort` 方法。这是 vLLM API 的当前实例，不能推出所有服务都采用相同接口或取消语义。
3. vLLM stable Production Metrics 将队列等待、Prefill、Decode、TTFT、端到端延迟等作为不同指标记录。指标名称、阶段边界和采集位置属于目标版本实现细节；跨系统比较须确认计时点，不能只凭同名字段比较。
4. vLLM stable Automatic Prefix Caching 文档说明 cache manager 跟踪 request 到 KV blocks 的关系、引用计数和可复用块。请求终止时撤销请求占用，不必然等于立即清除所有物理 KV 块；具体保留和回收由前缀缓存策略决定。
5. OpenTelemetry GenAI 属性文档标出输入消息和输出消息属性可能包含敏感信息（包括个人数据）。正文据此建议默认优先记录 request ID、阶段时间、token 长度、版本和错误类别；如需记录内容，应由数据治理、访问控制和保留策略约束。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers Tokenizer / apply_chat_template](https://huggingface.co/docs/transformers/en/main_classes/tokenizer) | Hugging Face Transformers 当前文档，检索于 2026-12-08 | 消息模板、generation prompt 与 tokenization；不是各模型共享的 chat wire format |
| [vLLM EngineClient protocol](https://docs.vllm.ai/en/stable/api/vllm/engine/protocol/) | vLLM stable API 文档，检索于 2026-12-08 | queue admission check 和按 request ID abort 的实现接口；不代表通用 serving 协议 |
| [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/) | vLLM stable 文档，检索于 2026-12-08 | queue、prefill、decode、TTFT 和 request latency 的观测示例；具体定义随版本核对 |
| [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) | vLLM stable 设计文档，检索于 2026-12-08 | 请求到 KV block 的引用与前缀复用；未用于推断特定服务的缓存命中率或性能收益 |
| [OpenTelemetry GenAI attributes](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/) | OpenTelemetry 当前语义约定文档，检索于 2026-12-08 | GenAI 消息内容可能包含敏感信息的边界提示；不是某个组织的完整日志保留策略 |

## 2026-12-08 检索补充：greedy、temperature、top-k、top-p 与可复现性

### 可支持的事实

1. Transformers 当前 generation 文档区分 `do_sample=False` 的 greedy 路径与 `do_sample=True` 的 multinomial sampling，并把 temperature、top-k、top-p 描述为生成 logits/概率处理参数。参数说明和默认值由模型 generation config 及库版本共同影响；不要把一个 API 的开关语义外推到其他框架。
2. vLLM 当前 stable `SamplingParams` 暴露 temperature、top-k、top-p、seed、logprobs、停止条件和 structured outputs 等请求参数；文档称 temperature 为 0 时走 greedy，top-k 以 0 或 -1 表示不限制候选，top-p 以 1 表示保留全部候选。该口径只支持 vLLM stable 文档所描述的接口，不代表其他框架或后续版本。
3. `torch.multinomial` 对输入每行按权重分布抽索引；权重不必预先和为 1，但必须非负、有限且总和非零；接口支持传入 `torch.Generator`。正文实现先 softmax，使采样权重成为概率。
4. Top-p/nucleus sampling 按概率降序取累计概率达到或超过 `p` 的最小前缀，跨过阈值的 token 必须保留；筛选后概率要在保留集合中重新归一化。top-k 控制数量，top-p 控制累计质量，两者及 temperature 的组合执行顺序会改变实际候选集合。Holtzman 等人的原始论文提供了 nucleus 采样动机和指定实验结果，不证明其对所有任务都提升质量。
5. vLLM 当前 reproducibility 文档说明默认不保证复现；离线模式可选择确定性调度或 batch invariance，在线模式可使用 batch invariance。即便采用这些方式，文档仍将保证限定在相同硬件、相同 vLLM 版本等条件。seed 是控制随机状态的条件之一，不是任意线上环境完全一致的保证。
6. PyTorch 当前数值精度文档指出，不同版本、提交或平台间的浮点结果不保证逐位一致；确定性算法配置本身也不一定足以保证整个应用可复现。此边界不能推导为所有生成服务都必然发生 token 差异。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | Hugging Face 当前主线文档，检索于 2026-12-08 | `do_sample` 对 greedy/multinomial 路径的区分；temperature/top-k/top-p 的参数口径。主线文档可更新，不作固定 release 保证 |
| [Transformers logits processors](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py) | Hugging Face Transformers `main` 源码，检索于 2026-12-08 | 当前 `TopPLogitsWarper` 和 `TopKLogitsWarper` 的 `min_tokens_to_keep` 边界；`main` 可变，不代表所有 release 的实现 |
| [vLLM SamplingParams](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/) | vLLM stable 文档，检索于 2026-12-08 | 当前 sampling 参数、seed 和关闭 top-k/top-p 的接口说明；只支持该文档版本 |
| [vLLM reproducibility](https://docs.vllm.ai/en/stable/usage/reproducibility/) | vLLM stable 文档，检索于 2026-12-08 | 离线/在线复现选项和硬件、版本边界；不是所有 serving engine 的共同行为 |
| [PyTorch `torch.multinomial`](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html) | PyTorch stable 文档，检索于 2026-12-08 | 抽样输入约束、行级抽取和可选 generator；不描述 vLLM 自定义 sampler 实现 |
| [PyTorch Generator](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html) | PyTorch stable 文档，检索于 2026-12-08 | 生成器和随机状态 API；不能保证不同执行路径的随机调用顺序一致 |
| [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) | PyTorch 2.15 文档，检索于 2026-12-08 | 浮点结果跨版本/提交/平台不保证逐位相同；不是对某一模型 token 输出的实测 |
| [PyTorch deterministic algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html) | PyTorch stable 文档，检索于 2026-12-08 | 确定性算子设置的含义和局限；设置本身不保证应用整体复现 |
| [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | Holtzman et al., ICLR 2020 / arXiv:1904.09751 | nucleus sampling 的提出动机及论文中的文本生成实验；结果限于作者测试的模型、数据与评估 |
| [Decoding strategies: LLM and VLM course](https://mseyfi.github.io/llm-vlm/inference/decoding-strategies.html) | 教学页面，检索于 2026-12-08 | 用可视化候选分布、逐步数字和同一筛选链讲解机制；仅用作讲法参考，不支撑框架默认值或普遍质量结论 |

### 教学数据与未验证边界

- 正文中的四个候选概率、温度变换后的近似值、top-k/top-p 过滤结果和随机抽样值均为教学数据，不是从模型运行得到的观测。top-p 实现按 `cumulative_before < top_p` 保留最小前缀，并在最终 softmax 时重新归一化。
- 教学 sampler 输入为 `[batch_size, vocab_size]`，所有行共用标量参数；它不覆盖 penalty、grammar/structured decoding、停止条件、不同请求逐行参数、专用 GPU kernel 或 speculative decoding。
- 本轮未执行 PyTorch 代码，未运行模型或性能测试，也未测量采样策略对输出质量、延迟或成本的影响。代码状态须在正文和 `progress/` 中标为“静态审阅，未运行”。

### 未验证边界

- 未运行目标模型、Transformers、vLLM 或 SGLang 请求；未验证任何接口在本地环境中的实际请求行为。
- 未压测队列上限、取消延迟、stream backpressure 或 cache 回收；文中状态机是教学模型，不是运行时状态枚举。
- 未比较不同 runtime 的 finish reason、超时或客户端断开语义；部署时需核对目标版本的 API 与源码。

## 2026-12-08 检索补充：Prefill、Decode、KV cache 与 streaming

### 可支持的事实

1. Transformers v4.57.0 cache 文档说明 cache 用于保留并复用历史 attention 状态，迭代 `forward` 时要将未缓存输入、cache position 与 attention mask 对齐。它支撑对 KV cache 的基础机制解释，不支撑把伪代码写成跨模型可运行 API。
2. vLLM stable KV cache interface 的 `AttentionSpec` 暴露 `num_kv_heads`、Key/Value head size、dtype、每个存储状态字节数等量；文档中的常规 dense 结构按 KV head 数和 K/V 数据宽度累计 page 大小。正文中的每 token KV 公式是基于常见全注意力结构、每层结构一致、未分片且 K/V 密集存储条件下的推导，不是 vLLM 生产配置公式。Hybrid attention、MLA、量化、TP 分片、对齐和 cache sharing 都会改变真实占用。
3. TNG 2025 年关于并发推理的工程记录将其 Prefill 描述为通常较计算密集、单请求 Decode 通常更受 GPU 内存带宽限制，并说明并发 batch 会改变两阶段的设备利用。该文中的图表和吞吐观察来自指定 Llama 3.1 8B、H100 和输入/输出长度；正文只采用阶段资源倾向并强调依赖工作负载，不复用其收益数字。
4. vLLM 当前 stable V1 架构文档把 waiting/running 请求放在统一 token-budget scheduler 中并说明支持 chunked prefill；Prefill/Decode 是计算工作差异，不要求所有 runtime 使用分离调度器。
5. Transformers Streamer 文档描述了把解码文本交给调用方迭代读取的接口；输出 token、可显示文本和网络事件不是同一个概念。缓冲、取消和客户端错误收尾是 serving 层责任。

### 教学估算的假设

- 估算每 token KV bytes 时，令 `L` 为全注意力层数，`H_KV` 为 KV head 数，`D_K`/`D_V` 为 K/V 每头维度，`B` 为每元素字节数。常规 dense cache 估算为 `L × H_KV × (D_K + D_V) × B`；当 K/V 维度相同时为 `2 × L × H_KV × D × B`。
- 示例取 32 层、8 KV heads、K/V head dimension 128、BF16 每元素 2 bytes、4096 个已缓存 token，得出 512 MiB/请求的理论值。
- 该计算不含 block padding、量化 scale 元数据、混合/滑动注意力、MoE 之外的额外运行状态、TP/CP 分片、prefix reuse、临时张量和 CUDA/运行时工作区；它不能直接推出线上并发数或 GPU 可用容量。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers Cache explanation](https://huggingface.co/docs/transformers/v4.57.0/cache_explanation) | Hugging Face Transformers v4.57.0，检索于 2026-12-08 | cache 更新、mask 与位置边界；不同模型接口可能不同 |
| [vLLM KV cache interface](https://docs.vllm.ai/en/stable/api/vllm/v1/kv_cache_interface/) | vLLM stable API 文档，检索于 2026-12-08 | KV heads、K/V 维度、dtype 和 page 的实现数据；不是跨模型统一显存公式 |
| [Prefill and Decode for Concurrent Requests](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests) | TNG Technology Consulting 工程记录，2025-04-16 | 并发推理阶段解释与指定硬件/模型观察；报告数字不外推 |
| [vLLM V1 Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/) | vLLM stable 文档，检索于 2026-12-08 | 统一调度、token budget 和 chunked prefill 的当前实例 |
| [Transformers generation utilities](https://huggingface.co/docs/transformers/main/internal/generation_utils) | Hugging Face Transformers 主线文档，检索于 2026-12-08 | Streamer 解码文本与迭代输出接口；不描述完整网络 serving 生命周期 |

### 未验证边界

- 未在目标模型或 GPU 上测量 Prefill/Decode 的算力、内存带宽、TPOT、KV bytes 或 streaming 延迟。
- 512 MiB 示例只用于算术推演；任何实际部署容量均需按模型配置和目标 runtime 的逐卡 KV cache 预算核验。
- Prefill/Decode 的瓶颈归类会随硬件、并发和模型结构变化；不从工程博客的单一负载推断普遍性能规律。

## 2026-12-08 检索补充：TTFT、TPOT、吞吐、并发、显存与成本

### 可支持的事实

1. vLLM 当前 benchmark 文档说明其 client-side TTFT 从客户端发送请求到收到首个 streamed output；ITL 是相邻 streamed outputs 的间隔；TPOT 是按请求计算，使用端到端延迟减 TTFT 后除以输出 token 数减一。标准解码时一个输出事件通常对应一个 token，因此 ITL 和 TPOT 可能接近；推测解码一次事件可含多个 token，二者会不同。其他工具对同名指标的计时点和聚合方式可能不同。
2. vLLM 文档区分 benchmark 客户端等待并发槽的 client-side queue time 与服务端 scheduler queue time，并指出开启逐请求服务端指标会产生 CPU 开销，应将其作为诊断运行看待。正文据此要求报告计时位置，且将诊断数据与 headline 性能数字区分。
3. NVIDIA Triton 2600 文档中的 GenAI-Perf 支持以并发请求数或请求速率描述负载，并报告 TTFT、ITL、请求吞吐和输出 token 吞吐等指标。这支持“固定并发”和“固定到达速率”是两种不同的压测提问方式；工具定义不代表跨工具指标统一。
4. Google SRE SLO 章节指出服务指标聚合时要规定窗口、请求范围、采集位置和聚合方式；平均延迟可能掩盖尾部延迟，分位数可用于观察延迟分布。正文据此要求同时报告统计窗口、请求人群、成功/超时处理和样本边界，不将 p99 当作无条件的容量保证。
5. PyTorch stable CUDA 文档区分 tensor-occupied memory（allocated）与 caching allocator 管理的 memory（reserved）；缓存分配器中未被张量使用的内存仍可能在 nvidia-smi 中显示为已占用。PyTorch 内存分析器默认只覆盖由 PyTorch allocator 管理的设备内存，因此不能用单一统计值推断所有运行时分配。

### 教学口径与边界

- 本章用客户端发送、服务端排队/调度/首 token、服务端发送和客户端接收构造排障时间线；它是教学观测模型，不承诺每个 runtime 都有这些相同的打点或阶段名。
- TPOT 公式明确标为 vLLM benchmark 的一种请求级口径。单 token 输出时分母为零，实际工具如何记录需查对应版本；章节不将该公式说成跨工具强制标准。
- 10 请求/秒及输入/输出长度示例只做乘法推演，不作为算力、延迟、容量或 token/s 的实测值。
- 每百万成功输出 token 成本公式是便于说明分摊口径的教学会计指标，不是通用定价规则。外部 API 账单、自建 GPU 成本、成功请求成本和输入/输出 token 成本应按各自业务定义核算。
- 本轮没有在 GPU 或生产服务上跑模型、压测、测显存或验证单位成本；所有优化方向均需在目标模型、版本、硬件和请求分布下验证。

## 2026-12-08 检索补充：最小 tokenizer、model wrapper 与 generate loop

### 可支持的事实

1. Hugging Face Tokenizer 文档说明 tokenizer 将文本编码为 token IDs，可按设置返回 PyTorch tensors；decode 可把 token IDs 转回文本，并可选择移除 special tokens。BOS/EOS 等特殊 token 的处理取决于 tokenizer/model 配置，不能假定不同模型有相同规则。
2. Hugging Face CausalLMOutput 文档将 logits 描述为 softmax 前每个词表 token 的预测分数，形状由 batch、sequence 和 vocabulary 三个维度组成。对单个自回归请求，最后一个位置的 logits 用于选择下一 token。
3. Transformers Generation 文档说明 max_new_tokens 只计新生成 token、不计 prompt，并把 EOS、停止条件和 decoding strategy 纳入生成配置。正文将 EOS 与新 token 上限作为教学 loop 的结束条件；对照高层 generate 时必须匹配生成配置。
4. PyTorch 文档指出 model.eval() 与 inference_mode() 是正交的：eval 切换模块中依赖训练/评估状态的行为；inference mode 禁止 autograd 记录并减少额外跟踪开销，但不会自动调用 eval。
5. minGPT 的 mingpt/model.py 展示了简洁的自回归教学路径：在 eval 模式下反复 forward 序列、取最后位置 logits、选择 token 并追加。它是教学代码样本，不是 Transformers 稳定接口或生产 serving engine 规范。

### 教学代码边界

- 本章代码限定为单条、未 padding 的 decoder-only 请求；不承诺 batch、chat template、KV Cache、流式传输、并发、取消或生产级错误处理。
- wrapper 假设 eos_token_id 为一个整数；多 EOS ID、stop strings、模型上下文限制和聊天模板需要按具体 tokenizer/model 版本处理。
- 为使循环易读，教学代码每轮重新输入完整已生成序列。它有意不使用 KV Cache；每轮依赖模型完整历史，说明重复计算但不声称实际运行时间或通用性能比例。
- 新 token ID 留在模型设备上，最后一次性转 CPU 供 tokenizer decode；循环中的 item() 停止判断仍可能造成同步，不作为高性能实现。
- 组合示例使用小型 GPT-2 checkpoint 作为运行入口。运行需安装匹配版本的 PyTorch/Transformers，并保证模型权重已下载或本地可用；本轮未执行示例。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Tokenizer](https://huggingface.co/docs/transformers/main_classes/tokenizer) | Hugging Face Transformers 当前文档，检索于 2026-12-08 | encode/decode、tensor 输出和 special-token 参数；模型 tokenizer 配置决定具体行为 |
| [Model outputs](https://huggingface.co/docs/transformers/main_classes/output) | Hugging Face Transformers 当前文档，检索于 2026-12-08 | CausalLM logits 的语义和 batch/sequence/vocabulary shape |
| [Generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | Hugging Face Transformers 当前文档，检索于 2026-12-08 | generate API、max_new_tokens、EOS 和 decoding 配置；行为按当前文档与所用模型配置核对 |
| [PyTorch inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html) | PyTorch stable 文档，检索于 2026-12-08 | inference mode 的作用、限制及其不会自动切换 eval 的边界 |
| [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) | PyTorch stable 文档，检索于 2026-12-08 | eval mode 与 grad modes 相互独立的说明 |
| [minGPT generate implementation](https://github.com/karpathy/minGPT/blob/master/mingpt/model.py) | karpathy/minGPT master，检索于 2026-12-08 | 小型 GPT 代码中的无 cache 讲解路径；master 分支可变，仅作实现教学参考，不作为 API 保证 |

### 未验证边界

- 未安装依赖、下载 GPT-2 权重或运行组合代码；没有验证 CPU/GPU 输出、耗时或与 Transformers generate 的逐 token 一致性。
- 当前 Hugging Face main_classes 和 PyTorch stable 文档随版本变化。学习者应按项目锁定版本确认接口。
- 生产聊天请求必须处理模型模板、输入限制、padding/mask、多个停止条件、cache position、超时/取消和多请求状态；不在本章最小代码承诺范围内。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) | vLLM latest 文档，检索于 2026-12-08 | 支持 client TTFT、ITL、TPOT 公式、队列测量点差异及逐请求诊断指标开销；指标定义属于该工具当前版本 |
| [GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2600/user-guide/docs/perf_benchmark/genai-perf-README.html) | NVIDIA Triton Inference Server 2600 文档，检索于 2026-12-08 | 支持按 concurrency/request rate 施加负载及工具报告项；不支持跨工具指标口径等同 |
| [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/) | Google SRE Book | 支持 SLI/SLO 的测量窗口、请求范围、采集位置和分位数解释；未提供 LLM serving 的专用阈值 |
| [CUDA semantics: memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) | PyTorch stable 文档，检索于 2026-12-08 | 支持 allocated/reserved 及缓存内存显示边界；不描述所有 serving runtime 的分配器 |
| [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) | PyTorch stable 文档，检索于 2026-12-08 | 支持 PyTorch 内存分析器的可见范围边界；不保证覆盖第三方 CUDA 分配 |

## 2026-12-08 检索补充：KV Cache 的状态、接口与容量

### 可支持的事实

1. Hugging Face Transformers v4.57.1 cache 文档说明：生成时每层会保留历史 key/value；新输入产生的新 K/V 会并入 cache，当前 query 仍通过 attention 使用历史 K/V。自定义循环要让 `attention_mask` 覆盖历史 cache 与当前输入，并按接口传入 `cache_position`。
2. 同一文档将 `cache_position` 定义为 cache 中 token 的绝对位置；它不会因为 padding 而跳过。`cache_position`、`attention_mask` 与模型的位置编码输入 `position_ids` 有关联，但不能互换。此参数组合和数据形状必须按模型类与 Transformers 版本核对。
3. Transformers v4.57.1 的示例使用 `DynamicCache(config=model.config)`。动态 cache 的简单实现便于展示状态增长，但连续扩容可能涉及张量增长/搬移；文档也提供 static cache 等不同存储策略，性能和兼容性要按目标模型/runtime 评估。
4. 在每层均保存 K/V 的常见 dense attention 中，若各层共享相同 KV head 数、head dimension 和元素字节数，cache 张量字节数可由形状直接估算为 `2 × B × L × T × H_kv × D_h × b`。因子 2 对应 K 和 V；该算术不包括 block padding、量化元数据、临时张量、workspace、模型并行切分或其他非标准 attention 结构，不可直接当作 GPU 可用显存或并发容量。
5. vLLM 当前 KV cache interface 按层规格、KV heads、数据类型及 block 布局管理 cache。PagedAttention 论文描述逻辑 KV blocks 到物理 blocks 的映射与块管理设计；论文中的实验结果只适用于其指定模型、硬件和负载，正文不将其外推为普遍性能承诺。
6. Hugging Face nanoVLM 实现文章和从零构建 inference server 的教学记录展示了把整段 prompt 的 prefill 与单 token decode 分成接口的做法。这些是具体教学实现，不构成任意模型共用的稳定 API。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers Cache explanation](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation) | Hugging Face Transformers v4.57.1，检索于 2026-12-08 | 支持 cache 更新、DynamicCache、attention mask 与 cache position 的版本化说明；模型实现仍需单独核对 |
| [Transformers Cache explanation: cache position](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation#cache-position) | Hugging Face Transformers v4.57.1，检索于 2026-12-08 | 支持绝对 cache position 与 padding 的边界；不等同于所有模型的 position_ids 构造方式 |
| [vLLM KV cache interface](https://docs.vllm.ai/en/stable/api/vllm/v1/kv_cache_interface/) | vLLM stable API 文档，检索于 2026-12-08 | 支持当前引擎按层规格与 block 组织 KV cache 的实现例子；不是跨 runtime 的统一分配接口 |
| [PagedAttention](https://arxiv.org/abs/2309.06180) | Kwon et al., SOSP 2023 | 支持逻辑/物理 KV block 映射及论文设定下的设计实验；性能数值不外推 |
| [KV Cache for LLMs: From Theory to Implementation](https://huggingface.co/blog/kv-cache) | Hugging Face 技术文章，检索于 2026-12-08 | 教学解释 KV cache 与实现状态；代码/API 以文章实现为限 |
| [Inference Server From Scratch, Part 4](https://pbelevich.github.io/2025/09/15/Inference_Server_From_Scratch_-_Part_4.html) | 教学型工程实现记录，2025-09-15 | 展示 prefill/decode 拆分和单步 cache 状态；不是通用模型接口或性能基准 |

### 未验证边界

- 本轮未安装或运行 Transformers 代码，也未下载模型；代码只针对所述 v4.57.1 `DynamicCache` 调用形态做静态审阅。
- 未在 GPU 上测量 cache 分配量、decode 延迟、吞吐或并发容量；显存算例是按张量形状计算的教学估算。
- 未验证 padding、batch、模型分片、量化 cache、滑动窗口 attention 或第三方模型类；读者必须按目标版本检查 forward 参数、位置输入、cache 布局与释放策略。

## 2026-12-08 检索补充：Batched prefill、padding 与请求行映射

### 可支持的事实

1. Transformers v4.57.1 tokenizer 文档支持批量文本编码、`padding=True`、`return_tensors="pt"`、选择 padding side 与返回 attention mask。padding 补齐到共同张量宽度；截断是单独的可选策略，正文因此关闭隐式截断并要求服务明确处理上下文上限。
2. Hugging Face 当前 LLM 教程说明 decoder-only 批量生成应使用 left padding：模型从输入右端继续生成时，右 padding 可能让短请求从 pad 位置预测。若教学代码只做一次 prefill 并显式按 mask gather 最后真实位置，右 padding 可以作为取 logits 的对照；继续 decode 时仍须正确处理逐请求位置和 cache 状态。
3. Transformers v4.57.1 `generation/utils.py` 在模型 forward 接受 `position_ids` 且用户未提供该参数时，根据 `attention_mask.cumsum(-1) - 1` 生成位置编号，并为 padding 位置设置占位值。该行为属于 generation 准备逻辑；自定义 `forward` 必须核对模型签名、位置编码和 `cache_position` 接口，不能假定所有模型自动执行同样处理。
4. Transformers cache 文档描述 cache 按层保存 K/V，Cache 数据包含 batch 维度；对 padding 输入，mask、position 和 cache 行/列必须一同解释。具体 Cache 对象的维度顺序和批量重排方法依模型/runtime 而定。
5. 正文的 padding ratio 由 batch 输入形状推导，只统计矩形输入中的 padding token 槽，不等于 attention FLOPs、延迟或真实 kernel 浪费比例；这些需在目标模型和 attention kernel 上测量。
6. vLLM stable scheduler 文档将 `max_num_batched_tokens` 描述为单轮可处理 token 上限，并说明启用 chunked prefill 时可按剩余预算切分请求。这只是 vLLM 当前配置实例，不代表其他推理引擎的统一参数或调度语义。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers Tokenization utilities](https://huggingface.co/docs/transformers/v4.57.1/en/internal/tokenization_utils) | Hugging Face Transformers v4.57.1，检索于 2026-12-08 | 支持批量编码、padding side、tensor 返回和 mask 参数；tokenizer 与模型配置决定具体特殊 token 行为 |
| [Transformers generation utils, v4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py#L3180-L3192) | Hugging Face Transformers 源码 tag v4.57.1，检索于 2026-12-08 | 支持该版本 generation 中 position_ids 从 mask 派生的实现；不保证自定义 forward 或其他版本同样行为 |
| [Text generation: padding side](https://huggingface.co/docs/transformers/main/llm_tutorial#padding-side) | Hugging Face 当前 LLM 教程主线，检索于 2026-12-08 | 支持 decoder-only 批量 generation 使用 left padding 的教程建议；主线页面可变，模型架构可能有额外约束 |
| [Transformers Cache explanation](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation) | Hugging Face Transformers v4.57.1，检索于 2026-12-08 | 支持逐层 cache、mask/cache-position 要求与 Cache 对象语义；不作为所有模型的相同布局承诺 |
| [Transformers attention interface](https://huggingface.co/docs/transformers/main/attention_interface) | Hugging Face 当前 attention interface 文档，检索于 2026-12-08 | 支持模型 causal mask 与外部 padding mask 的组合接口；主线 API 可能变化 |
| [vLLM scheduler](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/) | vLLM stable 文档，检索于 2026-12-08 | 支持当前 `max_num_batched_tokens` 与 chunked prefill 配置说明；不外推为通用 serving 参数 |

### 未验证边界

- 未在目标模型上运行左/右 padding forward、对照 `generate()` logits 或验证 cache 行重排；章节示例均为静态审阅，未执行。
- 未测量不同 padding ratio、长度分桶、batch size 或 chunked prefill 对吞吐、TTFT、TPOT、GPU 利用率和显存的影响；正文不承诺性能提升数字。
- 未验证 EOS/pad 共用 token ID 在所有 tokenizer/model 中的边界行为；示例要求使用 tokenizer 返回的显式 `attention_mask`。
- 未验证多卡、量化、混合 attention、状态空间模型、多模态输入、动态请求增删或异构采样参数；这些能力需按目标引擎实现复核。

## 2026-12-08 检索补充：固定 batch decode、cache 行选择与请求调度

### 可支持的事实

1. Transformers v4.57.1 cache 文档要求自定义 decode forward 的 `attention_mask` 覆盖历史 cache 与当前输入，并传入有效 `cache_position`。每层 cache 具有 batch 维；典型 `DynamicCache` layer 形状为 `[batch_size, heads, seq_len, head_dim]`，具体模型可能使用其他结构。
2. 同一版本的 cache 文档将 `cache_position` 描述为 cache 序列中的写入位置，与 padding/batch 的有效 token 位置区别开。对于本章的矩形左 padding batch，cache 物理列位置共享；每请求的 `position_ids` 则应根据各行有效 token mask/模型实现处理。具体模型 forward 是否接收显式 `position_ids` 仍要查模型实现。
3. Transformers v4.57.1 `Cache` API 提供 `batch_select_indices(indices)`，用于选择 cache batch 行；DynamicLayer 对 K/V tensor 按第 0 维选行，Cache 对象将该操作应用到各层。旧版 tuple cache、static/sliding/hybrid cache 以及第三方 runtime 的语义不能只凭此接口外推。
4. vLLM 当前架构说明 scheduler 每个 iteration 决定 waiting/running 请求的执行，并按 token budget 安排 prefill/decode 进度；KV cache 由 engine 管理。这个例子支持“固定教学 batch 不等于生产 continuous batching”，不能用于概括其他 engine 的所有调度策略。
5. 固定 batch 的 active 行数和额外行数是结构性计数，不等于 FLOPs、GPU 时间、TPOT 或吞吐差。压缩 cache batch 行会产生状态选择/搬运，是否值得需要在目标 cache 类型、active 比例和硬件上实测。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers Cache explanation](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation) | Hugging Face Transformers v4.57.1，检索于 2026-12-08 | 支持每步 cache 更新、mask 长度、cache position 与 batch 维语义；不代表任意模型使用相同 forward 参数 |
| [Transformers generation utilities](https://huggingface.co/docs/transformers/v4.57.1/en/internal/generation_utils) | Hugging Face Transformers v4.57.1，检索于 2026-12-08 | 支持 `DynamicCache`、Cache layer shape 与 batch 选择 API 文档；具体 Cache 子类能力有差异 |
| [Transformers cache_utils.py, v4.57.1](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/cache_utils.py#L3478-L3484) | Hugging Face Transformers 源码 tag v4.57.1，检索于 2026-12-08 | 支持 `Cache.batch_select_indices` 对各层执行行选择的实现；仅限该 API 实现 |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM latest 文档，检索于 2026-12-08 | 支持当前 vLLM scheduler、waiting/running 请求、token budget 和 KV cache 管理的架构示例；latest 文档会更新 |

### 未验证边界

- 未运行本章固定 batch decode 代码，也未核验目标模型对 padding cache、position IDs、dummy rows 和 cache position 的实际行为。
- 未比较 finished 行保留、mask 占位和 cache batch 压缩的速度、显存或随机采样复现效果；文中不提供性能比值。
- 未覆盖多请求加入/移除、异步调度、stop strings、取消、beam search、不同 runtime cache block、分布式 cache 或多模态/混合 attention 输入。

## 2026-12-08 检索补充：请求队列、迭代级调度与准入取舍

### 研究问题与检索范围

- 读者目标：理解一次请求从 waiting queue 到 prefill、decode、完成通知和 cache 资源释放的状态变化；能够解释调度预算、优先级与失败边界。
- 范围：单设备教学 scheduler 与当前公开 LLM serving 调度实例；不推断所有引擎采用同一实现，也不引入 benchmark 收益数字。
- 检索日期：2026-12-08。
- 检索词：`LLM iteration-level scheduling Orca OSDI`、`vLLM V1 scheduler token budget waiting running KV cache`、`vLLM chunked prefill scheduling tradeoff`、`LLM serving request lifecycle queue prefill decode course notes`。
- 来源筛选：优先读取 USENIX 论文页和 vLLM 官方 stable 文档；用公开课程讲义检查请求生命周期的教学组织。没有将搜索摘要或性能数字作为跨系统结论。

### 可支持的事实

1. Orca 论文提出 iteration-level scheduling：scheduler 以模型迭代为决策粒度，只运行当前 batch 的一个迭代，使完成请求可以更早退出、新到请求不必等待整批任务全部结束。论文报告的性能数字属于其模型、硬件、基线和负载设置，本记录不将其外推为通用收益。
2. vLLM 当前 stable V1 架构文档描述 token-budget scheduler：每轮在 waiting 和 running 请求之间分配工作，追踪已计算 token；文档还描述 KV cache 空间不足时的抢占、释放 cache blocks、将请求送回等待队列以及重新计算进度。这是 vLLM 当前公开实现说明，不等同于所有 LLM engine 的统一调度算法。
3. vLLM scheduler API 当前公开多个不同约束字段，包括活动序列数、每轮 batched-token 预算、队列请求数/ token 限制及调度 token 上限。字段与默认值随版本变化，不能把教学代码中的 `max_running_requests` 或其预算代理映射成某个固定 CLI 参数。
4. vLLM 当前调优文档讨论 chunked prefill：长 prompt 可切成小块并纳入多轮调度；相关配置会影响 prefill 与 decode 的工作编排。文档所述行为应绑定当前版本和配置，不支持“chunked prefill 对所有负载一定更快”的结论。
5. LLM/VLM 课程讲义以单个请求的 tokenization、排队、调度、prefill、decode、反解码和流式返回组织内容，并区分 engine 与 API 时间点，可作为教学路线材料；其中性能估算、产品架构和运行时细节不作为本研究的通用事实依据。
6. 本章固定 group 的教学预算按 dense 左填充 prefill 的 `batch_size × padded_prompt_len` 计，decode 按固定 group 行数计。它仅用于贯穿示例中的准入推演；不同于 vLLM 实际调度 token 账本，不等价于 FLOPs、延迟或显存安全上限。
7. 预算示例和队列生命周期为教学追踪，不是本地运行观察。代码未执行模型或 benchmark；没有对 decode-first/prefill-first 的延迟或吞吐效果给出实测主张。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) | Yu et al., USENIX OSDI 2022 | 支持 autoregressive iteration 与 iteration-level scheduling 的论文摘要；论文性能数字只适用于其报告的实验条件 |
| [vLLM V1 Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/) | vLLM stable 文档，检索于 2026-12-08 | 支持当前 V1 scheduler、waiting/running 预算分配、调度策略及 KV cache 抢占示例；稳定文档会随 release 更新 |
| [vLLM scheduler API](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/) | vLLM stable API 文档，检索于 2026-12-08 | 支持当前 scheduler 配置字段及其说明；不构成其他 runtime 的参数映射 |
| [vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) | vLLM stable 文档，检索于 2026-12-08 | 支持当前 chunked prefill 与调优入口；不支持跨任务的速度收益保证 |
| [The serving stack and the life of a request](https://mseyfi.github.io/llm-vlm/inference/the-serving-stack-and-the-life-of.html) | LLM & VLM 课程公开讲义，检索于 2026-12-08 | 用于核对请求生命周期与分层讲解路线；不是框架 API 规范或普遍性能证据 |

### 未验证边界

- 未运行教学 scheduler、Transformers 模型或 vLLM；代码只有静态审阅，未验证目标模型对 `DynamicCache`、padding dummy row 与逐请求采样参数的行为。
- 未测试 decode-first、prefill-first、FIFO、长度分桶、aging 或 chunked prefill 对 TTFT、TPOT、吞吐、队列尾延迟和显存的影响。
- 未实现或验证 cache 行压缩、block 分配与释放、抢占恢复、异步调度、请求取消、失败隔离、超时、租户配额和多 worker 执行。
- `time.monotonic()` 示例的 `arrival_at` 在 engine queue 入队点，`first_token_at` 在 engine 采样完成点；未覆盖 HTTP、tokenization、detokenization、流式网络和客户端接收时延。

## 2026-12-08 检索补充：token streaming、SSE、取消与 backpressure

### 研究问题与检索范围

- 读者目标：沿一条生成请求解释 token ID 如何变成可显示文本、事件如何经过队列和 HTTP/SSE 到达客户端，以及断连/慢消费怎样回传到 engine。
- 范围：内部 event 接口、增量 detokenization、SSE framing、bounded queue、客户端取消；不实现完整 HTTP server，也不将某家 API schema 当成通用协议。
- 检索日期：2026-12-08。
- 检索词：`Transformers TextIteratorStreamer printable text queue`、`OpenAI streaming responses semantic events SSE`、`WHATWG server sent events blank line UTF-8`、`Python Queue maxsize put blocking Full`、`vLLM client disconnect generator abort request`、`production SSE proxy buffering slow consumer cancellation incident`。
- 来源筛选：用官方库/API/标准文档核对接口行为；并行检索工程复盘和公开课程讲义，工程案例只支持其明确报告的环境和现象。

### 可支持的事实

1. Hugging Face Transformers 当前文档说明 `TextIteratorStreamer` 把“print-ready text”放进 queue，供下游迭代读取；`AsyncTextIteratorStreamer` 提供异步迭代形式。文档提示 streamer API 仍可能演进，因此正文以机制为主，目标版本接口需复核。
2. OpenAI 当前 Responses API 将 streaming 表示为 typed semantic events；文本增量与 response 完成有不同事件类型。Chat Completions streaming 使用 chunk/delta 结构。它们是产品 API 的协议实例，不是 SSE 标准规定的通用事件 schema。
3. WHATWG HTML standard 规定 SSE 为 UTF-8 event stream；`data:`、`event:` 字段组成文本事件，事件以空行完成 dispatch。此规范定义 framing，不定义 LLM token、usage 或 finish reason。
4. Python `queue.Queue(maxsize)` 提供线程间同步；达到正数容量后，阻塞 `put` 会等待空间；`maxsize <= 0` 表示无界。并发使用中不应把 `full()` 检查再 `put()` 当作原子操作。
5. vLLM v0.18.1 `AsyncLLM` 文档展示单请求异步输出队列；生成 async generator 遇到 `CancelledError` 或 `GeneratorExit` 时调用 `abort`。vLLM v0.21.0 API 工具文档展示并行监听 HTTP disconnect 并取消 handler task 的 helper。二者支持“取消必须从 HTTP task 传到 engine request”的实现例子，接口属于指定版本。
6. Fireworks 工程文章报告其一个约 200 条并发 SSE stream 的 chat 系统出现代理 idle timeout：model 仍在运行但用户流关闭；文章称通过 keepalive、调整读超时和观察断连后取消底层生成来处理。这是单个系统的工程复盘，不支持对所有代理、框架或负载的普遍结论。
7. LLM/VLM serving 课程讲义将请求拆成 tokenization、queue、schedule、prefill、decode、detokenize 和 stream，并通过字节拆分例说明单 token 解码可能没有可显示字符；它用于讲解路线和示例，不作为任何 tokenizer/服务版本的规范。
8. 本章 `FullDecodeDiffer` 要求新解码结果以已提交文本为前缀；这只是教学版 append-only 假设。不同 tokenizer 的稳定文本策略需要核对并用真实生成轨迹验证。stop-string buffer 是按 Python Unicode 字符串精确匹配的示意，不覆盖归一化、tokenizer 内部 byte fallback 或所有 API stop 语义。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [Transformers generation streamers](https://huggingface.co/docs/transformers/main/internal/generation_utils#streamers) | Hugging Face Transformers 当前 main 文档，检索于 2026-12-08 | 支持 `TextIteratorStreamer` / async streamer 的 queue、print-ready text 接口说明；API 文档注明可能变化 |
| [OpenAI Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses) | OpenAI 当前 API 文档，检索于 2026-12-08 | 支持 Responses typed semantic events 与 Chat Completions `delta` 的 API 实例；不定义通用 SSE application schema |
| [WHATWG Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html) | WHATWG HTML Living Standard，页面标注更新于 2026-12-07，检索于 2026-12-08 | 支持 UTF-8 SSE framing、事件类型与 `data` 字段；不定义 LLM 事件语义 |
| [Python `queue` module](https://docs.python.org/3/library/queue.html) | Python 3.15.2 文档，检索于 2026-12-08 | 支持 `Queue(maxsize)`、满队列阻塞和 `Full` 异常；不替代 async framework queue 行为 |
| [vLLM v0.18.1 AsyncLLM](https://docs.vllm.ai/en/v0.18.1/api/vllm/v1/engine/async_llm/) | vLLM v0.18.1 API 文档，检索于 2026-12-08 | 支持每请求 async output stream 和取消/生成器退出时 `abort` 的版本实现示例 |
| [vLLM v0.21.0 disconnect helper](https://docs.vllm.ai/en/v0.21.0/api/vllm/entrypoints/utils/) | vLLM v0.21.0 API 文档，检索于 2026-12-08 | 支持 HTTP disconnect 监听和 handler task cancellation helper；仅适用于该版本 API entrypoint |
| [Streaming Responses at Scale: SSE in Production](https://gofireworks.org/blog/streaming-responses-at-scale-sse-production) | Arjun Sharma, Fireworks AI, 2025-08-29 | 支持文章作者报告的 proxy buffering、idle timeout、断连与 backpressure 工程现象；不是独立复现实验或跨产品默认值说明 |
| [The serving stack and the life of a request](https://mseyfi.github.io/llm-vlm/inference/the-serving-stack-and-the-life-of.html) | LLM & VLM course 公开讲义，检索于 2026-12-08 | 用于请求生命周期、增量 detokenization 与取消传播的教学路线；其中性能估算不作为普遍实测事实 |

### 未验证边界

- 未运行本章 tokenizer、streamer、bounded queue、stop-buffer 或 cancellation 代码；未验证任何模型的真实 token-to-text 增量轨迹。
- 未运行 FastAPI/Starlette、SSE client、Nginx、ingress 或 cloud proxy；没有验证 flush、keepalive、idle timeout、HTTP/2 flow control 或 disconnect 的端到端行为。
- 未测量不同 event 粒度、合并策略、队列大小、慢客户端读取速度对 CPU、内存、TTFT、event gap、TPOT 或吞吐的影响。
- Fireworks 案例及公开课程说明保留其报告范围；不据此推断其他系统存在同一 proxy 默认值、事故发生率或解决效果。

## 2026-12-08 检索补充：HTTP API、engine bridge、SSE 响应与过载语义

### 研究问题与检索范围

- 读者目标：能从 HTTP body 一路追踪到内部 RequestState、engine 所有者、JSON/SSE 响应，并解释 body 限制、并发、超时、断连和过载的边界。
- 范围：FastAPI/Pydantic 请求体、Starlette 流式响应和断连观测、Python 同步/异步队列与 Future、HTTP 503/429 语义、OpenAI Responses 流式事件例子。
- 检索日期：2026-12-08。
- 检索词：`FastAPI request body Pydantic validation`、`Starlette StreamingResponse Request is_disconnected`、`ASGI http.disconnect send closed connection`、`Python queue Queue asyncio Queue thread safe`、`RFC 9110 503 temporary overload`、`RFC 6585 429 rate limiting`、`OpenAI streaming Responses semantic events`。
- 来源筛选：以框架官方文档、Python 官方文档、IETF RFC 与产品 API 文档核对外部事实；单线程 engine owner、Future 与有界准入是本章教学结构的设计选择，不声称为 FastAPI 默认架构或生产服务统一方案。

### 可支持的事实

1. FastAPI 文档说明 Pydantic 模型参数可作为 request body；框架读取 JSON、执行类型转换和校验，并把模型 schema 纳入 OpenAPI。`Field` 可为模型字段声明约束；这类字段校验不自动限制整个传输 body 的字节数。
2. Starlette 的 `StreamingResponse` 接受异步生成器或普通迭代器并逐段发送响应体。Starlette Request 文档提供 `request.is_disconnected()`，用于需要识别客户端断开的场景。ASGI HTTP 规范定义 `http.disconnect` 接收事件，并说明对已关闭连接发送可能产生 server-specific `OSError`；具体观察时点与框架/ASGI server 版本有关。
3. Python 标准 `queue.Queue` 是同步线程间队列；`asyncio.Queue` 文档明确说明该队列不是线程安全对象，适合事件循环内协程间使用。两类队列不能仅因都叫 Queue 就跨线程互换。
4. Python `concurrent.futures.Future` 文档定义完成、结果、异常与超时等待等接口。本章用它作为同步 engine 线程向 asyncio handler 交接请求完成结果的教学选择；它不替代请求取消协议，HTTP timeout 后仍需显式发取消信号。
5. RFC 9110 将 503 定义为服务暂时无法处理请求，可由临时过载或维护导致，并允许在合适时提供 `Retry-After`。RFC 6585 将 429 定义为请求方在一定时间内发出过多请求，即 rate limiting。将全局 engine 容量不足映射到 503、将用户/租户速率配额映射到 429，是正文的 API 设计建议；具体服务应固定自己的状态码和重试契约。
6. OpenAI 当前 Responses streaming 文档使用预定义类型的语义事件；本章据此说明“同为 SSE 不表示 JSON 事件 schema 兼容”，不将该产品协议推断成通用标准。
7. 本章的 engine owner thread、有限未完成请求 semaphore、线程安全提交队列、completion Future 和 per-request event queue 是对前面 MiniEngine 同步接口的教学适配。多个 Web worker 进程拥有独立进程内对象这一点意味着本章 Queue/Future 不会自动跨进程共享；实际进程拓扑、模型副本和 GPU 所有权仍需按目标部署设计。
8. 响应断连在生成器 `finally` 中转为 `cancel_requested`，随后由 engine 在安全调度边界处理，是 API 与 engine 的职责边界示例。它不证明特定 Starlette/ASGI server 组合一定在固定延迟内关闭 generator；需要在目标部署版本和代理链上验证。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [FastAPI Request Body](https://fastapi.tiangolo.com/tutorial/body/) | FastAPI 当前官方文档，检索于 2026-12-08 | 支持 Pydantic request body 的解析、校验和 schema 行为；不说明模型上下文或传输 body 字节上限 |
| [FastAPI Body Fields](https://fastapi.tiangolo.com/tutorial/body-fields/) | FastAPI 当前官方文档，检索于 2026-12-08 | 支持用 Pydantic `Field` 声明字段级验证与元信息 |
| [Starlette Responses](https://www.starlette.io/responses/#streamingresponse) | Starlette 当前官方文档，检索于 2026-12-08 | 支持 `StreamingResponse` 接收 async generator 或普通 iterator 并流式发送 |
| [Starlette Requests](https://www.starlette.io/requests/) | Starlette 当前官方文档，检索于 2026-12-08 | 支持 `Request.is_disconnected()` 接口；不保证所有 server/版本中的断连观测时延 |
| [ASGI HTTP specification](https://asgi.readthedocs.io/en/stable/specs/www.html) | ASGI HTTP 规范，检索于 2026-12-08 | 支持 `http.disconnect` 事件和关闭连接后的 send 行为边界 |
| [Python `queue`](https://docs.python.org/3/library/queue.html) | Python 当前文档，检索于 2026-12-08 | 支持同步队列的线程安全语义及有界队列行为 |
| [Python `asyncio.Queue`](https://docs.python.org/3/library/asyncio-queue.html) | Python 当前文档，检索于 2026-12-08 | 支持 asyncio 队列不是线程安全对象的说明 |
| [Python `concurrent.futures`](https://docs.python.org/3/library/concurrent.futures.html) | Python 当前文档，检索于 2026-12-08 | 支持 Future 的结果、异常和等待接口；本章跨线程 bridge 是教学设计 |
| [RFC 9110 §15.6.4](https://www.rfc-editor.org/rfc/rfc9110.html#name-503-service-unavailable) | IETF HTTP Semantics, 2022 | 支持 503 临时不可用/过载及可选 Retry-After 语义 |
| [RFC 6585 §4](https://www.rfc-editor.org/rfc/rfc6585.html#section-4) | IETF, 2012 | 支持 429 rate limiting 语义 |
| [OpenAI Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses) | OpenAI 当前 API 文档，检索于 2026-12-08 | 支持 Responses streaming 使用 typed semantic events 的产品接口实例；不定义通用 SSE schema |

### 未验证边界

- 未运行 FastAPI、Starlette、ASGI server、反向代理或客户端；未验证目标版本断连关闭 generator 的具体行为、SSE flush、缓冲和心跳策略。
- 未运行 EngineBridge、MiniEngine 或模型，也未检查代码示例在目标依赖版本下的类型、线程退出和 GPU 故障恢复行为；章节代码为静态教学骨架。
- 未验证 tokenizer 在 API 编码与 engine 增量解码并发调用时是否线程安全；服务需按所选 tokenizer 包装器确认并配置串行化或独立实例。
- 未实现/验证 body 字节限制中间件、认证、限流、分租户配额、全局 token/cache 准入、进程间通信、model worker 重启、优雅停机和请求状态持久化。
- 章节未给队列容量、重试等待、timeout 或 SSE polling interval 提供生产推荐值；这些值必须由目标负载、延迟目标、模型上下文、设备资源和代理配置决定。

## 2026-12-08 检索补充：LLM serving 指标、workload 与显存观测

### 研究问题与检索范围

- 读者目标：能为一个在线生成服务定义客户端与 engine 的测量点，选择并解释 TTFT/TPOT/ITL/吞吐/队列/KV cache/GPU memory 指标，并设计可复现的请求负载。
- 范围：vLLM metrics、NVIDIA GenAI-Perf/AIPerf 的测量字段与负载入口、MLPerf Server 到达场景、PyTorch allocator/CUDA timing、Transformers Cache 张量布局。
- 检索日期：2026-12-08。
- 检索词：`vLLM latest metrics TTFT TPOT inter token latency queue time KV cache usage`、`NVIDIA GenAI-Perf metric definitions output token throughput request throughput`、`NVIDIA Triton genai-perf deprecated AIPerf`、`MLPerf inference server Poisson query generation`、`PyTorch allocated reserved asynchronous timing CUDA events`、`Transformers v5 cache tensor shape`。
- 来源筛选：以运行时、GPU 框架、benchmark、标准组织与 Transformers 官方文档核对具体定义；数值例子仅用于推导 KV cache 粗估，不是性能测量或显存安全保证。

### 可支持的事实

1. vLLM 当前 metrics 文档列出 TTFT、per-request TPOT、ITL、request queue/prefill/decode 时间、waiting/running 请求数、prompt/generation token 直方图和 KV cache usage。其文档明确说明 ITL 是相邻 streamed outputs 的间隔；request TPOT 以每请求方式计算；当一个流式输出批次含多个 token 或聚合权重不同时二者会不同。该定义绑定检索时的 vLLM 文档版本。
2. NVIDIA GenAI-Perf 文档把 TTFT 定义为 request sent 到 first response received，把 request latency 定义为 sent 到 final response received，并分别报告 benchmark 输出 token 总数/benchmark duration 与 final response 数/benchmark duration。其每用户 output token rate、ITL 等属于工具具体定义，不能与其他工具同名字段自动等同。
3. NVIDIA Triton Perf Analyzer 文档提示 GenAI-Perf 正在弃用并指向 AIPerf。AIPerf 官方项目资料列出 concurrency、request-rate、trace replay、warmup 等模式/功能。工具迁移和接口可能继续变化，正文以指标和 workload 原则为主，不把某个 CLI 当成稳定唯一入口。
4. 当前 MLPerf Inference rules 的 Server 场景通过 Poisson 分布生成 query；该规则展示 benchmark 场景会固定到达模式，但不代表所有在线业务应模拟 Poisson 流量。
5. PyTorch CUDA 文档把 `memory_allocated()` / `max_memory_allocated()` 描述为张量当前/峰值占用，把 `memory_reserved()` / `max_memory_reserved()` 描述为 caching allocator 当前/峰值管理量；缓存中未活跃的块仍可能在设备工具里显示为使用。PyTorch memory profiler 默认只看到由 PyTorch allocator 管理的分配，外部 CUDA/C++ 分配可能不在其中。
6. PyTorch CUDA operations 默认可能异步排队。精确测 GPU 运算时需要适当同步或使用 CUDA events；这不同于客户端端到端延迟，且在每个 token 插入同步会改变被测运行节奏。
7. Python `time.monotonic()` 的绝对参考起点未定义、不会被系统时钟校时影响，适合计算持续时间；`monotonic_ns()` 可返回纳秒整数。压测客户端可在本地时钟测客户端 TTFT，engine 在自己的时钟测阶段时间；不能直接相减不同主机的 monotonic 绝对时间值。
8. Transformers v5.15.1 Cache 文档说明常见 cache 按层保存 key/value 张量，形状含 batch、head、sequence 和 head dimension；其文档同时列出 dynamic、static、sliding-window 等 Cache 行为差异。正文的 KV 粗估按标准稠密 K/V 向量推导；并行切分、block rounding、prefix sharing、窗口缓存、cache dtype 和运行时实现会改变实际显存。
9. 本章 KV 演算采用 `2 × 层数 × KV heads × head_dim × 每元素字节数 × 缓存 token 位置数`，前提是标准 K/V 各一份且示例布局按单卡直接计数。512 MiB 样例只验证该组整数的单位换算，不是某个真实模型运行或容纳并发数的预测。
10. request-level latencies 应从明确的请求样本计算；事件间隔是另一组粒度。报告需包含工作负载、输入/输出长度、到达/并发模式、测量窗口、软件硬件和错误样本，否则不同运行结果不可直接比较。分位数算法与样本集合也必须明确。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/) | vLLM 当前 `latest` 文档，检索于 2026-12-08 | 支持 TTFT、TPOT、ITL、queue、prefill/decode、request count、KV cache usage 的字段示例及 ITL/TPOT 区别；文档随 release 变化 |
| [NVIDIA GenAI-Perf metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) | NVIDIA Triton 当前用户指南，检索于 2026-12-08 | 支持 client-side TTFT/E2E、ITL、request/output throughput 的工具口径；并非其他工具的统一标准 |
| [NVIDIA Perf Analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2680/user-guide/docs/perf_analyzer/README.html) | NVIDIA Triton 文档，归档版本 2.68.0，检索于 2026-12-08 | 支持 GenAI-Perf 弃用并迁移到 AIPerf 的维护提示；该提示绑定检索时文档版本 |
| [AIPerf repository](https://github.com/ai-dynamo/aiperf) | NVIDIA AI-Dynamo 组织公开仓库，主分支，检索于 2026-12-08 | 支持当前工具定位、指标报告、并发/request-rate/trace/warmup 等功能描述；主分支文档会更新 |
| [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | MLCommons 当前公开规则仓库 master，检索于 2026-12-08 | 支持 benchmark Server scenario 使用 Poisson query arrival、workload 与 system/software 信息需绑定报告；不同模型/类别门限各不相同 |
| [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) | PyTorch stable 文档，页面标记更新于 2026-09-05，检索于 2026-12-08 | 支持异步 CUDA 执行、同步/CUDA event 计时方式、allocator 说明 |
| [PyTorch Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) | PyTorch 2.15 文档，检索于 2026-12-08 | 支持 allocator snapshot 和 memory profiler 对外部 CUDA 分配的可见边界 |
| [Python `time`](https://docs.python.org/3/library/time.html) | Python 当前 3.15 文档，检索于 2026-12-08 | 支持 monotonic/perf counter 语义与纳秒接口；具体项目 Python 版本需核对 |
| [Transformers Cache explanation](https://huggingface.co/docs/transformers/v5.15.1/cache_explanation) | Hugging Face Transformers v5.15.1，检索于 2026-12-08 | 支持 Cache K/V 的常见层级张量形状与不同 cache layer 类型；不覆盖所有 serving runtime 的物理 cache layout |

### 未验证边界

- 未执行本章计时、分位数、吞吐或 KV 估算脚本；没有在本地 MiniEngine、GPU、PyTorch、vLLM、Triton 或 AIPerf 环境产生观测值。
- 未确认目标运行时的 `first_token_at`、TPOT、ITL、usage、queue 和 KV cache 指标与本章示例在具体版本下完全同义；实现时需按版本文档核对。
- 未验证不同 tokenizer 的 token 计数、工具事件切分、SSE flush、代理缓冲、benchmark client 连接复用和测量边界。
- 未实测长上下文、prefix cache、tensor parallel、KV cache block round-up、sliding-window、非 PyTorch allocator 或 OOM 对显存曲线的影响。
- MLPerf 与 NVIDIA 工具的 workload/统计规则只作为公开实例；文中没有外推其 SLO、时长、请求分布或工具结果作为行业默认值。
