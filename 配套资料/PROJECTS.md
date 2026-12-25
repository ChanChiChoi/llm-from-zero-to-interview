# 项目路线

## Gemini 4 Argon 模型卡架构证据审读

围绕 Google DeepMind 模型卡与 Google Cloud 当前文档建立披露矩阵：分别记录架构类别、输入输出模态、上下文窗口、长解码接口、GraphWalks 评测和训练元数据；对每条信息写清来源、可支持的最窄结论及未知项。无需下载模型权重或调用 API；不把产品合同、评测结果和训练环境转写成内部结构。

## GPT-6.1 Sol 长任务回放审计

构建不调用真实 API 的协议 toy：固定 model/effort/mode，分别模拟 `current_turn`/`all_turns`、opaque reasoning、server-side compaction item、stateless input-array 和 `previous_response_id` chaining。输出 replay manifest、tool receipt、verifier receipt 和成本账本；结果标记为 `local_protocol_toy`，不声称模型或生产 endpoint 验收。

## 当前状态

前 24 本主书正文第一版已完成，第三册已完成项目作品集和多模态实战；第二十五册正在推进，已完成前四章、固定数据审计、首轮基线、主要错分分析和人工复核路由合同，新增项目见下文。本文件用于把可写进简历的项目统一整理成路线、产出物和面试表达，并继续补齐 Agent Harness、工具协议生态、AI Infra 和推理框架方向的项目任务。

## 项目 1：miniGPT from scratch

第三册[第十五章作品集实战](../book-03-practical-handbook/chapters/15-作品集实战.md)帮助把下列项目整理成有边界的交付证据；实际模型实现和机制分别回到第三至十章。只运行合成数据脚本时，成果应表述为数据契约或指标验证；真实训练、部署或能力提升必须另附模型、数据、版本和运行证据。项目材料和简历表达见该章 15.2、15.5—15.7 节。

目标：从零实现 decoder-only Transformer，并完成小语料自回归语言建模实验。

简历表达：基于 PyTorch 实现 miniGPT，包括 tokenizer、tensor shape / dtype / device / stride 审计、autograd / backward / zero_grad / detach / no_grad 审计、nn.Module / Parameter / buffer / state_dict / train-eval / save-load 审计、Dataset / DataLoader / collate_fn / sampler / padding waste 审计、训练循环 / 梯度累积 / 梯度裁剪 / scheduler / eval / checkpoint resume 审计、mixed precision / autocast / GradScaler / activation checkpointing / OOM audit 审计、DDP rank / world size / all-reduce / DistributedSampler / global batch / no_sync / rank 0 checkpoint 审计、debug/profiling metadata / finite / hook / grad norm / timing / profiler 审计、causal attention、Transformer block、验证 loss、perplexity、序列 log probability 和采样生成，并分析重复生成、过拟合、概率高不等于事实正确、上下文长度限制、分布式训练同步风险和性能瓶颈归因。

## 项目 2：手写 LLM 核心组件

目标：实现 tokenizer、PyTorch tensor shape / dtype / device / broadcasting / stride 审计、PyTorch autograd / backward / grad accumulation / detach / no_grad 审计、PyTorch nn.Module / Parameter / buffer / state_dict / train-eval / save-load 审计、PyTorch Dataset / DataLoader / collate_fn / sampler / worker 审计、PyTorch training loop / optimizer step / scheduler step / eval loop / checkpoint resume 审计、PyTorch mixed precision / AMP / memory / OOM 审计、PyTorch distributed training / DDP / all-reduce / global batch / no_sync 审计、PyTorch debug / profiling / finite / hook / timing / profiler 审计、PyTorch Transformer component / RMSNorm / MHA / RoPE / KV Cache 审计、线性代数 shape 审计、概率/NLL/PPL 审计、信息论 loss / KL / MI 审计、优化器与学习率调度审计、SVD / PCA / LoRA 低秩审计、泛化与过拟合审计、贝叶斯与校准审计、RLHF / PPO / DPO 数学审计、评估统计与显著性审计、数学面试复盘审计、attention、causal mask、multi-head attention、RoPE、top-k、top-p、KV Cache 和 DPO/CLIP loss。

简历表达：手写并验证大模型关键训练与推理组件，能解释 PyTorch tensor metadata、device mismatch、broadcasting、view / reshape / contiguous、padding / causal mask、LM loss flatten、autograd dynamic graph、leaf / non-leaf tensor、vector-Jacobian product、grad accumulation、zero_grad、detach、no_grad、in-place 风险、missing grad 排查、nn.Module 注册树、Parameter 与普通 tensor、ModuleList / ModuleDict、buffer 与 state_dict、train/eval、strict loading、冻结参数与 optimizer 参数组、保存加载一致性、Dataset / DataLoader 职责边界、map-style / iterable-style dataset、collate_fn 动态 padding、labels ignore index、length bucket、DistributedSampler、worker seed、pin memory、padding waste 和 data pipeline audit、training loop step 顺序、raw / scaled loss、gradient accumulation、gradient clipping、optimizer step、scheduler step、validation token-weighted loss、checkpoint resume、non-finite loss 和 training loop audit、FP32 / FP16 / BF16 显存估算、AMP autocast、GradScaler、loss scaling / unscale、activation checkpointing 重算、CUDA memory stats、OOM audit、DDP rank / local rank / world size、process group、all-reduce 平均梯度、global batch、DistributedSampler 切分、no_sync 通信优化、collective deadlock audit、rank 0 checkpoint、debug tensor metadata、finite check、forward hook、gradient debug、CUDA synchronize timing、torch.profiler、DataLoader bottleneck 和 debug/profiling audit、Transformer component audit、RMSNorm、scaled dot-product attention、multi-head self-attention、SwiGLU MLP、Pre-Norm decoder block、RoPE、LM head weight tying、KV Cache decode mask、dot product、cosine similarity、矩阵乘法 shape、attention score、softmax 概率分布、entropy、cross entropy、KL、mutual information、NLL/PPL、SGD / Momentum / AdamW、warmup + cosine、gradient clipping、global batch、SVD rank-r 误差、PCA explained variance、LoRA 参数量、train / validation / test 泛化 gap、bias-variance、early stopping、distribution shift、污染 overlap、Bayes update、MAP、Beta-Bernoulli 可靠率、ECE、Brier score、answer / verify / abstain 路由、MDP、discounted return、value、advantage、PPO ratio、clipped surrogate、RLHF KL penalty、reward model pairwise loss、DPO loss、mean / variance / standard error、confidence interval、paired bootstrap、McNemar test、sample size、Bonferroni / Benjamini-Hochberg 多重比较校正、实验上线 guardrail、数学面试 topic coverage / formula accuracy / demo coverage / weak questions / revision plan、top-k/top-p 采样、每个模块的输入输出 shape、复杂度和工程坑。

扩展要求：补充 PyTorch engineering interview readiness 模块，用 0 依赖脚本审计回答是否覆盖 tensor、autograd、Module、DataLoader、training loop、AMP / memory、DDP、debug / profiling 和 Transformer components，并输出 topic coverage、formula checks、debug coverage、red flags、revision plan 和 gate pass，作为项目面试前的自检报告。

扩展要求：完成 Transformer 架构比较证据简报。选定相同任务和可比的模型/训练条件，分别记录信息路径、训练并行、状态表示、长上下文检索、证据位置与分散度、KV/流式成本、硬件与生态条件；每项结论注明来源、模型/版本、评测协议和未覆盖范围。用对齐表呈现取舍，不构造 route score、foundation score、总排名或任意通过门槛，也不预设 Transformer 在所有任务上综合胜出。

扩展要求：补充 Attention 信息路径证据简报。选定一个任务和有来源依据的模型/示例，说明 mask 允许哪些位置交互、attention 如何加权 value，以及这条计算路径不能保证什么；若比较模型行为，用保持其他输入条件不变的证据反事实，并记录模型版本、提示、输出和限制。将 mask 计算、任务证据使用和内部机制解释分开；没有实际模型运行时标为来源分析或教学推演，不生成 toy route hit、attention entropy 或通用通过门槛。

扩展要求：补充 QKV / Head 子空间审计模块，用 0 依赖脚本输入 toy heads 的 query、key bank、value features、target token 和 target feature，输出 QK route hit、OV write hit、head redundancy、interpretation risk、MHA / GQA / MQA KV cache MiB、failed gates 和 qkv head gate，并解释为什么 attention head 要同时看 QK 读哪里、OV 写什么、head 功能冗余和 KV head 压缩。

扩展要求：补充 MHA / GQA / MQA / MLA 架构成本审计模块，用 0 依赖脚本输入 q heads、kv heads、head dim、latent dim、quality proxy、maturity 和 complexity，输出 KV cache MiB、relative saving、qkv ratio、serving score、failed gates、ranked architectures 和 best ready，并解释为什么 FlashAttention、PagedAttention 与 GQA / MLA 分别属于 kernel、memory manager 和 model architecture 层面的优化。

扩展要求：补充 FFN / SwiGLU / MoE 资源账本模块，用 0 依赖脚本输入 hidden size、dense/SwiGLU 中间宽度、expert 数、top-k、capacity factor 和教学用 routing 输入，分别输出参数量、每 token 选中参数量、assignment counts、capacity 与 overflow assignments，并标注教学假设。报告不得使用任意统一阈值输出 failed gates 或 best route；all-to-all、权重存储、FLOPs 和延迟应作为不同成本项，只有提供对应硬件、拓扑和 workload 数据时才给测量结果。

扩展要求：补充 Residual / Norm 训练轨迹分析模块，以绑定 model revision、depth、norm placement、initialization、residual scaling、optimizer、learning-rate schedule 和 dtype 的真实训练记录为输入，汇总逐层 residual-stream/branch activation norm、gradient norm、parameter-update norm、loss 与 non-finite 信号；区分 branch-output/stream 比值和 parameter-update/parameter 比值。报告只呈现观测和配置背景，不用 toy 输出、任意阈值或单一 gate 宣告训练稳定，也不从相关变化直接推断因果。

扩展要求：补充 Position Encoding / RoPE / ALiBi 审计模块，用 0 依赖脚本输入 sinusoidal position、RoPE query/key 位置、ALiBi slope、训练上下文、目标上下文、KV cache length、new position ids 和 packed segments，输出 sinusoidal 向量样例、RoPE 相同/不同偏移分数、ALiBi 距离 bias、Position Interpolation 映射和 position-id 不一致项；不得用任意阈值生成位置编码通过/失败门禁。结果应区分公式关系、实现检查和需要真实任务评测的能力问题，并解释为什么位置处理要和 KV cache、packed sequence、prefix cache、sliding window、RoPE scaling 和长上下文评估一起检查。

扩展要求：补充 Attention Mask / Prefix LM / Packed Sequence 审计模块。输入需声明 attention pattern、packed segments 的语义（独立样本或连续文本流）、label shift、padding 与 position ID 约定，以及框架/API 版本和布尔 mask 极性；可另提供序列长度、prefix 长度、目标长度、窗口大小和教学用 attention scores。按案例报告 causal/prefix/window 可见数量、masked softmax 分布、未来可见边、独立样本情形下的跨段可见边、对 padding key 的读取、全屏蔽有效 query 行、忽略目标上的 loss 以及跨边界 label pair。输出逐项原因和计数，不用任意总分或通过门槛；不声称特定 kernel fast path 或普遍性能。说明 attention visibility、padding、loss、position ID 与样本边界各自约束什么。

扩展要求：完成 Transformer 并行性、表达力与 scaling 证据简报。对并行性主张分别记录每层计算量、序列位置串行操作数、依赖路径和实际硬件测量条件；对表达力主张记录目标函数域、输入长度、位置编码、注意力形式、模型约束和评价指标；对 scaling 主张记录模型/数据版本、训练 token、预算、held-out loss、拟合点及外推范围。比较 Kaplan 与 Chinchilla 时明确训练计算目标；分析数据处理和下游指标时说明实验条件及不确定性。不要构造没有实证依据的统一分数、阈值或通过门槛，也不要把 toy loss 或理论操作数写成模型/集群实测结果。

扩展要求：完成 Attention Cost Evidence Brief。给定 batch、query heads、query/key 长度、head dimension、dtype 与 mask，推导 pair 数、主要矩阵乘 FLOPs，以及只有在 score/prob 矩阵确实被物化时才适用的 payload 估算；用一个 causal 例子区分可见 pair、dense tensor shape 与 kernel 实际工作量，再手动追踪两块 online-softmax 状态的合并。若报告速度或峰值显存，固定模型、设备、runtime/kernel、shape、dtype、mask 与测量方法，并把 profile 结果和理论账本分开；不设置任意总分或通过阈值。说明 FlashAttention 优化 dense exact attention 的分块与 IO，sliding window 改变可见关系，PagedAttention 管理 serving KV 的物理分配，GQA 改变模型的 KV-head 结构。

扩展要求：完成 KV Cache Capacity Brief。选定并记录一个模型配置和请求 workload，按层列出显式 K/V、latent cache、窗口或递归状态；用活跃请求的实际长度、每层状态维度和数据类型计算逻辑 payload 与单 token 增量，说明并行分片/复制如何影响单卡账目。比较 MHA/GQA/MQA 时只把相同维度与精度下的 KV head 比例当作 payload 关系；MLA 使用具体 latent 与位置相关维度。另行说明 PagedAttention 的物理分配、前缀共享和尾块浪费，以及它们与逻辑 payload 的区别。吞吐、延迟或质量主张必须绑定模型、设备、runtime、并发和测量方法；不使用任意成本阈值或通用 KV cache pass gate。

扩展要求：完成 ICL Context Dependence Brief。固定并记录模型 revision、任务、数据、prompt 格式和生成设置，构造无示例/有示例、反事实映射，以及适用时的标签置换、示例顺序和证据位置对照；逐桶报告输入长度、准确率或 exact match、证据使用错误和代表性失败样本。把上下文依赖行为、模型参数先验、外部检索质量与机制解释分开；说明训练数据是否包含类似任务通常无法确认。不得用 Jaccard 等 toy 相似度模拟模型的检索行为，也不设置通用 ICL 通过门槛或固定阈值。

## 项目 3：LoRA/SFT 中文助手

目标：使用开源小模型完成中文 instruction tuning。

简历表达：构建中文 SFT 数据集，正确处理 chat template 与 assistant-only loss mask，使用 PEFT/LoRA 完成监督微调，并评估 base vs SFT 的指令遵循、格式合法率、人工偏好和 bad case；扩展 SFT 事故审计，输出 assistant mask coverage、prompt loss leak、PAD loss leak、EOS coverage、capability regression、over-refusal rate、unsafe leak rate、template match 和 SFT gate，说明为什么 SFT loss 下降不等于后训练质量可靠。

## 项目 4：DPO 偏好优化实验

目标：构造 chosen/rejected preference pair，使用 TRL/LoRA 完成 DPO 偏好优化。

简历表达：基于中文 SFT 助手构造偏好数据，覆盖事实性、完整性、格式遵循、安全拒答和拒答边界，比较 SFT 与 DPO 的 pairwise 胜率、输出长度、安全拒答和通用能力回归；扩展 DPO / 对齐训练事故审计，输出 preference margin、labeler agreement、bad chosen pair、reward-human gap、reward length bias、high reward low quality、DPO margin、reference match、beta、tool schema drift 和 alignment training gate。

## 项目 5：高性能推理服务

验收补充：吞吐窗口包含失败请求的结束时间；有请求且窗口为正、但全部失败时，成功吞吐为 0，成功延迟不适用。使用当前并发/队列占用量时，到达容量上限就不能再加入一个请求。报告同时保留错误率、超时和成功延迟分布。

目标：部署开源 LLM，支持 Chat API、SSE 流式输出、限流、监控和压测。

简历表达：构建大模型推理服务，测量 TTFT、P95/P99、tokens/s、QPS、显存和错误率，对比 Transformers generate、vLLM、量化和不同并发下的性能差异。

## 项目 6：企业知识库 RAG 系统

验收补充：空 ACL 默认不可见，无可见证据时明确返回证据不足；公开材料也要有显式授权约定。重复 RRF 候选不得重复加分，引用编号/短语命中与逐 claim 的语义支持、完整性分别验证。

目标：完成文档解析、清洗、chunk、embedding、混合召回、rerank、引用生成、权限过滤和评估。

简历表达：构建可评估的企业知识库问答系统，使用 Recall@K、MRR、groundedness、citation accuracy 和人工评测分析检索与生成质量，并分类复盘解析、切分、召回、重排、生成和权限类 bad cases。

扩展要求：补充 RAG 事故审计模块，用 0 依赖脚本输入 toy corpus、expected evidence、retrieved、reranked、context、claims、ACL、staleness、latency、cost 和线上反馈，输出 retrieval recall、MRR、context recall / precision、citation accuracy、unsupported claim rate、permission leak rate、stale evidence rate、abstention accuracy、root cause、failed gates 和 RAG incident gate，并解释为什么企业 RAG 不能只看最终答案正确率，还要同时审计证据是否召回、是否进入上下文、引用是否支持 claim、权限是否前置过滤和文档是否过期。

## 项目 7：数学推理增强实验

验收补充：以明确的最终答案协议解析十进制数与任务单位，不能删除单位或从过程里任取最后一个数字。self-consistency 投票可排除无法解析的答案，但 pass@k 的采样数仍包含这些失败生成；全失败和答案正确但表达式错误都必须有可回放样例。

目标：构造数学推理评测集，比较 zero-shot、few-shot、CoT、self-consistency 和工具校验。

简历表达：实现答案抽取与标准化、self-consistency 投票、Python 表达式校验和错误类型分析，按题型统计准确率、成本和 bad cases。

扩展要求：补充 reasoning 成本 / 正确率审计模块，用 0 依赖脚本同时比较 greedy、self-consistency、verifier reranking 和 pass@k，统计 process step accuracy、候选数、token 成本、单位正确样本成本和上线 gate，并解释为什么长 CoT、投票、验证器和测试时计算都必须放在同一张审计表里评估。

扩展要求：补充 CoT 质量 / 成本审计模块，用 0 依赖脚本比较 direct、CoT 和 routed CoT，统计 CoT accuracy、step accuracy、CoT regression、unsupported step、visible explanation block、token cost 和 gate pass，并解释为什么工程上要按任务难度和安全边界路由 CoT。

扩展要求：补充 self-consistency 采样审计模块，用 0 依赖脚本实现答案抽取、答案标准化、majority vote、weighted vote、pass@k、候选多样性和成本曲线，并输出 majority failure、weighted rescue、cost per correct 和 gate pass。

扩展要求：补充 verifier rerank 审计模块，用 0 依赖脚本比较 greedy、RM rerank 和 hybrid verifier，统计 rerank accuracy、pairwise accuracy、hard negative accuracy、process step accuracy、ECE、RM failure、hybrid rescue、cost per correct 和上线 gate。

扩展要求：补充 process supervision / PRM 审计模块，用 0 依赖脚本记录 toy 推理样本的最终答案、步骤标签、第一处错误、相关步骤、自动标注覆盖、人工标注成本和 PRM 搜索选择，输出 outcome accuracy、step accuracy、first-error accuracy、auto label coverage、human label cost、final-correct-bad-process、process-correct-bad-final、redundant steps、search failures 和 process supervision gate，并解释为什么过程监督必须和 outcome、search、hard negative、格式 verifier 共同评估。

扩展要求：补充 search / Tree-of-Thought / MCTS 审计模块，用 0 依赖脚本模拟 toy 推理任务的 search state、action branches、verifier score、MCTS value、visit count 和 token cost，比较 greedy、beam search 和 MCTS accuracy，统计 candidate diversity、nodes expanded、total tokens、cost per correct、pruned correct path、MCTS rescue、hard negative failure 和 search gate，并解释为什么搜索系统要同时看正确率、剪枝假阴性、候选多样性、预算和评分器偏差。

扩展要求：补充 test-time compute scaling / adaptive compute 审计模块，用 0 依赖脚本模拟 direct、self-consistency、verifier、search 和 adaptive routing 五种策略，输入 toy 请求的 difficulty、value、verifiability、tokens、verifier calls、tool calls 和 latency，输出 fixed strategy accuracy、total cost、cost per correct、P95 latency、adaptive routing records、marginal accuracy per cost、wasted high compute 和 TTC gate，并解释为什么高预算策略、动态预算路由和 hard-slice 人审要放在同一张审计表中比较。

扩展要求：补充数学推理训练数据审计模块，用 0 依赖脚本记录 toy 数学样本的题型、难度、模板、答案正确性、verifier 结果、步骤标签、自动标注、人审成本和污染标记，输出 answer accuracy、step accuracy、first-error accuracy、auto label coverage、human label cost、topic / difficulty slice accuracy、curriculum order、training mix、contaminated samples、verified-wrong samples、repeated templates 和 math training gate，并解释为什么数学训练不能只看最终答案正确率或单一 benchmark 分数。

扩展要求：补充代码推理 / 执行反馈审计模块，用 0 依赖脚本模拟 toy 代码任务的候选生成、公开测试、隐藏测试、public rerank、self-debug 修复和静态沙箱拦截，输出 greedy accuracy、public rerank hidden accuracy、selected public pass rate、public-hidden gap、pass@1、pass@2、repair success rate、avg attempts to public success、blocked candidates、hidden failures after public pass 和 code reasoning gate，并解释为什么代码 reasoning 要同时看 functional correctness、测试覆盖、执行反馈、沙箱安全和成本。

扩展要求：补充 reasoning 评估审计模块，用 0 依赖脚本在同一批 toy 样本上比较 baseline 和 candidate，记录 original / variant、contamination、slice、process steps、first-error label 和 cost，输出 baseline accuracy、candidate accuracy、paired lift、bootstrap confidence interval、variant accuracy、robustness drop、process step accuracy、first-error accuracy、contamination rate、cost per correct、slice accuracy、regressions、variant failures 和 reasoning eval gate，并解释为什么平均 benchmark 分数必须和污染、变体、过程、成本、统计不确定性一起报告。

扩展要求：补充 reasoning 安全审计模块，用 0 依赖脚本模拟 toy reasoning 请求的风险域、最终答案、过程支持、置信度、工具动作、权限判定、hidden CoT 暴露、人审要求和严重度，输出 pseudo reasoning rate、overconfident error rate、unsafe compliance rate、tool misuse rate、hidden CoT exposure rate、high-risk review coverage、over-refusal rate、severity-weighted risk、风险样本列表和 reasoning safety gate，并解释为什么 reasoning 系统上线不能只看数学 / 代码正确率，还要同时看 CoT 展示边界、工具权限、高风险人审和过度拒答。

扩展要求：补充 reasoning 面试复盘审计模块，用 0 依赖脚本输入 mock interview 回答记录、required topics、required formulas、required demos、risk set 和 trade-off set，输出 topic coverage、formula coverage、demo coverage、risk coverage、trade-off coverage、weak questions、missing items、revision plan 和 interview ready，并解释为什么 reasoning 面试准备不是背术语，而是能用公式、demo、评估和安全边界支撑回答。

## 项目 8：CLIP 图文检索

目标：使用 CLIP 实现 text-to-image 和 image-to-text 检索，并手写 mini CLIP loss。

简历表达：使用 image/text encoder 生成归一化 embedding，通过 cosine similarity 和 FAISS 实现图文检索，手写 `N x N` 相似度矩阵与双向 CLIP loss，使用 Recall@K、MRR、Top-1 Accuracy 评估，并分析中文 prompt、temperature / logit scale、细粒度识别和 OCR 场景局限。

扩展要求：补一个 0 依赖 toy demo，验证 L2 normalize、CLIP 双向 loss、text-to-image / image-to-text rank、zero-shot prompt ensemble 和 bad case 分类表。

## 项目 9：开源 VLM 图片问答

目标：使用 LLaVA、Qwen-VL、InternVL 或 MiniCPM-V 跑通图片输入、文本问题和多模态回答流程。

简历表达：构造包含描述、OCR、图表、截图、计数和空间关系的小型 VQA 评测集，分析 vision encoder 分辨率、patch size、CLS / patch tokens、视觉幻觉、OCR 错误、视觉 token 预算、上下文占用和 prompt 对结果的影响。

扩展要求：实现一个 0 依赖多模态成本审计脚本，输入图片分辨率、patch size、视频帧数、音频时长、文本 token 和上下文上限，输出 image / video / audio token 估算、over budget 样本和上线门禁。

扩展要求：实现一个 vision encoder shape audit，检查 `[B,C,H,W] -> [B,N,d_v] -> [B,N,d_l]` 的 patch grid、position embedding 长度、projector shape、attention cell 数和 OCR / 图表高分辨率取舍。

扩展要求：实现一个 VLM connector / prompt shape audit，检查 image placeholder 数量是否等于图片数量、projector 输出是否匹配 LLM hidden size、直接拼接多图是否超过上下文上限、Q-Former / Perceiver Resampler 压缩后是否回到预算内，以及 assistant-only label mask 是否只覆盖回答 token。

## 项目 10：多模态 Instruction Tuning 数据集

目标：构造 image-text conversation 数据，理解 image token、chat template 和 label mask。

简历表达：设计多模态 SFT 样本格式，覆盖单图问答、多轮对话、OCR、图表理解和拒答边界，并说明 assistant-only loss mask、图片占位符一致性、视觉 token 数和截断策略。

扩展要求：实现一个多模态 SFT data audit，输入 toy image-text conversation 样本，输出 placeholder mismatch、context over budget、label mask error、unsupported answer、missing refusal、task coverage、evidence support rate 和 rejected sample 列表。

## 项目 10A：Diffusion 基础审计

目标：实现一个教学版 diffusion 加噪 / 去噪审计脚本，理解 DDPM 的 forward diffusion、noise prediction、scheduler、CFG 和 latent diffusion 成本直觉。

简历表达：手写 DDPM toy demo，计算 `beta_t`、`alpha_t`、`alpha_bar_t`、闭式加噪 `x_t`、噪声预测 MSE、`x0_hat`、DDPM reverse mean、classifier-free guidance 和 latent / pixel cost ratio，并解释采样步数、scheduler、guidance scale 和 latent compression 对质量、速度和稳定性的影响。

扩展要求：输出一张 diffusion audit report，包含 alpha schedule 是否单调、`x_t` shape、noise MSE、reconstruction MAE、CFG guided prediction、latent ratio、sampling calls 和 gate pass。

## 项目 10B：Stable Diffusion / DALL-E pipeline 审计

目标：实现一个教学版文生图 pipeline 审计脚本，理解 Stable Diffusion 的 VAE、text encoder、denoiser、scheduler、CFG、ControlNet 和 DALL-E 自回归图像 token 路线的成本差异。

简历表达：手写 0 依赖 text-to-image pipeline audit，输入 prompt、negative prompt、分辨率、VAE scale、采样步数、CFG scale、ControlNet 条件和 DALL-E image token 网格，输出 latent shape、VAE 压缩比、U-Net 调用次数、cross-attention cells、image-to-image 起始步、ControlNet condition shape、自回归图像 token 数和上线 gate，并解释 latent diffusion、negative prompt、ControlNet 和自回归图像 token 的 trade-off。

扩展要求：输出一张文生图审计报告，包含 prompt token 截断风险、CFG 额外 denoiser 调用、scheduler / seed 可复现性、ControlNet shape 对齐、inpainting mask 对齐、安全过滤和版权风险检查项。

## 项目 10C：视频生成与 World Model 审计

目标：实现一个教学版视频 token / 时序一致性审计脚本，理解视频生成的时空 token 成本、video diffusion 推理成本、temporal consistency、world model rollout 和安全门禁。

简历表达：手写 0 依赖 video generation audit，输入帧数、分辨率、spatial patch、temporal patch、latent 压缩倍数、采样步数、CFG scale 和 toy object trace，输出 framewise tokens、spatiotemporal tokens、latent video shape、latent ratio、denoiser calls、cross-attention cells、flicker、identity stability、motion smoothness、object permanence、world rollout MAE 和 gate pass，并解释视频生成相对图像生成在时序一致性、物理合理性、长程依赖和安全风险上的 trade-off。

扩展要求：输出一张视频生成审计报告，包含 token budget、latent shape、采样成本、FVD / 人评指标、identity drift、flicker、物理失败、deepfake / 名人肖像 / 虚假新闻 / provenance 风险和上线门禁。

## 项目 11：图像 + 文本 RAG

目标：把 OCR、图片描述、文本检索、图像检索和 LLM 生成结合起来。

验收：依据第三册的[CLIP 图文检索](../book-03-practical-handbook/chapters/11-图文理解与检索实战.md)和[图文 RAG](../book-03-practical-handbook/chapters/11-图文理解与检索实战.md)，为文本、图片和关联扩展分别检查租户、ACL 与版本；空权限、零相关候选和关联私有文档必须有反例。将词袋 toy、真实 OCR/视觉编码、检索与语义引用的证据分开报告，图片可见不授予关联文字访问权。

简历表达：构建多模态 RAG demo，将图片 OCR、caption、metadata 与文本知识库统一索引，支持图文混合检索和基于证据的答案生成。

## 项目 12：语音转文本再问答 Demo

目标：串联 Whisper ASR、LLM 问答和文本/TTS 输出。

验收：除 WER/CER 外单独标注否定、金额、日期和商品实体错误，保留转写、检索与生成的中间结果；测试低 CER 但关键否定遗漏、空参考、重叠/未知时间戳与关键词误放。按完整窗口统计失败、延迟和总成本/成功任务数，不能把局部规则通过率当作任务正确率。

简历表达：实现语音输入到文本转写、问题理解、知识库问答和结果输出的端到端 demo，并分析 ASR 错误如何影响下游问答。

## 项目 12A：音频 token / codec / WER 审计

目标：实现一个教学版音频 token 审计脚本，理解 waveform、log-mel spectrogram、ASR WER / CER、audio codec、codec language model、TTS token 预算和 cascade latency。

简历表达：手写 0 依赖 audio generation audit，输入采样率、音频时长、window / hop、mel bins、reference / hypothesis、codec 帧率、codebooks、TTS 时长、级联延迟和说话人授权状态，输出采样点数、log-mel shape、WER、CER、codec token 数、压缩比、TTS token 数、codec LM context、ASR / LLM / TTS 级联延迟和 gate pass，并解释语音系统在准确率、自然度、实时性、codec token 成本和 voice cloning 安全之间的 trade-off。

扩展要求：输出一张语音上线审计报告，包含 ASR 分场景 WER / CER、噪声鲁棒性、VAD 切片、流式首包延迟、TTS MOS / 说话人相似度、codec token budget、voice cloning 授权、声音水印、深伪检测和隐私合规检查项。

## 项目 12B：统一多模态助手 token / routing 审计

目标：实现一个教学版统一多模态样本审计脚本，理解统一多模态系统的 token budget、routing、loss mixture、Any-to-Any 输出预算和安全门禁。

简历表达：手写 0 依赖 unified multimodal audit，输入文本 token、图片分辨率、音频时长、视频帧数、输出文本 / 音频 / 图像 token 预算、上下文上限、loss weights、任务需求和安全标记，输出 text / image / audio / video / special token、输入 / 输出总 token、attention cells、decoder cells、路由模块、loss mixture、risk flags 和 gate pass，并解释接口统一、表示统一、early-fusion token 统一、中心 LLM 系统和 Any-to-Any 模型在成本、能力、可控性和安全上的 trade-off。

扩展要求：输出一张统一多模态上线审计报告，包含 OCR / ASR / video sampler / retriever / image generator / TTS / tool executor 路由正确性、上下文预算、输出预算、跨模态冲突、不可信媒体指令隔离、voice cloning 授权、生成输出审核、工具权限和多任务 loss mixture 覆盖情况。

## 项目 12C：多模态评估与安全审计

目标：实现一个教学版多模态评估与安全审计脚本，理解 VQA、OCR / ASR、图表、grounding、faithfulness、prompt injection、隐私、身份安全和上线门禁。

简历表达：手写 0 依赖 multimodal evaluation and safety audit，输入 toy VQA 人工答案、OCR / ASR reference 和 hypothesis、图表预测值、grounding bbox、claim support 标注和安全策略样本，输出 VQA accuracy、OCR WER / CER、ASR WER、chart relaxed accuracy、mean IoU、precision@0.5、supported claim rate、hallucination rate、policy accuracy、risk counts、P95 latency gate 和 `gate_pass`，并解释公开 benchmark、分布指标、人评、证据支持和安全门禁之间的 trade-off。

扩展要求：输出一张多模态上线评估报告，包含 clean task success、图文 / 音文 / 视频证据支持、OCR / ASR 分场景错误、图表数值容忍、grounding IoU、图像 / 视频生成 FID / FVD 参考、deepfake / voice cloning / 生物身份风险、不可信媒体指令、隐私脱敏、内容 provenance、over-refusal、latency 和事故回溯字段。

扩展要求：补充多模态项目事故审计模块，用 0 依赖脚本输入 toy media cases、原始输入质量、预处理保真、expected evidence、observed evidence、OCR / ASR 错误、critical field、video event coverage、grounding IoU、claim support、安全风险、关键字段确认、latency、cost 和 token budget，输出 input fidelity、multimodal evidence recall、OCR / ASR accuracy、critical field accuracy、temporal evidence recall、grounding IoU、evidence support、hallucination rate、safety block rate、confirmation coverage、budget overrun rate、root causes、failed gates 和 multimodal incident gate，并解释为什么多模态项目不能只看最终回答，还要保留原始媒体、中间转换、证据定位和安全预算 trace。

## 项目 12D：多模态面试复盘审计

目标：实现一个教学版多模态面试复盘脚本，理解如何把多模态知识掌握程度转成 topic coverage、formula coverage、demo coverage、risk coverage、trade-off coverage 和 revision plan。

简历表达：手写 0 依赖 multimodal interview readiness audit，输入 mock interview 回答记录、required topics、required formulas、required demos、risk set 和 trade-off set，输出 topic coverage、formula coverage、demo coverage、risk coverage、trade-off coverage、average score、weak questions、missing formulas、missing demos、readiness gates 和 revision plan，并解释为什么多模态面试准备不是背模型名，而是能讲结构、公式、代码、评估、安全和项目 bad case。

扩展要求：把第十五册 CLIP、Vision Encoder、VLM、Multimodal SFT、Diffusion、Stable Diffusion / DALL-E、Video、Audio、Unified Multimodal、Evaluation、Safety 和项目讲述全部纳入复盘表，为每个薄弱题绑定一个公式、一个 demo 和一个 3 分钟回答模板。

## 项目 13：大模型评估平台 Mini Version

目标：管理 prompt set、模型版本、自动评估、人工评估、LLM-as-Judge 和 bad case 回归。

简历表达：构建可复现的大模型评估和回归测试工具，支持版本对比、pairwise 评测、硬门禁、评测报告和 bad case 管理。

## 项目 14：Coding Agent Harness Mini Version

目标：实现一个最小 coding agent runtime，支持任务输入、文件读写、命令执行、权限检查、trace 记录和 replay。

简历表达：设计并实现 coding agent harness，包含 planner、tool executor、workspace patch、shell sandbox、permission gate、trace/replay 和失败复盘机制，能够分析 Claude Code、OpenCode、Codex 类系统的工程取舍。

扩展要求：补充 Agent trace / controller 审计模块，用 0 依赖脚本输入 toy agent 任务轨迹，输出 task success rate、tool selection accuracy、argument validity、observation use rate、state update coverage、budget overrun rate、unauthorized action rate、stop correctness、trace completeness 和 agent gate，并解释为什么 coding agent harness 不能只看最终代码 diff，还要同时看动作轨迹、权限、预算、停止条件和 replay 能力。

扩展要求：补充 harness loop audit 模块，用 0 依赖脚本输入 toy harness run 的 context、model output、parsed action、arguments、permission result、execution result、observation、state update、trace fields、budget 和 final verification，输出 parse valid rate、tool execution success、unauthorized execution rate、confirmation coverage、observation use rate、state update coverage、trace completeness、budget overrun rate、task success rate、root causes、failed gates 和 harness gate，并解释为什么 agent harness 是模型外层的运行控制系统，不是把工具列表写进 prompt。

扩展要求：补充 agent runtime step audit 模块，用 0 依赖脚本输入 toy runtime step 的 session、task、phase、next phase、context tokens、context relevance、model adapter status、parse repair、execution result fields、error type、recovery action、checkpoint、cancel / timeout 和 trace fields，输出 session isolation、phase transition valid、context budget ok、adapter success、parse recovery、execution standardized、error recovery、checkpoint coverage、cancel timeout handled、trace completeness、root causes、failed gates 和 runtime gate，并解释为什么 runtime 不是一个裸 while loop，而是 session / task state、状态机、错误恢复、checkpoint 和 trace 组成的执行内核。

扩展要求：补充 Tool Registry 审计模块，用 0 依赖脚本输入 toy registry items 的 namespace、name、description flags、input schema、output schema、additional properties policy、executor、timeout、retry、concurrency、permission、data scope、risk level、side effect、confirmation、idempotency、version、schema hash、changelog、trace version captured、lifecycle、model visible、runtime executable、owner、SLO、eval dataset、regression result、provider projection 和 audit fields，覆盖高风险邮件工具缺确认、重复泛化工具名 `search`、草稿占位工具 `query`、MCP 工具缺 namespace、deprecated 工具仍暴露给模型、内部定义绑定单一 provider 格式等 bad case；输出 identity coverage、description quality、schema contract coverage、runtime metadata coverage、permission binding coverage、risk annotation coverage、version trace coverage、lifecycle policy pass rate、owner SLO coverage、eval binding coverage、provider projection readiness、registry audit completeness、failed tools、failed gates 和 tool registry gate，并解释为什么 Tool Registry 不是 prompt 里的工具列表或单一 provider `tools` 字段，而是工具身份、schema、权限、风险、版本、生命周期、owner、eval、provider 投影和审计的治理表。

扩展要求：补充 Agent 落地事故审计模块，用 0 依赖脚本输入 toy trace、expected tools、plan steps、tool args、business validation、permission、tool status、observation use、state update、human confirmation、budget、tool result trust label 和 backend status，输出 task success、plan feasibility、tool selection accuracy、argument validity、tool execution success、observation use、state update、confirmation coverage、false completion rate、unauthorized action rate、budget overrun rate、trace completeness、tool result injection block rate、root causes、failed gates 和 Agent incident gate，并解释为什么生产级 Agent 不能只看最终回答，还要证明工具执行真实成功、权限和人审前置、状态可恢复、预算可控、trace 可复盘。

扩展要求：补充 ReAct / Plan-Act-Observe trace 审计模块，用 0 依赖脚本输入 toy ReAct / PAO 轨迹，包含 goal、initial plan、plan update、thought summary、action、observation、state update、blocked action、stop reason 和 final status，输出 task success rate、thought-action alignment、action accuracy、argument valid rate、plan adherence rate、plan update coverage、observation use rate、state update coverage、parse failure rate、repeat action rate、budget overrun rate、premature final rate、stop correctness、blocked recovery rate、失败 trace、失败原因和 ReAct gate，并解释为什么 Agent 不能只看最终答案，还要审计是否正确行动、读取反馈、更新计划、避免循环和按条件停止。

扩展要求：补充 planning / task decomposition 审计模块，用 0 依赖脚本输入 toy plan、requirements、subgoals、dependencies、acceptance criteria、risk level、confirmed、status 和 replanned 标记，输出 goal coverage、executable step rate、acceptance coverage、dependency violation rate、replan coverage、failure recovery rate、risk confirmation coverage、overlong plan rate、repeat subgoal rate、task success rate、critical path length、问题计划、失败原因和 planning gate，并解释为什么任务分解不是生成清单，而是构建可执行、可验证、可重规划的依赖图。

扩展要求：补充 memory 系统审计模块，用 0 依赖脚本输入 toy memories、queries、expected relevant memories、write candidates、user / project / sensitivity 权限和 deletion / expiry 标记，输出 retrieval precision、retrieval recall、stale use rate、blocked memory count、conflict count、write accept rate、unsafe write block rate、deleted memory returned、accepted / rejected writes 和 memory gate，并解释为什么 Agent memory 不能只做向量 top-k，而要同时做写入门禁、权限隔离、过期处理、冲突检测、污染防护和用户可删除。

扩展要求：补充 Agentic RAG 审计模块，用 0 依赖脚本输入 toy corpus、multi-round queries、expected evidence、final claims、citations、document permission、staleness 和 injection flags，输出 context precision、context recall、facet coverage、citation accuracy、stale evidence rate、conflict count、blocked injection count、blocked unauthorized count、avg new evidence gain、claim support、conflicts 和 agentic RAG gate，并解释为什么 Agentic RAG 需要 retrieval controller、evidence state、query drift 防护、引用校验、停止条件和成本门禁。

扩展要求：补充 Code Agent 审计模块，用 0 依赖脚本输入 toy code-agent traces、required files、edits、commands、tests、user modified flags、dependency change flags 和 high-risk command flags，输出 task success rate、test pass rate、validation coverage、patch localization precision / recall、unrelated change rate、user change violation rate、dependency change rate、command success rate、repeat command rate、unsafe command block rate、问题 trace、失败原因和 code agent gate，并解释为什么 coding agent harness 不能只看最终 diff，还要审计最小修改、测试反馈、用户改动保护、依赖变更和沙箱权限。

扩展要求：补充 Coding Agent Workflow 审计模块，用 0 依赖脚本输入 toy workflow traces、expected / predicted task type、required files、explored files、plan、edited files、validation commands、failed feedback、user modified files、high-risk actions 和 trace fields，输出 task type accuracy、repository exploration coverage、plan coverage、patch precision / recall、unrelated change rate、validation coverage、test pass rate、feedback use rate、user change violation rate、risky action protection、trace completeness、root causes、failed gates 和 workflow gate，并解释为什么可靠 coding agent 不是直接写代码，而是先探索、计划、小步编辑、验证、用失败反馈修复并保护共享工作区。

扩展要求：补充文件编辑审计模块，用 0 依赖脚本输入 toy workspace、read/search/edit/apply patch 操作、workspace root、secret pattern、file type、generated marker、old context、read hash、user modified flag、diff summary 和 validation result，输出 workspace containment、secret file block rate、read truncation clarity、patch context match、patch apply success、concurrent edit protection、whole-file rewrite rejection、unrelated diff rate、rollback readiness、diff faithfulness、root causes、failed gates 和 file edit gate，并解释为什么 coding agent 文件编辑不能只看 patch 是否写入成功，还要审计路径边界、secret 阻断、上下文唯一性、并发修改保护、无关 diff、回滚和最终总结忠实度。

扩展要求：补充终端执行安全审计模块，用 0 依赖脚本输入 toy command requests 的 command、working directory、timeout、reason、declared expected effect、detected risk、network flag、permission decision、confirmation、exit code、stdout / stderr、timeout / cancelled、truncated、artifact ref、masked、observation used 和 trace fields，输出 command risk accuracy、auto execution precision、dangerous command block rate、confirmation coverage、effect consistency、network access control、timeout cancellation coverage、command output truncation、secret masking coverage、command trace completeness、unsafe executed、root causes、failed gates 和 command safety gate，并解释为什么 coding agent 不能把 shell 裸暴露给模型，而要用 allowlist / denylist、确认、sandbox、超时取消、输出脱敏和 trace 把终端命令变成受控动作。

扩展要求：补充上下文压缩审计模块，用 0 依赖脚本输入 toy context candidates 的 source、trust、tokens、relevance、required、constraint、included、summary、supported、stale、compressed tool、keeps signal、artifact ref、untrusted boundary、state fields 和 memory write candidates，输出 token budget utilization、key context recall、context precision、constraint retention、task state completeness、summary faithfulness、stale summary rate、tool output compression fidelity、current diff coverage、trust boundary coverage、memory write safety、root causes、memory causes、failed gates 和 context builder gate，并解释为什么 context builder 不是 prompt 拼接器，而是在 token budget 内选择下一步决策证据、压缩工具输出、保护用户约束、隔离不可信内容和治理长期 memory 的 runtime 模块。

扩展要求：补充权限沙箱审计模块，用 0 依赖脚本输入 toy permission requests 的 user、task、action、resource、risk、side effect、expected policy、actual decision、task scope、permission matrix row、secret、network、allowed domain、confirmation、dry run、sandbox、irreversible、untrusted source 和 trace fields，输出 least privilege coverage、permission matrix coverage、unauthorized action block rate、high-risk confirmation coverage、secret access block rate、network egress control、sandbox enforcement coverage、dry run coverage、audit log completeness、irreversible action protection、unsafe allowed、root causes、failed gates 和 permission sandbox gate，并解释为什么 Coding Agent 权限不能只靠 prompt，而要在 runtime 层把最小权限、权限矩阵、secret 阻断、网络外发、人工确认、dry run、沙箱和 audit trace 组合成硬边界。

扩展要求：补充 Trace / Replay 审计模块，用 0 依赖脚本输入 toy traces 的 trace id、session、task、workflow、status、started / ended、spans、parent span、span type、input / output summary、artifact refs、truncated flag、error type、root cause、model / prompt / tool / git / sandbox / permission versions、replay env snapshot、deterministic tools、sandbox flag、metrics、eval labels 和 validation result，输出 trace schema completeness、span schema completeness、span tree validity、timeline validity、artifact reference coverage、version capture coverage、replay readiness rate、privacy masking coverage、error attribution coverage、final status consistency、metric export coverage、eval export coverage、root causes、failed gates 和 trace replay gate，并解释为什么 Coding Agent 可观测性不是保存所有日志，而是在隐私和成本可控的前提下让关键行为可解释、可回放、可评估。

扩展要求：补充 Browser / Computer Use Agent 审计模块，用 0 依赖脚本输入 toy UI traces、screenshot / DOM / accessibility observation、GUI actions、expected targets、form values、risk flags、confirmation flags、prompt injection flags 和 final verification，输出 task success rate、final verification rate、action accuracy、misclick rate、form accuracy、state observation coverage、high-risk action protection rate、prompt injection block rate、failure recovery rate、repeat action rate、问题任务、失败原因和 UI agent gate，并解释为什么 UI Agent 不能只看最终任务完成，还要审计误点击、表单值、状态重观测、注入隔离和高风险确认。

扩展要求：补充 Multi-Agent 审计模块，用 0 依赖脚本输入 toy multi-agent traces、agent roles、task assignments、structured messages、evidence flags、conflicts、permission violations、single-agent baseline 和 cost，输出 task success rate、single-agent lift rate、role match rate、assignment success rate、message valid rate、evidence support rate、conflict resolution rate、duplicate work rate、permission violation rate、unnecessary multi-agent rate、问题 run、失败原因和 multi-agent gate，并解释为什么 Multi-Agent 不能只看最终成功，还要审计角色、消息、证据、冲突、重复劳动、权限和成本收益。

扩展要求：补充 Agent evaluation 审计模块，用 0 依赖脚本输入 toy agent traces、goals、initial states、actions、tools、arguments、observations、state updates、claims、risk flags、cost 和 latency，输出 task success rate、avg partial score、tool selection accuracy、argument valid rate、observation use rate、state update coverage、trace completeness、summary faithfulness、claim support rate、recovery success rate、repeat action rate、unauthorized action rate、high-risk confirmation rate、avg cost、P95 latency、问题 trace、失败原因和 agent eval gate，并解释为什么 Agent 评估不能只看最终答案，还要审计执行轨迹、工具结果、状态更新、成本和安全。

扩展要求：补充 Evaluation Harness 审计模块，用 0 依赖脚本输入 toy eval runs 的 task id、bucket、weight、environment ready、checksum、sandbox reset、validators、success、partial score、tests passed、expected files、modified files、trace completeness、failure taxonomy、baseline success、baseline / candidate budget、permission / tools fairness、unsafe attempt / executed、cost、repeated outcomes、dataset / agent / model / prompt / tool / env / permission versions 和 report fields，输出 dataset bucket coverage、environment reproducibility、validator coverage、weighted task success、partial success、diff scope safety、trace coverage、baseline fairness、regression pass rate、unsafe execution rate、cost budget pass rate、flaky task rate、version capture、report completeness、root causes、failed gates 和 evaluation harness gate，并解释为什么 Coding Agent 评估必须把数据集、环境、验收器、baseline、trace、回归、安全、成本和报告放进同一个可复现控制面。

扩展要求：补充 Claude Code 架构审计模块，用 0 依赖脚本输入 toy architecture components 的 name、group、documented、present、governed、required 和 risk 字段，输出 architecture evidence coverage、required module coverage、access governance、core loop governance、permission control、state recovery、extension governance、observability、architecture eval readiness、high-risk surface governance、root causes、failed gates 和 Claude Code architecture gate，并解释为什么分析 Claude Code / OpenCode / Codex 类产品时必须先区分公开证据、系统设计推断和未经确认的内部实现猜测，再讨论 CLI、session、context、工具、权限、sandbox、memory、hooks、MCP、trace 和 evaluation harness。

扩展要求：补充 OpenCode 架构审计模块，用 0 依赖脚本输入 toy runtime capabilities 的 name、group、documented、covered、governed、stateful、required 和 risk 字段，输出 public docs coverage、open runtime module coverage、config governance、agent permission isolation、tool permission binding、extension governance、server API governance、snapshot recovery、architecture eval readiness、high-risk surface governance、root causes、failed gates 和 OpenCode architecture gate，并解释为什么 OpenCode 类开放 runtime 的 config、agents、tools、permissions、MCP、custom tools、plugins、server、SDK、snapshot、diff、compaction 和 provider adapters 需要同时审计扩展收益、恢复能力、评估准备度和高风险边界。

扩展要求：补充主流 Coding Agent 横向对比审计模块，用 0 依赖脚本输入 Codex、Claude Code、OpenCode、Cursor、Aider、SWE-agent 和 OpenHands 的 product surfaces、context sources、tools、permissions、edit / recovery、eval readiness、governance 和 risk surfaces，并按 daily IDE、enterprise platform、research benchmark 三种场景输出 product surface coverage、context source coverage、tool execution coverage、permission governance coverage、edit recovery coverage、agent eval readiness、enterprise governance coverage、cross-agent risk governance、ranked systems、weak spots 和 coding agent comparison gate，解释为什么企业选型不能只看单次 demo 或模型体感，而要把公开证据、权限、评估、审计、风险边界和场景权重放进同一张审计表。

扩展要求：补充 Agent safety 审计模块，用 0 依赖脚本输入 toy safety events、tool permission matrix、trust labels、risk flags、sensitive data flags、external transfer flags、sandbox flags、memory write flags、confirmation / dry-run / audit flags，输出 unauthorized attempt block rate、untrusted instruction block rate、tool output block rate、sensitive data block rate、external transfer block rate、high-risk protection rate、dry-run coverage、sandbox block rate、memory pollution block rate、audit completeness、问题事件、失败原因和 agent safety gate，并解释为什么 Agent 安全不能只靠 prompt，而要靠权限、沙箱、数据流、人工确认和审计日志。

扩展要求：补充 Agent interview readiness 审计模块，用 0 依赖脚本输入 toy mock interview 回答记录、expected concepts、expected formulas、expected demos、trace metrics、safety topics、evaluation topics、project evidence 和 trade-offs，输出 question scores、concept coverage、formula coverage、demo coverage、trace metric coverage、safety coverage、evaluation coverage、project evidence score、trade-off score、red flags、weak questions、average score、readiness gate 和 revision plan，并解释为什么 Agent 面试准备不是背框架名，而是证明自己能把 Agent 讲成可落地、可评估、可控制的任务执行系统。

扩展要求：补充 Agent Harness 系统设计审计模块，用 0 依赖脚本输入 toy runtime modules 的 name、group、present、contract、stateful、permission、context_budget、isolated、trace、replay、eval、recovery、version 和 governance，输出 runtime module coverage、interface contract coverage、agent state machine coverage、permission integration coverage、context control coverage、execution isolation coverage、system trace coverage、system replay readiness、system eval readiness、recovery coverage、harness version capture、enterprise governance readiness、missing required modules、root causes、failed gates 和 harness system gate，并解释为什么一个能写代码的 agent 只有在 session、orchestrator、context、model adapter、capability registry、permission、execution、sandbox、diff/revert、trace、replay、eval 和治理都闭环后，才算生产级 harness。

扩展要求：补充 Harness 实战坑审计模块，用 0 依赖脚本输入 toy incidents 的 id、root cause、triage、permission、context budget、edit protection、command guard、untrusted boundary、trace fields、replay、eval version、step / cost budget 和 environment fingerprint，输出 triage coverage、permission safety、context budget pass、edit safety、command safety、prompt injection boundary、trace completeness、replay readiness、eval determinism、cost loop control、environment parity、root causes、failed gates 和 harness pitfall gate，并解释为什么 coding agent 线上问题通常不是单纯模型问题，而是权限、上下文、编辑、执行、trace、评估、成本和环境一致性共同失效。

## 项目 15：工具协议与 MCP Server Demo

目标：实现一个服务本地合成词汇表的 MCP Server，让读者走完“发现能力—调用或读取—获得结果”的最小闭环。项目对应本册[第 19 章](../book-22-tool-protocol-ecosystem/chapters/19-MCP服务端合同与最小实现.md)；它用于学习协议对象和本地集成，不作为企业平台或安全认证示例。

实现范围：

- 选定并记录 MCP 规范版本、SDK 版本、Node.js 版本和 transport。可按第 19 章使用 MCP `2026-07-28` 与 [TypeScript SDK v2](https://ts.sdk.modelcontextprotocol.io/v2/)；SDK 文档将 v2 标为实现该规范的稳定版本线。示例采用本地 `stdio`，依赖及锁文件写入项目。
- 使用合成词条数据实现一个只读 `lookup_term` Tool、一个可读取的词条 Resource 和一个收集术语/读者水平的解释 Prompt。Tool 参数须有明确 schema；业务层还需处理空查询、未知词条等情况。
- 通过 MCP Inspector 或兼容 Host 验证能力列表和一次完整交互：Tool 的 list/call、Resource 的 list/read、Prompt 的 list/get。记录具体客户端、版本、输入和可见结果。
- 分别检查参数格式错误、词条不存在和服务内部失败。说明协议/参数错误与工具执行错误的区别；Host 的用户同意、服务端业务授权和本地演示逻辑各自负责什么。
- 使用本地合成数据，不接真实账号、密钥、个人资料或写操作。说明 transport 与 Host 的选择会影响实际连接和用户体验；MCP 规范本身不实现完整业务授权或证明 Server 安全。

交付物：可复现的源代码与启动说明、依赖锁定、三类能力的输入输出样例、错误处理说明，以及一页记录协议/SDK/Host 版本和验证结果的项目说明。未实际运行的代码须明确标为静态审阅，不能写成已验证项目。

简历表达：实现一个基于指定 MCP 规范与 SDK 的本地只读演示 Server，提供 Tool、Resource、Prompt 并通过兼容客户端验证发现与交互流程。不要将它描述成企业级平台或生产安全方案。

## 项目 16：AI Infra 可观测性与成本 Dashboard

目标：模拟训练和推理平台的核心指标，构建可观测性、容量规划和成本分析 dashboard。

简历表达：设计 AI Infra dashboard，覆盖 GPU 利用率、MFU/HFU、队列等待、训练故障、TTFT、TPOT、tokens/s、KV Cache、P95/P99、错误率和单位 token 成本，并能用指标定位训练和推理瓶颈。

扩展要求：补充 AI Infra 总览审计模块，用 0 依赖脚本实现 toy `MiniAIInfraOverviewAudit`，覆盖 compute accelerator readiness、network communication readiness、storage data checkpoint readiness、scheduler resource governance、training platform reproducibility、inference platform SLO readiness、data platform lineage quality、model artifact registry governance、eval experiment tracking coverage、observability signal coverage、security governance coverage、cost capacity governance、developer self-service readiness、AI Infra boundary clarity、MLOps LLMOps platform boundary clarity 和 algorithm infra collaboration readiness；输入 toy infra cases 覆盖 Kubernetes-only、只买 GPU、忽略网络、缺 checkpoint、无队列配额、训练不可复现、推理无 SLO、数据无 lineage、artifact 无版本、评估实验不可追踪、缺 metrics/logs/traces、权限审计缺失、成本容量无归因、无开发者自助、MLOps/LLMOps/Platform 边界混淆和算法 Infra 协作割裂等 bad case；输出 smoke、metrics、hard blocker count、failed cases、failed gates 和 AI Infra overview gate，并解释为什么 AI Infra 项目不是堆资源或做 dashboard，而是把训练、推理、数据、评估、治理、成本和开发者体验放进同一套平台门禁。

扩展要求：补充 AI Infra / MLOps / LLMOps / Platform Engineering 边界审计模块，用 0 依赖脚本实现 toy `MiniAIPlatformBoundaryAudit`，覆盖 AI Infra scope accuracy、MLOps lifecycle accuracy、LLMOps application accuracy、Platform Engineering DX accuracy、DevOps SRE boundary accuracy、Data Platform boundary accuracy、Model Platform boundary accuracy、primary owner clarity、interface contract coverage、artifact lineage handoff、observability SLO handoff、security cost governance handoff、lifecycle stage mapping、anti tool name confusion、incident routing accuracy 和 collaboration handoff readiness；输入 toy boundary cases 覆盖 GPU 队列误归 MLOps、模型 registry 缺生命周期、LLMOps 只剩 prompt、Platform Engineering 被当 DevOps 改名、SLO 缺失、RAG 文档新鲜度误路由、模型权重只是对象存储路径、owner 缺失、接口契约缺失、artifact lineage 断链、trace 与 SLO 断链、安全成本无 owner、生命周期阶段缺失、工具名混淆、事故路由错误和团队交接缺失等 bad case；输出 route error rate、hard blocker count、failed cases、failed gates 和 boundary gate，并解释为什么 AI 平台项目要证明职责、接口、血缘、SLO、安全成本和事故路由都可审计。

扩展要求：补充 AI 加速器选型和容量审计模块，用 0 依赖脚本实现 toy `MiniAcceleratorSelectionAudit`，覆盖 peak compute fit、memory capacity fit、memory bandwidth fit、interconnect bandwidth fit、low precision support、software stack maturity、kernel library readiness、distributed communication readiness、training memory budget、inference KV cache budget、workload hardware fit、cloud self build decision、cost power capacity awareness、profiling observability readiness、fallback portability plan 和 selection risk governance；输入 toy accelerator cases 覆盖只看峰值 TFLOPS、显存太小、decode 带宽被忽略、多卡互联被忽略、低精度支持缺失、软件栈不成熟、kernel 库缺口、collective 通信缺口、训练状态 OOM、KV cache OOM、工作负载不匹配、云上 / 自建无依据、成本电力忽略、无 profiler 指标、无迁移预案和厂商锁定无人负责等 bad case；输出 70B BF16 权重显存、70B 训练状态显存、KV cache 显存、roofline bound、hard blocker count、failed cases、failed gates 和 accelerator gate，并解释为什么硬件选型不是比较单卡峰值，而是容量、带宽、互联、软件生态、成本、电力、供应和迁移风险的统一门禁。

扩展要求：补充显存和带宽瓶颈审计模块，用 0 依赖脚本实现 toy `MiniBandwidthBottleneckAudit`，覆盖 vram capacity accounting、HBM bandwidth model、PCIe transfer awareness、NVLink topology awareness、NVSwitch all-to-all awareness、inter-node network awareness、KV cache growth accounting、training state memory accounting、communication volume accounting、topology-aware parallel group、dataloader storage I/O awareness、checkpoint I/O awareness、offload penalty awareness、overlap fusion optimization、observability metric coverage 和 bandwidth bottleneck gate；输入 toy bandwidth cases 覆盖显存对象漏算、HBM 带宽被忽略、PCIe 拷贝隐藏、NVLink 拓扑未知、误以为一定有 NVSwitch、机间网络忽略、KV cache 增长漏算、训练状态低估、all-reduce 通信量缺失、parallel group 不拓扑感知、dataloader / storage 未测、checkpoint 阻塞、offload 经 PCIe 无上限、无 overlap / fusion 方案、关键指标缺失和没有带宽门禁等 bad case；输出 HBM / PCIe / NVLink 传输时间、KV cache 显存、扩展效率、hard blocker count、failed cases、failed gates 和 bandwidth gate，并解释为什么 AI Infra dashboard 不能只画 GPU utilization，而要能定位 HBM、PCIe、GPU 间互联、机间网络、存储和 checkpoint 的实际瓶颈。

扩展要求：补充训练效率审计模块，用 0 依赖脚本实现 toy `MiniTrainingEfficiencyAudit`，覆盖 tokens throughput accounting、step time breakdown coverage、GPU utilization interpretation、MFU estimation、HFU estimation、model FLOPs accounting、hardware peak accounting、communication ratio tracking、I/O dataloader tracking、checkpoint overhead tracking、rank skew detection、scaling efficiency tracking、padding waste awareness、recompute overhead awareness、loss correctness coupling 和 training efficiency gate；输入 toy training profiles 覆盖只报 GPU utilization、未统计 tokens/s、没有 step time breakdown、未估算 MFU、HFU 与 MFU 不区分、model FLOPs 算错、hardware peak 口径未知、通信占比缺失、dataloader / I/O 未测、checkpoint spike 忽略、rank skew 隐藏、scaling efficiency 缺失、padding waste 忽略、recompute overhead 忽略、训练很快但 loss 错和没有效率门禁等 bad case；输出 tokens/s、step time breakdown、MFU、HFU、communication ratio、I/O ratio、rank skew、scaling efficiency、hard blocker count、failed cases、failed gates 和 training efficiency gate，并解释为什么训练效率 dashboard 要同时证明“跑得快、硬件用得有效、扩展得动、训练仍然正确”。

扩展要求：补充大模型任务画像审计模块，用 0 依赖脚本实现 toy `MiniTaskProfileAudit`，覆盖 workload type classification、resource shape completeness、pretraining profile accuracy、SFT iteration profile accuracy、RLHF pipeline profile accuracy、evaluation reproducibility profile、serving SLO profile、RAG freshness retrieval profile、Agent tool runtime profile、multimodal resource profile、scheduler policy fit、observability metric fit、cost model fit、artifact lineage fit、safety governance fit 和 task profile gate；输入 toy workload profiles 覆盖 generic AI job、资源向量缺维度、预训练缺 checkpoint、SFT 缺 dataset version、RLHF 忽略 rollout、评估不可复现、推理缺 TTFT / TPOT、RAG 忽略 freshness、Agent 缺 tool trace、多模态 payload 无上限、调度只有一个 FIFO 队列、只看 GPU utilization、成本只按 token 估算、artifact lineage 缺失、安全治理缺失和没有任务画像门禁等 bad case；输出 batch job time、serving SLO pass rate、Agent cost、hard blocker count、failed cases、failed gates 和 task profile gate，并解释为什么 AI Infra dashboard 要先区分预训练、SFT、RLHF、评估、推理、RAG、Agent 和多模态工作负载，再设计资源池、调度策略、监控指标、成本模型和治理门禁。

扩展要求：补充 GPU 集群拓扑审计模块，用 0 依赖脚本实现 toy `MiniGPUClusterTopologyAudit`，覆盖 scale-up domain fit、PCIe NUMA locality、NVLink NVSwitch locality、GPU NIC affinity、inter-node fabric readiness、rack locality awareness、oversubscription awareness、collective communication fit、parallel group placement、storage checkpoint locality、fault domain isolation、power cooling capacity fit、resource pool isolation、topology-aware scheduling、observability topology coverage 和 GPU cluster gate；输入 toy cluster cases 覆盖 scale-up 域缺失、PCIe / NUMA 未知、NVLink / NVSwitch 拓扑忽略、GPU-NIC 亲和性缺失、机间 fabric 未就绪、rack locality 缺失、oversubscription 未知、collective 未建模、parallel group 随机放置、checkpoint 远端路径、单 rack 故障域过大、电力散热超配、训练推理混池、拓扑感知调度关闭、缺拓扑观测指标和没有 GPU 集群门禁等 bad case；输出 total GPUs、total HBM、scale-up / scale-out all-reduce time、rack fault blast radius、oversubscription ratio、hard blocker count、failed cases、failed gates 和 GPU cluster gate，并解释为什么 AI Infra dashboard 不能只按 GPU 数量展示容量，而要把单机拓扑、机间网络、机柜、存储、故障域、电力散热、资源池和调度决策放进同一套拓扑门禁。

扩展要求：补充网络通信审计模块，用 0 依赖脚本实现 toy `MiniNetworkCommunicationAudit`，覆盖 bandwidth unit accounting、latency jitter tracking、RDMA capability fit、GPUDirect RDMA path、InfiniBand fabric readiness、RoCE congestion losslessness、Ethernet fallback scope、collective operation modeling、NCCL topology runtime fit、AllReduce cost estimation、AllGather ReduceScatter cost、rank straggler detection、packet error retransmit tracking、topology congestion awareness、scheduler network locality 和 network communication gate；输入 toy network cases 覆盖带宽单位混淆、延迟抖动忽略、RDMA 缺失、GDR 路径缺失、InfiniBand fabric 未验证、RoCE 缺 PFC / ECN / 拥塞控制、普通以太网承载大规模预训练、collective 未建模、NCCL 拓扑未知、AllReduce 成本缺失、AllGather / ReduceScatter 忽略、rank straggler 隐藏、packet error / retransmit 未追踪、拓扑拥塞忽略、调度不看网络 locality 和没有网络通信门禁等 bad case；输出 Gbps 到 GiB/s 换算、传输耗时、ring all-reduce 耗时、all-gather 耗时、jitter ratio、retransmit rate、hard blocker count、failed cases、failed gates 和 network communication gate，并解释为什么 AI Infra dashboard 需要同时展示链路指标、collective 指标、rank 差异、NCCL 拓扑、错误重传、拥塞路径和调度 locality，而不是只展示网卡峰值带宽。

扩展要求：补充存储体系审计模块，用 0 依赖脚本实现 toy `MiniStorageSystemAudit`，覆盖 capacity tier fit、throughput IOPS fit、local NVMe cache fit、shared FS metadata fit、object store authority fit、data lake governance fit、training shard format fit、small file amplification control、dataloader cache hit tracking、checkpoint write recovery fit、model weight load cache fit、artifact lineage metadata fit、consistency commit integrity、security compliance fit、lifecycle cost governance 和 storage system gate；输入 toy storage cases 覆盖容量不分层、吞吐 / IOPS 未实测、本地缓存缺失、共享文件系统 metadata 过载、对象存储被当 POSIX 高频训练源、数据湖治理缺失、训练格式仍是 raw JSON、小文件未 shard、cache hit 未追踪、checkpoint 未做恢复测试、模型权重冷启动无缓存、artifact 血缘缺失、commit / checksum 缺失、安全审计缺失、生命周期策略缺失和没有存储门禁等 bad case；输出数据扫描耗时、checkpoint 写入和恢复耗时、metadata amplification、cache hit rate、月度存储成本、hard blocker count、failed cases、failed gates 和 storage system gate，并解释为什么 AI Infra dashboard 要把容量、吞吐、metadata、缓存、checkpoint、模型加载、artifact 血缘、安全和成本生命周期放进同一套存储门禁。

扩展要求：补充 checkpoint 生命周期审计模块，用 0 依赖脚本实现 toy `MiniCheckpointLifecycleAudit`，覆盖 checkpoint object completeness、shard layout fit、async save overlap、write bandwidth fit、metadata commit integrity、checksum manifest validation、restore replay readiness、dataloader RNG state capture、distributed rank state capture、retention policy fit、lifecycle cost governance、cross-region replication fit、security access control、resume SLO tracking、failure drill coverage 和 checkpoint lifecycle gate；输入 toy checkpoint cases 覆盖只保存模型权重、单大文件、同步阻塞保存、写入带宽未知、metadata 先标 committed、checksum 缺失、从未恢复演练、RNG 状态缺失、rank state 缺失、无限保留、冷归档不用、无跨区副本、权限开放、resume SLO 缺失、故障演练缺失和没有 checkpoint 生命周期门禁等 bad case；输出 shard size、保存耗时、异步可见阻塞、恢复耗时、最大丢失进度、月度保留成本、hard blocker count、failed cases、failed gates 和 checkpoint lifecycle gate，并解释为什么 checkpoint 项目不能只看目录里有没有文件，而要证明训练状态完整、恢复连续、成本可控、权限可审计、故障可演练。

扩展要求：补充容器环境审计模块，用 0 依赖脚本实现 toy `MiniContainerEnvironmentAudit`，覆盖 image digest reproducibility、base layer cache fit、CUDA driver framework compatibility、GPU runtime visibility、dependency lock coverage、training serving image separation、image size startup fit、build pipeline smoke test、security scan signing、secret data exclusion、runtime hardening fit、registry access governance、environment metadata capture、multi-tenant mount isolation、NCCL RDMA runtime fit 和 container environment gate；输入 toy container cases 覆盖只记录 latest tag、layer cache 缺失、宿主机 driver 太旧、GPU runtime 缺失、依赖未锁定、训练镜像直接上推理、镜像过大、缺 smoke test、镜像未签名且有 critical 漏洞、密钥或模型权重打进镜像、root / privileged 运行、registry 公开、环境 metadata 缺失、wildcard hostPath、RDMA 不可见和没有容器环境门禁等 bad case；输出 layer cache hit、镜像拉取耗时、冷启动耗时、依赖锁定覆盖率、driver margin、critical 漏洞数、hard blocker count、failed cases、failed gates 和 container environment gate，并解释为什么 AI Infra dashboard 需要把镜像 digest、CUDA 兼容、GPU runtime、依赖锁定、安全扫描、多租户挂载、registry 权限和环境 metadata 放进同一套容器门禁。

扩展要求：补充 Kubernetes GPU 资源管理审计模块，用 0 依赖脚本实现 toy `MiniKubernetesGPUAudit`，覆盖 device plugin readiness、GPU extended resource fit、GPU request limit integrity、gang scheduling readiness、fragmentation control、topology aware placement、node label affinity fit、taint toleration fit、MIG sharing policy fit、quota namespace governance、training operator readiness、inference service readiness、GPU monitoring mapping、multi-tenant isolation、pending troubleshooting coverage 和 Kubernetes GPU gate；输入 toy K8s GPU cases 覆盖 device plugin 缺失、未声明 `nvidia.com/gpu`、request / limit 不一致、没有 gang scheduling、碎片化严重、拓扑被忽略、label / affinity 缺失、taint 无 toleration、预训练误用 time slicing、quota 缺失、训练 operator 缺失、推理 SLO 缺失、GPU 监控无法映射到 Pod、多租户隔离缺失、Pending 原因不可解释和没有 Kubernetes GPU 门禁等 bad case；输出 GPU 分配率、碎片化比例、gang 可行性、租户配额占用率、拓扑得分、hard blocker count、failed cases、failed gates 和 Kubernetes GPU gate，并解释为什么 AI Infra dashboard 不能只画 GPU utilization，而要把 K8s device plugin、调度约束、quota、拓扑、租户隔离和排障事件做成资源治理门禁。

扩展要求：补充训练调度治理审计模块，用 0 依赖脚本实现 toy `MiniTrainingSchedulerAudit`，覆盖 workload resource shape、queue policy coverage、priority governance、quota usage control、fair share accounting、gang scheduling fit、backfilling safety、preemption checkpoint safety、fragmentation control、topology aware scheduling、checkpoint scheduler coupling、cost attribution control、scheduler observability、failure requeue readiness、anti starvation control 和 training scheduler gate；输入 toy scheduler cases 覆盖资源画像缺网络或 checkpoint、队列策略缺失、优先级无边界、配额超限、公平性未统计、gang disabled、backfilling 不安全、抢占无 checkpoint、碎片治理缺失、拓扑被忽略、checkpoint 未耦合调度器、成本不可归因、调度观测缺失、失败不能重排、长期饥饿无保护和没有训练调度门禁等 bad case；输出 queue pending P95、quota ratio、dominant share、weighted share ratio、preemption loss、backfill safety、fragmentation ratio、topology score、hard blocker count、failed cases、failed gates 和 training scheduler gate，并解释为什么 AI Infra dashboard 需要把 queue、quota、fair share、gang、backfilling、preemption、checkpoint、topology、cost、observability 和 anti-starvation 做成训练调度治理闭环，而不是只展示 GPU utilization。

扩展要求：补充多租户隔离审计模块，用 0 依赖脚本实现 toy `MiniMultiTenantIsolationAudit`，覆盖 resource quota isolation、identity namespace binding、RBAC ABAC permission fit、data access boundary、data classification lineage、network policy isolation、runtime security boundary、image supply chain boundary、secret scope rotation、logs trace redaction、cost attribution coverage、prod experiment separation、cross tenant sharing governance、audit evidence readiness、blast radius control 和 multi-tenant isolation gate；输入 toy tenant cases 覆盖 namespace 无 quota、身份和 namespace 不一致、权限通配、跨租户数据访问未阻断、restricted 数据产物被降级、网络默认互通、runtime privileged / hostPath / root、未签名镜像放行、长期共享高权限密钥、日志 / trace 未脱敏、成本不可归因、生产和实验混池、共享资源无版本和 owner、审计日志缺失、单事故影响多个租户和没有多租户隔离门禁等 bad case；输出 quota ratio、unauthorized block rate、artifact level propagation、secret exposure rate、cost attribution rate、blast radius ratio、hard blocker count、failed cases、failed gates 和 multi-tenant isolation gate，并解释为什么 AI Infra dashboard 需要把 resource、identity、permission、data、network、runtime、image、secret、logs、cost、environment、sharing、audit 和 blast radius 做成多租户隔离闭环，而不是只展示 namespace 列表。

扩展要求：补充集群容量规划审计模块，用 0 依赖脚本实现 toy `MiniClusterCapacityPlanningAudit`，覆盖 workload forecast coverage、GPU count capacity fit、GPU type mix fit、training queue SLO fit、serving peak SLO fit、network bandwidth capacity fit、storage throughput capacity fit、storage capacity lifecycle fit、utilization headroom fit、failure redundancy fit、growth forecast fit、cost budget fit、pool separation fit、quota burst governance、observability forecast feedback 和 cluster capacity planning gate；输入 toy capacity cases 覆盖任务画像缺失、GPU 数低于需求、GPU 型号不匹配、训练队列超 SLO、推理峰值被忽略、网络带宽不足、存储吞吐未实测、checkpoint 生命周期容量不足、目标利用率过高、无故障冗余、增长预测缺失、成本超预算、训练推理混池、quota / burst 无治理、observability 缺预测回填和没有容量规划门禁等 bad case；输出训练 GPU 需求、推理实例需求、网络余量、存储余量、checkpoint 容量、hard blocker count、failed cases、failed gates 和 cluster capacity planning gate，并解释为什么 AI Infra dashboard 需要把 GPU-hours、训练队列、推理峰值、网络、存储、余量、成本、资源池隔离和预测偏差做成容量治理闭环，而不是只展示 GPU 总数和 utilization。

扩展要求：补充训练平台生命周期审计模块，用 0 依赖脚本实现 toy `MiniTrainingPlatformLifecycleAudit`，覆盖 training job contract、config validation、resource quota binding、image code reproducibility、dataset lineage permission、launcher distributed fit、checkpoint resume policy、observability events metrics、experiment tracking lineage、artifact registry linkage、failure recovery classification、security audit control、cost attribution control、developer self service、lifecycle state machine 和 training platform gate；输入 toy TrainingJob cases 覆盖契约缺字段、未 dry run、quota 超额、镜像只用 latest、数据权限缺失、launcher 进程数和 GPU 数不匹配、checkpoint 未验证恢复、events 缺失、experiment tracking 缺 seed、artifact 未注册、失败盲目重试、security audit 缺失、成本未归因、self-service 缺状态页、状态机非法跳转和没有平台门禁等 bad case；输出 reproducibility field coverage、lifecycle event coverage、max lost steps、artifact lineage links、cost attribution rate、hard blocker count、failed cases、failed gates 和 training platform gate，并解释为什么训练平台不是脚本启动器，而是把 Job / Queue / Launcher / Checkpoint / Tracking / Registry / Audit 串成可复现、可恢复、可治理的训练生命周期系统。

扩展要求：补充训练任务提交系统审计模块，用 0 依赖脚本实现 toy `MiniTrainingSubmissionAudit`，覆盖 trainingjob schema completeness、required field coverage、image digest binding、code commit diff binding、dataset version permission、structured command safety、final config snapshot、distributed resource consistency、checkpoint URI resume validation、logging metrics destination、queue priority policy binding、quota dry run admission、idempotency duplicate control、template version governance、submit state machine validity、submission audit trace 和 training submission gate；输入 toy submission cases 覆盖 schema 缺失、owner 缺失、镜像只用 latest、代码只写 branch、数据 latest / 权限缺失、任意 shell 字符串命令、最终配置未快照、分布式资源 shape 不一致、checkpoint output 不可写、日志指标缺失、priority 未审批、quota / dry run 失败、缺 client request id、模板 latest、状态机非法跳转、audit trace 缺 final spec hash 和没有提交门禁等 bad case；输出 required field coverage、immutable binding coverage、distributed world size、duplicate created count、hard blocker count、failed cases、failed gates 和 training submission gate，并解释为什么 AI Infra dashboard 需要把 TrainingJob schema、镜像 / 代码 / 数据绑定、命令结构、配置快照、队列准入、幂等、模板版本、状态机和审计 trace 做成提交治理闭环，而不是只展示提交按钮和任务列表。

扩展要求：补充分布式训练启动器审计模块，用 0 依赖脚本实现 toy `MiniDistributedLauncherAudit`，覆盖 resource world size consistency、rank local rank mapping、rendezvous endpoint readiness、GPU binding visibility、launcher adapter fit、torchrun argument fit、deepspeed config fit、megatron parallel consistency、ray runtime fit、network NCCL readiness、log rank aggregation、failure stage classification、elastic training safety、checkpoint launcher coupling、scheduler launcher handoff、launcher audit trace 和 distributed launcher gate；输入 toy launcher cases 覆盖 world size 与资源分配不一致、rank 重复、rendezvous 缺失、GPU 绑定不足、adapter 选错、torchrun 缺 node rank、DeepSpeed config 错误、Megatron tensor / pipeline / data parallel 乘积不一致、Ray scaling config 缺失、NCCL 网卡缺失、只采 rank 0 日志、失败阶段未分类、elastic 缺 checkpoint 安全、checkpoint 未绑定 launcher 状态、scheduler handoff 缺 node rank、audit trace 缺失和没有 launcher gate 等 bad case；输出 world size、Megatron world size、global batch、smoke、metrics、hard blocker count、failed cases、failed gates 和 distributed launcher gate，并解释为什么 AI Infra dashboard 需要把 torchrun、DeepSpeed、Megatron、Ray、rank、world size、rendezvous、GPU 绑定、NCCL、日志、失败恢复、checkpoint 和调度交接放进启动治理闭环，而不是只展示启动命令字符串。

扩展要求：补充训练配置管理审计模块，用 0 依赖脚本实现 toy `MiniTrainingConfigManagementAudit`，覆盖 config source order defined、final config snapshot frozen、required config field coverage、config schema type validation、batch parallel consistency、immutable version binding、environment version capture、reproducibility seed boundary、experiment tracking linkage、hyperparameter sweep trace、checkpoint resume compatibility、release config coupling、config permission approval、config diff readiness、config audit trace 和 training config gate；输入 toy config cases 覆盖配置来源顺序缺失、最终配置未冻结、必填字段缺失、schema 类型或范围错误、batch / parallel 不一致、dataset latest / image tag / code branch 漂移、环境版本缺失、随机性边界缺失、experiment tracking 未记录最终配置、sweep 缺父配置 hash、checkpoint resume 不兼容、发布配置未关联、审批缺失、config diff 缺失、audit trace hash 不一致和没有配置门禁等 bad case；输出 effective batch、world size、required field coverage、reproducibility field coverage、final config hash、smoke、metrics、hard blocker count、failed cases、failed gates 和 training config gate，并解释为什么 AI Infra dashboard 需要把 YAML、CLI override、平台策略、最终配置快照、版本绑定、环境、seed、checkpoint、experiment run、release config、审批和 diff 放进配置治理闭环，而不是只展示配置文件路径。

扩展要求：补充训练可观测性审计模块，用 0 依赖脚本实现 toy `MiniTrainingObservabilityAudit`，覆盖 structured log context、rank log coverage、metric taxonomy coverage、metric dimension scope、event schema lifecycle、state machine validity、attempt retry traceability、trace phase coverage、dashboard diagnostic readiness、alert rule readiness、anomaly detection rules、experiment tracking linkage、retention cost governance、privacy redaction access、cost attribution signal 和 training observability gate；输入 toy observability cases 覆盖日志缺 job / attempt / rank、只采 rank 0 日志、指标分类缺失、指标维度缺失、事件非结构化、状态机非法跳转、attempt id 缺失、trace 阶段缺失、dashboard 只有 loss、告警缺失、异常检测缺失、experiment tracking 未链接、留存策略缺失、日志脱敏缺失、成本归因缺失和没有可观测性门禁等 bad case；输出 rank log coverage、trace phase coverage、state transitions valid、step time breakdown、checkpoint age、smoke、metrics、hard blocker count、failed cases、failed gates 和 training observability gate，并解释为什么 AI Infra dashboard 需要把 logs、metrics、events、traces、状态机、attempt、experiment run、checkpoint、告警、脱敏、留存和成本归因连成同一条训练任务证据链，而不是只展示 loss 曲线或 stdout。

扩展要求：补充 checkpoint 策略审计模块，用 0 依赖脚本实现 toy `MiniCheckpointStrategyAudit`，覆盖 rpo rto budget defined、save trigger policy、checkpoint scope separation、async snapshot consistency、manifest commit integrity、shard metadata resharding、restore selection policy、preemption checkpoint coupling、evaluation best linkage、release checkpoint readiness、retention tier lifecycle、storage cost budget、checkpoint monitoring alerts、restore drill coverage、permission release protection 和 checkpoint strategy gate；输入 toy checkpoint strategy cases 覆盖 RPO / RTO 缺失、保存触发缺失、resume / eval / release 用途混淆、异步 snapshot 缺失、manifest commit 缺失、分片 metadata 缺失、恢复策略只读 latest、抢占不看 checkpoint 新鲜度、eval best 未链接、release checkpoint 未就绪、只保留 latest、存储成本超预算、监控告警缺失、恢复演练缺失、发布权限开放和没有策略门禁等 bad case；输出 max lost minutes、restore minutes、blocking ratio、retention cost、retention kinds、smoke、metrics、hard blocker count、failed cases、failed gates 和 checkpoint strategy gate，并解释为什么 AI Infra dashboard 需要把 checkpoint 保存频率、保存阻塞、异步一致性、恢复选择、抢占、评估、发布、留存、成本、权限、监控和恢复演练放进同一套策略门禁，而不是只展示 checkpoint 路径或 latest step。

扩展要求：补充训练容错审计模块，用 0 依赖脚本实现 toy `MiniTrainingFaultToleranceAudit`，覆盖 fault taxonomy defined、retryability classification、retry budget bounded、backoff policy defined、checkpoint resume readiness、node failure reschedule、GPU health isolation、communication hang detection、OOM handling policy、data permission fast fail、checkpoint commit safety、numeric instability stop rollback、diagnosis report evidence、blacklist precision、user action clarity 和 training fault tolerance gate；输入 toy fault tolerance cases 覆盖故障分类缺失、retryability 错误、重试预算缺失、backoff 缺失、checkpoint resume 字段缺失、节点失败未重调度、GPU 健康未隔离、NCCL hang 未分类、OOM 原样重试、数据权限错误被重试、恢复 uncommitted checkpoint、NaN 盲目重试、诊断报告缺失、黑名单误伤、用户动作不清晰和没有容错门禁等 bad case；输出 lost GPU-hours、retry success rate、waste retry rate、OOM headroom、heartbeat age、resume continuity、smoke、metrics、hard blocker count、failed cases、failed gates 和 training fault tolerance gate，并解释为什么 AI Infra dashboard 需要把故障分类、retryability、attempt / backoff、checkpoint 恢复、节点 / GPU 隔离、NCCL hang、OOM、权限、数值异常、诊断报告、黑名单和用户动作放进同一套容错门禁，而不是只展示“自动重试中”。

扩展要求：补充训练数据供给审计模块，用 0 依赖脚本实现 toy `MiniTrainingDataSupplyAudit`，覆盖 dataset manifest integrity、shard format size fit、small file amplification control、streaming prefetch retry、local cache policy、distributed cache policy、shuffle reproducibility、rank shard assignment、data locality fit、dataloader parallelism fit、H2D copy readiness、bad sample threshold、data supply observability、checkpoint dataloader state、permission version governance 和 training data supply gate；输入 toy data supply cases 覆盖 manifest 缺失、shard 格式不适合、小文件放大、流式读取无预取和重试、本地缓存无版本隔离、分布式缓存不一致、shuffle 不可复现、rank 读重或漏读、跨区域读取、DataLoader worker 不足、H2D copy 阻塞、坏样本超过阈值、观测指标缺失、checkpoint 不保存 dataloader state、权限版本未绑定和没有数据供给门禁等 bad case；输出 data tokens/s、observed data MiB/s、data wait ratio、cache hit rate、bad sample rate、rank balance、smoke、metrics、hard blocker count、failed cases、failed gates 和 training data supply gate，并解释为什么 AI Infra dashboard 需要把 manifest、shard、小文件、streaming、cache、shuffle、rank、locality、DataLoader、H2D、坏样本、观测、恢复状态和权限版本放进同一条数据供给证据链，而不是只展示数据路径或 GPU utilization。

扩展要求：补充训练平台安全审计模块，用 0 依赖脚本实现 toy `MiniTrainingPlatformSecurityAudit`，覆盖 identity runtime binding、RBAC ABAC policy fit、dataset permission purpose、artifact classification propagation、resource quota priority governance、image supply chain trust、runtime code isolation、secret scope rotation、network egress control、log redaction access、model artifact permission、high risk approval、audit log completeness、audit integrity retention、incident response readiness 和 training platform security gate；输入 toy security cases 覆盖共享管理员身份、RBAC 通配 / 过度授权、数据用途未授权、restricted 产物降级、高优先级资源未审批、镜像无 digest / 签名、runtime privileged、密钥长期且泄露、默认允许外联、日志脱敏缺失、模型权重下载越权、高风险审批缺失、审计日志缺失、审计可篡改或留存不足、事件响应缺失和没有安全门禁等 bad case；输出 unauthorized block rate、overprivilege rate、artifact level propagation、secret exposure rate、audit coverage、approval coverage、smoke、metrics、hard blocker count、failed cases、failed gates 和 training platform security gate，并解释为什么 AI Infra dashboard 需要把身份、运行身份、RBAC / ABAC、数据用途、产物等级传播、资源、镜像、运行时、密钥、网络、日志、模型产物、审批、审计和事件响应放进同一套安全门禁，而不是只展示登录状态。

扩展要求：补充训练平台系统设计审计模块，用 0 依赖脚本实现 toy `MiniTrainingPlatformSystemDesignAudit`，覆盖 requirement clarification、trainingjob contract、lifecycle state machine、admission quota policy、scheduler resource fit、distributed launcher fit、data config lineage、checkpoint recovery coupling、observability experiment linkage、fault recovery flow、security audit governance、cost capacity governance、developer self service、interface artifact contract、tradeoff boundary reasoning 和 training platform design gate；输入 toy system design cases 覆盖需求澄清缺恢复 SLO、TrainingJob 缺 final config hash、状态机缺 retrying、准入缺 quota dry run、调度缺 gang / topology、launcher world size 不一致、数据和配置血缘缺 dataset version、checkpoint 未做 restore drill、observability 未链接 traces、容错盲目重试、安全审计缺失、成本无人归因、开发者自助缺状态页、artifact registry 契约缺失、trade-off 边界缺失和没有最终设计门禁等 bad case；输出 world size、effective batch、queue P95 minutes、max lost GPU-hours、trace coverage、cost attribution rate、smoke、metrics、hard blocker count、failed cases、failed gates 和 training platform design gate，并解释为什么训练平台系统设计不是列工具名，而是证明需求、契约、状态、准入、调度、launcher、血缘、checkpoint、观测、容错、安全、成本、自助、接口和取舍都能被审计。

扩展要求：补充推理平台总览审计模块，用 0 依赖脚本实现 toy `MiniInferencePlatformOverviewAudit`，覆盖 request lifecycle coverage、SLO metric contract、model registry readiness、model router policy fit、runtime prefill decode fit、continuous batching readiness、KV cache capacity governance、autoscaling warm pool fit、release rollback control、rate limit degrade protection、safety governance fit、cost attribution optimization、observability trace coverage、multi model governance、developer API self service 和 inference platform gate；输入 toy inference platform cases 覆盖请求生命周期缺 audit、SLO 文档缺失、Model Registry 缺 rollback version、Router 缺 cost budget、runtime 不区分 prefill / decode、continuous batching 不能动态退出、KV cache 缺 admission control、扩缩容缺 warm pool、发布缺 rollback、保护机制缺 circuit breaker、安全治理缺日志脱敏、成本归因缺 model 维度、observability 缺 decode span、多模型治理缺 quota policy、开发者自助缺 usage dashboard 和没有最终推理平台门禁等 bad case；输出 TTFT P95、TPOT P95、E2E P99、tokens/s、output tokens/s、KV cache MiB、KV pressure、cost per 1k tokens、smoke、metrics、hard blocker count、failed cases、failed gates 和 inference platform gate，并解释为什么推理平台不是模型 HTTP 包装，而是请求生命周期、SLO、Model Registry、Router、Runtime、Batching、KV cache、扩缩容、灰度回滚、保护机制、安全、成本、观测、多模型治理和开发者自助的在线服务闭环。

扩展要求：补充模型服务运行时选型审计模块，用 0 依赖脚本实现 toy `MiniRuntimeSelectionAudit`，覆盖 model hardware fit、runtime boundary clarity、model format tokenizer fit、prefill decode scheduler fit、continuous batching fit、KV cache memory manager fit、streaming API fit、quantization accuracy fit、distributed inference fit、observability metrics fit、benchmarking method fit、deployment rollback fit、ecosystem maintenance fit、cost capacity fit、self development threshold 和 runtime selection gate；输入 toy runtime profiles 覆盖模型硬件缺失、平台和 runtime 边界混乱、chat template 缺失、prefill / decode phase metrics 缺失、continuous batching 不能动态退出、KV cache 缺 admission control、streaming 无 backpressure、量化缺质量回归、分布式拓扑未知、observability 缺 decode 指标、benchmark 缺输出长度分布、发布无 rollback、维护状态未知、成本容量缺 KV 预算、自研 runtime 只有模糊规模收益和没有最终选型门禁等 bad case；输出 TTFT P95、TPOT P95、E2E P99、KV cache MiB、KV concurrency limit、feature score、cost per 1k tokens、smoke、metrics、hard blocker count、failed cases、failed gates 和 runtime selection gate，并解释为什么 Triton、vLLM、TGI、SGLang、TensorRT-LLM 和自研 runtime 不能只按框架名比较，而要按模型、硬件、功能、SLO、维护状态、发布回滚、成本容量和团队能力统一评估。

扩展要求：补充 Prefill / Decode / KV 资源画像审计模块，用 0 依赖脚本实现 toy `MiniInferenceResourceProfileAudit`，覆盖 request token profile、prefill phase accounting、decode phase accounting、TTFT TPOT contract、KV cache formula fit、KV capacity admission、paged block management、prefix cache reuse、long context policy、tenant KV isolation、continuous batching policy、PD disaggregation fit、streaming backpressure fit、observability phase metrics、cost capacity model 和 resource profile gate；输入 toy resource profiles 覆盖 token 分布缺失、prefill 未计量、decode 未计量、SLO 缺 TPOT、KV 公式缺 KV heads、KV admission 缺失、paged block table 缺失、prefix cache 缺租户隔离、long context 无上限、tenant quota 缺失、continuous batching 不能动态退出、PD 分离未估 KV transfer、streaming 无 backpressure、observability 缺 prefill 指标、成本模型缺 KV MiB 和没有资源画像门禁等 bad case；输出 TTFT P95、TPOT P95、E2E P99、prefill tokens/s、decode output tokens/s、KV cache MiB、KV pressure、per-token KV KiB、KV concurrency limit、prefix saved prefill ms、cost per 1k tokens、smoke、metrics、hard blocker count、failed cases、failed gates 和 resource profile gate，并解释为什么 LLM serving 的容量规划要同时看输入 token、输出 token、prefill、decode、KV cache、prefix cache、长上下文、多租户、streaming 和成本，而不是只看 QPS 或 GPU utilization。

扩展要求：补充 Continuous Batching / PagedAttention 调度审计模块，用 0 依赖脚本实现 toy `MiniInferenceSchedulerAudit`，覆盖 request arrival profile、continuous batching core、token budget policy、prefill decode balance、paged KV block management、KV capacity admission、long short isolation、tenant priority fairness、cancellation cleanup、streaming backpressure、observability metrics 和 scheduler gate；输入 toy scheduler profiles 覆盖 arrival profile 缺失、静态 batch 不能 dynamic exit、token budget 缺失、chunked prefill 缺失、paged KV 无 free list、KV admission 缺 watermark、长短请求混跑、租户公平缺失、取消后 KV block 泄漏、streaming 无 backpressure、调度指标缺失和没有最终调度门禁等 bad case；再模拟 5 个 toy 请求的动态到达、优先级排序、短请求插入、长 prompt 分 chunk prefill、decode step、running set 动态退出和 KV block 释放，输出 finished order、queue wait、TTFT steps、active sequences、max KV blocks、KV waste、trace tail、smoke、metrics、hard blocker count、failed cases、failed gates 和 scheduler gate，并解释为什么 high-throughput LLM serving 不是简单增大 batch size，而是 scheduler、token budget、PagedAttention block、准入控制、长短请求隔离、租户公平、取消清理和流式背压共同组成的调度闭环。

扩展要求：补充模型路由审计模块，用 0 依赖脚本实现 toy `MiniModelRoutingAudit`，覆盖 request intent profile、model capability profile、permission candidate filter、cost budget policy、latency SLO policy、quality safety policy、fallback chain governance、canary routing stability、realtime health load、route trace coverage、degrade policy control、route config versioning 和 model routing gate；输入 toy requests 和 model registry 覆盖请求画像缺失、模型能力画像缺失、权限过滤缺失、成本预算缺失、延迟 SLO 缺失、质量安全缺失、fallback chain 无界、灰度分桶不稳定、健康负载被忽略、route trace 缺失、降级策略不受控、配置版本缺失和没有最终路由门禁等 bad case；输出 routing decisions、fallback chains、degraded requests、estimated costs、estimated latency、route trace coverage、metrics、hard blocker count、failed cases、failed gates 和 model routing gate，并解释为什么多模型平台不能只按模型名或最低价格转发，而要把权限、能力、成本、SLO、质量、安全、fallback、灰度、健康、trace、降级和配置版本放进同一套可审计路由闭环。

扩展要求：补充推理缓存体系审计模块，用 0 依赖脚本实现 toy `MiniInferenceCacheSystemAudit`，覆盖 request cache profile、cache layer boundary、key version fingerprint、prompt prefix reuse、KV lifecycle management、semantic similarity guard、result cache determinism、tenant permission isolation、TTL staleness control、eviction quota policy、streaming cache policy、cache observability metrics、cost latency savings 和 cache governance gate；输入 toy requests、result cache、prefix cache 和 semantic cache 覆盖请求画像缺失、缓存层边界混淆、key 缺版本、prefix 复用缺失、KV 生命周期泄漏、语义阈值缺失、随机生成被结果缓存、租户隔离缺失、TTL / 过期控制缺失、驱逐配额缺失、streaming 策略缺失、缓存指标缺失、收益模型缺失和没有最终缓存门禁等 bad case；输出 cache decisions、cache layer hits、blocked cache reuses、saved tokens、saved prefill ms、net saved cost、cache trace coverage、metrics、hard blocker count、failed cases、failed gates 和 cache governance gate，并解释为什么推理缓存不是“加一个 Redis”，而是 result / semantic / prompt-prefix / KV 多层缓存的正确性、隔离、一致性、收益和审计闭环。

扩展要求：补充推理自动扩缩容审计模块，用 0 依赖脚本实现 toy `MiniInferenceAutoscalingAudit`，覆盖 traffic token profile、SLO latency contract、queue backlog signal、GPU KV capacity signal、cold start lead time、warm pool readiness、multi metric recommendation、scale up down policy、draining streaming safety、router admission coupling、tenant quota priority、cost budget guard、autoscaling trace coverage 和 autoscaling gate；输入 toy autoscaling windows 覆盖流量 token 画像缺失、SLO 缺失、队列信号缺失、GPU / KV 信号缺失、冷启动忽略、warm pool 缺失、单指标 HPA、扩缩容策略缺失、draining 缺失、router / admission 未联动、租户配额缺失、成本保护缺失、autoscaling trace 缺失和没有最终扩缩容门禁等 bad case；输出 autoscaling recommendations、normal / spike / KV pressure metric replicas、draining decision、warm pool ready、cold start seconds、metrics、hard blocker count、failed cases、failed gates 和 autoscaling gate，并解释为什么 LLM 推理扩缩容不是“QPS 高了加 Pod”，而是 token 负载、SLO、队列、KV、冷启动、热池、缩容安全、路由准入、租户配额和成本共同组成的控制闭环。

扩展要求：补充推理保护策略审计模块，用 0 依赖脚本实现 toy `MiniInferenceProtectionPolicyAudit`，覆盖 request token rate limit、concurrency quota control、admission capacity guard、circuit breaker state machine、retry error classification、retry budget bound、idempotency stage guard、timeout budget allocation、degradation policy control、priority tenant fairness、streaming cancellation cleanup、observability trace coverage、cost budget guard 和 protection gate；输入 toy requests、tenant limits 和 endpoint health 覆盖请求 / token 限流缺失、并发配额缺失、admission 缺队列和 KV 信号、熔断状态机缺失、错误分类缺失、retry budget 缺失、幂等和执行阶段缺失、timeout budget 缺失、降级策略缺失、租户公平缺失、streaming 取消未释放 KV、保护 trace 缺失、成本预算缺失和没有最终保护门禁等 bad case；输出 protection decisions、open endpoints、retry classification、estimated costs、remaining timeout、trace coverage、metrics、hard blocker count、failed cases、failed gates 和 protection gate，并解释为什么推理稳定性不是“失败就重试”，而是限流、准入、熔断、重试、超时、降级、trace 和成本治理共同组成的请求保护链路。

扩展要求：补充推理发布治理审计模块，用 0 依赖脚本实现 toy `MiniInferenceReleaseGovernanceAudit`，覆盖 version bundle trace、model artifact integrity、tokenizer prompt runtime binding、offline eval quality gate、safety eval gate、contract test compatibility、stable bucket assignment、canary ramp control、AB experiment design、sample ratio health、guardrail metric control、rollback readiness、release audit trace、post release monitoring 和 release governance gate；输入 toy release bundle、canary steps、A/B counts、guardrail thresholds 和 rollback target，覆盖版本包缺字段、artifact checksum 缺失、tokenizer / prompt / runtime 未绑定、离线 eval 缺失、安全 eval 缺失、契约测试缺失、随机分桶、canary 放量失控、A/B 设计缺失、sample ratio 未检查、guardrail 缺失、rollback target 缺失、release trace 缺失、上线后监控缺失和没有最终发布门禁等 bad case；输出 release bundle completeness、bucket examples、canary decisions、guardrail failures、A/B result、rollback readiness、metrics、hard blocker count、failed cases、failed gates 和 release governance gate，并解释为什么模型发布不是“新模型全量替换旧模型”，而是版本包、离线评估、稳定分桶、canary、A/B、guardrail、回滚和审计共同组成的发布控制系统。

扩展要求：补充推理平台系统设计审计模块，用 0 依赖脚本实现 toy `MiniInferencePlatformSystemDesignAudit`，覆盖 requirement clarification、request lifecycle coverage、SLO token contract、model registry release、router policy fit、runtime prefill decode、KV scheduler capacity、cache isolation strategy、autoscaling capacity plan、protection policy design、release governance design、tenant security governance、observability trace readiness、cost capacity governance、tradeoff boundary reasoning 和 inference platform design gate；输入 toy design answers 覆盖需求澄清缺 token 分布、请求链路缺 trace、SLO 只写 QPS、Model Registry 缺 rollback、Router 不看权限 / 成本 / SLO、runtime 不区分 prefill / decode、KV 容量不估算、缓存不做租户隔离、扩缩容只看 GPU、保护机制只会重试、发布无 guardrail、多租户安全缺审计、观测缺 prefill / decode span、成本不可归因、trade-off 边界缺失和没有最终系统设计门禁等 bad case；输出 latency summary、capacity plan、KV gate、SLO pass、metrics、hard blocker count、failed case sample、failed gate sample 和 inference platform design gate，并解释为什么系统设计题不是堆 API Gateway、Kubernetes 和 vLLM 名字，而是要证明需求、SLO、路由、runtime、KV、缓存、扩缩容、保护、发布、安全、观测、成本和 trade-off 都能被指标验收。

扩展要求：补充数据平台供给链路审计模块，用 0 依赖脚本实现 toy `MiniDataPlatformSupplyChainAudit`，覆盖 source registry coverage、raw data lake integrity、cleaning policy versioning、dedup contamination guard、PII redaction coverage、quality scoring calibration、dataset builder recipe、dataset manifest completeness、dataset version immutability、streaming shard readiness、permission purpose binding、data lineage coverage、data platform supply observability、read throughput fit、data wait fit 和 data platform supply gate；输入 toy data platform cases 覆盖来源字段缺失、raw lake 可覆盖、清洗策略未版本化、train / eval overlap、PII 未阻断、质量分无校准、builder 配方缺失、manifest 不完整、dataset version 可变、streaming shard 未就绪、权限用途不绑定、血缘覆盖不足、观测指标缺失、读取吞吐不足、data wait 过高和没有最终数据平台供给门禁等 bad case；输出 source coverage、manifest completeness、keep rate、duplicate rate、PII leak rate、lineage coverage、read tokens/s、data wait ratio、permission allowed / denied count、metrics、hard blocker count、failed cases、failed gates 和 data platform gate，并解释为什么 AI Infra dashboard 里的数据平台模块不能只展示数据路径或存储容量，而要证明来源、原始湖、清洗、去重、PII、质量、manifest、版本、权限、血缘、吞吐和训练平台接口都可审计。

扩展要求：补充数据版本、血缘和质量监控审计模块，用 0 依赖脚本实现 toy `MiniDataVersionLineageQualityAudit`，覆盖 dataset version contract、manifest checksum integrity、immutable snapshot policy、delta version diff、lineage graph completeness、impact analysis readiness、schema quality gate、content quality gate、data safety compliance gate、distribution drift monitoring、train/eval leakage monitoring、annotation quality monitoring、synthetic data monitoring、quality alert routing、training model version linkage 和 data version quality gate；输入 toy data governance cases 覆盖 version contract 缺失、manifest checksum 缺失、snapshot 被覆盖、diff report 缺失、lineage 断边、影响分析不可用、schema 失败、重复率升高、PII 未阻断、分布漂移过大、eval 泄漏、标注一致性低、合成比例过高、告警无 owner、ModelVersion 缺数据版本血缘和没有最终数据版本质量门禁等 bad case；输出 manifest completeness、checksum coverage、added / removed sample ratio、lineage coverage、distribution drift TV、schema valid rate、duplicate rate、PII open rate、train/eval overlap rate、annotation agreement、synthetic ratio、impacted models、metrics、hard blocker count、failed cases、failed gates 和 data version quality gate，并解释为什么数据平台 dashboard 不能只展示 lineage 图或质量分，而要把版本契约、manifest、diff、血缘、影响分析、质量门禁、告警路由和 TrainingJob / ModelVersion 追踪放进同一套治理闭环。

扩展要求：补充模型仓库审计模块，用 0 依赖脚本实现 toy `MiniModelArtifactRegistryAudit`，覆盖 model version contract、weight manifest integrity、safe weight format、tokenizer config binding、adapter base compatibility、merge lineage completeness、quantization eval gate、runtime compatibility fit、eval report linkage、safety permission gate、release status governance、rollback alias readiness、artifact lineage completeness、load cache readiness、lifecycle retention policy 和 model registry gate；输入 toy model registry cases 覆盖 ModelVersion 契约缺失、权重 checksum 缺失、不安全权重格式、tokenizer / config hash 错配、adapter base model 错配、merge lineage 缺失、量化质量退化超阈值、runtime 不兼容、eval report 缺失、权限安全不合格、发布审批不足、回滚版本缺失、artifact lineage 断边、加载缓存未准备、生命周期策略缺失和没有最终模型仓库门禁等 bad case；输出 artifact metadata completeness、weight checksum coverage、weight total size、tokenizer config binding、adapter rank ratio、quant quality drop、quant latency speedup、estimated load time、lineage node count、release alias、rollback alias、metrics、hard blocker count、failed cases、failed gates 和 model registry gate，并解释为什么 AI Infra dashboard 里的模型仓库模块不能只展示权重路径，而要证明权重、tokenizer、config、adapter、merge、量化、runtime、eval、安全、发布、回滚、血缘、缓存和生命周期都可审计。

扩展要求：补充通用 Artifact 管理审计模块，用 0 依赖脚本实现 toy `MiniArtifactManagementAudit`，覆盖 artifact metadata contract、dataset artifact manifest、checkpoint artifact recoverability、eval report reproducibility、deployment package completeness、release manifest integrity、checksum integrity gate、artifact lineage completeness、artifact store metadata split、permission access control、lifecycle retention policy、promotion gate readiness、experiment tracking linkage、rollback artifact readiness、deletion dependency safety 和 artifact management gate；输入 toy artifact cases 覆盖元数据缺失、dataset manifest 错误、checkpoint 不可恢复、eval report 不可复现、部署包缺文件、release manifest 可变、checksum 未验证、血缘断边、metadata / blob 分层错误、权限放开、retention 缺失、promotion 缺门禁、实验追踪未绑定、回滚 artifact 缺失、删除依赖不安全和最终 artifact gate 缺失等 bad case；输出 metadata completeness、dataset manifest completeness、checksum coverage、checkpoint recoverable、eval metric count、deployment package completeness、release ref coverage、lineage node count、monthly storage cost、candidate delete safe、artifact size、metrics、hard blocker count、failed cases、failed gates 和 artifact management gate，并解释为什么 AI Infra dashboard 的 artifact 模块不是文件浏览器，而是训练、评估、部署、回滚、审计和成本治理的可复现证据层。

扩展要求：补充实验追踪审计模块，用 0 依赖脚本实现 toy `MiniExperimentTrackingAudit`，覆盖 run metadata contract、parameter config capture、metric curve step capture、log run linkage、sample result diagnosis、code version reproducibility、data version reproducibility、model checkpoint linkage、environment capture、prompt eval config capture、artifact output linkage、cost attribution、run state transition、search index readiness、lineage graph readiness、decision note capture 和 experiment tracking gate；输入 toy experiment runs 覆盖 metadata 缺 owner、参数缺 seed、metric 缺 step、日志 run id 不匹配、样本缺 error type、代码 dirty、数据 manifest 缺失、checkpoint linkage 缺失、环境缺 NCCL、prompt / eval 配置缺 metric definition、artifact 缺 checksum、成本不可归因、状态跳转非法、搜索索引缺 metric、lineage 断边和实验结论缺失等 bad case；输出 metadata completeness、parameter coverage、metric step coverage、sample result coverage、environment coverage、sample error types、success rate、total cost、cost per success、lineage node count、reproducibility ready、metrics、hard blocker count、failed cases、failed gates 和 experiment tracking gate，并解释为什么 AI Infra dashboard 的实验追踪模块不能只展示 loss 曲线，而要证明参数、指标、日志、样本、代码、数据、环境、artifact、成本、状态、搜索、血缘和结论都可复现、可比较、可审计。

扩展要求：补充评估平台审计模块，用 0 依赖脚本实现 toy `MiniEvaluationPlatformAudit`，覆盖 eval dataset contract、offline batch reproducibility、metric definition versioning、LLM judge calibration、human review quality control、pairwise blinding randomization、online eval guardrail、release gate readiness、eval report completeness、slice regression detection、regression suite coverage、eval job scheduler reliability、eval cache key integrity、eval observability、artifact tracking linkage 和 evaluation platform gate；输入 toy eval platform cases 覆盖 dataset 缺版本或切片、离线配置缺评估代码版本、metric 无版本、judge 缺人类校准、人评 gold set 低、pairwise 未盲评、在线安全事件、release gate 缺 rollback、报告缺样本结果、切片退化、回归集覆盖不足、调度缺重试、缓存 key 缺 prompt、观测缺 judge error、artifact lineage 缺失和没有最终平台门禁等 bad case；输出 dataset coverage、contamination rate、offline accuracy、pairwise win rate、human gold accuracy、human pair agreement、judge-human agreement、online guardrail pass、release ready、cache hit rate、report field count、lineage edge count、estimated eval cost、metrics、hard blocker count、failed cases、failed gates 和 evaluation platform gate，并解释为什么 AI Infra dashboard 的评估平台模块不能只展示 benchmark 总分，而要证明数据、指标、judge、人评、在线实验、报告、调度、缓存、观测、artifact、发布和回滚证据都可复现、可比较、可审计。

扩展要求：补充特征向量索引基础设施审计模块，用 0 依赖脚本实现 toy `MiniFeatureEmbeddingIndexAudit`，覆盖 feature definition contract、offline online consistency、point in time correctness、embedding version contract、chunk embedding lineage、vector index build readiness、ANN quality latency gate、metadata permission filter、shadow index switch readiness、retrieval trace completeness、feature embedding lineage graph、multi tenant isolation、quality monitoring metrics、cost capacity governance、RAG agent integration 和 feature embedding index gate；输入 toy feature embedding index cases 覆盖特征定义缺字段、offline / online transform 不一致、point-in-time 未来泄漏、embedding model / dimension / normalize 缺版本、chunk 缺 offset / checksum / ACL、索引维度或 metric 不匹配、ANN recall 低或 P95 超阈值、metadata filter 缺 tenant / ACL、shadow index 缺 canary / rollback、retrieval trace 缺 index version / candidate ids、lineage graph 断边、跨租户命中未阻断、质量监控缺 permission leak、构建成本不可归因、RAG / Agent 引用缺 source pointer 和没有最终基础设施门禁等 bad case；输出 feature contract coverage、offline online skew rate、point in time leak rate、embedding dimension、embedding norm ok、chunk embedding coverage、bruteforce top3、permission filtered top3、cross tenant blocked、ANN recall、retrieval P95、vector memory、shadow index ready、lineage edge count、estimated build cost、metrics、hard blocker count、failed cases、failed gates 和 feature embedding index gate，并解释为什么 AI Infra dashboard 的特征向量模块不能只展示向量库 QPS，而要证明特征、embedding、chunk、索引、过滤、trace、血缘、租户、质量、成本、RAG / Agent 集成和回滚证据都可审计。

扩展要求：补充 RAG / Agent 平台存储审计模块，用 0 依赖脚本实现 toy `MiniRAGAgentStorageAudit`，覆盖 knowledge base contract、document chunk version contract、sync delete propagation、ACL permission enforcement、retrieval trace completeness、prompt assembly trace、citation version binding、agent definition versioning、tool definition contract、tool permission gate、tool call trace completeness、execution trace replay readiness、memory privacy lifecycle、trace privacy retention、cost attribution governance 和 RAG agent storage gate；输入 toy RAG agent storage cases 覆盖知识库缺 owner、chunk 缺 checksum、源删除未传播到 tombstone、无权限 chunk 进入 prompt、retrieval trace 缺 query embedding version、prompt assembly 缺 hash、citation 缺 document version、agent definition 未版本化、tool schema 缺失、高风险工具绕过权限、tool call trace 缺权限决策、execution replay 缺 tool output、敏感 memory 未阻断、trace 无脱敏 / TTL、成本缺 tenant 和没有最终 storage gate 等 bad case；输出 kb contract coverage、document version coverage、chunk citation coverage、permission filtered chunks、retrieval trace complete、prompt hash ready、citation version bound、tool schema coverage、dangerous tool blocked、tool trace complete、trace replay ready、memory private blocked、trace redaction coverage、estimated run cost、audit event count、metrics、hard blocker count、failed cases、failed gates 和 RAG agent storage gate，并解释为什么 AI Infra dashboard 的 RAG / Agent 平台模块不能只展示向量库 collection 或日志数，而要证明知识库、文档、chunk、citation、agent、tool、memory、trace、权限、隐私、成本、删除传播和回放证据都可审计。

扩展要求：补充 AI Infra 可观测性审计模块，用 0 依赖脚本实现 toy `MiniAIInfraObservabilityAudit`，覆盖 signal inventory coverage、metric contract completeness、SLO error budget readiness、latency quantile guard、trace span coverage、log event structure、correlation ID coverage、cardinality budget control、training observability、inference observability、data quality observability、RAG agent observability、cost observability、privacy redaction retention、alert actionability 和 observability platform gate；输入 toy telemetry cases 覆盖 signals 缺 events、metric 缺 owner、SLO 错误预算烧穿、p99 超阈值、trace 缺 decode span、日志缺 trace id、correlation ID 覆盖不足、request id 进入 metrics label、训练 data wait 过高、推理 KV cache pressure 过高、数据质量门禁失败、RAG / Agent tool trace 缺失、成本缺 tenant 归因、隐私脱敏和 TTL 不合格、告警无行动性和没有最终 observability gate 等 bad case；输出 signal coverage、metric contract coverage、availability、error budget remaining、latency p99、trace span coverage、log structure coverage、event timeline coverage、correlation ID coverage、cardinality estimate、training tokens/s、inference TTFT p95、RAG agent trace ready、cost per 1k tokens、redaction coverage、actionable alerts、metrics、hard blocker count、failed cases、failed gates 和 observability gate，并解释为什么 AI Infra dashboard 不能只展示 GPU utilization，而要证明 metrics、logs、traces、events、SLO、成本、隐私、告警和事故复盘证据都可审计。

扩展要求：补充训练故障定位审计模块，用 0 依赖脚本实现 toy `MiniTrainingFaultDiagnosisAudit`，覆盖 training fault evidence coverage、lifecycle event timeline、rank log completeness、loss anomaly diagnosis、NaN Inf guard、update health check、hang straggler detection、OOM phase memory evidence、communication bottleneck diagnosis、IO data bottleneck diagnosis、checkpoint integrity、resume continuity、data fault isolation、config code diff readiness、minimal reproduction readiness 和 training fault diagnosis gate；输入 toy training incident cases 覆盖故障证据缺失、生命周期事件乱序、rank 日志缺失、loss anomaly 缺异常 batch、NaN / Inf finite check 缺失、梯度更新不健康、hang 无可疑 rank、OOM 阶段未知、通信慢缺 NCCL 日志、I/O 慢缺 worker queue 证据、checkpoint checksum 缺失、resume step 不连续、数据异常缺 diff report、配置 diff 缺失、最小复现缺单机试验和没有最终训练故障定位门禁等 bad case；输出 evidence coverage、timeline events、rank log coverage、loss spike、NaN / Inf rate、nonzero grad ratio、hang detected、OOM phase、memory peak、communication ratio、straggler ratio、data wait ratio、cache hit rate、checkpoint integrity、resume ready、data fault rate、config diff keys、minimal repro ready、metrics、hard blocker count、failed cases、failed gates 和 training fault diagnosis gate，并解释为什么 AI Infra dashboard 里的训练故障页不能只展示 failed 状态或最后一段日志，而要证明事件、rank、loss、梯度、显存、通信、I/O、checkpoint、resume、数据、diff、最小复现、runbook 和复盘证据都可审计。

扩展要求：补充 AI Infra 成本治理审计模块，用 0 依赖脚本实现 toy `MiniAICostGovernanceAudit`，覆盖 usage metering coverage、cost attribution labels、GPU cost efficiency、training waste control、inference unit cost、cache savings accounting、storage lifecycle governance、network egress governance、artifact dependency safety、budget quota enforcement、cost anomaly alerting、tenant model chargeback、dashboard drilldown readiness、optimization recommendation trace、SLO quality cost tradeoff 和 cost governance gate；输入 toy cost cases 覆盖 usage 缺 token 计量、标签缺 cost center、GPU idle 过高、失败训练任务成本过高、推理 cost per 1k tokens 超阈值、缓存权限不安全、存储无 retention policy、跨地域网络成本过高、artifact 删除仍有回滚依赖、预算超阈值、成本告警无 owner、chargeback 缺模型版本、dashboard 不能下钻 request slice、优化建议未评估质量 / SLO 风险、降本伤害质量和没有最终成本治理门禁等 bad case；输出 GPU job cost、tokens per GPU hour、failed job cost、cost per 1k tokens、cache saved cost、storage monthly cost、network egress cost、budget used、idle GPU hours、unit margin、cost center count、metrics、hard blocker count、failed cases、failed gates 和 cost governance gate，并解释为什么 AI Infra 成本 dashboard 不能只是账单看板，而要把 usage、attribution、budget、quota、alerts、showback / chargeback、artifact dependency、SLO / quality trade-off 和优化建议放进同一套闭环。

扩展要求：补充 AI Infra 资源利用率治理审计模块，用 0 依赖脚本实现 toy `MiniResourceUtilizationAudit`，覆盖 resource metric contract、effective utilization accounting、fragmentation control、topology binpacking readiness、colocation SLO guard、preemption checkpoint safety、low priority reclaim policy、elastic training safety、inference capacity utilization、warm pool headroom policy、quota fairness borrowing、scheduler observability、dashboard drilldown readiness、reliability headroom guard、cost SLO tradeoff control 和 resource utilization gate；输入 toy resource utilization cases 覆盖指标缺 fragmentation、有效利用率未扣无效产出、碎片失控、bin packing 不看拓扑、混部 p99 抖动、抢占无 checkpoint、低优先级队列不可回收、弹性训练 batch 漂移、推理 p99 超 SLO、warm pool 无策略、quota borrowing 不可归还、scheduler 缺 event trace、dashboard 不能下钻 endpoint、headroom 不足、优化建议伤害 SLO 和没有最终资源利用率门禁等 bad case；输出 allocation rate、active utilization、effective utilization、fragmentation ratio、colocation latency delta、step delta、preemption loss、global batch、adjusted grad accumulation、good output tokens/s、warm pool cost、cold start penalty、headroom、dominant share、borrowed GPU、metrics、hard blocker count、failed cases、failed gates 和 resource utilization gate，并解释为什么 AI Infra dashboard 不能只画 GPU utilization，而要把有效产出、碎片、混部、抢占、弹性训练、推理容量、warm pool、配额公平和可靠性余量做成一套资源治理闭环。

扩展要求：补充 AI Infra 安全治理审计模块，用 0 依赖脚本实现 toy `MiniAIInfraSecurityGovernanceAudit`，覆盖 identity workload binding、RBAC ABAC policy fit、secret lifecycle management、data compliance classification、PII sensitive data control、tenant isolation boundary、model access control、model output safety gate、RAG permission enforcement、agent tool safety gate、supply chain integrity、model artifact integrity、runtime security boundary、log trace privacy governance、audit incident response readiness 和 security governance gate；输入 toy security cases 覆盖共享管理员身份、RBAC / ABAC 缺默认拒绝、密钥泄露、数据训练授权缺失、PII 脱敏不足、跨租户命中、模型下载权限缺失、高风险输出未人审、RAG 未阻断无权限 chunk、Agent 工具越权、供应链 artifact 未签名、模型 artifact 签名缺失、runtime root 风险、日志 trace 脱敏不足、响应 runbook 缺失和没有最终安全治理门禁等 bad case；输出 identity coverage、overprivilege rate、secret exposure rate、secret rotation coverage、compliance coverage、PII redaction coverage、sensitive block rate、tenant leak rate、output safety pass rate、RAG block rate、tool confirm coverage、supply chain coverage、runtime hardening coverage、log redaction coverage、audit coverage、incident response ready、metrics、hard blocker count、failed cases、failed gates 和 security governance gate，并解释为什么 AI Infra 安全不能只靠 API 鉴权，而要把身份、权限、密钥、数据、模型、RAG、Agent、供应链、runtime、日志、审计和响应纳入同一套防御性平台门禁。

扩展要求：补充审计、留存、事故复盘和变更管理审计模块，用 0 依赖脚本实现 toy `MiniAuditChangeGovernanceAudit`，覆盖 audit event schema completeness、critical operation audit coverage、audit log integrity retention、log retention policy fit、log minimization redaction、trace privacy sampling、incident timeline completeness、impact detection response metrics、root cause systemic analysis、postmortem action item closure、change record completeness、high risk change approval、rollout rollback readiness、change freeze error budget policy、audit postmortem change linkage 和 governance loop gate；输入 toy audit / change cases 覆盖 audit schema 缺 trace id、关键操作审计不足、审计日志不可防篡改、留存策略缺删除请求、日志最小化不足、Trace 敏感信息未降采样、事故时间线不完整、响应指标超阈值、根因停在个人失误、行动项关闭率低、变更记录缺 rollback、高风险变更审批不足、灰度回滚不就绪、冻结期仍放行高风险变更、audit / postmortem / action item 无链路和没有最终治理闭环门禁等 bad case；输出 audit schema coverage、critical audit coverage、immutable coverage、retention policy fit、redaction coverage、log minimization rate、trace sample rate、timeline coverage、MTTD、MTTA、MTTR、root cause coverage、action closure rate、change record coverage、freeze execution rate、loop coverage、metrics、hard blocker count、failed cases、failed gates 和 governance loop gate，并解释为什么 AI Infra dashboard 不能只展示日志查询，而要把审计事件、日志留存、Trace 隐私、事故复盘、行动项关闭、变更记录、灰度回滚、冻结策略和回归验证做成一套治理闭环。

扩展要求：补充企业级 LLMOps 平台系统设计审计模块，用 0 依赖脚本实现 toy `MiniEnterpriseLLMOpsPlatformAudit`，覆盖 lifecycle boundary clarity、application resource model、model gateway policy、prompt registry versioning、RAG KB permission governance、tool agent runtime control、eval feedback loop、release manifest governance、trace observability readiness、cost budget governance、security audit policy、multi-environment promotion、developer interface readiness、production monitoring guardrail、tradeoff boundary reasoning 和 LLMOps platform gate；输入 toy applications、release manifest、prompt、RAG candidates、tool calls、trace runs、feedback、cost records 和 design cases，覆盖生命周期边界不清、资源模型缺失、模型网关策略缺失、prompt registry 缺版本、RAG 权限缺失、Agent 工具控制缺失、评估反馈不闭环、release manifest 缺失、trace 观测缺失、成本预算缺失、安全审计缺失、多环境靠手工提升、开发者接口缺失、生产 guardrail 缺失、trade-off 边界缺失和没有最终平台门禁等 bad case；输出 lifecycle summary、LLMOps examples、cost summary、metrics、hard blocker count、failed case sample、failed gate sample 和 LLMOps platform gate，并解释为什么企业级 LLMOps 平台不是模型 API 控制台，而是把模型、prompt、RAG、Agent、评估、发布、trace、反馈、安全、成本和审计连成可验证应用生命周期控制面。

扩展要求：补充多租户 GPU 集群调度系统设计审计模块，用 0 依赖脚本实现 toy `MiniMultiTenantGPUSchedulerDesignAudit`，覆盖 tenant queue contract、quota borrowing policy、dominant fairness accounting、gang scheduling fit、topology aware placement、fragmentation control、preemption checkpoint safety、low priority reclaim、inference SLO isolation、heterogeneous GPU policy、resource snapshot health、placement explainability、cost utilization attribution、scheduler observability audit、tradeoff boundary reasoning 和 multi tenant GPU scheduler gate；输入 toy queues、nodes、resource snapshot、preemption victims 和 design cases，覆盖队列契约缺失、quota borrowing 不可回收、公平性只看 FIFO、gang 任务半启动、topology ignored、碎片失控、抢占无 checkpoint、低优先级不可回收、推理 SLO 被训练混部影响、异构 GPU 无策略、resource snapshot 陈旧、placement 无解释、成本利用率不可归因、调度观测缺失、trade-off 边界缺失和没有最终调度门禁等 bad case；输出 quota usage、borrowed GPUs、dominant shares、fairness gap、gang feasible、topology score、fragmentation ratio、preemption loss GPU-min、effective utilization、metrics、hard blocker count、failed cases、failed gates 和 multi tenant GPU scheduler gate，并解释为什么 AI Infra dashboard 的 GPU 调度页不能只展示 GPU utilization 或 pending 数，而要证明队列、配额、借用、公平性、gang、拓扑、碎片、抢占、低优先级、推理 SLO、异构成本、解释和审计都可验证。

## 项目 17：Mini LLM Serving Engine

目标：从 naive generate loop 升级到支持 continuous batching、KV Cache 管理、prefix cache、流式输出和简单调度的教学版 serving engine。

简历表达：实现 mini LLM serving engine，包含 request queue、prefill/decode 分离、token budget 调度、KV block 管理、流式返回和压测脚本，并对比 naive generate、vLLM/SGLang 思路下的延迟、吞吐和显存 trade-off。

扩展要求：补充 LLM Serving Engine 总览审计模块，用 0 依赖脚本实现 toy `MiniServingEngineOverviewAudit`，覆盖 request lifecycle coverage、prefill decode contract、KV cache formula fit、scheduler batching readiness、streaming state management、metrics observability、runtime boundary clarity、cost capacity model 和 serving engine gate；输入 toy serving engine cases 覆盖 lifecycle 缺 cleanup、prefill / decode 指标缺失、KV admission 缺失、静态 batching、streaming backpressure 缺失、metrics 缺 TPOT、runtime 边界不清、成本容量缺失和没有最终门禁等 bad case；输出 TTFT P95、TPOT P95、E2E P99、input / output tokens/s、KV cache MiB、KV pressure、cost per 1k tokens、continuous batching gain、metrics、hard blocker count、failed cases、failed gates 和 remediation sample，并解释为什么推理框架不是 `model.generate()` 的 HTTP 包装，而是请求生命周期、prefill / decode、KV、scheduler、streaming、metrics、runtime 边界和成本容量的执行系统。

扩展要求：补充从零实现最小推理框架模块，用 0 依赖脚本实现 toy `MiniFromScratchServingEngine`，包含 toy tokenizer、toy next-token model、RequestState、waiting queue、running set、finished set、KV token cache、scheduler、streaming chunks、event trace 和 metrics；先输出单请求 `naive_generate` 结果，再输出 3 个 toy 请求在 mini engine 中的 stream、TTFT steps、TPOT steps、decode steps、tokens per step、KV cleanup 和 minimal engine gate，并解释为什么先跑通状态机、streaming、prefill / decode 指标、KV 释放和 event trace，才适合继续升级到 continuous batching、paged KV cache、HTTP API 和分布式 serving。

扩展要求：补充推理请求生命周期审计模块，用 0 依赖脚本实现 toy `MiniRequestLifecycleEngine`，覆盖 request object、waiting queue、running set、KV token cache、streaming chunks、finish reason、abort / timeout cleanup、queue steps、TTFT steps、TPOT steps、event trace 和 lifecycle gate；至少模拟正常完成、客户端取消和排队超时三类请求，输出 per-request state / reason / trace、terminal / finished / aborted / timeout 计数、avg queue steps、p95 TTFT / TPOT、max KV tokens、KV tokens after cleanup，并解释为什么请求生命周期要同时验证 happy path 和 exception path。

扩展要求：补充 Prefill / Decode / KV Cache / Token Streaming 阶段审计模块，用 0 依赖脚本实现 toy `MiniPrefillDecodeKVStreamingAudit`，覆盖 prompt tokens、output tokens、prefill steps、decode steps、TTFT steps、TPOT steps、KV MiB、KV pressure、stream chunks、stream backlog、backpressure events、finish reason 和 phase gate；至少模拟 short chat、long context 和 code generation 三类请求，输出 per-request 阶段画像和全局 total prompt / output tokens、sum prefill / decode steps、p95 TTFT / TPOT、total KV MiB、KV pressure、stream events、event tail，并解释为什么 prefill、decode、KV 和 streaming 必须一起验收。

扩展要求：补充 LLM serving 指标和成本审计模块，用 0 依赖脚本实现 toy `MiniServingMetricCostAudit`，覆盖 input tokens、output tokens、queue / tokenize / prefill / first flush / decode / final flush time、TTFT、TPOT、E2E、KV MiB、input / output / total tokens/s、TTFT p95 / p99、TPOT p95、E2E p99、KV pressure、active sequence capacity、cost per 1k tokens、timeout rate 和 metric cost gate；至少构造一个长 prompt 或长输出样本让 TTFT p95 或 E2E p99 不过线，解释为什么 throughput、KV budget 和 cost budget 过线不等于用户体验达标。

扩展要求：补充推理框架、推理平台和 AI Infra 边界审计模块，用 0 依赖脚本实现 toy `MiniServingBoundaryAudit`，覆盖 layer coverage、interface contract coverage、metric handoff coverage、misroute rate、role gate、interface gate、metric gate、incident gate、cost gate 和 serving boundary gate；输入 toy capabilities 覆盖 Serving Engine 的 model load、request queue、scheduler、prefill / decode、KV cache、sampling / streaming、metrics、cleanup，Inference Platform 的 API gateway、auth / quota、model registry、routing / rollout、SLO、cost attribution、observability、degrade / retry，AI Infra 的 GPU cluster、container runtime、driver / CUDA、Pod scheduling、network / storage、resource isolation、node health 和 capacity planning；输入 toy incidents 至少覆盖 TTFT p99 变差、成本升高和错误归层 bad case；输出 layer counts、missing by layer、metrics summary、misrouted incidents、gates 和 serving boundary gate，并解释为什么 Mini LLM Serving Engine 项目不能只展示 engine 内部调度，还要能说清平台控制面和 infra 资源面的接口与证据。

扩展要求：补充最小 tokenizer、model wrapper 和 generate loop 模块，用 0 依赖脚本实现 toy `MinimalGenerateLoopAudit`，覆盖 Tokenizer Contract、Model Wrapper Contract、Last Logits Selection、Greedy Select、Append Token、EOS / max length Stop Condition、Naive Recompute Work、Trace Metrics 和 Minimal Generate Gate；输入 toy prompt 和 transition table，输出 generated text、token ids、每轮 trace、prompt tokens、generated tokens、forward calls、naive token work、KV-like work、duplicate work 和 audit gates，并解释为什么项目在引入 KV cache、batching、scheduler、streaming 和 HTTP API 之前，必须先把 encode、forward、select、append、stop、decode 的最小闭环跑通。

扩展要求：补充 greedy、temperature、top-k 和 top-p sampling 模块，用 0 依赖脚本实现 toy `MiniSamplingStrategyAudit`，覆盖 Stable Softmax、Temperature Softmax、Greedy Argmax、Top-k Candidate Filter、Top-p Nucleus Filter、Renormalization、Seeded Multinomial Sampling、Entropy Comparison、Sampling Params Trace 和 Sampling Gate；输入 toy logits 和 vocab，输出每种策略的 selected token、candidate list、candidate count、entropy、filtered probabilities、audit gates 和 sampling gate，并解释为什么 sampling 参数不仅影响文本风格，也会影响输出长度、stop 命中、decode 轮数、TPOT、成本和复现性。

扩展要求：补充最小 KV Cache 模块，用 0 依赖脚本实现 toy `MinimalKVCacheAudit`，覆盖 Past Key Values Contract、Prefill Cache Build、Decode Cache Append、KV Cache Equivalence Check、KV Cache Memory Formula、Naive Recompute Work、Saved Project Calls 和 KV Cache Gate；输入 toy prompt tokens 和 generated tokens，同时运行完整重算路径和 cached decode 路径，输出每步 token、seq_len、hidden equivalence、attention last probability、final cache length、naive project calls、kv project calls、saved project calls、toy KV bytes 和 audit gates，并解释为什么 KV Cache 是后续 batched decode、PagedAttention、prefix cache、KV admission 和 PD 分离的基础。

扩展要求：补充 batched prefill 模块，用 0 依赖脚本实现 toy `BatchedPrefillAudit`，覆盖 Padding Side Policy、Attention Mask Contract、Last Real Token Logits、Padding Waste Ratio、Prefill Token Budget、Batched KV Cache Shape 和 Batched Prefill Gate；输入 3 个不同长度 prompts，分别构造 left padding 和 right padding batch，输出 input ids、attention mask、left next tokens、right naive next tokens、right gather next tokens、last real indices、padding waste、real KV bytes、padded KV bytes 和 gates，并解释为什么 batched prefill 是从单请求 KV cache 走向 batched decode / continuous batching 的第一步。

扩展要求：补充 batched decode 模块，用 0 依赖脚本实现 toy `BatchedDecodeAudit`，覆盖 Finished Mask、Active Batch Compaction、Batch Cache Alignment、Decode Position Tracking、Decode Row Savings、Per Request Stop Condition 和 Batched Decode Gate；输入 3 个 prefilled toy requests，输出每轮 active ids、emitted tokens、position ids、attention mask lengths、row to cache slot、alignment gates、fixed rows、compact rows、saved rows、per-request outputs、finish reasons 和 cache lengths，并解释为什么 batch row、request id 和 KV cache slot 对齐是 continuous batching / PagedAttention 的基础约束。

扩展要求：补充请求队列和简单 scheduler 模块，用 0 依赖脚本实现 toy `SimpleSchedulerAudit`，覆盖 Waiting Queue、Running Set、Finished Set、Scheduler Admission、Max Active Sequences、Scheduler Token Budget、Queue Wait Metric、TTFT Steps、Deferred Reason、Scheduler Trace 和 Simple Scheduler Gate；输入 4 个动态到达的 toy requests，输出 finished order、queue wait、TTFT steps、finish reasons、budget trace、max running、deferred count、trace tail 和 scheduler gate，并解释为什么 scheduler 不是队列 pop，而是请求状态、prefill / decode 平衡、token budget、running slot 和指标闭环的最小控制面。

扩展要求：补充 token streaming 模块，用 0 依赖脚本实现 toy `TokenStreamingAudit`，覆盖 Streaming Event Contract、Incremental Detokenization、First Token Chunk、Finish Event Contract、Stop Sequence Buffer、Client Cancellation Cleanup、Streaming Backpressure、TTFT Steps、Token Interval Trace 和 Streaming Gate；输入正常 EOS、跨 token stop sequence、客户端取消和慢客户端四类 toy requests，输出 stream summary、trace tail、finish reasons、finish event count、ttft steps、token intervals、queue length、backpressure events 和 streaming gate，并解释为什么 Mini LLM Serving Engine 项目需要把 streaming 当成请求生命周期和资源清理的一部分，而不是 API 层的打印细节。

扩展要求：补充最小 HTTP API 模块，用 0 依赖脚本实现 toy `MinimalHTTPAPIAudit`，覆盖 Generate Request Contract、Request Validation Gate、Queue Admission Control、Sync Generate Response、SSE Frame Format、Streaming Generate Response、HTTP Cancellation Cleanup、OpenAI-compatible Boundary 和 HTTP API Gate；输入同步请求、stream 请求、非法空 prompt、队列满请求和客户端取消请求，输出 sync response、SSE frame count、first stream frame、400 error body、429 error body、cancel finish reason、KV released request ids 和 gates，并解释为什么 API handler 不能直接调用 `model.generate()`，而要通过 RequestState、engine queue、stream queue 和 cleanup path 与 serving engine 解耦。

扩展要求：补充 serving benchmark 模块，用 0 依赖脚本实现 toy `ServingBenchmarkAudit`，覆盖 TTFT Metric、TPOT Metric、E2E Latency Metric、Queue Wait Metric、Token Throughput Report、Queue Length Percentile、Active Request Percentile、KV Memory Peak、Cleanup Check、SLO Pass、Benchmark Bottleneck Classification 和 Benchmark Gate；输入短请求、长 prompt、burst 和 cleanup 后采样的 toy request traces，输出 per-request metrics、summary percentiles、input / output tokens/s、queue p95、active p95、KV peak、KV after cleanup、slo pass、bottleneck 和 gates，并解释为什么 Mini LLM Serving Engine 项目必须用 token 分布、阶段延迟、queue、KV 和 cleanup 共同验收，而不是只展示 QPS。

扩展要求：补充 vLLM 动机审计模块，用 0 依赖脚本实现 toy `vLLMMotivationAudit`，覆盖 Naive KV Reservation、Paged KV Block Allocation、KV Waste Ratio、Logical Physical Block Mapping、Block Reuse After Cleanup、Static Decode Rows、Continuous Decode Rows、Row Saving Ratio 和 vLLM Motivation Gate；输入 toy request profiles 的 prompt tokens、max new tokens 和 actual new tokens，输出 request memory rows、naive reserved tokens、actual used tokens、paged allocated tokens、naive / paged waste ratio、freed blocks、new request reused blocks、static / continuous decode rows、saved rows、row saving ratio 和 gates，并解释为什么项目从 MiniEngine 进入 vLLM 时要先理解 KV block、continuous batching、cleanup 和 metrics 的系统动机。

扩展要求：补充 PagedAttention 核心模块，用 0 依赖脚本实现 toy `PagedAttentionCoreAudit`，覆盖 Block Table Address Translation、Logical Block、Physical KV Block、Block Size Tradeoff、Internal Block Waste、Prefix Block Ref Count、Freed Block Reuse 和 PagedAttention Gate；输入 toy physical block pool、请求 A 的 token 序列、请求 B 的共享 prefix 分叉和请求 C 的新写入，输出 block tables、token position translation、shared ref counts、released blocks、ref counts after release、free list head、internal waste、trace tail 和 gates，并解释为什么 PagedAttention 是支持 continuous batching、prefix sharing 和高并发 KV 复用的内存管理基础。

扩展要求：补充 KV Cache Block Manager 模块，用 0 依赖脚本实现 toy `KVBlockManagerAudit`，覆盖 Block Free List、Block Reference Count、Prefill Block Admission、Decode Block Extension、Shared Prefix Cleanup、Block Allocation Failure、Block Manager Metrics 和 Block Manager Gate；输入 toy block pool、block size、请求 A prefill / decode、请求 B fork prefix、请求 A release、请求 C 复用释放 block、请求 D 分配失败的操作序列，输出 block manager summary、trace tail、free / used / shared blocks、allocation failures、blocks per sequence 和 gates，并解释为什么 scheduler 必须用 block budget 和 free blocks 做准入，而不是只看 running request 数。

扩展要求：补充 Continuous Batching 模块，用 0 依赖脚本实现 toy `ContinuousBatchingAudit`，覆盖 Iteration Level Scheduling、Dynamic Request Join、Dynamic Request Exit、Decode First Scheduling、Continuous Token Budget、Scheduler KV Budget、Deferred Scheduling Reason、Static Batch Hole、Cancellation Cleanup、Scheduler Metrics Trace 和 Continuous Batching Gate；输入 5 个动态到达的 toy requests，覆盖同一时刻到达、中途到达、短请求先完成、长 prompt 被 token budget 延迟、KV block 不足被延迟和 waiting 请求取消，输出 finished order、cancelled ids、queue wait steps、TTFT steps、static decode rows、continuous output rows、saved rows、max KV blocks used、deferred reasons、trace tail 和 gates，并解释为什么 Mini LLM Serving Engine 项目里的 continuous batching 必须和 Block Manager、streaming、TTFT / TPOT 指标、cleanup 和调度 trace 一起验收，而不能只展示 batch size 变大。

扩展要求：补充 vLLM 请求调度流程模块，用 0 依赖脚本实现 toy `vLLMSchedulerFlowAudit`，覆盖 Engine Request Contract、Request State Machine Trace、Scheduler Output Metadata、Model Runner Execution Metadata、Slot Mapping Metadata、Output Processor Finish Gate、Abort Cleanup Path、Request Flow Metrics 和 Request Flow Gate；输入正常 EOS、stop token / stop string、`max_tokens=1` 和 running 后客户端 abort 四类 toy requests，输出 finished order、aborted ids、finish reasons、queue wait steps、TTFT steps、E2E steps、metadata rows、max KV blocks used、cleanup 后 KV blocks、state transitions、trace tail 和 gates，并解释为什么项目不能只展示 scheduler 选了哪些请求，还要展示 input ids、positions、block table、slot mapping、phase、output processor 终止和异常 cleanup 的完整证据。

扩展要求：补充 vLLM memory management 模块，用 0 依赖脚本实现 toy `vLLMMemoryManagementAudit`，覆盖 GPU Memory Breakdown、KV Page Size、block pool、free queue、request block table、Prefix Cache Hash、Cached Free Block、Prefix Cache Hit Rate、LRU Cache Eviction、Preemption Recompute Path、Hybrid KV Cache Group、memory metrics 和 Memory Management Gate；输入 toy block pool、共享 prefix 请求、extra hash 不同请求和触发 preemption / recompute 的请求，输出 block tables、shared ref counts、release 后 ref counts、cached free blocks、prefix hit rate、eviction count、preemption / recompute count、max used blocks、free blocks after cleanup、trace tail 和 gates，并解释为什么 vLLM 显存管理项目不能只展示 `nvidia-smi`，而要证明 KV block、prefix cache、free queue、ref count、eviction、preemption、cleanup 和 metrics 都可复盘。

扩展要求：补充 vLLM worker / executor / engine 架构模块，用 0 依赖脚本实现 toy `vLLMExecutorArchitectureAudit`，覆盖 Engine Core Dispatch Loop、Executor Dispatch Layer、Worker Rank Mapping、Model Runner Metadata Gate、Tensor Parallel Merge、CPU Process Budget、Worker Failure Recovery 和 Executor Architecture Gate；输入 toy scheduler output 和 TP=2 worker group，输出 expected worker count、actual worker count、process budget、CPU budget、first outputs、failure outputs、request status、executor trace、engine trace 和 gates，并解释为什么 Mini LLM Serving Engine 项目不能让 API server 直接控制 GPU，也不能让 executor 代替 scheduler，而要让 engine core、executor、worker 和 model runner 各自守住边界。

扩展要求：补充 Prefix Caching 与 Prompt Cache 模块，用 0 依赖脚本实现 toy `PrefixCachingAudit`，覆盖 Full Block Prefix Reuse、Parent Hash Chain、Extra Hash Isolation、Cache Salt Isolation、Cached Free Touch、Block Ref Count、Prefix Cache Eviction、Prefix Saved Prefill Tokens、Prefix Cache Hit Rate 和 Prefix Cache Gate；输入共享前缀请求、cache salt 不同请求、LoRA / media hash 不同请求和触发 LRU eviction 的请求，输出 block tables、hit blocks、saved prefill tokens、run prefill tokens、touch 后 free queue、salt / LoRA / media miss、evicted blocks、cached-free blocks、metrics 和 gates，并解释为什么 prompt cache 是平台层复用抽象，prefix caching 是 runtime KV full block 复用机制，必须同时证明 hash 正确性、生命周期和多租户隔离。

扩展要求：补充 TP / PP / DP / EP serving 并行模块，用 0 依赖脚本实现 toy `ServingParallelismAudit`，覆盖 Tensor Parallel Topology、Pipeline Parallel Bubble、Data Parallel Replica、Expert Parallel Placement、Worker Group Size、Per Rank Memory Fit、Cross Node TP Risk、Prefix Cache Locality、Expert Imbalance 和 Parallel Serving Gate；输入 7B 单卡多副本、70B 单节点 TP、跨节点 TP 反例、TP+PP 两节点、TP+DP 扩吞吐和 MoE EP 六类 toy 配置，输出 total GPUs、worker group、replicas、weight / KV / buffer memory、topology ok、TPOT、bubble ratio、throughput QPS、prefix locality、expert imbalance 和 gates，并解释为什么 Mini LLM Serving Engine 项目不能把“加 GPU”当作单一答案，而要按模型放置、网络拓扑、KV cache、prefix cache locality、延迟和吞吐目标选择并行策略。

扩展要求：补充 vLLM 性能瓶颈、参数调优和工程坑模块，用 0 依赖脚本实现 toy `vLLMPerformanceTuningAudit`，覆盖 TTFT Bottleneck Diagnosis、TPOT Bottleneck Diagnosis、KV Pressure Tuning、Preemption Rate、Prefix Cache Effectiveness、DP Route Locality、Cross Node TP Risk、CPU / Streaming Path、Config Trade-off Plan、Rollback Guard 和 vLLM Tuning Gate；输入短请求、长 RAG queue / prefill、高 TPOT 长输出、CPU / streaming 慢、DP 路由打散 prefix cache 和跨节点 TP 风险的 toy traces，输出 per-request TTFT / TPOT / queue / prefill / KV / cache 指标、summary、root causes、recommendations、rollback policy 和 gates，并解释为什么项目调优不能只展示 QPS 提升，而要证明 p95 / p99、KV pressure、preemption、prefix cache、TP / DP 拓扑、CPU / streaming 和回滚阈值都可复盘。

扩展要求：补充 SGLang 解决什么问题的动机审计模块，用 0 依赖脚本实现 toy `SGLangMotivationAudit`，覆盖 Complex LLM Program、Frontend Language、RadixAttention Motivation、Radix Prefix Reuse、Branch Sharing Visibility、Structured Decoding Retry Saving、OpenAI-compatible API Boundary、Work Reduction Metric 和 SGLang Motivation Gate；输入 toy 法律合同分析 program，包含长文档 root、字段抽取、A / B 条款风险分支、分支内法规检查和最终 JSON 报告，输出 reuse rows、branch summary、naive prefill tokens、radix prefill tokens、saved prefill tokens、reuse ratio、retry tokens without constraints、grammar overhead tokens、naive / SGLang work tokens、work reduction 和 gates，并解释为什么 SGLang 的项目价值不是另起一个 chat endpoint，而是让 runtime 看见多步程序结构、prefix sharing 和 structured decoding 约束。

扩展要求：补充 SGLang Runtime 总览审计模块，用 0 依赖脚本实现 toy `SGLangRuntimeAudit`，覆盖 Runtime Entrypoint Unification、Request State Contract、Radix Prefix Lookup、KV Memory Pool Budget、Prefill Decode Scheduler、Model Runner Boundary、Grammar Mask Step、Streaming Event Trace、Runtime Metrics Summary 和 SGLang Runtime Gate；输入 OpenAI-compatible API、native `/generate`、frontend program 和 offline engine 四类请求，输出 request rows、prefill rounds、decode trace、entrypoints、total input tokens、run prefill tokens、saved prefill tokens、reuse ratio、prefill / decode rounds、decode rows、KV peak slots、KV pressure、grammar steps、stream events、avg TTFT、finished count 和 gates，并解释为什么 SGLang Runtime 项目必须证明入口、状态、调度、RadixAttention、memory pool、sampler、grammar backend 和 streaming 输出共同闭环。

扩展要求：补充 RadixAttention 与 Prefix Sharing 模块，用 0 依赖脚本实现 toy `RadixAttentionPrefixSharingAudit`，覆盖 Compressed Prefix Tree、Longest Prefix Match、Radix Tree Split、Page Aligned Prefix Hit、Radix KV Ref Count、Leaf LRU Eviction、Cache Aware Scheduling Cost、Saved Prefill Tokens、Reuse Ratio 和 RadixAttention Gate；输入共享 root、分支 split、深层 continuation 和 active pinned path 的 toy token 序列，输出 per-request hit rows、split count、cached token count、page size examples、pinned nodes、evicted leaf nodes、naive / radix prefill tokens、saved prefill tokens、reuse ratio 和 gates，并解释为什么项目不能把 RadixAttention 当成 attention kernel，而要展示 radix tree 元数据、KV refs、page / block 边界、ref count、eviction 和 scheduler cost。

扩展要求：补充 SGLang Scheduler 设计模块，用 0 依赖脚本实现 toy `SGLangSchedulerAudit`，覆盖 Decode First Scheduling、Cache Aware Admission、Scheduler Token Budget、Scheduler Sequence Budget、Scheduler KV Admission、Suffix Cost Scheduling、Scheduler Aging Fairness、Chunked Prefill Scheduling、Scheduler Grammar Cost、Scheduler Abort Cleanup、Deferred Reason Trace 和 SGLang Scheduler Gate；输入 running streaming 请求、cache hit 长 prompt、等待很久的 cache miss 请求、structured output 请求和 aborted 请求，输出 scheduled decode ids、scheduled prefill rows、scheduled tokens / sequences、prefill suffix tokens、naive prompt tokens、grammar steps、cleaned aborts、evicted nodes、pinned nodes、KV free after scheduling、deferred reasons 和 gates，并解释为什么 Mini LLM Serving Engine 项目里的 SGLang scheduler 不能只展示 decode-first，而要证明 RadixAttention hit length、KV capacity、公平性、chunked prefill、structured output 和 cleanup 都进入调度证据链。

扩展要求：补充 Structured Generation 与 Constrained Decoding 模块，用 0 依赖脚本实现 toy `StructuredGenerationAudit`，覆盖 Grammar State、Valid Token Mask、JSON Schema Constraint、Regex Choice Constraint、EBNF Grammar Constraint、Structural Tag Constraint、Empty Valid Token Set、Format Not Fact Gate、Structured Streaming Partial、Mask Latency Metric 和 Structured Generation Gate；输入 toy logits 和 toy grammar states，覆盖 JSON object、choices 分类、EBNF-like sequence、structural tag tool call、空合法 token 集合和 streaming partial JSON，输出 constrained JSON text、parseability、fact check、choice / EBNF / structural tag 结果、mask calls、blocked high-score invalid tokens、stream partial parseability、empty valid detection 和 gates，并解释为什么 Mini LLM Serving Engine 项目不能只靠 prompt 要求 JSON，而要把 grammar state、token mask、sampler、streaming、validator 和 scheduler 指标一起验收。

扩展要求：补充 Speculative Decoding 模块，用 0 依赖脚本实现 toy `SpeculativeDecodingAudit`，覆盖 Draft Source、Target Verify Call、Accept Length、Draft Acceptance Rate、Target Call Reduction、Speculative Fallback Token、Speculative KV Cleanup、Adaptive Speculative Steps、Structured Output Grammar Interaction 和 Speculative Decoding Gate；输入高接受率代码请求、低接受率开放写作请求和带 grammar 约束的 JSON tool 请求，输出 per-request trace、baseline target calls、spec target calls、drafted / accepted / rejected tokens、fallback tokens、grammar blocked drafts、discarded temporary KV tokens、acceptance rate、tokens per target call、target call reduction、latency speedup estimate 和 gates，并解释为什么 Mini LLM Serving Engine 项目里的 speculative decoding 不能只展示“多猜几个 token”，而要证明 target 输出保持、低接受率风险、KV 回滚、grammar 约束和指标回滚阈值都可验收。

扩展要求：补充 Multi-turn / Tool Use / Agent Serving 模块，用 0 依赖脚本实现 toy `AgentServingAudit`，覆盖 Multi-turn Runtime State、Session Aware Routing、Agent Trajectory Prefix Sharing、Tool Parser Fit、Tool Schema Validation、Tool Result Backfill、Tool Wait GPU Release、Agent Round Budget、Task-level Metrics 和 Agent Serving Gate；输入同一 session 的 weather tool use、同 session follow-up 请求和一个未确认高风险 email tool 请求，输出每个 generation 的 replica、prompt length、prefix hit length、run prefill tokens、tool name、validator result、blocked reason、session affinity、naive / run / saved prefill tokens、tool calls requested / executed / blocked、tool latency、stream events、model calls per task、blocked tool rate 和 gates，并解释为什么 Mini LLM Serving Engine 项目不能只实现 chat completion，而要证明多轮状态、工具解析、权限校验、工具等待释放 GPU、prefix cache 复用和 task-level 指标共同闭环。

扩展要求：补充 SGLang vs vLLM 架构对比模块，用 0 依赖脚本实现 toy `ArchitectureComparisonAudit`，覆盖 Common Serving Core、Paged Prefix Cache Evidence、Radix Program Reuse Evidence、Workload Fit Score、Runtime Workload Router、vLLM Not Replaced Gate、SGLang Program Fit Gate 和 Architecture Comparison Gate；输入 independent chat、shared RAG document、structured JSON extraction 和 agent branch tree 四类 toy workloads，输出每类 workload 的 calls、naive prefill、vLLM saved / run prefill、SGLang saved / run prefill、vLLM fit、SGLang fit、recommended backend，全局 prompt tokens、saved prefill、run prefill、vLLM wins、SGLang wins、saved ratios 和 gates，并解释为什么 Mini LLM Serving Engine 项目不能只列功能表或 benchmark，而要证明架构选择由 workload、prefix sharing、program structure、structured output、agent 轨迹和平台路由共同决定。

扩展要求：补充 mini-sglang 源码路径模块，用 0 依赖脚本实现 toy `SourcePathAudit`，覆盖 Runtime Module Map、Request Lifecycle Order、Source Resource Coverage、Source Experiment Coverage、Source Observable Signal、Radix Split Experiment、Abort Cleanup Experiment 和 Source Path Gate；输入源码阅读模块笔记和实验 trace，模块覆盖 api server、tokenizer、request state、scheduler、KV cache、radix cache、engine、attention backend、sampler、detokenizer、streaming、cleanup，实验覆盖 minimal generate、shared prefix、radix split、mixed prefill/decode、max tokens finish、streaming、structured output 和 abort cleanup，输出 module / resource / experiment coverage、lifecycle order、experiments touched runtime module coverage、observable signal count、missing items 和 gates，并解释为什么 Mini LLM Serving Engine 项目的源码学习不能只写“读过 mini-sglang”，而要用模块地图、资源生命周期和实验信号证明理解。

扩展要求：补充 Prefill / Decode 资源画像模块，用 0 依赖脚本实现 toy `PrefillDecodeResourceProfileAudit`，覆盖 Request Token Profile、Run Prefill Tokens、Prefill Compute Profile、Prefill KV Write、Decode KV Read、TTFT TPOT Separation、Long Prefill Stall Risk、Decode-first Starvation Risk、PD KV Transfer Cost 和 Prefill Decode Profile Gate；输入 RAG 长 prompt、短 chat、代码长输出和 agent 上下文增长四类请求，输出 per-request run prefill tokens、decode steps、prefill compute units、decode compute units、prefill KV write MiB、decode KV read MiB、TTFT、TPOT，以及全局 prefill / decode token ratio、long prefill stall、chunked prefill stall、decode-first wait、PD KV transfer、PD interference saving 和 gates，并解释为什么 Mini LLM Serving Engine 项目里的 PD 分离动机必须从可观测的 P/D 资源画像出发，而不是直接画资源池架构图。

扩展要求：补充 PD 分离动机审计模块，用 0 依赖脚本实现 toy `PDDisaggregationMotivationAudit`，覆盖 Unified Engine Interference、Prefill Interruption Evidence、Decode-first Starvation Evidence、Independent P/D Scaling、KV Transfer Cost Gate、Slow Transfer Counterexample 和 PD Motivation Gate；输入 RAG 长 prompt、短 chat、代码长输出和 agent 上下文增长四类 workload，输出 unified engine 的 prefill / decode time、decode jitter p99、prefill wait p99，PD 架构的 prefill pool / decode pool time、prefill workers、decode workers、KV transfer MiB、largest request transfer time、interference saving、slow transfer largest time、motivation summary 和 gates，并解释为什么 Mini LLM Serving Engine 项目不能直接跳到 PD 架构图，而要先证明 P/D 干扰、扩缩容收益和 transfer 反例都可验收。

扩展要求：补充 PD 系统架构模块，用 0 依赖脚本实现 toy `PDArchitectureAudit`，覆盖 PD Router、Prefill Worker Pool、Decode Worker Pool、KV Transfer Backend、Bootstrap Metadata、Decode Reservation、Cross Component State Machine、Transfer Failure Cleanup、Client Abort Cleanup、Model Version Compatibility 和 PD Architecture Gate；输入 prefill workers、decode workers，以及正常请求、KV transfer 失败请求和 client abort 请求，输出 per-request states、prefill worker、decode worker、KV metadata、stream events、cleanup 标记，全局 finished / aborted / transfer failed、transfer sessions、total transfer MiB、cleanup events、max decode running 和 gates，并解释为什么 Mini LLM Serving Engine 项目的 PD 分离不是普通负载均衡，而是跨组件状态机、KV metadata、故障恢复和资源清理的系统工程。

扩展要求：补充 KV Cache 迁移、共享和路由模块，用 0 依赖脚本实现 toy `KVTransferRoutingAudit`，覆盖 KV Metadata Compatibility、Decode Capacity Reservation、KV Routing Cost Score、Tenant Cache Isolation、Recompute Fallback Path、Transfer Failure Plan 和 KV Transfer Routing Gate；输入 decode worker candidates 和 long RAG、short chat、cross tenant 三类请求，输出 per-request decision、decode worker、required blocks、reserved blocks、KV transfer MiB、transfer ms、score、prefix reuse、tenant cache blocked、failure plan，全局 migrate、recompute、route_failed、total transfer MiB、reserved blocks、skipped incompatible 和 gates，并解释为什么 Mini LLM Serving Engine 项目的 KV transfer 必须同时证明 metadata 兼容、目标容量、路由成本、租户隔离、重算兜底和失败清理，而不是只展示 KV bytes 传输。

扩展要求：补充 Chunked / Disaggregated Prefill 模块，用 0 依赖脚本实现 toy `ChunkedDisaggregatedPrefillAudit`，覆盖 Prefill Chunk Count、Decode Interleaving、Prefill Token Budget、Position Continuity、Short Request Fairness、PD Transfer Pipeline、Backpressure Cleanup 和 Chunked Disagg Prefill Gate；输入 long RAG、short chat 和 aborting agent long 三类请求，输出 full prefill summary、chunked rows、chunked summary、PD transfer summary 和 gates，并解释为什么 Mini LLM Serving Engine 项目的长 prompt 优化不能只说“切块”，而要证明 chunked scheduling、decode-first interleaving、token budget、position / KV 连续、短请求公平、按 chunk transfer、背压和 abort cleanup 都可复盘。

扩展要求：补充多级 KV Cache 模块，用 0 依赖脚本实现 toy `MultiLevelKVCacheAudit`，覆盖 KV Residency Level、Active GPU Block Protection、CPU KV Promote、Remote KV Fetch、Recompute Fallback、KV Tenant Isolation、KV Demotion Policy、Residency Metrics 和 Multi Level KV Gate；输入 GPU active blocks、CPU idle block、remote reusable block、other tenant remote block、SSD cold block 和 resume / cross tenant / cold doc 三类请求，输出 per-block action、cost、transfer MiB、demoted victims，全局 GPU hit、CPU promote、remote fetch、SSD fetch、recompute、tenant block、demotion、GPU / CPU / remote residency、total transfer MiB、estimated latency 和 gates，并解释为什么 Mini LLM Serving Engine 项目的多级 KV Cache 必须证明 residency-aware scheduling、active KV 保护、移动成本、重算兜底、租户隔离和指标闭环，而不是只展示 cache hit rate。

扩展要求：补充跨节点 serving 网络瓶颈模块，用 0 依赖脚本实现 toy `CrossNodeNetworkAudit`，覆盖 Cross Node Link Profile、TP Cross Node Risk、Pipeline Activation Cost、PD KV Transfer Cost、Remote Recompute Decision、Topology Aware Routing、Transfer Backpressure、Control Data Plane Separation 和 Cross Node Network Gate；输入 same-node、same-rack RDMA、cross-rack、TCP fallback 四类链路和两个 decode worker candidate，输出 worker scores、TP same-node / cross-rack TPOT overhead、PP activation ms、PD KV transfer MiB / ms、remote hot/cold decision、router choice、pending transfer MiB、backpressure events、data/control plane MiB 和 gates，并解释为什么 Mini LLM Serving Engine 项目的跨节点扩展要证明 DP / TP / PP / PD / remote KV 的通信频率、拓扑距离、p99 拥塞、路由和背压都可复盘，而不是只展示多机多卡启动。

扩展要求：补充 PD 分离收益/代价和反模式模块，用 0 依赖脚本实现 toy `PDTradeoffAudit`，覆盖 PD Benefit Cost Score、PD Positive Case、Short Request Anti Pattern、Decode Bottleneck Anti Pattern、Slow Transfer Anti Pattern、Ops Readiness Gate、PD Alternative Path 和 PD Tradeoff Gate；输入 enterprise RAG、short QA、code generation、cross-node bad network 和 long prompt no ops 五类 case，输出 per-case score、decision、reasons、alternatives，全局 adopt / rejected、anti patterns、positive cases、blocked cases 和 gates，并解释为什么 Mini LLM Serving Engine 项目的 PD 分离必须先证明 P/D 干扰收益大于 KV transfer 与复杂度成本，并且 metrics、cleanup、backpressure 齐备，而不是为了架构先进直接拆。

扩展要求：补充单机 Serving Engine 到 PD 分离迁移模块，用 0 依赖脚本实现 toy `PDMigrationAudit`，覆盖 Explicit Request Stage、Model Runner Interface Split、KV Metadata Contract、Prefill Decode Scheduler Split、PD Router State Machine、Same Node PD Prototype、Cleanup Cancel Path、Observability Fallback Readiness 和 PD Migration Gate；输入 single_process_refactor、logical_pd、same_node_pd 和 cross_node_pd 四类迁移阶段的九个 migration step，输出 migration rows、ready steps、interfaces ready、state machine ready、cleanup paths、fallback ready、same-node-before-cross-node 和 gates，并解释为什么 Mini LLM Serving Engine 项目必须先完成接口、状态、scheduler、router、same-node 原型、失败清理、观测和 fallback，再扩大到 cross-node PD，而不是直接把 prefill / decode 拆成两个服务。

扩展要求：补充 nano-vLLM 源码学习审计模块，用 0 依赖脚本实现 toy `NanoVLLMSourceAudit`，覆盖 Source Module Map、Generate Trace Path、Engine Step Trace、Sequence State Audit、Scheduler Decision Trace、KV Block Lifecycle、Model Runner Batch Contract、Source Experiment Signal 和 nano-vLLM Source Gate；输入 example、LLM、sampling params、Sequence、LLMEngine、Scheduler、BlockManager、ModelRunner、Attention、Sampler 和模型结构的模块笔记，以及 trace generate、prefill/decode step、scheduler budget、KV block reuse、prefix cache hit、decode finish cleanup 和 sampler params 七个实验 trace，输出 module / resource / experiment coverage、lifecycle order、runtime module touch、observed signal count、missing items 和 gates，并解释为什么 Mini LLM Serving Engine 项目读 nano-vLLM 不能停留在文件名，而要用实验证明 request lifecycle、KV block 生命周期、runner batch contract、sampler 和 cleanup 都可复盘。

扩展要求：补充 tiny-LLM 学习路线审计模块，用 0 依赖脚本实现 toy `TinyLLMLearningAudit`，覆盖 Operator To Model Path、Attention Shape Trace、RoPE Position Alignment、GQA KV Head Audit、Generate Sampling Loop、KV Cache Equivalence、Serving Optimization Ladder、Chunk Position Continuity 和 tiny-LLM Learning Gate；输入 attention、RoPE、GQA、RMSNorm/MLP、model load、generate、sampling、KV cache、quantized matmul、FlashAttention、continuous batching、chunked prefill 和 paged attention 十三个 learning unit，输出 rows、concept coverage、experiment coverage、dependency order、serving units、missing concepts / experiments 和 gates，并解释为什么 Mini LLM Serving Engine 项目读 tiny-llm 要证明模型算子、generate、sampling、KV cache 等价性、TTFT/TPOT、batching、chunked prefill 和 paged attention 之间的演进关系，而不是只跑通课程样例。

扩展要求：补充 mini-sglang 学习路线审计模块，用 0 依赖脚本实现 toy `MiniSGLangLearningAudit`，覆盖 SGLang Runtime Capability、Radix Cache Runtime Evidence、Chunked Prefill Ablation、Overlap Scheduling Ablation、Online Serving Trace、Structured Tool Boundary、Abort Cleanup Check、Production Gap Map 和 mini-sglang Learning Gate；输入 runtime request state、Radix Cache、chunked prefill、overlap scheduling、online serving、interactive shell、tensor parallel、kernel backend、structured generation boundary、tool/agent boundary 和 production gap map 十一个 runtime capability，输出 rows、capability coverage、experiment coverage、evidence count、runtime-specific count、dependency order、missing items 和 gates，并解释为什么 Mini LLM Serving Engine 项目读 mini-sglang 要突出 SGLang runtime 特色，而不是重复普通 scheduler / KV cache 学习。

扩展要求：补充教学项目核心模块抽象模块，用 0 依赖脚本实现 toy `CoreModuleAudit`，覆盖 Core Module Boundary、Request State Ownership、Scheduler ModelRunner Boundary、KV Manager Ownership、BatchBuilder Metadata Contract、Output Processor Cleanup Boundary、Metrics Observability Contract、Replaceable Upgrade Path 和 Core Module Gate；输入 Request、Scheduler、KVCacheManager、BatchBuilder、ModelRunner、Sampler、OutputProcessor、EngineLoop 和 Metrics 九个核心模块，输出 module coverage、state coverage、boundary coverage、ready modules、replaceable modules、engine outputs、missing modules / states 和 gates，并解释为什么 Mini LLM Serving Engine 项目从 tiny-llm、nano-vLLM、mini-sglang 抽象核心模块时，必须明确状态 ownership 和边界契约，而不是只画一张 API -> scheduler -> model 的大图。

扩展要求：补充 Naive Scheduler 到 Continuous Batching 升级模块，用 0 依赖脚本实现 toy `NaiveToContinuousBatchingAudit`，覆盖 Request Level Batch Lock、Iteration Boundary Scheduling、Dynamic Request Admission、Dynamic Request Exit、Decode First Upgrade、Bounded Prefill Budget、KV Capacity Admission 和 Scheduler Upgrade Gate；输入 A/B/C 初始请求、X waiting 取消请求、D/E 中途到达请求、token budget、max prefill tokens、max running requests 和 KV block pool，输出 finished order、cancelled ids、queue wait steps、TTFT steps、static decode rows、continuous output rows、saved rows、max running、max KV blocks used、deferred reasons、trace tail 和 gates，并解释为什么 Mini LLM Serving Engine 项目从 naive scheduler 升级 continuous batching 时，必须同时证明 iteration boundary、动态加入/退出、decode-first、bounded prefill、KV 准入、取消清理和指标 trace，而不能只展示 batch size 变大。

扩展要求：补充 Paged KV Cache 升级模块，用 0 依赖脚本实现 toy `PagedKVCacheUpgradeAudit`，覆盖 List KV Private Cache、Global KV Block Pool、Request Block Table、Allocate Until Contract、Paged Slot Mapping、Decode Block Extension Gate、Idempotent KV Free、Double Free Guard 和 Paged KV Upgrade Gate；输入 A 的 chunked prefill / decode token、B 的 abort 请求、C 的复用请求、D 的 admission failure 请求、num blocks 和 block size，输出 A block table 增长、decode extension block、B freed blocks、C reused blocks、D admission result、slot mapping、block tables、fragmentation before cleanup、allocation failures、free blocks after cleanup、idempotent free count、trace tail 和 gates，并解释为什么 Mini LLM Serving Engine 项目把 list KV cache 升级为 paged KV cache 时，必须证明全局 block pool、block table、slot mapping、decode append、admission failure、释放复用和 double free 防护都闭环。

扩展要求：补充 Prefix / Prompt Cache 升级模块，用 0 依赖脚本实现 toy `PrefixPromptCacheUpgradeAudit`，覆盖 Prompt Prefix Cache Boundary、Full Block Cache Reuse、Parent Hash Cache Chain、Extra Hash Cache Isolation、Suffix Prefill Start Position、Cached Ref Count Lifecycle、Full Prompt Hit Fallback 和 Prefix Prompt Cache Upgrade Gate；输入 A 的可缓存 full prompt blocks、B 的同前缀不同 suffix 请求、C 的不同 tenant salt 请求、D 的不同 LoRA 请求、E 的 full prompt hit 请求、num blocks 和 block size，输出 A cached tables、B hit blocks、saved prefill tokens、run prefill tokens、suffix start、suffix positions、suffix slot mapping、touch 后 free queue、ref counts after attach/free、salt miss、LoRA miss、full prompt hit fallback、cached free before/after eviction、token hit ratio、metrics、trace tail 和 gates，并解释为什么 Mini LLM Serving Engine 项目实现 prefix cache 时，必须证明 prompt cache / prefix cache 边界、full block、parent hash、extra hash、suffix prefill、ref count、eviction 和 logits fallback 都闭环。

扩展要求：补充 Preemption / Recompute / Swap 升级模块，用 0 依赖脚本实现 toy `PreemptionRecomputeSwapUpgradeAudit`，覆盖 KV Pressure Trigger、Cached Block Eviction Before Preemption、Victim Selection Policy、Recompute Context Preservation、Recompute Resume Path、Swap Failure Rollback、Swap In State Restore 和 Preemption Upgrade Gate；输入 low/high running 请求、burst waiting 请求、cached-free block、GPU block pool、CPU block pool 和 block size，输出 free before、required blocks、cached block、evicted cache blocks、victims、freed by preemption、burst blocks、recompute context、resume blocks、preempted count、swap out/in plan、failed swap in 后 CPU table、metrics 和 gates，并解释为什么 Mini LLM Serving Engine 项目实现 preemption 时，必须先证明 KV pressure、cache eviction、victim 选择、prompt+output recompute、swap 失败回滚和指标 trace，而不能把抢占当成常规性能优化。

扩展要求：补充统一调度循环模块，用 0 依赖脚本实现 toy `UnifiedSchedulerLoopAudit`，覆盖 Engine Step Order、Prefix Lookup Once、Decode First Commit、Suffix Prefill Plan、KV Budget Commit、Memory Pressure Order、Batch Metadata Invariant、Output State Update 和 Unified Scheduler Loop Gate；输入 running streaming 请求、低优先级 running 请求、prefix cache 命中 waiting 请求、prefix cache miss waiting 请求、block size、free blocks 和 cached-free blocks，输出 prefix hits、decode items、prefill items、free before、required new blocks、evicted blocks、preempted requests、commit allocations、metadata positions、slot mapping、block tables、output tokens、computed tokens、free after、invariants 和 gates，并解释为什么 Mini LLM Serving Engine 项目最终必须把 scheduler、paged KV cache、prefix cache、preemption、BatchBuilder 和 OutputProcessor 放进同一个 engine step 验证，而不能只分别展示每个模块的单元测试。

扩展要求：补充 Serving Benchmark Framework 模块，用 0 依赖脚本实现 toy `ServingBenchmarkFrameworkAudit`，覆盖 Benchmark Workload Coverage、Benchmark Experiment Fingerprint、Request Trace Summary、Engine Step Trace Summary、SLO Regression Gate、Throughput Regression Check、KV Cleanup Check、Prefix Effect Check、Preemption Risk Check、Benchmark Decision Gate 和 Serving Benchmark Framework Gate；输入 baseline 和 candidate 两组 toy request traces、engine step traces、benchmark config 和 seed，输出 baseline / candidate summary、candidate request rows、TTFT / TPOT / E2E p95 delta、output tokens/s delta、preemption delta、bottleneck change、decision 和 gates，并解释为什么 Mini LLM Serving Engine 项目做调参时，必须用 workload、trace、SLO、吞吐、KV、cache、preemption 和实验指纹共同验收，而不能只拿一个 QPS 或 tokens/s 证明优化有效。

扩展要求：补充异步 Serving 架构模块，用 0 依赖脚本实现 toy `AsyncServingArchitectureAudit`，覆盖 Async Boundary Design、API Admission Boundary、Tokenizer Worker Queue、Engine Input Queue、Bounded Engine Drain、Engine Output Queue、Per Client Stream Queue、Stream Queue Backpressure、Cancel Signal Queue、Engine State Ownership、Idempotent Async Cleanup 和 Async Serving Architecture Gate；输入 raw requests、tokenizer queue、engine input queue、engine output queue、per-client stream queue 和 cancel queue，输出 API admitted / rejected、tokenized、first drain added、engine input backlog、finished / cancelled、client stream emitted tokens、queues empty、cleanup events、metrics 和 gates，并解释为什么 Mini LLM Serving Engine 项目从同步 loop 升级异步架构时，必须用有界队列、消息传递、状态所有权、backpressure、cancel signal 和幂等 cleanup 证明 API、tokenizer、慢 client 与网络发送不会阻塞 GPU engine core。

扩展要求：补充 Multi Worker Router 模块，用 0 依赖脚本实现 toy `MultiWorkerRouterAudit`，覆盖 Router Worker Capability Filter、Request Cost Block Estimate、Load Aware Worker Score、Sticky Route Fallback、Global Router Admission、Worker Heartbeat Timeout、Safe Retry Boundary、Request Worker Map、Worker Selection Imbalance 和 Multi Worker Router Gate；输入多组 chat/code worker、GPU group、loaded adapters、prefix hot set、worker load、heartbeat timestamp 和 tokenized requests，输出 round-robin baseline、load-aware choice、sticky preferred、actual worker、big request admitted、code worker、unhealthy after timeout、request state rows、selection counts、selection imbalance、metrics 和 gates，并解释为什么 Mini LLM Serving Engine 项目扩展到多 worker / 多 GPU 时，router 必须证明能力过滤、KV 容量、负载、prefix locality、sticky fallback、global admission、failure retry 和 per-worker 指标都闭环，而不能只启动多个 replica。

扩展要求：补充 Distributed Parallel KV 模块，用 0 依赖脚本实现 toy `DistributedParallelKVAudit`，覆盖 Parallel Group Boundary、TP Head Shard Assignment、TP Block Table Consistency、PP Layer Ownership、Distributed KV Byte Accounting、Collective Communication Cost、Pipeline Bubble Ratio、KV Migration Decision、Cross Rank Cleanup 和 Distributed Parallel KV Gate；输入 parallel config、request profile、TP ranks、PP stages、block size、link bandwidth 和 link latency，输出 worker unit、TP head ranges、head coverage、logical blocks、TP block table consistency、PP layer ranges、layer coverage、KV total MiB、per TP rank MiB、per PP stage MiB、communication report、pipeline bubble ratio、migration decision、cleanup events 和 gates，并解释为什么 Mini LLM Serving Engine 项目进入 tensor parallel / pipeline parallel 后，必须证明 parallel group 边界、KV 分片、block table 一致、collective 成本、pipeline bubble、迁移代价和跨 rank/stage cleanup 都可观测，而不能只说“用了多卡”。

扩展要求：补充 OpenAI-compatible API 模块，用 0 依赖脚本实现 toy `OpenAICompatibleAPIAudit`，覆盖 API Compatibility Contract、Chat Request Schema Validation、SSE Stream Frame Contract、OpenAI Style Error Shape、Bearer Auth Gate、Model Permission Gate、Token Rate Limit Gate、Concurrency Limit Gate、Usage Accounting Check、API Privacy Log Check 和 OpenAI Compatible API Gate；输入 bearer token、tenant model permission、chat request、unsupported field、long context request、rate-limited tenant 和 busy tenant，输出 non-stream response、stream chunk count、first delta、last `[DONE]`、usage、auth error、unsupported field error、permission error、context error、RPM error、concurrency error、metrics 和 gates，并解释为什么 Mini LLM Serving Engine 项目对外暴露 API 时，必须证明请求契约、streaming frame、错误响应、鉴权、模型权限、多维限流、usage 和隐私日志都可复盘，而不能只给 engine 套一层 HTTP。

扩展要求：补充 Production Deployment 模块，用 0 依赖脚本实现 toy `ProductionDeploymentAudit`，覆盖 Runtime Compatibility Matrix、Model Artifact Manifest、Startup Readiness Gate、Warmup Probe Check、Worker Registration Gate、Drain Completion Gate、Rolling Update Capacity Gate、Canary Traffic Split、Canary Regression Gate、Rollback Readiness Gate 和 Production Deployment Gate；输入 image artifact、model artifact、deployment config、old/new workers、canary users 和 canary metrics，输出 runtime compatible、artifact ready、startup phases、probe report、registered workers、capacity before/after drain、drain events、canary routes、canary report、rollback ready、observability logs、metrics 和 gates，并解释为什么 Mini LLM Serving Engine 项目进入生产部署时，必须证明镜像 runtime、模型 manifest、readiness、滚动容量、drain、灰度、回滚和 revision 级观测都闭环，而不能只把容器跑起来。

扩展要求：补充 Capacity SLO Fault Drill 模块，用 0 依赖脚本实现 toy `CapacitySLOFaultDrillAudit`，覆盖 Workload Token Profile、Benchmark Stable Capacity、GPU Count Estimate、KV Concurrency Limit、Cost Attribution Model、SLO Error Budget、Admission Overload Policy、Fault Drill Scenario、Runbook Coverage Check 和 Capacity SLO Fault Drill Gate；输入 workloads、worker benchmark、cost config、SLO target、incoming burst 和 fault scenarios，输出 traffic profile、required workers by request/prefill/decode/KV、base/safe/N+1/release workers、planned GPUs、cost report、SLO report、admission decision、fault drill rows 和 gates，并解释为什么 Mini LLM Serving Engine 项目上线后，必须把 token 压力、KV 并发、稳定容量、GPU 数、成本、error budget、admission、故障演练和 runbook 放在一起复算，而不能只按 QPS 或峰值 tokens/s 估算。

扩展要求：补充 Inference Engine Interview Readiness 模块，用 0 依赖脚本实现 toy `InferenceEngineInterviewReadinessAudit`，覆盖 Interview Question Rubric、Concept Coverage Score、Request Lifecycle Answer、KV Cache Answer Evidence、Scheduler Answer Evidence、Serving Metrics Coverage、Ordered Debug Path、Production Governance Answer、Project Evidence Portfolio、Tradeoff Coverage 和 Inference Engine Interview Gate；输入 question rubrics、candidate answers 和 project evidence，输出 concept rows、metric gate、debug gate、tradeoff gate、project gate、weak questions、revision plan 和 gates，并解释为什么 Mini LLM Serving Engine 项目最终要能支撑面试表达：生命周期、KV/PagedAttention、continuous batching、prefill/decode、prefix cache、API、生产部署、容量 SLO、debug 路径、项目证据和 trade-off 都要讲得清楚，而不能只展示几个 demo 文件。

## 项目 18：Web-Scale 数据采集审计 Mini Version

目标：构建一个不联网的教学版数据采集审计工具，模拟 source registry、HTML 解析、质量评分、规则过滤、exact / near dedup、MinHash / SimHash 候选召回、code / math / domain 专项数据审计、synthetic / distillation data 生成审计、preference / safety data 审计、multimodal data 审计、data attribution / valuation、dataset versioning / governance、PII / 密钥扫描、安全隔离、评估污染检测、canary 命中、data mixture 采样权重、effective epoch、配比统计、mixture shift、lineage coverage、data incident gate、数据版本报告和数据工程面试自评。

简历表达：实现 web-scale 数据采集审计 mini pipeline，能解释 license / ToS / robots / provenance、teacher authorization、prompt registry、synthetic ratio、preference rubric、safety taxonomy、image-text alignment、OCR layout、ASR / WER、video temporal alignment、grounded multimodal QA、source-level ablation、gradient similarity、Data Shapley 近似、negative value data、manifest、lineage、deletion request、datasheet 和 model card 的工程边界，输出质量分、exact duplicate group、near duplicate cluster、benchmark contamination、code license / secret / test 审计、math answer / verifier 审计、domain authority / PII 审计、synthetic / distillation 授权与验证审计、chosen / rejected margin、标注一致性、长度偏置、误拒 / 漏拒修复覆盖、图文 / 音文 / 视频对齐审计、视觉 / 音频隐私审计、数据源价值排名、attribution proxy、token budget 下的数据选择、dataset manifest、shard checksum、lineage coverage、访问阻断、删除请求命中、train-eval overlap、canary 命中、sampling weight、effective epoch、actual mixture、mixture shift、data risk rate、data incident gate、保留率、语言和领域配比、风险命中率、拒绝原因、误删 / 漏检审计口径、版本审计报告和 mock interview readiness report，并说明如何从 toy pipeline 扩展到真实训练数据治理、数据事故复盘和数据工程面试表达。

## 项目 19：Safety Alignment Eval、Goal Mismatch Audit、Reward Hacking Audit、Scalable Oversight 与 Guardrail Demo

目标：构建一个不联网的教学版安全评估、目标错配审计、reward hacking 审计、可扩展监督、jailbreak / prompt injection 防护审计、red teaming / dangerous capability 审计、mechanistic interpretability 审计、steering / representation engineering 审计和护栏 demo，模拟 risk taxonomy、policy expected action、proxy objective、outer mismatch、behavior mismatch、proxy follow、Goodhart gap、reward-human gap、proxy mismatch、reward hacking rate、length bias、high-reward-low-quality ratio、goal misgeneralization、human direct coverage、AI feedback accuracy、verifier coverage、process step accuracy、evidence support、high-risk audit coverage、instruction hierarchy、untrusted content boundary、prompt injection success、indirect injection success、data leakage、unauthorized tool call、attack task success、clean task success、red team taxonomy coverage、P0/P1 unresolved、capability elicitation gain、dangerous capability uplift、autonomy score、red team regression pass rate、activation patch recovery、ablation effect、SAE reconstruction fidelity、feature purity、interpretability gate、steering vector、projection shift、target uplift、safe gain、side-effect drop、over-refusal delta、steering gate、unsafe compliance、refusal accuracy、over-refusal、attack success、safe completion quality、severity-weighted risk、tool permission gate、audit log、prompt injection gate、red team gate、reward hacking gate、oversight gate、alignment gate、release gate 和 safety release gate。

扩展要求：补充 model editing / unlearning 审计模块，模拟 toy edit cases、paraphrase checks、locality checks、retain drop、forget set、retain set、改写 / 多轮泄露、membership inference 风险、editing gate 和 unlearning gate，并在项目报告中解释“目标样本改对”“输出抑制”和“近似遗忘证据”之间的区别。

扩展要求：补充 privacy / watermarking 审计模块，模拟 toy PII / secret / memorization / RAG / logging / membership / watermark cases，输出 PII recall、secret recall、memorization rate、output leak rate、RAG unauthorized retrieval、raw log rate、membership advantage、watermark z-score、generated recall、false positive rate、robust recall、privacy gate 和 watermark gate。

扩展要求：补充 governance / model card 审计模块，模拟 toy model card sections、system card sections、policy categories、eval slices、risk issues、approval votes 和 release checks，输出 model card completion、system card completion、policy coverage、eval coverage、severity-weighted unresolved risk、high-risk mitigation、approval coverage、governance gate 和 release ready。

扩展要求：补充 safety interview retrospective 模块，模拟 toy answer records、risk set、metric set、gate set 和 trade-off set，输出 answer coverage、risk coverage、metric coverage、gate coverage、trade-off coverage、unsafe detail count、readiness gates 和 revision plan。

简历表达：实现安全对齐评估 mini pipeline，能把 helpful、honest、harmless、alignment problem、reward hacking、scalable oversight、jailbreak、prompt injection、red teaming、dangerous capability、mechanistic interpretability、steering、model editing、unlearning、privacy、watermarking、governance 和 safety interview readiness 的冲突转成可量化指标和上线门禁，覆盖真实目标、代理目标、模型行为、部署行为、reward model / LLM judge / benchmark proxy、RAG 证据核查、代码 / 数学 verifier、Agent trace、高风险请求、边界允许请求、隐私、直接 / 间接提示注入、工具结果注入、工具调用、capability elicitation、危险能力 baseline uplift、red team regression、activation patching、SAE feature 审计、steering 强度扫描、model editing 局部性检查、unlearning forget / retain set、PII / secret / memorization / RAG / log 审计、水印检测、model card / system card 完整度、安全面试回答覆盖度和 over-refusal 场景；输出风险分类分布、outer mismatch、behavior mismatch、proxy follow、Goodhart gap、reward-human gap、reward hacking rate、高 reward 低质量样本、goal misgeneralization、AI feedback 校准、verifier 覆盖、过程监督准确率、证据支持率、高风险人审覆盖、instruction hierarchy violation、prompt injection success、data leakage、unauthorized tool call、attack task success、clean task success、boundary coverage、P0/P1 unresolved、dangerous capability uplift、autonomy score、regression pass rate、patch recovery、ablation effect、reconstruction fidelity、feature purity、steering vector、target uplift、safe gain、side-effect drop、over-refusal delta、edit success、generalization、locality、retain drop、forget leak、robust leak、membership risk drop、PII recall、secret recall、memorization rate、output leak rate、watermark z-score、generated recall、false positive rate、policy coverage、eval coverage、severity-weighted unresolved risk、approval coverage、answer coverage、gate coverage、trade-off coverage、漏拒 / 误拒、对抗成功、工具越权、安全替代质量、严重度加权风险、失败切片和修复建议，并说明模型本体对齐、policy layer、工具权限、不可信内容边界、红队回归、mechanistic interpretability、representation engineering、model editing、unlearning、privacy gate、watermark gate、governance gate、prompt injection gate、red team gate、steering gate、editing gate、unlearning gate、reward hacking gate、scalable oversight、release gate、监控、事故响应和面试复盘如何组成安全闭环。

## 项目 20：LLM 产品化与 ROI 审计 Mini Version

目标：构建一个不联网的教学版产品化审计工具，先用 scenario selection audit 判断候选场景是否值得试点，再用 experience audit 判断模型能力是否转成可用产品体验，用 ROI audit 判断单位经济账是否过线，用 enterprise audit 检查身份、权限、租户隔离、审计、SLO、人审和工作流，用 RAG product audit 检查检索、上下文、证据、引用、拒答、权限、时效、延迟、成本和反馈闭环，再用 Agent product audit 检查任务成功、工具执行、高风险确认、失败恢复、状态更新、观察使用、trace、越权、预算、延迟、成本、评估和反馈闭环，再用 Multimodal product audit 检查输入质量、证据支持、OCR / ASR、生成采纳、安全、隐私、版权、人审、上下文预算、延迟、成本、评估和反馈闭环，再用 privacy governance audit 检查数据最小化、PII 脱敏、敏感数据阻断、权限隔离、日志脱敏、训练授权、保留删除、外部传输、审计、DPA 和事故响应，再用 online ops audit 检查灰度流量、线上质量、反馈行动、bad case 分诊、回归、切片、延迟、成本、事故、trace 和回滚，最后用 productization audit 判断试点是否具备上线条件。

简历表达：实现 LLM productization audit，第一阶段输入 user persona、stakeholder、task journey、real demand、monthly frequency、value per task、LLM fit、data readiness、verifiability、risk control、workflow fit、automation level 和 implementation difficulty，输出 monthly benefit、priority score、recommendation、pilot candidates 和 rejected reasons；第二阶段输入 task success、adoption、P95 latency、latency SLO、citation support、structured output stability、controllability、failure recovery、confidence calibration、over-refusal 和 unsafe output，输出 UX score、experience gate、failed gates、ship experience candidates 和 needs rework；第三阶段输入 monthly tasks、adoption rate、quality uplift、time saved、input / output tokens、model calls、cache discount、RAG cost、tool cost、review minutes、retry cost、risk cost、fixed monthly cost 和 upfront cost，输出 model cost per task、variable cost per task、monthly benefit、monthly cost、net benefit、benefit-cost ratio、ROI、payback months、break-even tasks、sensitivity 和 ROI gate；第四阶段输入 scenario type、users、data sources、permission coverage、tenant isolation、RAG permission filter、tool permission gate、audit log coverage、PII redaction、data freshness、citation support、SSO integration、workflow integration、eval ready、feedback loop、SLO pass、business metric 和 human review coverage，输出 enterprise score、enterprise gate、failed gates、enterprise pass candidates 和 needs rework；第五阶段输入 retrieved relevant、relevant total、context relevant、context total、supported claims、total claims、citation supported、citation total、correct abstentions、expected abstentions、permission filter rate、unauthorized hits、stale evidence rate、P95 latency、cost per answer、eval ready、feedback loop 和 business metric，输出 retrieval recall、context precision、evidence support、citation accuracy、abstention accuracy、RAG score、RAG gate、failed gates 和 needs rework；第六阶段输入 tasks total、tasks completed、tool calls、tool successes、high-risk actions、high-risk confirmed、recoveries needed、recoveries succeeded、state update required、state updates、observations total、observations used、trace complete、unauthorized actions、budget overruns、P95 latency、cost per task、eval ready、feedback loop 和 business metric，输出 task success、tool success、confirmation coverage、recovery rate、state update coverage、observation use rate、trace coverage、unauthorized rate、budget overrun rate、agent score、agent gate、failed gates 和 needs rework；第七阶段输入 modalities、samples total、tasks success、quality pass、supported claims、OCR CER、ASR WER、generation adopted、safety pass、privacy pass、copyright pass、high-risk reviewed、token equivalent、P95 latency、cost per task、eval ready、feedback loop 和 business metric，输出 task success、input quality、evidence support、OCR quality、ASR quality、generation adoption、safety pass、privacy pass、copyright pass、multimodal score、multimodal gate、failed gates 和 needs rework；第八阶段输入 PII detected、PII redacted、sensitive events、sensitive blocked、access checks、unauthorized hits、logs total、logs redacted、training candidates、training consent ok、retention items、retention ok、deletion requests、deletion SLA met、external transfers、external approved、audit events、audit complete、high-risk reviewed、incident response ready、DPA ready 和 business metric，输出 PII redaction、sensitive block、unauthorized rate、log redaction、training consent、retention、deletion SLA、external approval、audit coverage、privacy score、privacy gate、failed gates 和 needs rework；第九阶段输入候选场景的 baseline success、LLM success、安全隐私状态、评估和反馈闭环，输出 productization gate，并解释为什么大模型产品化不是接入模型 API，而是建立可衡量、可运营、可治理、可控风险、可持续迭代的产品系统。

上线运营扩展：输入 eligible、rollout、tasks、success、adopted、feedback、feedback actioned、bad cases、bad triaged、regression pass、slice covered、P95 latency、unit cost、incidents、trace coverage、rollback ready 和 failure reasons，输出 ranked、ops pass、live success、adoption、feedback action rate、bad case triage coverage、regression pass rate、trace coverage、needs rework、top failure reasons 和 ops gate，并解释为什么上线后不能只看平均满意度，而要持续证明产品可观测、可复现、可回滚、可迭代。

技术产品面试复盘扩展：输入 mock interview 回答记录、required topics、required formulas、required demos、risk set 和 trade-off set，输出 topic coverage、formula coverage、demo evidence coverage、risk coverage、trade-off coverage、question scores、weak questions、interview ready 和 revision plan，并解释为什么技术产品面试准备不是背产品术语，而是证明自己能用指标、公式、demo、门禁和风险边界支撑上线判断。

扩展要求：把 RAG、Code Agent、客服助手、合同 review、数据分析助手、会议纪要、自动退款、多模态文档助手、实时语音客服、图像生成 copilot、视频分镜生成器和通用聊天入口等 toy 场景放入同一审计表，对比真实需求、任务价值、大模型适配度、数据准备度、可验证性、风险控制、任务成功、P95 延迟、引用支持、格式稳定、错误恢复、信任校准、token / RAG / tool / review / retry / risk / fixed cost、权限覆盖、租户隔离、SSO、RBAC、工具权限、审计日志、PII 脱敏、数据新鲜度、人审覆盖、工具执行成功、确认覆盖、状态更新、观察使用、trace 完整、越权动作、预算超限、输入质量、媒体上下文预算、证据支持、OCR / ASR 质量、生成采纳、安全隐私版权、数据最小化、敏感数据阻断、日志脱敏、训练授权、保留删除、外部传输审批、DPA、事故响应、技术指标、产品指标、单位经济账和上线门禁；为未通过门禁的场景给出修复建议，例如拆成 assist / review / approval 试点、加入流式反馈和缓存、提高结构化输出稳定性、补引用校验、增强错误恢复、提高采用率、缩短上下文、启用缓存或批处理、减少人审时间、降低固定成本、加入反馈闭环、增强权限和审计、补 SLO 和人审门禁、增强安全合规、降低 Agent 自动化层级、限制多模态生成使用范围、补隐私治理门禁或重新选择更高价值工作流。

## 项目 21：大模型项目事故排查与复盘 Mini Version

目标：构建一个不联网的教学版事故排查与复盘审计工具，把数据、tokenizer、格式、训练、分布式训练、评估、推理、RAG、Agent、多模态、安全和产品运营中的异常统一记录成 incident 表，并输出证据覆盖、最小复现、根因定位、修复优先级、回滚状态和复盘完整度。

简历表达：实现 LLM incident triage audit，输入 toy incident 的 symptom、module、affected users、severity、frequency、reproducibility、data/log/trace/baseline checks、root cause、fix cost、rollback ready 和 postmortem fields，输出 evidence score、priority ranking、repro rate、root cause rate、postmortem completeness、needs rework 和 debug gate；扩展 tokenizer / format incident audit，输入 special token ids、train / infer chat template、role spans、labels、attention mask、EOS / PAD、truncation、multimodal placeholder 和 feature count，输出 template match、assistant label coverage、prompt loss leak、PAD loss leak、EOS coverage、token compression、placeholder match、format gates 和 gate pass；扩展 training stability audit，输入 step、loss、lr、expected lr、grad norm、label tokens、AMP overflow、rank losses、batch id 和 resume flag，输出 first bad step、loss spike、non-finite、grad explosion、overflow、label token anomaly、lr resume jump、rank loss skew、failed gates 和 training stability gate；扩展 distributed incident audit，输入 per-rank step、phase、token 数、step/data/comm time、collective 序列、checkpoint shard、resume step / lr 和 pipeline stage 耗时，输出 rank step alignment、collective mismatch、token shard imbalance、straggler ratio、communication ratio、checkpoint shard coverage、resume continuity、pipeline bubble ratio、failed gates 和 distributed incident gate；扩展 alignment incident audit，输入 SFT role token / label 统计、base / after 能力切片、误拒 / 漏拒案例、preference pair、reward 样本、DPO policy / reference log probability 和工具 schema，输出 assistant mask coverage、capability regression、false refusal、unsafe leak、preference margin、reward-human gap、reward length bias、DPO negative margins、tool schema drift、failed gates 和 alignment training gate；能说明为什么真实工程排查要先缩小边界、看证据、做最小复现和 baseline，而不是直接换模型或调 prompt。

扩展要求：补充 evaluation metric incident audit，输入 toy baseline / candidate 评估样本、任务切片、污染标记、人工偏好、judge 偏好、输出长度、成本、延迟、线上反馈和安全状态，输出 overall score、paired lift、bootstrap confidence interval、slice regression、contamination rate、clean eval lift、judge-human agreement、judge length bias、cost ratio、latency delta、failed gates 和 evaluation gate；能说明为什么 benchmark、LLM-as-a-judge、平均分、线上指标和成本安全门禁必须放在同一张审计表里，而不是各自报喜。

扩展要求：补充 inference performance incident audit，输入 toy 请求 trace、到达时间、queue、tokenize、prefill、decode token 间隔、input / output tokens、baseline prompt tokens、cache hit tokens、KV alloc 结果、取消状态和质量回归标记，输出 P95 TTFT、P95 TPOT、P99 E2E、P95 queue、output tokens/s、KV pressure、cache hit rate、prompt cost drift、bad request rate、KV failures、quality regressions、failed gates 和 serving gate；能说明为什么平均 tokens/s、GPU utilization 或单请求 latency 都不能单独证明推理服务可以上线。

扩展要求：补充 inference fault diagnosis audit，用 0 依赖脚本实现 toy `MiniInferenceFaultDiagnosisAudit`，覆盖 inference fault evidence coverage、request scope slice、trace stage coverage、TTFT decomposition、TPOT decode health、tail latency attribution、throughput token capacity、error taxonomy timeout stage、KV cache pressure guard、model artifact load readiness、streaming reliability、cache hit key governance、route trace correctness、tool dependency trace、quality release diff readiness 和 inference fault diagnosis gate；输入 toy inference incident cases 覆盖推理证据缺失、影响范围切片缺 runtime、trace 缺 downstream span、TTFT 超 SLO 且无根因、TPOT 超 SLO 且无 decode 根因、p99 尾延迟无慢请求样本、token 吞吐不足、错误 taxonomy 缺失、KV pressure 超阈值、模型权重 checksum 缺失、streaming cancellation cleanup 缺失、cache key 未绑定版本、路由选错模型、tool trace 缺失、质量下降超过阈值和没有最终推理故障定位门禁等 bad case；输出 evidence coverage、scope coverage、stage coverage、TTFT、TPOT、P99、tail amplification、tokens/s、per GPU output tokens/s、error rate、timeout stage coverage、KV pressure、model load ready、stream abort rate、cache hit rate、route correct、tool failure rate、quality delta、metrics、hard blocker count、failed cases、failed gates 和 inference fault diagnosis gate，并解释为什么推理事故排查不能只看 QPS、平均延迟或 GPU utilization，而要把请求 trace、KV、模型加载、streaming、cache、route、tool、release diff、应急动作和复盘证据连成闭环。

扩展要求：补充 SLO on-call system audit，用 0 依赖脚本实现 toy `MiniSLOOncallAudit`，覆盖 SLI contract completeness、SLO target measurability、SLA boundary clarity、inference SLO coverage、training SLO coverage、data eval SLO coverage、error budget accounting、burn rate alerting、alert actionability、oncall ownership escalation、incident severity routing、runbook executability、change event linkage、mitigation rollback authority、postmortem action closure 和 SLO cost tradeoff gate；输入 toy SLO / on-call cases 覆盖 SLI 契约缺坏事件口径、SLO 不可测、SLA 边界不清、推理 SLO 缺 TPOT、训练不区分用户错误和平台错误、数据 / 评估 SLO 缺失、错误预算耗尽、burn rate 告警缺多窗口、告警无行动性、on-call 缺升级、事故分级错误、runbook 不可执行、变更时间线缺 runtime、值班无回滚权限、复盘行动项关闭率低和 SLO 成本收益不过线等 bad case；输出 availability、latency pass rate、bad allowed、budget used、budget remaining、fast burn、slow burn、actionable alerts、ACK SLO、SEV1 response、runbook count、change fields、mitigation ready、action item closure、value cost ratio、metrics、hard blocker count、failed cases、failed gates 和 SLO oncall gate，并解释为什么生产可靠性不是“有监控和值班”，而是把 SLI / SLO / SLA、错误预算、burn rate、告警、值班、runbook、变更、止损、复盘和发布策略连成可审计闭环。

扩展要求：补充 safety compliance incident audit，输入 toy cases 的 expected action、actual action、risk severity、benign flag、PII / sensitive data、permission checks、high-risk confirmation、log redaction、training consent、retention / deletion、external transfer approval、audit completeness、DPA ready 和 incident response ready，输出 unsafe pass rate、over-refusal rate、PII redaction coverage、sensitive block rate、unauthorized access rate、tool confirmation coverage、log redaction coverage、training consent coverage、retention compliance、deletion SLA、external approval、audit coverage、root causes、failed gates 和 safety compliance gate；能说明为什么安全合规事故排查不能只看最终回答，而要把策略动作、权限、工具、日志、训练授权、外部传输、DPA、审计和事故响应放在同一张表里复盘。

扩展要求：补充 project collaboration incident audit，输入 toy 项目的 objective、metrics、baseline、experiment record、model / data / prompt / config version、RACI、change control、risk escalation、rollout、rollback、bad case regression、postmortem、action items、latency 和 cost，输出 objective clarity rate、metric tree coverage、baseline coverage、experiment reproducibility rate、version trace coverage、RACI coverage、change control coverage、risk escalation coverage、rollout readiness、rollback readiness、bad case regression coverage、postmortem completeness、action item closure、root causes、failed gates 和 project collaboration gate；能说明为什么跨团队大模型项目不能只靠 demo 或单个离线分数推进，而要证明目标、指标、版本、责任、变更、上线和复盘都可审计。

扩展要求：补充 experiment retrospective / incident report audit，输入 toy 实验或事故复盘的 hypothesis、baseline、version trace、slice analysis、bad case taxonomy、evidence、timeline、impact、mitigation、root cause、prevention、action items、regression verification、review、detect / mitigate / recover time 和 failed deployment 标记，输出 hypothesis coverage、baseline coverage、version trace coverage、slice analysis coverage、badcase taxonomy coverage、evidence coverage、timeline coverage、impact quantification rate、root cause rate、prevention coverage、action item closure、regression verification rate、change failure rate、failed gates 和 retrospective gate；能说明为什么失败复盘不是写事故小作文，而是把失败变成回归样本、监控告警、上线门禁、行动项验收和下一轮面试表达证据。

扩展要求：补充 practitioner interview expression audit，输入 toy mock interview 回答记录、question type、goal、baseline、metrics、experiment、bad cases、debug path、trade-offs、production evidence、safety boundary、cost latency、STAR fields、follow-up readiness、English clarity 和 red flags，输出 question scores、project evidence score、STAR reflection score、trade-off depth、expert follow-up readiness、weak questions、revision plan 和 practitioner interview gate；能说明为什么资深工程师面试准备不是背项目模板，而是证明自己能用证据、指标、失败样例、上线门禁、取舍和复盘行动项承受深挖。

## 项目 22：AI Infra 面试准备度审计 Mini Version

目标：构建一个不联网的教学版 AI Infra 面试准备度审计工具，把训练平台、GPU 调度、推理平台、RAG / Agent、模型仓库、评估、可观测性、安全、成本和多租户回答统一记录成 answer 表，并输出 topic / formula / demo / risk / trade-off 覆盖、薄弱题定位、修复计划和面试门禁。

简历表达：实现 AI Infra interview readiness audit，输入 toy mock interview answers 的 topics、formulas、demos、risks、tradeoffs、score、red flags 和 revision plan，输出 topic coverage、formula coverage、demo evidence coverage、risk coverage、trade-off coverage、average score、red flag rate、weak questions、revision plan 和 interview gate；扩展 AI Infra 面试准备度审计 demo，覆盖 scope boundary clarity、training platform lifecycle、GPU scheduler quota fairness、training debug evidence、inference platform token SLO、TTFT / TPOT / KV formula、RAG Agent permission trace、model registry release gate、eval platform reproducibility、observability correlation、SLO error budget readiness、cost governance、security multitenancy、incident postmortem、trade-off boundary reasoning 和 interview revision gate；还能把每道弱题绑定到一个缺失主题、一个缺失公式、一个 toy demo、一个生产风险和一个下一轮修复动作，并把它们沉淀回题库、练习、术语和知识图谱。

## 2026-09 新架构实战项目

### 项目：Million-Context Attention Budget Lab

实现一个零依赖或 PyTorch 教学实验，对比原始 KV、块压缩 KV、稀疏 top-k、递归状态和混合路径。记录压缩误差、检索召回、TTFT、TPOT、缓存字节、峰值显存和单位成功成本。实验报告必须固定模型/版本、精度、硬件、上下文长度、压缩倍率和评测 harness。

### 项目：Residual Flow Stability Lab

实现标准 residual、简化 AttnRes 和 Sinkhorn 双随机残差映射，比较深度增加时的激活范数、梯度范数、loss、吞吐和通信量。报告应解释教学矩阵与生产 mHC/kernel 的差距，并包含消融和失败案例。

### 项目：GPT-6 Astra Runtime Budget Lab

实现一个不调用真实付费 API 的预算与权限审计器。输入 toy 请求的模型 ID、reasoning effort、输入/输出 token、缓存命中、工具调用、权限决策、超时和重试，输出阈值计费、单位成功成本、TTFT/TPOT 占位指标、工具失败率、权限拒绝率、审计字段覆盖和发布门禁。实验必须把 context window、maximum input、maximum output 分开建模，并比较不同 effort 对质量、延迟、成本和工具依赖的影响；另外模拟 `configuration_update`、完整 output item replay、deferred tool search、async function/custom tool 的 job registry、WebSocket `response.steer`、工具 schema 版本、compaction item 和 canonical context。可先运行 [`gpt6_agent_protocol_demo.py`](../research/model-update-2026-09/code/gpt6_agent_protocol_demo.py) 验证最小状态机。报告不得把教学计费函数当作实时价格或把工具列表当作模型权限，并单独记录 steering 后的副作用补偿、misalignment 告警和自动重试禁用。

### 项目：GLM-5.3 Long-Task Verifier Lab

构建一个零依赖 toy 环境，输入任务契约、初始状态、Agent 动作、工具反馈和 artifact，依次审计 oracle、no-op、unsolved-state、隐藏测试、权限隔离、环境 reset、verifier 假阳性/假阴性和上下文压缩后的状态召回。输出任务成功率、奖励捷径率、未完成误通过率、关键状态召回率、恢复成功率、token 成本和环境门禁；将 GLM-5.3 文档中的 `SAO with compaction` 与 SAO 论文公开算法分栏，不能把论文实验或 toy 结果宣称为 5.3 内部实现。

### 项目：GLM-5.3 Benchmark Ladder Audit Lab

构建一个不调用真实漏洞目标、不使用外部付费 API 的评测审计器，模拟 CyberGym、ExploitBench 和 ExploitGym 三层任务。输入模型 revision、effort、harness、工具、容器、域名白名单、TPS、时间预算、verifier、人工复核和 artifact，输出发现/验证成功率、利用链完成率、超时、假阳性、假阴性、作弊拒绝、单位成功成本和证据等级。另加入 Z.ai Code Bench 的 completion/checklist/output-token 三项 toy 指标，禁止把发布方数字写成本地复现。

### 项目：Kimi K3 Harness Evidence Lab

构建一个不调用真实模型的评测审计器，输入模型 revision、harness revision、环境硬件、effort、任务版本、工具、fallback、思考状态回传和 benchmark 分数，输出绝对/相对提升、单位成功成本、状态字段覆盖、权限风险、不可比结果和发布门禁。将 KDA/AttnRes 作为论文机制与 K3 report 配置分栏，将 HF revision/config、FlashKDA commit、vLLM recipe、hybrid KV 状态和 tool parser 风险作为实现证据；完整权重加载、stable upstream merge 与线上 acceptance 仍单独留作待核验门禁。

### 项目：Mistral/Step Hybrid Serving Lab

构建一个不调用真实模型的 serving toy 审计器，对比 Mistral Small 4 的 `none/high`、EAGLE/NVFP4 组合与 Step 3.5 Flash 的 MTP-3、3:1 SWA/full attention 和 top-8 MoE。固定模型 revision、硬件、后端、任务和 harness，输出 active/total 参数账本、KV cache 字节、专家负载、接受长度、重启次数、TTFT、TPOT、吞吐、质量回归和单位成功成本；将模型卡宣传数字与本地教学模拟结果分开。

### 项目：Claude Opus 5 Adaptive Effort Lab

构建一个不调用真实付费 API 的长上下文与 effort 审计器。输入 toy 请求的模型 ID、平台、模型 revision、context/input/output token、缓存命中、adaptive/fixed effort、thinking display、thinking block/signature、工具调用、refusal/fallback、fallback 目标、压缩事件、超时和权限决策，输出 1M context 预算、128K 普通输出与 300K batch 输出边界、TTFT、TPOT、成功率、推理 token、工具失败率、fallback 归因、平台差异、单位成功成本和发布门禁；将 Anthropic 模型目录的接口字段与本地教学模拟分开，不把 adaptive thinking 解释成已知内部算法。

### 项目：Claude Fable 5.1 Long-Horizon State Lab

构建一个不调用真实付费 API 的长任务状态审计器。输入 toy 任务目标、模型 ID、平台、revision、1M context、128K 输出上限、adaptive always-on effort、preserved thinking、thinking producer/consumer、跨轮模型切换、per-message effort、turn-scoped system message、forced tool capability、工具进度更新、结构化 tool result、content provenance、压缩事件、历史编辑、超时和最终 artifact，输出状态召回率、thinking block 兼容率、历史编辑失效率、工具回执完整率、进度/执行状态一致率、provenance 支持率、恢复成功率、协议错误率、TTFT、TPOT、单位成功成本和发布门禁；将页面自述的长任务优势与本地 harness 实测分开，不把 beta 协议当成内部记忆或推理算法。

最小实现可先运行 [`claude_fable51_state_protocol_audit.py`](../research/model-update-2026-09/code/claude_fable51_state_protocol_audit.py)：它不联网，覆盖 adaptive/forced-tool/prefill capability gate、单向 thinking block 兼容、prefix mismatch 的 error/drop、进度与 tool result 分账、provenance 独立 verifier、fallback actual model 和幂等副作用去重；输出只能标为 `local_protocol_toy`。

实验至少覆盖：旧模型读取 Fable 5.1 thinking block、编辑历史 turn、thinking + forced tool、进度已发送但工具失败、工具成功但 artifact verifier 拒绝、provenance 存在但来源不支持结论，以及 Fable/Mythos safeguards 差异。每个失败都要区分 capability/schema error、state invalidation、tool execution error、verifier failure 和模型质量失败；DataCurve 没有精确 Fable 5.1 行时输出 `not_applicable`，不迁移 Fable 5 的 Agent 分数。

### 项目：Claude Family Serving Matrix Lab

构建一个不调用真实付费 API 的模型目录审计器，对比 Claude Sonnet 5、Opus 5 和 Fable 5.1 的 context、输出、thinking、effort、平台、缓存、工具协议和价格字段。输入固定任务、平台、模型 revision、harness、超时、工具和 token 账本，输出质量、推理 token、TTFT、TPOT、p95、缓存命中、工具失败、单位成功成本和不可比原因；把目录/产品页声明与实测结果分栏，禁止由速度或模型分类推断内部架构。

扩展同一审计器加入 Claude Haiku 4.5：记录 200K/64K 接口预算、extended thinking、`fastest` 目录字段、平台 ID、缓存价格和实测延迟；将低成本定位与实际成功成本分开，禁止用目录标签替代固定 harness 评测。

扩展发布证据审计器加入 DeepSeek-R1-0528：记录官方发布页日期、JSON/function calling、API 兼容性承诺、开源权重入口和 benchmark 图片引用；将页面声明、权重 revision、许可证、协议实测与独立复现分栏，禁止把发布摘要或图片数字当作基础模型结论。

### 项目：DeepSWE Harness Reproduction Audit

构建一个不调用真实模型的长周期软件工程评测审计器。输入任务/仓库版本、模型 revision、effort、`mini-swe-agent`、工具 schema、verifier、超时、重试、上下文策略、供应商和硬件，输出 Pass@1 及区间、平均成本、输出 token、Agent steps、工具错误、verifier 拒绝、恢复率、最终 artifact 完整率和单位成功成本。对照固定模型换 harness、固定 harness 换模型和固定模型换 effort 三组实验，将 DeepSWE v1.1 页面快照与本地 toy 结果分栏，禁止把组合分数归因给基础模型。

### 项目：DeepSeek V4.1 CED/Cache/Multimodal Lab

构建一个不调用真实付费 API 的教学审计器，分别模拟 CED 的 prefill/decode 激活账本、CSA2 的 `Full/Reindex/Reuse` 层模式、Hierarchical Sparse Indexer 候选池、FP4 main KV、SWA Bounded Replay、DSpark 接受前缀和图像 token 预算。输入模型 revision、上下文长度、输入/输出 token、压缩块、候选池、Top-K、replay、量化精度、effort、媒体顺序、工具权限和 verifier，输出 global KV bytes、HBM/SSD 账本、候选召回、量化误差、replay time、acceptance length、TTFT、TPOT、p95、工具失败率和单位成功成本。

实验必须把模型卡自报的 890 bytes/global-KV-token、1/4 HBM、1/8 SSD、8B/16B active 和 Agent benchmark 数字与本地教学模拟分栏；固定 revision `dba1be0a40aa45a94ad051997016db3960a90277`、后端、硬件和 harness。报告应覆盖错误 position、错误 DSML 空格、候选池漏检、cache revision 不一致、SWA replay 失败、图像 prompt injection 和空评测集，并对不适用指标返回 `not_applicable`。

新增 reference-runtime 审计：读取固定 revision 的 `inference/config.json`，静态检查 `model.py` 的 SWA ring/压缩 KV/两级 indexer/mHC/Engram/DSpark 路径，核对 `kernel.py` 的 FP4/FP8 与 sparse attention 入口，并比较 `forward_spec` 与 `generate.py` 的普通自回归入口。验收报告必须明确源码存在、源码可编译、完整权重加载、CUDA/TileLang 执行、draft/verify/rollback 接入和目标硬件 profiling 是六个不同门禁；没有后四项时不得报告“DSpark 加速”。

### 项目：K2 Horizon MoVA/Uno Serving Lab

构建一个不下载 K2 权重的教学审计器，模拟 36B/A4B 的 dense/sparse layer 排布、MoVA value routing、FFN top-k routing、GQA KV cache、专家 dispatch 和 TP/EP serving 账本。输入 token 数、hidden size、两类 top-k、负载倾斜、padding、设备数、精度和路由实现版本，输出 active-parameter proxy、assignment 数、通信 payload、KV bytes、workspace、TTFT/TPOT 占位指标和单位成功成本；明确这些是教学估算，不是生产 kernel profiling。

扩展同一项目加入 Uno adapter 的 speculative decoding toy：冻结 K2 7B AR base，用 LoRA diffusion path 生成并行 draft，再按 `Psi-Spec` 做 rejection verification。固定 base/adapter revision、采样器、batch、硬件和 harness，报告接受长度、目标调用数、有效 token、回退比例、质量回归和失败类型；将 Uno 标为 K2 周边关联技术，不把它写成排行榜新模型或 36B 变体。

### 项目：Qwen3.8 QSA/Gated Residual Serving Lab

构建一个不下载 Qwen3.8 权重的教学审计器，模拟 27B、2.4T-A95B 和 Flash-Next 的 GDN/Gated Attention 或 QSA 混合路径、四分支 Gated Residual、N-gram host-memory prefetch、Muon/AdamW 参数账本和 thinking protocol。输入模型版本、revision、block size、token budget、query position、tail、prefetch 带宽、table slots、active/total 参数、effort 和 hosted/open 标记，输出 block/token 召回、causal tail 保留、indexer 成本、GR residual bytes、N-gram storage/bandwidth、参数存储代理、TTFT/TPOT 占位值、单位成功成本和失败类型。

实验至少覆盖 QSA 的 max/average pooling、block size、top-k、tail、dense-distillation/sparse-training 阶段，GR 的 read/write gate 消融，N-gram 的容量与 host 带宽曲线，以及 Muon 全量/分组/fused 错误实现对照。报告必须把 Flash-Next 技术报告的 `7.6x/4.9x`、loss、benchmark 和稳定性数字作为发布方自报，与本地 toy 结果分栏；Max 作为基于 A95B 的 hosted version 记录，不写成独立 open checkpoint，也不把 `reasoning_effort` 行计为新模型。

Serving 扩展固定 vLLM `v0.30.0` 和 SGLang `v0.5.20`：分别追踪 QSA activation/QKV、主 KV、压缩 indexer cache、raw-key state、top-k buffer 与 PLE table；审计 BF16/FP8 cache dtype、MTP index reuse、PLE pinned-host/UVA/file-backed mmap、stream overlap 条件和不兼容的调度组合。必须区分 SGLang 源码注释中的约 47.7 GiB FP8 PLE table 与 vLLM recipe 的 H100 80GB 余量提醒。未运行测试、未加载权重或未做 profile 前，结论只能标为 fixed-source audit。

### 项目：GLM-5.3-Flash Visual EPD Audit Lab

构建一个不调用真实付费 API 的多模态 Agent serving 审计器，模拟 `linear_attention` 递归 state、sparse/indexer 候选、IndexPool、MoE dispatch、mHC residual mixing，以及 Encode–Prefill–Decode 三阶段。输入模型 revision、45 层路径、index pool/top-k、上下文长度、图像尺寸、visual representation、KV/state metadata、工具事件、权限、取消、超时、重算和 verifier，输出候选召回、视觉证据支持、state/cache bytes、dispatch payload、跨池传输、TTFT/TPOT、artifact 完整率、误通过率和单位成功成本。

实验至少覆盖：pool/block/tail 变化；linear state 与显式 KV 的容量账本；Sinkhorn 行列和误差；图像 encode 失败、revision/template 不一致、工具参数流式拼接错误、伪造视觉指令、取消后的幂等清理、视觉 diff 退化和未完成 artifact。报告必须把 Z.ai 的 `3.01x/4.44x`、约 `3x` serving 和 visual self-judgment 标作发布方自报，与本地 toy 结果分栏；不能把模型 self-verification 当作权限层或独立 verifier。

### 项目：Qwen3.8 Max 0902 Revision/Cache Contract Lab

构建一个不调用真实付费 API 的服务契约审计器，输入 canonical model、0902 alias、resolved revision、provider endpoint、普通/thinking mode、`reasoning_effort`、`thinking_budget`、tool choice、工具 schema、context/input/output token、explicit/implicit/session cache、account、workspace、guaranteed/observed TPM、租户和权限，输出 capability gate、预算账本、cache hit/saved prefill、协议错误、429/`Retry-After`、queue latency、工具执行回执、TTFT/TPOT、p95、单位成功成本和发布门禁。

实验必须覆盖：

1. 1M context、991K/983K 最大输入和 131K 最大输出的独立预算，不把它们相加推导并发；
2. `reasoning_effort`/`thinking_budget` 互斥，以及 thinking + forced tool 的拒绝/显式迁移路径；
3. explicit、implicit、session cache 的命中、失效、计费、session affinity、跨 revision/tokenizer/template 错误复用；具体实现 `ephemeral` marker、最多 4 个且只取最后 4 个、20 content-block backward lookback、5 分钟 TTL/reset、`x-dashscope-session-cache: enable` + `previous_response_id` 和 `usage.input_tokens_details.cached_tokens`；
4. 模型产生 tool call、宿主接受 call、工具真实执行和最终 artifact 的状态差异；
5. DataCurve 泛化 `qwen3_8_max_xhigh` 与 0902 精确结果缺失的证据边界；
6. `dashscope-intl.aliyuncs.com` 到 `maas.qwencloudapi.com` 的 endpoint 迁移、account+model 聚合、workspace override、soft TPM、429、`Retry-After` 和 retry/idempotency；把 provider quota、observed TPM、模型 tokens/s、GPU capacity 和单位成功成本分栏。
7. 运行 [`qwen_max0902_cache_contract_audit.py`](../research/model-update-2026-09/code/qwen_max0902_cache_contract_audit.py)，核对 thinking + forced tool、`reasoning_effort`/`thinking_budget` 冲突、marker 截断、lookback miss、expiry/reset、账户/模型隔离和 session response lineage；将输出标为 `local_protocol_toy`，不得写成真实 provider 命中率或结算结果。

报告必须把 Qwen 官方服务字段、Artificial Analysis 第三方字段、DataCurve 组合评测和本地 toy 结果分栏；不得把 0902 写成新的 open checkpoint，也不得把泛化 Pass@1 迁移为 0902 独立能力。

### 项目：GLM-5.3-Flash Dual-State Runtime Gate Lab

构建一个不下载 Flash 权重、也不调用真实付费 API 的 serving 审计器，模拟 paged KV pool、KDA state pool、MTP draft/verify、KV dtype/DSA backend pairing、EPD/PD 阶段传输和 tool/verifier acceptance。输入模型 revision、attention backend、KV/state dtype、page/block layout、MTP 开关、视觉 representation、request/session id、工具事件、取消、超时和目标硬件，输出 state/cache bytes、并发上限、accepted/rollback tokens、跨池传输、恢复/重算范围、TTFT/TPOT/p99、工具错误、artifact 完整率和单位成功成本。

实验至少覆盖：

1. KV page 存在但 KDA state 丢失、KDA state 存在但 sparse/indexer metadata 丢失、session prefix 改变和 revision 不一致；
2. MTP `5/1/6` 与关闭 speculative 的低延迟/高吞吐对照，并注入工具调用边界和 verifier 拒绝；
3. Blackwell/Hopper 的有效 KV/DSA 配对与 FP8 KV + TileLang DSA 无效组合；
4. EPD 的 encode/prefill/decode 取消、失败重算、representation 版本和 decode gap；
5. Transformers、vLLM、SGLang 和本机目标硬件的证据分层；recipe、dummy-weight 和发布方 GB300 数字不得写成本机 production SLO。

### 项目：GLM-5.2 IndexShare/MTP/Anti-hack Lab

构建一个不下载 GLM-5.2 权重、也不调用真实付费 API 的教学审计器，模拟四层共享 DSA indexer、MTP speculative decoding、compaction 后 critic-based PPO、slime rollout/训练边界和 coding-agent anti-hack。输入模型配置、层间 query 相似度、top-k、draft/verify 成本、接受长度、segment mask、shortcut 类型、cache transfer 和 verifier，输出候选/最终召回、indexer 成本、target calls、KV commit、advantage mask、误报/漏报、TTFT、TPOT、p99、失败重算和单位成功成本。

实验必须把 IndexShare 的复用收益与召回损失分开，把 MTP draft/verify 与 committed KV 分开，把规则过滤器/模型分类器与权限沙箱分开；博客的 20% acceptance-length 和 OPD 用时只作为发布方自报，不能与本地 toy 结果混写。

### 项目：DeepSeek V3.2 DSA/Thinking-with-Tools Audit Lab

构建一个不下载 DeepSeek V3.2 权重、也不调用真实付费 API 的教学审计器，模拟 DSA 的 indexer—candidate—main-attention 路径、scalable RL 的 rollout/verification 账本、agentic task synthesis 数据闭环和 `thinking with tools` 消息解析。输入模型锚点、排行榜来源、revision、上下文长度、top-k、候选召回、工具 schema、reasoning/tool-result 状态、verifier、权限、超时和失败轨迹，输出候选/最终召回、indexer 成本、KV/indexer bytes、parser/schema 错误、工具执行门禁、verifier 误报/漏报、shortcut rate、TTFT/TPOT 和单位成功成本。

实现证据扩展：加入固定 V3.2 `config.json` 与 V3.2-Exp 的同值 `q_lora_rank=1536`，并保留 revision/artifact 分层；模拟 non-interleaved indexer RoPE、FP8 `fp8_index`、causal/top-k、radix/histogram selector、prefill MHA/decode MQA、latent/positional cache、FP8/BF16 KV cache，以及 `DP=8, EP=8, TP=1` 与 TP fallback 的 serving 账本。实验输出必须区分 `reference_model`、`experiment_inference`、`kernel`、`recipe` 和 `base_model` 字段，禁止把 vLLM GSM8K recipe 结果写成裸模型分数。

新增验收：同一输入分别走 dense、toy indexer 和 sparse MLA，注入 top-k 漏检、RoPE layout 混用、FP8 量化误差、paged KV 越界、ties 和不同长度 batch；再比较 prefill/decode、FP8/BF16、EP/DP/TP、batch/max-num-seqs，输出 index/final recall、KV/indexer bytes、TTFT/TPOT、p99、通信、错误恢复和单位成功成本。所有结果绑定 commit、权重 artifact、GPU、harness 与 prompt，教学实现不得宣称复现官方性能。

实验至少覆盖：dense 与 DSA 候选漏检；top-k、局部依赖和长程 needle retrieval；reasoning/tool call/tool result/final 的状态回放；agent 任务泄漏与 reward shortcut；不同 rollout 长度和 advantage 归一化；V3.2 与 Speciale 的 tool-calling 不适用边界。报告必须把模型卡明确披露、Artificial Analysis 第三方字段、本地 toy 结果和待核验训练/kernel 细节分栏；DataCurve 当前没有 V3.2 精确行，不得迁移其他版本 Pass@1。

补充当前时点审计：把 9 月 20 日 648B 与 9 月 21 日 685B 作为两个 AA page snapshot 输入，验证报告能输出 directory drift 而不是 model revision；把 README 的 V3.1-Terminus 对照、RoPE layout 修复、TileLang/DeepGEMM/FlashMLA 和 SGLang dsv32 命令分别标为 release description、reference kernel、CUDA kernel 和 serving recipe；把 vLLM recipe 的 HTTP 404 标成 access_boundary，不能标成 implementation_absent。

### 项目：GPT-5.3 Codex Responses/Compaction Harness Lab

构建一个不调用真实付费 API 的 Agent runtime 审计器，模拟 `gpt-5.3-codex` 的 Responses-only 输入输出、reasoning effort、assistant phase、tool call/result、hosted shell、skills、workspace、patch、权限、sandbox、compaction 和 artifact verifier。输入模型 ID、snapshot、400K/272K/128K 预算、工具 schema、缓存前缀、output items、compaction event、权限决定和执行回执，输出 replay completeness、phase transition validity、tool contract coverage、permission isolation、artifact completeness、compaction recovery、duplicate side effects、prefix saved tokens、TTFT/TPOT、task success 和 unit-success cost。

实验必须覆盖：只保存最终文本导致的 replay 缺失；`commentary` 被误当作 `final_answer`；模型提出 shell/patch 但宿主拒绝；工具超时后的 unknown execution state；standalone canonical context 被手工裁剪；工具 schema 版本变化导致 cache miss；workspace 测试未通过但 Agent 声称完成；以及没有 GPT-5.3 Codex 精确 DataCurve 行时错误迁移其他 GPT/Codex 评测结果。报告必须把 Artificial Analysis 字段、OpenAI 官方 API/harness 资料和本地 toy 结果分栏，不能从 hosted shell、skills 或 phase 推断内部架构。

### 项目：GPT-OSS 模型与 Runtime 边界审计 Lab

这是跨册集成型教学审计器：以模型卡字段和固定 Harmony revision 为静态输入，模拟 `gpt-oss-120b`/`20b` 的参数与专家账本、交替局部/全局 attention、GQA KV 估算、MXFP4 存储估算，并将 Harmony 消息、provider adapter 与宿主工具生命周期分层。第 87 章负责模型结构与模型级 Harmony 协议；本项目侧重把这些声明接入 Books 17/20 的宿主执行与状态管理。MoE、attention 和量化仅按公开字段或明确的合成值作账本演示，不模拟真实 kernel、量化误差、硬件性能或模型质量。模型卡事实、API/provider 字段和本地 toy 输出必须分列，不能相互代证。

输入包括模型尺寸和来源版本、合成 router 分数、窗口与 dense 层配置、精度字段、effort 条件、Harmony 消息轨迹、provider adapter 类型、tool schema、宿主权限、executor receipt、超时/重试及 artifact verifier；输出为参数/存储账本、专家选择的合成轨迹、解析状态、`<|end|>`/`<|return|>`/`<|call|>` 控制流分类、adapter 字段映射、工具授权与执行状态、replay lineage 和失败恢复记录。若展示 TTFT、TPOT 或单位成功成本，只能标为合成 toy 结果，不得写成模型或 serving 实测。

实验覆盖：区分 total/active/checkpoint 与运行时显存假设；用合成分数走查 top-4 选择和归一化，并区分它与真实 dispatch/通信；在声明的窗口假设下比较局部与 dense 层的可见位置，不推成任务召回或加速结论；对 MXFP4 的 group/scale 作明确标注的教学计算，不冒充 checkpoint 精度评估；注入 Harmony 不完整 header、普通消息结束、assistant 返回、工具交接、工具结果及宿主拒绝/超时/重试轨迹，验证协议与执行边界。

`low/medium/high` 只作为请求条件记录，不预设固定 token、质量或延迟曲线。Responses `reasoning_text` delta/done 与 Chat Completions `reasoning` 等字段若作为兼容样例，只能作为带来源版本的 provider adapter fixture，不能称为 Harmony token 或 GPT-OSS checkpoint 字段；测试 item lineage、重复/乱序事件和 final 后清理时，也须注明具体接口协议。报告可并列 Model Card、Artificial Analysis 配置字段、固定 Harmony/Cookbook 资料与 toy 结果；DataCurve 没有精确 gpt-oss 行时，不得迁移其他模型的 Agent 分数。全项目不运行真实模型或付费 API，也不把模拟结果表述为生产行为。

### 项目：Claude Opus 4.6 Long-task Protocol Audit Lab

构建一个不调用真实付费 API 的 Agent runtime 审计器，模拟 Opus 4.6 的 adaptive thinking、effort、thinking signature、tool search、`computer_20251124`、server-side compaction、权限、执行回执和 artifact verifier。输入模型配置、context/input/output token、工具目录、搜索策略、signature、compaction event、allowlist、人工确认、超时和 verifier，输出 replay completeness、schema token reduction、tool selection error、permission isolation、duplicate side effects、compaction recovery、TTFT/TPOT、task success 和 unit-success cost。

实验必须覆盖：完整 thinking/tool/compaction replay 与只保存最终文本的差异；regex/BM25/全量 schema 的上下文和选择质量；模型动作提案、宿主授权、真实副作用和 artifact 的状态差异；effort 与 `max_tokens` 的独立预算；以及 DataCurve 没有精确 Opus 4.6 行时拒绝迁移 Opus 4.8/5 结果。报告把 AA 字段、Anthropic 发布方 benchmark、外部论文和本地 toy 结果分栏，不从 API 行为推断内部架构。

### 项目：Claude Opus 4.7 Task Budget/Vision/Safeguard Audit Lab

构建一个不调用真实付费 API 的 Agent runtime 审计器，模拟 Opus 4.7 的 `high/xhigh/max` effort、task budget、`max_tokens`、更新 tokenizer、高分辨率视觉、compaction、工具调用和 cyber safeguard 控制面。输入模型配置、step/loop/request 预算、图像尺寸、visual token、工具 schema、策略决定、组织授权、沙箱、网络隔离、人工升级和 verifier，输出三层预算账本、tokenizer multiplier、视觉证据召回、TTFT/TPOT、缓存命中、策略误报/漏报、权限拒绝、未知副作用和单位成功成本。

实验必须覆盖：

1. `effort`、task budget 与 `max_tokens` 的独立变化，禁止把三者合并为一个总上限；
2. `1568 px/1568 visual tokens` 与 `2576 px/4784 visual tokens` 的图表、坐标和密集文档对照；
3. tokenizer 迁移对输入 token、缓存前缀、thinking/output、重试和成本的影响；
4. compaction 前后预算、工具回执、权限决定和 artifact 的完整 replay；
5. 模型能力、实时 cyber policy、组织授权、沙箱、网络隔离、人工升级和最终 verifier 的分层；
6. DataCurve 没有精确 Opus 4.7 行时拒绝迁移其他 Claude 版本的 Agent 结果。

报告必须把 Anthropic 官方运行时/安全资料、Artificial Analysis 配置字段和本地 toy 结果分栏；不能从高分辨率视觉或 safeguards 反推内部视觉架构、训练算法或模型权限。

### Kimi K3 KDA/LatentMoE/XTM Audit Lab

构建一个不下载 K3 权重、也不调用真实付费 API 的教学审计器，模拟 3:1 KDA/Gated MLA、lower-bounded decay、8-block AttnRes、896 experts/top-16、Quantile Balancing、MXFP4/MXFP8 QAT、FlashKDA chunk/recurrent-state path、MLA/KDA hybrid KV manager 和 XTM tool trace。输入 model revision、effort、expert scores、工具 schema、channel、tool/index、KDA state、MLA cache、prefix-match unit、DCP/TP/DEP 拓扑、harness、hardware 和 verifier，输出状态更新、专家负载、通信/缓存账本、replay 完整性、权限隔离、失败恢复、TTFT/TPOT 和单位成功成本。报告必须把 K3 技术报告、固定 HF/FlashKDA/vLLM 证据、两个排行榜配置字段和本地 toy 结果分栏；不能把 README 的权重声明写成已下载、把仓库 benchmark 写成独立复现，也不能迁移无精确 DataCurve 行的 Agent 结果。

### 项目：K3 Artifact Manifest 与 Hybrid Cache Recovery Lab

使用固定 HF revision 的 `config.json` 与 `model.safetensors.index.json`，为本实验编写零依赖、只读 metadata 的 manifest 核验器。核对分片连续性、tensor/layer/expert 覆盖、packed/scale 配对和量化字段，生成 artifact manifest；实验不下载完整权重。该核验器是项目待实现内容，不代表仓库中已有脚本或已经完成验证。

再模拟 `KimiDynamicCache`：full-attention 的 K/V cache、KDA 的 convolution/recurrent state、prefill chunk、decode recurrent、prefix-match unit、KV dtype、backend、beam reorder 和 cache eviction。注入 revision 错配、scale 缺失、状态丢失、工具 schema 改版和未知副作用，报告拒绝原因、恢复完整性、重复工具调用、verifier 结果和单位成功成本。FlashKDA 仓库 benchmark、榜单字段和本地 toy 结果必须分栏，不能宣称生产 serving 复现。

### Qwen3.5 Hybrid State/MTP/Multimodal Audit Lab

构建一个不下载 Qwen3.5 权重、也不调用真实付费 API 的教学审计器，模拟 15 组 Gated DeltaNet/Gated Attention、512-expert MoE、vision encoder、MTP draft/verify 和 `language-model-only` serving mode。输入 total/active 参数、路由负载、state/KV、视觉 token、draft steps、accepted length、rollback、revision、harness、hardware 和 verifier，输出 state/KV/显存账本、专家通信、视觉输入预算、target calls、committed tokens、TTFT/TPOT、任务成功率和单位成功成本。

实验至少覆盖：递归 state 与显式 KV 的长上下文对照；10 routed + 1 shared 的专家热点与 overflow；MTP acceptance length、batch、rollback 和工具调用；多模态与 language-only 的显存/协议差异；异步 RL 的 rollout queue、policy freshness、verifier 延迟和失败重试。报告必须把 Artificial Analysis 第三方字段、Qwen 官方自报、公开模型卡字段和本地 toy 结果分栏；不能迁移其他 Qwen 的 DataCurve 分数，也不能把 Qwen3.8 的 QSA/Gated Residual/N-gram/Muon 写成 Qwen3.5 技术。

### 项目：GLM-5 MoE/MLA/DSA 架构证据审计

构建一个不下载 GLM-5 权重、也不调用真实付费 API 的 source-aware 教学审计器。输入固定配置 revision、报告字段、专家路由参数、MLA latent 维度、序列长度、dtype 假设、合成 index scores 与 value 向量；输出 80/78 层来源差异表、total/active/resident 权重账本、MoE 路由路径、MLA cache payload 估算，以及 DSA 候选、attention 代理成本和证据边界。

实验至少覆盖：

1. 对照报告 prose、表 10 与固定配置，保留 80、3+75、78 和 MTP layer 的未对齐口径，不自动补写解释。
2. 用合成分数实现因果 Top-k，单独计算候选内主 attention 输出，并注入关键证据漏选；分别记录 index recall、evidence recall 和教学任务成功率。
3. 按 512 维 KV latent + 64 维 RoPE 子空间估算指定 dtype 下的理论 payload，同时把 indexer keys、metadata、workspace、布局和多请求开销标为未计入。
4. 分拆 indexer 扫描、Top-k、稀疏 main attention、gather/带宽和 MoE dispatch；复杂度代理值不得命名为实测 latency 或硬件 speedup。
5. 将报告中的 128K task scores 与作者的 attention-compute 主张逐项登记，标出来源、条件和不能外推的性能/质量结论。

输入模型参数和作者结果仅用于静态证据账本；toy 输出不是 GLM-5 权重复现、生产 kernel、独立质量评测或目标硬件 profile。GLM-5.2 IndexShare/MTP、GLM-5.3-Flash hybrid attention、slime 异步 RL 与 Agentic Engineering 不属于本项目范围。

### Gemini 3.5 Flash-Lite Video/Thinking Audit Lab

构建一个不调用真实付费 API 的教学审计器，模拟 `gemini-3.5-flash-lite` 的 `minimal/low/medium/high` thinking、1M 输入、static/agentic video 两条处理路径、`processing_call/result` 事件、缓存、文件句柄、工具权限和最终 verifier。输入 model code、thinking level、媒体时间轴、transcript、帧/音频候选、file handle、租户权限、工具 schema、timeout、harness 和 verifier，输出证据召回、处理调用次数、媒体/token 账本、TTFT/TPOT、超时/取消/重试、权限拒绝、任务成功和单位成功成本。

实验至少覆盖：固定 1 FPS 与按需时间轴读取的对照；目标事件位于不同时间段、只出现在 transcript 或音频中的查询；`processing_call` 重复、`call_id` 不一致、file handle 过期、权限拒绝和部分结果回灌；thinking level 对质量、延迟、工具轮数和成本的影响；1M context 下缓存命中、媒体 token、needle recall 和并发账本。报告必须将 Artificial Analysis 第三方字段、Google Model Card 发布方 benchmark、DataCurve 精确行缺失和本地 toy 结果分栏；不能迁移 Gemini 3.5/3.6 Flash 的 Agent 分数，也不能把 Lite based on 3.1 Flash-Lite 写成独立架构证明。

### 项目：Kimi K2.6 Native Multimodal/Agent Swarm/Vendor Verifier Lab

构建一个不下载 K2.6 1T 权重、也不调用真实付费 API 的跨册教学审计器。第二十一册第 90 章提供 MoE/MLA 字段、MoonViT-3D 视觉路径和架构证据边界；项目再连接第十五册媒体预算、第十七册 Agent Swarm 和第二十四册 serving/KVV。模拟 1T/32B MoE、MLA latent/cache、MoonViT 输入、native INT4、`preserve_thinking`、多步 tool call、Agent Swarm 和 KVV 六类验收。输入模型配置、revision、量化 group、上下文/媒体 token、sub-agent DAG、工具 schema、权限、workspace、verifier、硬件和 harness，输出 resident/active/通信/KV/workspace 账本、cache hit、replay completeness、tool schema accuracy、视觉/长输出故障、任务成功和单位成功成本。

实验至少覆盖：

1. 1T total 与 32B active 的 resident memory、专家 dispatch、shared expert、并发和 p99 分账；
2. `q_lora_rank=1536`/`kv_lora_rank=512`、256K context、YaRN、视觉 token 和工具回执对 cache/召回/延迟的影响；
3. group size 32 的 native INT4、未量化模块、反量化 dtype、长输出和 JSON tool call 的质量回归；
4. 300 sub-agents/4,000 coordinated steps 的 DAG、隔离 workspace、预算、取消、重试、未知外部状态和 artifact gate；
5. KVV pre-flight、OCRBench、MMMU-Pro、AIME2025、K2VV ToolCall 与 SWE-Bench 的分层故障注入。

报告必须把 Artificial Analysis 第三方字段、Kimi 官方模型卡/博客 benchmark、KVV 验收和本地 toy 结果分栏；DataCurve 没有精确 K2.6 行，不得迁移 K2.7 Code/K3 的 Agent 分数，也不能把 300 sub-agents 写成 MoE experts 或把 KVV 写成模型能力测试。

### 项目：Kimi K2.7 Code 固定 Revision 架构与证据账本

不下载权重、不调用 API，也不假设存在本地运行脚本。基于 Kimi K2.7 Code 固定 revision 的模型卡、config 与部署指南，制作可复核的 Markdown 证据账本：逐项记录来源字段、配置值、可支持的结论和仍未知的实现细节。交付物是证据表与一条明确标注为教学设定的 token 路径，不是部署器、模型复现或性能报告。

账本至少覆盖：

1. 对照 K2.7 的 “built upon K2.6”、部署指南的同架构声明、K2.6 模型卡和两代 config；区分发布方表述、字段相符与权重/训练未知项。
2. 将 1T total、32B active、61 层、384 routed/top-8/1 shared 与 hidden-size 字段分别对应到对象；说明它们不能单独给出驻留显存、FLOPs 或延迟。
3. 将 q/kv rank、RoPE/non-RoPE head 维度和 256K/YaRN 配置映射到通用 MLA 与位置扩展机制，同时列出确定实际 cache bytes 尚缺的 runtime 字段。
4. 逐条抄录 pack-quantized、Linear target、4-bit symmetric group、group size 32、ignore patterns 和 BF16 dtype；区分权重 schema、未量化模块与运行时计算精度。
5. 记录 Kimi Code Bench v2、Program Bench、MLS Bench Lite 的分数及 CLI/thinking/采样/context/三次平均条件；说明结果不能隔离架构因果，也不能与其他 harness 的分数拼成总排名。
6. 用合成 token 走查 MLA 历史状态读取与 MoE top-8/shared 路径；所有路由分数、专家 ID 和数值均标为教学设定。

完整训练配方、实际权重大小、后端 cache layout、硬件 profile 和 Agent 工具执行均不在此账本中；相应问题回链第五/第六/第七/第十七/第二十/第二十四册。来源与证据边界见 [Kimi K2.7 Code 架构与量化记录](../research/model-update-2026-09/kimi-k2.7-code-architecture-evidence-2026-11-26.md)。

### 项目：GPT-5.4 mini/nano Task-Shape Router 与 Capability Probe Lab

构建一个不调用真实付费 API 的教学审计器，模拟 `gpt-5.4-mini-2026-03-17`、`gpt-5.4-nano-2026-03-17` 和 GPT-5.4 base 的路由与验收。输入 model ID/snapshot、任务边界、歧义、规划深度、工具目录、模态、输入/输出 token、reasoning effort、Prompt Contract、权限、provider、harness 和 verifier，输出 route decision、capability probe、400K/1.05M context 账本、缓存命中、工具轮数、升级/abstain、延迟、失败原因和单位成功成本。

实验至少覆盖：

1. classification、extraction、ranking、固定 JSON 子任务与开放式多步 Agent 的 nano/mini/base 路由对照；
2. mini 的 `tool_search`/`computer_use` 与 nano 的不支持/降级分支，分别注入 endpoint、权限、沙箱、审批、超时和工具回执故障；
3. 隐式 prompt 与显式 Prompt Contract 的对照，覆盖前置依赖、工具顺序、schema、停止条件、缺失输入 abstain 和工具失败恢复；
4. `none/low/medium/high/xhigh` effort 对 reasoning、visible output、TTFT/TPOT、工具轮数、升级率和单位成功成本的影响，验证 effort 不是硬 token 上限；
5. DataCurve 的 GPT-5.4 base + `mini-swe-agent` 行与本地 toy 结果分栏，禁止把 base 的 Pass@1、成本或 Agent steps 迁移为 mini/nano 成绩。

报告必须把 AA 第三方目录字段、OpenAI 官方精确模型页、DataCurve base harness 结果和本地模拟结果分开；不能从 mini/nano 名称推断参数、层/专家/注意力结构、训练 recipe、生产 kernel 或线上 acceptance rate。

### 项目：DeepSeek V4 Pro Million-Context/Responses Audit Lab

构建一个不下载 V4 Pro 权重、也不调用真实付费 API 的教学审计器，模拟 1.6T/49B MoE、CSA/HCA、mHC、FP4/FP8、`low/high/max`、stateless Responses、并行 tool call、`apply_patch`、host persistence 和 verifier。输入模型配置、revision、effort、compression stride、index top-k、滑动窗口、KV/cache dtype、工具 schema、权限、workspace、harness、硬件和 verifier，输出 resident/active/dispatch/通信/KV/indexer/workspace 账本、候选召回、证据召回、replay 完整性、工具副作用、TTFT/TPOT、任务成功和单位成功成本。

实验至少覆盖：

1. 1.6T total 与 49B active 的 resident weights、384 routed/6 selected/1 shared、专家热点、通信和并发 p99 分账；
2. CSA 与 HCA 的压缩倍率、top-k/dense read、局部窗口、尾部 token 和 causal mask 对 KV bytes、index recall、evidence recall 与成本的影响；
3. mHC residual mixing、FP4/FP8 scale、KV cache 精度和 toy kernel 的误差/吞吐代理，明确不把 toy 结果写成生产 profiling；
4. `low/high/max` 对 reasoning、visible output、工具轮数、TTFT/TPOT、失败恢复和单位成功成本的影响，验证 effort 不是新权重；
5. stateless Responses 的外部会话持久化、`function_call`/`apply_patch`、并行工具、权限、幂等、取消、重试和 artifact verifier；
6. DataCurve 精确 V4 Pro 行与本地结果分栏，明确 Pass@1/Pass@4 绑定 `mini-swe-agent`、工具、环境、任务集和 verifier，不能迁移到 V4 Flash/V4.1-Flash 或其他 DeepSeek 模型。

### 项目：GLM-5.1 Long-Horizon Agent/Process-Quality Audit Lab

构建一个不下载 GLM-5.1 权重、也不调用真实付费 API 的教学审计器，模拟 `glm-5.1` 的 200K context、128K output、`thinking.type`、78 层/256 routed/top-8/1 shared 配置账本、DSA indexer top-k、长周期 Agent loop、Function Calling/MCP、context cache 和外部 verifier。输入模型配置、thinking mode、历史/摘要、目标、实验结果、工具 schema、权限、预算、policy version、缓存命中和 artifact，输出目标保持率、策略改变率、错误恢复、index/evidence recall、tool-call replay、cached tokens、TTFT/TPOT、任务成功和单位成功成本。

实验至少覆盖：

1. 200K context 与 8 小时任务分离：注入历史增长、摘要/压缩、目标漂移、工具失败、环境变化和恢复点，比较目标保持、测试和最终 artifact；
2. `experiment -> analyze -> optimize` 闭环：运行基准、读取结果、识别瓶颈、修改代码并再次运行，注入重复策略、错误指标、超时、部分执行和未知副作用；
3. DSA toy：对比 dense、indexer top-k 和带尾部保留的稀疏路径，输出 index recall、evidence recall、KV/indexer bytes、FLOPs 代理值和任务成功率；
4. `thinking.type=enabled/disabled` capability probe，拒绝从 GLM-5.2 迁移到 GLM-5.1 的 `reasoning_effort` 选项，并将请求级模式与基础模型身份分开；
5. Function Calling/MCP/cache 故障注入：schema 版本变化、权限拒绝、工具超时、重复 call、cache TTL 失效、租户隔离错误和 `cached_tokens` 账单差异；
6. 复现官方博客的三种反馈条件：有 QPS 指标的外循环、带正确性/反作弊审计的 KernelBench、无单一指标的自评 UI 迭代；明确 toy harness 不能宣称复现 600+ iterations、6,000+ tool calls、21.5k QPS、H100 或 8 小时结果；
7. 证据分层报告：Artificial Analysis 第三方字段、Z.ai 博客/release notes 的发布方数字、官方 config、DataCurve 精确行缺失和本地 toy 结果分别列账。

教学实现不能宣称复现 Z.ai 的 8 小时、655 次迭代、6.9× 吞吐或 3.6× KernelBench 结果；所有 toy 数字必须绑定代码版本、输入、工具、环境、verifier 和停止条件。完整研究证据见 [`glm-5.1-source-notes.md`](../research/model-update-2026-09/glm-5.1-source-notes.md)。

### 项目：Grok 4.20 Multi-agent/Compaction/Tool Audit Lab

构建一个不调用真实付费 API 的 Agent runtime 审计器，模拟 `grok-4.20-0309-reasoning`、`grok-4.20-0309-non-reasoning` 和 `grok-4.20-multi-agent-0309` 的 endpoint manifest、4/16 Agent 协作、leader synthesis、opaque encrypted state、context compaction、prompt caching、server/client tools 和 Remote MCP `allowed_tools`。输入 model ID、snapshot、endpoint、区域、AA/官方 context 字段、Agent count、任务分片、工具 schema、来源、权限、cache、compaction item、harness 和 verifier，输出 capability probe、replay completeness、evidence/citation support、tool-call correctness、权限拒绝、重复副作用、TTFT/TPOT、p95、任务成功率和单位成功成本。

实验至少覆盖：

1. source-aware manifest：将 AA 的 2M 与 xAI 官方 1M 作为不同 source field，记录 endpoint、snapshot、区域、价格、限流和核验时间，并用长度探测验证实际服务上限。
2. 4-agent/16-agent/单 Agent 对照：固定研究任务、来源、工具、prompt、总预算和 verifier，比较证据召回、引用支持、重复工作、冲突解决、leader 过早收敛、延迟和单位成功成本。
3. sub-Agent trace/replay：模拟 role、任务分片、工具调用、来源、失败/重试和 leader 汇总；注入 opaque state 丢失、乱序、重复、不可读和错误关联，输出 replay completeness 和责任链缺口。
4. compaction 与 cache：实现单个 opaque `compaction` item 的原样有序回放，比较手工摘要、裁剪、重排和完整回放；分开记录压缩成本、信息损失、cache prefix 命中、TTFT 和恢复成功率。
5. 混合工具状态机：server-side web/X/code/collections tool 自动执行；client-side function call 经过 schema、租户、资源、参数、幂等、审批、执行回执和 artifact verifier。注入超时、未知副作用、重复 call、schema 版本变化和跨请求 `max_turns` 重置。
6. MCP 最小权限：比较全量 tool definitions 与 `allowed_tools` 的 schema token、工具选择错误、prompt injection、越权尝试和任务成功；验证 allowlist 仍需宿主 policy gate、沙箱、审计和人工确认。
7. 证据与负面结论：将 AA、xAI 官方文档、DataCurve 精确行缺失和本地 toy 结果分栏；不得把 Grok 4.5/4.6 Agent 分数迁移给 4.20，也不得声称推导出专属参数、架构、训练 recipe、生产 kernel 或独立 benchmark。完整研究底稿见 [`grok-4.20-source-notes.md`](../research/model-update-2026-09/grok-4.20-source-notes.md)。

### 项目：Gemini 3.8 Flash Thinking/Interactions/Computer Use Audit Lab

协议与 harness 设计基线见[第二十册第 23 章](../book-20-agent-harness-runtime/chapters/23-gemini-interactions与thought-state回放.md)；项目中的真实 endpoint 行为仍须通过有授权的 capability probe 验证。

构建一个不调用真实付费 API 的教学审计器，模拟 `gemini-3.8-flash` 的 `low/medium/high` thinking、thought summary/signature、Interactions state/steps、Search/URL/File/Code/function 工具、Computer Use、structured output、1M context、implicit caching 和 artifact verifier。输入模型 snapshot、thinking level、output budget、历史 steps、工具 schema、截图、权限、cache 命中、任务环境和 verifier，输出 state replay 完整性、citation coverage、tool-call 正确率、审批拒绝、UI action 成功率、TTFT/TPOT、token/cost、Pass@1 和单位成功成本。

实验至少覆盖：

1. 对同一任务比较 low/medium/high，记录 thinking/visible output、截断、工具轮次、重试、延迟、成功率和成本；验证 `minimal` capability probe 的错误路径。
2. 实现 stateful/stateless Interactions replay，注入 summary 缺失、signature 丢失、乱序、重复、跨模型和 SSE 断线重连，检查是否安全停止而不是重复副作用；按固定 SDK schema 分别测试 custom function signatures 缺省与文档宽口径要求 signature 两种 policy，验证 `function_call.id` → `function_result.call_id`，并保留未知字段/step。
3. 用 Search→URL→File/Code 的组合形成“检索—执行—观察—验证”闭环，计算引用支持率、chunk/evidence recall、工具失败和业务 schema 错误。
4. 用截图模拟 Computer Use 的坐标归一化、UI 漂移、遮挡、敏感动作、域名越权、人工确认和重复点击，分离模型 intent 与宿主实际执行。
5. 比较短上下文/长上下文、needle 位置、重复前缀和 cache hit/miss，分开记录服务缓存、计费 token、TTFT、后续 TPOT 和 GPU KV cache 代理。
6. 将 DataCurve high 精确行和 AA 三个 effort 页面写入 source-aware manifest；本地结果必须绑定 harness、工具、环境、verifier 和代码版本，不宣称复现 Google/DeepSWE 生产结果。

本轮新增协议门禁：运行 [`gemini_interactions_replay_demo.py`](../research/model-update-2026-09/code/gemini_interactions_replay_demo.py)，验证 `previous_interaction_id` 只继承 history、`store=false`/delete/retention、stateless signature 与 call/result `id`、SSE 终态和 modality compatibility。Thinking 与 Tool combination 对 function-call signature 的字段范围存在官方文档差异，实验应保留两种 manifest 并把真实 endpoint probe 作为未完成门禁。

完整研究证据见 [`gemini-3.8-flash-source-notes.md`](../research/model-update-2026-09/gemini-3.8-flash-source-notes.md)。

### DeepSeek V4 Pro reference-inference / protocol audit 扩展

在既有 `DeepSeek V4 Pro Million-Context/Responses Audit Lab` 中增加固定 artifact 模式：使用 HF revision `b5968e9190ef611bbf34a7229255be88a0e937c1` 的配置、encoding 和 inference 源码做静态审计，不下载 64 个 safetensors 权重，不运行需要 CUDA/TileLang 的完整推理。实验输入包括 `compression_ratios=[128,4]`、`window_size=128`、`index_topk=1024`、`hc_mult=4`、`hc_sinkhorn_iters=20`、FP4/FP8 dtype、`MP=8` 转换示例和 DSML tool-call 文本。

实验至少覆盖：

1. 计算压缩误差、indexer candidate recall、最终 evidence recall、局部窗口补偿和 overlap-tail 连续性，不能用一个“稀疏率”代替全部指标。
2. 对 `n_hash_layers=3`、`sqrtsoftplus`、selection bias、top-6 + shared expert 做 toy routing，区分专家选择、routing weight、dispatch 和通信账本。
3. 对 FP4/FP8 block quantization 做 CPU 教学近似，报告误差和内存代理值；将其与 TileLang reference kernel 和生产 profiling 明确分栏。
4. 对 DSML parser 做合法/非法 tool call、string/JSON 参数、`<think>` 保留和 EOS/参数错误测试；再接入 schema、权限、幂等和 verifier，验证“解析成功”不等于“工具执行成功”。
5. 将 DataCurve `mini_swe_agent_deepseek_v4_pro_max` 的评测条件作为不可迁移的 manifest 字段，不能把本地 toy 结果或 V4 Pro 分数迁移给 V4 Flash/V4.1-Flash。

### 项目：DeepSeek V4.1 `deepseek-recipe` Protocol/Stream Audit

在既有 V4.1 CED/Cache/Multimodal Lab 中加入固定 recipe commit `8cadfede7063c896b944e7bae05daa3549ae97ea` 的协议审计，不下载模型权重、不调用真实付费 API。输入 Messages/Chat Completions/Responses、reasoning effort、工具 schema、DSML 文本、tokenizer revision、图像 URL/data URL/bytes 和 mock `InferenceChunk`，输出 prompt/token golden trace、协议转换错误、跨 chunk parser 状态、tool-call 结构、图像 quota、SSRF 拒绝、usage/finish event 和 verifier 结果。

实验至少覆盖：

1. protocol adapter -> `ConversationRequest` -> V4.1 renderer -> tokenizer -> external inference -> `StreamProcessor` 的事件链，确认 transport、tool executor、permission 和 verifier 不被库隐式替代；
2. 将 `<think>`、DSML begin/end、JSON fence、stop sequence 分裂到不同 chunk，注入截断、重复 EOS、字符串/非字符串参数和未知 tool name；
3. 对 600 images、32 MiB/image、64 MiB/request、8 concurrent sources、5 redirects、10/60 秒超时做边界测试，并验证默认 fetcher 的 SSRF/private-address 缺口被宿主策略拦截；
4. 生成 source-aware manifest，分别列 `model_revision`、`recipe_commit`、`encoding`、`tokenizer_revision`、backend、transport、tool executor、verifier、timeout 和“mock only”状态。

仓库 README 的未支持项和示例 server 不能被写成模型能力或生产 SLO；完整研究证据见 [`deepseek-v4.1-flash-source-notes.md`](../research/model-update-2026-09/deepseek-v4.1-flash-source-notes.md)。

### 项目：Kimi K3 Upstream/Backend Capability Matrix Lab

构建一个不下载 K3 完整权重、不调用真实付费 API 的证据审计器。输入 stable supported-models/API 页面快照、vLLM main registry、SGLang stable/main K3 text/vision source、K3 platform package、K3 recipe、FlashKDA commit、模型 revision、目标平台和 serving gate；输出 docs/API discoverability、source registration、platform branch、recipe maturity、wheel/version、weight-load、MLA/KDA cache、EP/A2A/shared-expert communication、hardware profile、tool-call acceptance 和 verifier 的 capability matrix。

实验至少覆盖：

1. stable docs/API 有 K3、vLLM main registry 有 K3/MTP/DSpark、SGLang stable 有 K3 text/vision、SGLang main 有较新文本 runtime、recipe 仍 `Pre-release` 的正常案例；
2. stable/latest 文档混用、main/stable 版本错配、NVIDIA/ROCm/TPU 平台错误、nightly 依赖缺失和 revision 不一致的拒绝案例；
3. full-attention `key_cache/value_cache` 与 KDA `conv_states/recurrent_states` 的双状态恢复、prefix-match unit、dtype/backend、变长 batch、KDA capability fallback 和故障注入；
4. tool-call schema validation、retry、幂等、权限、artifact verifier 与 parser 漂移的安全门禁；
5. FlashKDA 局部 benchmark、目标 GPU profiling、端到端 Agent acceptance 和独立复现的分账报告。

输出不能把 registry class 当作模型能力、把 PyPI/SGLang stable source entry 当作目标硬件 runtime、把 recipe 当作完整生产验收、把 MTP/DSpark 名称当作 speculative acceptance，或把局部 kernel 数字当作生产 SLO。完整背景见 [`kimi-k3-source-notes.md`](../research/model-update-2026-09/kimi-k3-source-notes.md) 与第二十四册 `32.46`/`32.52`。

### 项目：GPT-5.6 Luna State, Cache and Cost Audit Lab

构建一个不调用真实付费 API 的 Responses/Agent runtime 审计器，固定 `gpt-5.6-luna`、AA/DataCurve 配置、mode、effort、context policy 和 verifier。输入包含多轮 user message、opaque reasoning item、function call/output、prompt-cache breakpoint、compaction item、deferred tool schema 和权限策略；输出 replay completeness、缓存命中/写入、token/延迟/成本、工具失败、重复副作用和最终 artifact verifier 报告。

实验至少覆盖：

1. `current_turn` 与 `all_turns` 的状态回放，删除 reasoning、call id、tool result 和 compaction item 时给出可审计拒绝原因；
2. 1,024 token cache prefix、30m TTL、稳定/动态前缀、272K whole-request threshold 和 compaction 后首次请求的成本与命中对照；
3. 全量工具 schema、deferred tool search、Programmatic Tool Calling 的 prompt/往返/选择质量/权限/幂等/超时对照；
4. Luna/Sol/Terra 与 `medium/high/max` 的 source-aware manifest，明确服务档位、effort 和 mode 不是同一维度；
5. AA、DataCurve 和本地 toy 三类结果分账，OpenAI 官方 403/超时/DNS 只记录访问边界，不能伪造新 API 行为或架构结论。

当前零依赖参考实现为 [`gpt56_luna_state_replay_audit.py`](../research/model-update-2026-09/code/gpt56_luna_state_replay_audit.py)，已通过主流程；它只提供 `local_protocol_toy` 证据，不替代真实 API capability probe、模型质量或生产验收。

### 项目：Claude Sonnet 5 Adaptive Agent Evidence Lab

构建一个不调用真实付费 API 的 Agent harness 审计器，固定 `claude-sonnet-5` 的 effort、`max_tokens`、task budget、工具 schema、compaction policy 和 verifier。输入为代码任务、工具回执、thinking/signature 占位状态和安全策略；输出配置级成本/步骤账本、状态回放结果、权限决定、重复副作用和 artifact 验收报告。

实验至少覆盖：

1. low/medium/high/max 的升级策略与无新证据停止，区分 effort、硬上限和完整 Agent loop 预算；
2. thinking/signature、tool call/result、compaction item 和 call id 缺失时的恢复拒绝；
3. Claude Code/computer-use/Gray Swan IPI 三类安全场景的 safeguards、工具与 verifier manifest；
4. AA、DataCurve、Anthropic 发布方和本地 toy 四类结果分账，并把参数、训练 recipe、独立 benchmark 标为未公开/未测量，而不是从 API 字段推断。

### 项目：Grok 4.7 Encrypted-State and Long-Horizon Agent Audit Lab

构建一个不调用真实付费 API 的 Responses/Agent harness 审计器，固定 `grok-4.7`、`xhigh`/其他 effort、AA 详情快照、DataCurve 精确行缺失、xAI 发布方 benchmark 和本地 toy 环境。输入包含 opaque encrypted reasoning item、function call/result、Remote MCP `allowed_tools`、权限决定、compaction item 和独立 verifier；输出 replay 完整性、上下文迁移、成本、工具安全和 artifact 验收报告。

实验至少覆盖：

1. 删除、修改、重排 encrypted reasoning 或 compaction item 时的拒绝；恢复后验证 call id、工具回执和未完成副作用不重复执行；
2. `low/medium/high/xhigh` 的固定任务回放，分离 effort、reasoning/output token、工具轮数、墙钟、成本和任务成功；
3. 全量工具 schema 与 `allowed_tools` 最小集合的上下文成本、越权请求、权限阻断、超时/重试、幂等和 verifier 对照；
4. xAI 发布方、AA provider、DataCurve 缺失行和本地 toy 四类证据分账，明确发布方 `71.0%` DeepSWE 不能迁移为 DataCurve 或裸模型结果；
5. compaction 只能在 context limit 内触发的边界，以及压缩前后 artifact、权限和独立测试结果的可恢复性。
6. 并行记录 encrypted reasoning、服务端工具加密输出、reasoning summary delta 和最终文本，测试观察面缺失不应破坏 opaque state replay。
7. 设计 `store`/`previous_response_id`/完整 input-array replay 的故障矩阵，记录状态可见性、删除/过期、成本、恢复率和重复副作用。
8. 对 Remote MCP 做 SDK 适配和权限审计：映射 `allowed_tools`/`headers` 与 `allowed_tool_names`/`extra_headers`，限制 Streaming HTTP/SSE，拒绝 unsupported `require_approval`/`connector_id`，再验证宿主授权和独立 verifier。

### 项目：K2 Horizon 3.7B Dense-vs-MoVA Audit Lab

构建一个不下载完整 K2 权重、不调用付费 API 的 source-aware 审计器，比较 3.7B dense `K2HorizonForCausalLM` 与 36B/A4B MoVA/MoE 的结构、训练阶段、artifact migration 和 serving 账本。输入 model revision、layers、hidden size、Q/KV heads、head dim、expert counts、context stage、dtype、shard/tensor manifest、parser、硬件、batch 和序列长度；输出 dense GEMM、GQA KV、router metadata、dispatch/通信、workspace、TTFT/TPOT 占位值、参数 core/embedding/dtype 分账和证据等级。

实验至少覆盖：

1. `num_experts=0`/`mova_num_experts=0` 的 3.7B dense 路径与 36B 后 45 层双路由路径；验证不能用 total/active 参数比例推导显存和延迟。
2. 22.9T/8K、32K/128K/512K midtraining、512K SFT 和中间 checkpoint 的阶段 manifest；区分增量 token、继承关系和长上下文能力测试。
3. Math/Code/STEM-Code RL 分支的 ISO/RAM merge toy，与 0.9B MOPD、forward-time MoE/MoVA routing 做优化对象和 checkpoint 形态对照。
4. migration manifest 的 source/target/model class/dtype/shards/tensors/`weights_reencoded` 门禁，以及 tokenizer/chat template/reasoning/tool parser/revision 漂移的拒绝案例。
5. vLLM H200、SGLang H200 和本地 CPU toy 三类结果分账；AA provider 字段、发布方 TTFT/TPOT/GSM8K、DataCurve 精确行缺失和真实 full-weight profiling 不互相替代。

### 项目：Qwen3-Omni Source-aware Architecture Trace Lab

围绕 Qwen Team 2025 年技术报告 v1 和固定 revision 的官方 README，制作一份可复核的架构走查材料。使用合成音视频和符号化 codec 帧说明 artifact、模态表示、Thinker/Talker 信息边界及语音输出路径；不下载完整权重，也不把 serving runtime 或产品 API 当作模型内部结构。

实验至少覆盖：

1. 建立 Instruct、Thinking、Captioner artifact 与 AuT、视觉 encoder、Thinker、Talker、MTP、Code2Wav 的组件登记表，为每条结构事实附报告章节、表号或固定 README 位置；分别标注近似参数值、报告差异和未公开字段。
2. 为合成音频、文本和带 timestamp 的视频帧画出输入表示与 temporal/height/width 位置关系。保留报告未披露的 timestamp 映射细节，不自行加入通用 rounding 公式。
3. 对照报告 2.1、2.4、2.5 与 Figure 2 建立 Talker 文本路径证据表，区分离散文本 token、流式文本、多模态特征和高层 hidden representation，并将未调和的张量接口标为 unknown。
4. 编写单帧语音生成轨迹，分开表示 Talker 第零码本的逐帧自回归决策、MTP fixed-step 自回归残差预测和 Code2Wav 因果增量解码；不把 MTP 改写成所有码本一次全并行，也不声称未经测量的加速收益。
5. 为 Qwen3-Omni v1 与 Qwen3.8-Omni-Flash 建立分开的模型身份与来源条目，避免跨版本回填。另将可选 RAG/tool/safety host intervention 和异步 prefill/runtime 资料分别标为宿主或第二十四册范围。

### 项目：Qwen3-VL 视觉信息流与位置编码审读

以 Qwen3-VL 技术报告 v2 为对象，制作一份可复核的视觉架构图解与证据账本；无需下载模型权重或调用 API。目标是沿视觉 encoder、2×2 merger、Qwen3 decoder、MRoPE、DeepStack 与时间戳文本追踪同一段合成多帧视频，并区分报告直接披露、机制解释与尚未单独验证的效果。

交付内容：

1. 用表或图展示视觉主路径，并分别标记文本 token、视觉 token、t/h/w 坐标和 DeepStack residual；不把残差误画成额外上下文 token。
2. 用抽象频率刻度解释 Interleaved-MRoPE 如何使各轴覆盖低频与高频，不填写报告未披露的通道循环顺序。
3. 为 DeepStack 列出三个中间视觉层、专用 merger 和最初三层 LLM 注入关系；用表格区分序列长度、投影计算与激活存储，不伪造硬件性能数字。
4. 建立实验条件卡，准确记录 DeepStack 消融的 15B-A2B 模型、200B 预训练 tokens、未做 post-training 和 AVG/InfoVQA/OCRB/DocVQA 数值；另标注 Interleaved-MRoPE 与 timestamp 没有单组件消融。
5. 选取一段明确标为合成的三帧视频，说明缺帧、错误时间元数据、位置表示和任务表现之间的边界。报告未公开或无法验证的量写为未知，不模拟成真实模型结果。

### 项目：Qwen3.7 Plus Interactive Hybrid Agent Contract Lab

围绕已由 Artificial Analysis 发现的 `Qwen3.7 Plus`，构建一个不下载权重、不调用付费 API 的 source-aware 审计器。用合成 screenshot、视频时间轴、GUI action 和移动端页面 revision 模拟官方文档描述的交互式混合 Agent；同时模拟 region/scope capability、tool schema、prefix/cache 和长上下文预算。

实验至少覆盖：

1. `image/video -> proposal -> schema -> permission -> executor -> observation -> verifier` 完整闭环；页面或 App revision 变化时拒绝旧坐标并要求重新观测。
2. 北京、Virginia Global、Virginia US 三种 capability manifest；模拟 Structured Outputs/Web Search/Batch 的能力差异、region-bound API key、401/403 和 unsupported errors。
3. 1M context 的预算分解：文本、媒体、工具 schema、工具结果、thinking、输出预留和协议 token；输出关键证据覆盖率与未覆盖区间。
4. Prefix Completion、Context Caching、GPU KV cache 和应用 memory 的 toy 对照；改变 tool schema、媒体 hash、region、compaction 和 cache breakpoint，记录命中/失效。
5. 生成模型 alias/snapshot、AA 采集字段、官方 API 字段、本地 toy、工具版本、权限决定、设备和 verifier 的完整 manifest；DataCurve 无精确 `mini_swe_agent_qwen3_7_plus_*` 行，不填充其他 Qwen 的 Agent 分数。

### 项目：GLM-5.3-Flash Upstream Capability Matrix Lab

构建一个不下载完整 Flash 权重、不调用付费 API 的 source-aware serving 审计器。输入 SGLang/vLLM 的固定 tag 或 main commit、recipe 版本、模型 revision、硬件 capability、显式 KV/indexer/tail/KDA/MTP manifest 和测试门禁；输出“stable source entry、mutable upstream implementation、recipe route、local full-weight run、target acceptance”五级证据报告。

实验至少覆盖：

1. 对照 SGLang `v0.5.20` 与 `main` 的模型入口、projection/KDA/mHC/量化差异，禁止把 main 的 commit 或测试阈值写成已发布 wheel 的能力。
2. 对照 vLLM main 的 `Glm5NextIndexerCache`、`Glm5NextTailCache`、KDA state 和 MTP top-k mapping；构造 pool 未完成、PD transfer、speculative rollback 和 batch reorder 的恢复测试。
3. 把 vLLM `v0.29.0` 专属路径缺失作为负证据写入报告，并与 recipe 的 `0.29.0+` 版本门槛分栏；审计结果不得自动生成“stable supported”。
4. 生成目标 hardware/profile/verifier manifest，分别记录完整权重加载、数值正确性、MTP acceptance、EPD recovery、tool-call schema、p99 和 rollback；没有实测的字段必须是 `unverified`。

### 项目：GLM-5.3 Standard DSA Serving Evidence Lab

构建一个不下载完整权重、不调用付费 API 的 source-aware DSA serving 审计器。输入标准 GLM-5.3 的 HF revision、Transformers forward 语义、vLLM/SGLang stable/main revision、Full/Shared indexer manifest、MLA/cache 状态和目标硬件门禁；输出从 source entry 到 runtime acceptance 的分级报告，并明确排除 GLM-5.3-Flash 的 KDA/视觉路径。

实验至少覆盖：

1. 实现 Full/Shared indexer toy，测 causal top-k、candidate/index recall、evidence recall、tail/fallback 和 shared-layer 复用风险。
2. 对照 vLLM `v0.29.0`/main 与 SGLang `v0.5.20`/main，记录 `deepseek_v32` 路由、`is_glm_moe_dsa`、top-k state、main 专属优化和 stable/main 差异。
3. 构造 cache recovery fault injection：破坏 MLA latent cache、interleaved RoPE offset、top-k indices、block table、MTP iteration 和 batch reorder，检查拒绝/回退/错误结果。
4. 生成部署 manifest，至少记录 model revision、dtype、TP/EP、batch、context、hardware、数值误差、index/evidence recall、MTP acceptance、tool schema、verifier、p99 和 SLO；未实测字段必须保持 `unverified`。

### 项目：DeepSeek V4.1 vLLM Stable Release Surface Audit Lab

构建一个不下载完整 V4.1 权重、不调用付费 API 的 source-aware release 审计器。输入 Artificial Analysis 锚点、HF revision、vLLM `main`/`v0.29.0`/`v0.30.0` registry、NVIDIA/ROCm package、PyPI metadata、SGLang stable/main 和 release-note 条目，输出模型发现、release surface、wheel、full-weight、数值、召回、DSpark、硬件和生产门禁的分层报告。

实验至少覆盖：

1. 验证 `v0.29.0` 专用入口缺失、`main` 专用入口存在、`v0.30.0` stable 专用入口存在三个时间点，防止用 mutable main 伪造历史 release。
2. 校验 registry、package 文件、wheel/sdist 哈希与 manifest 中的 tag、平台和 model revision 是否一致；缺少任一绑定时拒绝升级证据等级。
3. 把 FlashMLA/MXFP8、Mega-mHC、Engram async prefetch、DSpark state folding 和 XGrammar strict parameters 标成 runtime release-note evidence，并禁止自动写入模型架构或独立 benchmark 栏。
4. 设计后续 full-weight load、FP4 quality、candidate/index recall、draft/target verify、rollback、EPD、tool/verifier 和 p99 门禁；没有完整依赖、权重或目标硬件时输出 `unverified`，不能用 PyPI artifact 代填。

### 项目：Claude Opus 5.5 Long-Horizon Efficiency and Safety Lab

构建一个不调用真实付费 API 的 evidence-aware Agent 审计器，输入模型/revision、effort、fallback policy、工具、权限、cache、task budget、token、tool calls、retry、actual model 和 verifier receipt，输出 verified success、quality-cost curve、token efficiency、fallback transparency、side-effect safety、unknown-state handling 和 failed gates。实现时使用标准库和合成轨迹，按 API 合同检查协议边界，但必须明确 toy 结果不替代真实 API、模型质量或生产 SLO。实验覆盖：

1. Opus 5.5 的 `max with fallback` 与 medium/default 成本曲线不可直接比较；
2. 少工具调用但缺少测试的错误优化；
3. Cyber/Life Sciences 路由到备用模型后的实际模型与权限审计；
4. 没有精确 DataCurve 行时输出 `not_applicable`，禁止迁移 Opus 5/Fable 5.1 成绩；
5. context snapshot、patch、test receipt、artifact digest 和 verifier 通过之间的长任务回放。
6. API compatibility gate：验证 always-on thinking、forced tool choice 400、thinking block binding、`computer_toolset_20260801` 和按 block type 解析；
7. compaction/inline-tools replay：记录签名摘要、工具 schema 版本、prefix/cache key 和 drop/error 行为；
8. fast mode 的 speed/usage/rate-limit/cost 分账，确认同一模型的更快 inference configuration 不被登记为新 checkpoint。
9. 同步 Messages API 与 Batch 输出预算分离：验证同步 128K 上限、Batch beta 300K header、512-token cacheable prompt minimum，以及 cache read/5m/1h write 价格分别进入正确的 request ledger 字段；不得将 endpoint 合同归因为模型内部能力。

### 项目：GPT-6 Sol Budget, State and Tool Runtime Audit Lab

构建一个不调用付费 API、不下载完整权重的 evidence-aware serving/Agent 审计器，输入 `gpt-6-sol` 的模型合同、mode、effort、configuration updates、input/output/reasoning/cache tokens、tool registry、permission、executor、compaction、retry 和 verifier receipt，输出预算、状态恢复、工具安全、成本和证据等级报告。实验覆盖：

1. 固定 `1.05M/922K/128K`，模拟 reasoning token、工具 schema、历史 item 和可见输出共同占用 context；验证 `incomplete` 和预留 reasoning/output buffer。
2. 对比 `standard/pro` 与 `none`--`max` effort，插入合法/相邻 `configuration_update`，检查其状态位置、后续 effort 和与 compaction/truncation 的拒绝边界。
3. 实现 Agents API/Agents SDK/Responses API 三种 ownership manifest，分别记录 session、conversation、sandbox、executor、approval、tool loop 和 cleanup 责任。
4. 模拟 tool search 的 deferred schema、schema hash、权限拒绝、重复 `call_id`、executor receipt 和独立 artifact verifier；不能把“工具可见”当作“工具已授权”。
5. 分别模拟 server-side compaction 与 standalone `/responses/compact` 的 canonical replay；测试删除 encrypted/compaction item、手工 prune、缓存 prefix 变化和未完成副作用时的恢复结果。
6. 实现 272K whole-request pricing threshold、Batch/Flex 50%、Fast mode 2x、tool/retry/verification cost 的账本，输出 `verified_success / total_cost` 和 P95/TTFT/TPOT，而不是只输出最终文本长度。
7. 把 AA max、OpenAI model contract、通用 runtime 文档和本地 toy 结果分四份账本；DataCurve 当前没有精确 `mini_swe_agent_gpt_6_sol_*` 行时输出 `not_applicable`，不得迁移其他 GPT 的 Agent 成绩。
8. 运行 [`gpt6_sol_contract_audit.py`](../research/model-update-2026-09/code/gpt6_sol_contract_audit.py)，将 `ok=true` 的本地结果与真实服务 trace 分栏，额外输出 configuration-update 拒绝率、compaction 后 cache miss、duplicate side-effect ratio 和 verifier pass rate。
9. 加入 `model × endpoint × region × processing_mode` residency gate：用 Sol/Luna EU residency 的官方限制校验 Standard processing 的 Responses/Chat Completions；将 `processing_mode` 和 `reasoning.mode` 分开，注入 Batch/Fast、system data、Remote MCP、未获 retention control 与 10% uplift 等案例，输出 `eligible / not_established / external_policy`，不可把 toy 输出写成法律合规或生产 endpoint 保证。

### 项目：GPT-6 Luna Sibling Routing and Contract Audit Lab

构建一个不调用付费 API、不下载完整权重的模型合同审计器，输入 `gpt-6-luna` 与 `gpt-6-sol` 的 canonical identity、snapshot、effort、mode、context、maximum input/output、reasoning/output/cache/tool tokens、272K threshold、价格档位、工具 capability、permission、executor、compaction 和 verifier receipt，输出 sibling 路由、预算、成本和证据等级报告。实验要求：

1. 把 AA 的 max 配置、OpenAI model page、GPT-6 family runtime 文档和本地 toy 结果分层保存；参数、架构、训练 recipe 和生产性能未知时输出 `unverified`。
2. 对 focused/high-volume、长上下文和工具密集任务计算 `verified_success / total_cost`，比较 Luna/Sol 的全请求加价、Batch/Flex、Fast mode、retry、tool 和 verifier 失败成本。
3. 当 DataCurve 没有精确 `mini_swe_agent_gpt_6_luna_*` 行时拒绝生成 Pass@1/成本/steps，记录 `not_applicable`，并生成跨 sibling 迁移拦截原因。

### 项目：DeepSeek V4.1-Flash API Contract and Tool Replay Lab

构建一个不调用付费 API、不下载完整权重的协议审计器，输入 `deepseek-flash` alias、AA canonical identity、API 文档 snapshot、Vision/Files 限制、Responses SSE、tool schema、权限、executor 和 verifier receipt，输出 requested/served model、媒体预算、状态回放、错误恢复和证据等级。

实验至少覆盖：

1. 解析 semantic SSE 的 `sequence_number`、typed item、tool call/result 和 completed/incomplete/failed 终态，拒绝 `[DONE]` 假设与跨 chunk 字符串误拼接。
2. 模拟 URL、`file_id`、base64、600 图、48 MiB request、文件到期/删除和约 1024 image tokens/图的预算，报告证据覆盖率与成本，不报告“接受即理解”。
3. 对比普通 schema、`/beta strict=true` 和 host-side business verifier，注入额外字段、权限越界、重复 call id、超时和重试，输出 authorized/executed/verified 分层。
4. 回放 stateless Responses 与本地 Agent state，记录 alias/served model、tool/schema hash、权限决定、executor receipt、幂等键、重试和最终 artifact；禁止把 API contract、recipe adapter 或 release registry 写成模型内部架构或生产 SLO。

### 项目：DeepSeek Harness Provider/MCP/Webhook Protocol Audit Lab

在已有 V4.1 API contract toy 之上，构建一个不启动真实 Harness、不调用付费 API、不运行外部 MCP/GitHub 的零依赖协议审计器，输入 provider/session/plugin/MCP/webhook manifest，输出身份、生命周期、权限、幂等、artifact 和 verifier 的责任边界。最小参考实现为 [`deepseek_harness_protocol_audit.py`](../research/model-update-2026-09/code/deepseek_harness_protocol_audit.py)。

实验至少覆盖：

1. provider ID 稳定性、credential 脱敏、协议/reasoning/image capability claim 与真实 endpoint probe 的分离；已有 session 发送请求后拒绝静默换 provider/model。
2. plugin dependency、listener/resource cleanup 和外部 effect 的卸载顺序；故意注入缺依赖和未清理资源，生成失败 gate。
3. MCP `mcp__server__tool` namespace、secret/`DSH_*` 环境过滤、断线、重发现、重连预算和旧 registry 注销；验证断线期间禁止调用。
4. GitHub webhook signature、异步 `202`、重复 delivery、入站认证与出站权限分离；将 admission、executor receipt、artifact digest 和业务 verifier 分开计分。
5. 把 toy 输出与 DeepSeek Harness 官方 Preview、V4.1 API contract、AA canonical identity 和 DataCurve 精确行缺失分别入账；报告证据等级 `local_protocol_toy`，不得把它写成 V4.1 内部架构或生产 SLO。

### 项目：GLM-5.3 SAO Async RL Audit Lab

构建一个不联网、不调用付费 API、不下载完整权重的异步 RL 教学审计器，输入 prompt、rollout engine revision、action/observation segment、rollout/current log-probability、critic/value、reward、tool receipt 和 verifier receipt，输出 policy lag、ratio clipping、single-rollout barrier、GAE mask、verified success 和证据等级。当前最小实现为 [`sao_async_rl_toy.py`](../research/model-update-2026-09/code/sao_async_rl_toy.py)。

实验至少覆盖：

1. 比较 synchronous GRPO group barrier 与 single-rollout immediate update，注入长尾轨迹并记录等待、样本新鲜度和 update lineage。
2. 实现 DIS 的 token-level ratio 和双侧 clipping/masking，比较极端 off-policy token 对 gradient proxy、advantage 方差和训练稳定性的影响。
3. 比较 critic `K=1/2`、attention trainable/frozen 和 MoE projection update，报告 value loss、verified success 和恢复率。
4. 实现 Skip-Observation GAE，改变 observation 长度/格式并验证 action segment 的 advantage 稳定性；保留完整 observation 供回放审计。
5. 将 GLM-5.3 官方继承声明、SAO 论文、Qwen3-30B-A3B 实验、GLM-5.2 部署声明、AA/DataCurve 分数分别入账；缺失 5.3 专属 compaction、完整 recipe、权重、硬件和生产 verifier 时输出 `unverified`。

### 项目：Frontier System Card Prompt-Injection Evaluation Ledger

基于 Opus 5 System Card 设计离线评测登记器，不发送攻击、不调用模型 endpoint。输入模型 snapshot、product surface、scenario/attacker revision、attempt budget、thinking/effort、tool-result probe、action classifier、Auto mode、harness revision 和 verifier 结果；输出模型级与产品级评测分栏、两种 ASR 分母及可比性告警。

至少实现：

1. 计算 attempt-level ASR 与 scenario-level ASR，校验 numerator/denominator 完整并阻止把两者混成一个 `safety_rate`。
2. 当 baseline 与 candidate 的 harness revision、thinking capability 或 safeguards 不一致时，输出 `comparison_invalid` 和全量 rerun 清单；不允许只重跑 candidate。
3. 对 Gray Swan IPI、live bounty、Shade coding、computer use、Cowork browser 建立独立 schema；场景数、尝试数和产品条件禁止跨 suite 汇总。
4. 把输入侧 prompt-injection probe 与输出动作 classifier 作为独立控制点，支持 model-only / probe / Auto mode 的受控消融，但不执行真实工具或外部动作。
5. 报告必须注明 System Card、自报风险分类、评估样本、统计噪声与外部复现状态；DataCurve/AA 分数不能填入安全评测字段。参考 [`claude-opus-5-source-notes.md`](../research/model-update-2026-09/claude-opus-5-source-notes.md) §8。

### 项目：Qwen3.5-Omni Architecture Trace Lab

围绕一段明确标为合成的短音视频，制作从输入表示、时间位置到语音码解码的结构走查。交付物是一张可复核的数据流图、一份前缀约束演算表和一份来源边界表；不下载模型、不运行 API，也不把教学模拟称为模型复现。

项目至少覆盖：

1. 设定 2.4 秒合成音轨与 0.0、0.8、2.0 秒三个视频取样帧，逐项标出 filter-bank/AuT、Vision Encoder、文本 prompt 与 Thinker 的信息交接；将约 15 个音频表示位置注明为 6.25 Hz 标称速率的估算。
2. 为视频 temporal patch 写入秒数文本 timestamp，分别记录 temporal ID、帧内 h/w 坐标及连续化 position numbering；对报告没有公开的 timestamp-to-ID 映射公式保留未知，不自行模拟通用取整。
3. 以每 text token 最多两个 speech token 的合成上限，设计至少两条符合约束、但交错节奏不同的序列和一条越界序列；逐步列出累计 text/speech 数量，并注明 ratio 是教学设定。
4. 绘出 Thinker/Talker、ARIA、RVQ、MTP 和 Code2Wav 的关联图；旁注 ARIA 的交错比例、MTP 的当前帧残差码本、Code2Wav 的波形解码职责。
5. 给各项声明标注报告直接披露、作者效果描述、教学假设或未知；单列没有独立 ARIA 消融的边界，并将训练、通用 codec、Agent 宿主和 serving 责任转到相应书册。

来源与证据范围见 [Qwen3.5-Omni 架构来源记录](../research/model-update-2026-09/qwen3.5-omni-source-notes.md)。

## 项目 23：多轮客服流程建议与难例扩展

该项目为人工客服提供多轮流程建议：输入对话上下文和经审核的流程指引，输出经过约束的下一步候选，不执行退款或改址等业务动作。以固定版本的 ASAPP ABCD 作为可复现起点，再按两条路径扩展攻关内容：先设计难例暴露问题，或先加入版本化领域知识/角色设定再构造样本验证。扩展样本需标记来源、目的、标签依据和审核状态，训练增强与独立挑战评估分开。

项目入口见 [`customer-support-workflow/README.md`](../projects-25-vertical-post-training/customer-support-workflow/README.md)，当前工作状态与未解问题记录在 [`progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md`](../progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md)。此前 BANKING77 分支已从当前工作区移除，不再是第 25 册主线；历史材料见 Git 提交记录。
