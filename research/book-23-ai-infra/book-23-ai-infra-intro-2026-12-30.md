# 第二十三册简介修改：2026-12-30 联网复核记录

复核日期：2026-12-30。用途：按用户要求参照第二十五册简介的写法修改第二十三册简介时，核对 AI Infra 定位、当前官方资料状态和表述边界。本轮未启动集群/GPU/调度器/推理引擎/存储基准，未独立复现供应商性能或成本主张，也未开展企业访谈。

## 检索范围与方法

- 参照与对照材料：`book-25-vertical-post-training/简介.md`（2026-12-30 读取，仅作写法参照，不修改）；`book-23-ai-infra/简介.md`、`book-23-ai-infra/目录.md`、`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/总纲.md` 与 `目录.md`；第 1、5、12、15、46、48、61、62、63 章选段及 `research/book-23-ai-infra/` 既有研究记录。
- 检索平台：WebSearch（lite）与 WebFetch；中英文。
- 检索词：
  - AI infrastructure engineer responsibilities LLM training inference platform skills 2026
  - Kubernetes dynamic resource allocation GPU official documentation 2026
  - OpenTelemetry GenAI semantic conventions metrics traces official
  - vLLM disaggregated prefill decode production documentation
  - MLSys AI Infrastructure course syllabus GPU memory training inference systems
- 检索日期：2026-12-30。

## 主要发现与可支持主张

1. **2026 年招聘页面把训练/推理基础设施、调度、成本与稳定性放在同一能力集合。**
   - 来源：[拼多多“云弧计划-AI Infra 研发工程师”](https://career.muc.edu.cn/front/zwxx.jspa?xqzwId=37665&zpxxId=31784)（页面标注发布 2026-07-14；访问 2026-12-30）；[猎聘 AI Infra 工程师职位页](https://m.liepin.com/a/82582199.shtml)（页面显示 12 月 15 日更新；访问 2026-12-30）。
   - 可支持：公开岗位职责同时提到大规模分布式训练/推理平台、集群资源调度、训练效率、推理服务、成本与弹性、稳定性保障；可用于支持简介中“算法工程师也需要平台资源视角”的行业信号。
   - 不能支持：个别招聘页面不能代表全行业统一职位分类或能力标准；不采用页面中的薪酬、人才缺口等宣传数字，也不把具体框架清单写成岗位必备标准。

2. **当前机器学习系统教材强调资源约束、性能建模与测量。**
   - 来源：[Machine Learning Systems](https://mlsysbook.ai/)（Harvard University / MIT Press，Volume I 2026；页面显示 Last updated December 2026；访问 2026-12-30）。
   - 可支持：以“工作负载—资源与性能约束—测量/建模—部署”组织系统知识的教材视角，和本册“从模型工作负载到基础设施平台”的主线一致。
   - 不能支持：不把该教材的目录当作本册结构依据，也不据此声称某种编排提高了学习效果。

3. **Kubernetes DRA 是版本相关的设备资源机制，官方文档持续更新。**
   - 来源：[Dynamic Resource Allocation | Kubernetes](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)（访问 2026-12-30；页面标注 Feature state: Stable since Kubernetes v1.35，首次 v1.30 可用，并说明当前调度器不支持对 DRA 资源抢占）。
   - 可支持：简介中“GPU 资源表达、调度链和版本边界”的表述；不能把 API 稳定等同于所有厂商 GPU 驱动/共享能力都成熟。
   - 差异待核：第 12 章当前写“DRA 核心 API 自 Kubernetes v1.34 起稳定”，引用 2025-09-01 Kubernetes DRA GA 说明；与本次官方页面标注的 v1.35 起始稳定版本不同。本轮只改简介，不改正文；列入后续正文复核项。
   - 另：搜索还返回 [vLLM-omni PD 分离文档](https://docs.vllm.tw/projects/vllm-omni/en/latest/configuration/pd_disaggregation)（访问 2026-12-30），示例列出 prefill/decode 阶段、KV connector、GPU/TP 配置等依赖；可作为“PD 分离是依赖版本与硬件的具体部署选项”的示证，不当作默认优化或跨环境结论。

4. **OpenTelemetry GenAI 语义约定仍在演进。**
   - 来源：[OpenTelemetry 官方页](https://opentelemetry.io/docs/specs/semconv/gen-ai/)（访问 2026-12-30）显示 GenAI 语义约定已迁移至独立仓库，页面不再在原名录维护；[中文镜像页](https://opentelemetry.org.cn/docs/specs/semconv/gen-ai) 显示状态“开发中”，并说明 GenAI 约定有版本迁移与 stability opt-in 机制。
   - 可支持：简介与正文应保留观测字段/口径/版本的证据边界，不把具体字段名或某一版本约定当永久标准。
   - 不能支持：不据此断言所有供应商或框架都支持同一套字段。

5. **既有研究记录可沿用，但仍是历史检索结果。**
   - `research/book-23-ai-infra/book23-ai-infra-foundations-2026-12-01.md`、`book23-accelerators-2026-12-01.md`、`book23-ai-infra-cost-governance-2026-12-02.md`、`book23-ai-infra-trends-2026-12-02.md` 等覆盖硬件、带宽、存储、容量、平台、可观测性、成本与安全来源；`book-23-ai-infra-2026-12-25.md` 复核过 NVIDIA Rubin 发布并保留厂商主张边界。本轮不重复列举，不在简介引用具体厂商性能/成本数字。

## 对本次简介修改的结论与未采用项

- 采用：以“接手一套大模型训练与推理平台”的具体症状和对话开篇；用角色判断表说明算法、训练平台、推理平台、值班与技术负责人各自要作出的判断；用能力清单、训练/请求证据表、现象与责任边界表和指标/术语表组织全书；明确“没有真实多卡集群时怎样练习”的证据边界；保留 63 章正文 + 6 篇综合导读 + 690 题及跨册分工。
- 未采用：不声称读者拥有真实多卡集群或生产运行经验；不引用岗位薪资、人才缺口或营销数字；不把供应商发布、论文 benchmark 或课程宣传写成普遍效果；不新增总纲之外的章节或工程交付承诺；不改动第二十五册及其他书册。

## 来源清单

| 来源 | 机构/日期/版本 | 本轮用途 | 边界 |
| --- | --- | --- | --- |
| [Machine Learning Systems](https://mlsysbook.ai/) | Harvard / MIT Press；Volume I 2026；页面显示 2026-12 更新 | 系统教材的组织视角 | 不是本册结构模板或学习效果证据 |
| [Kubernetes DRA 文档](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/) | Kubernetes 官方；2026-12-30 访问；页面标注 v1.35 起 Stable | 版本/资源机制边界；记录第 12 章差异 | 不覆盖厂商驱动支持状态 |
| [OpenTelemetry GenAI 语义约定（官方页）](https://opentelemetry.io/docs/specs/semconv/gen-ai/) | OpenTelemetry；2026-12-30 访问（已迁移） | 观测术语持续演进 | 不代表所有工具实现 |
| [OpenTelemetry GenAI 语义约定（中文镜像）](https://opentelemetry.org.cn/docs/specs/semconv/gen-ai) | OpenTelemetry 中文文档；状态“开发中”；2026-12-30 访问 | 版本迁移与稳定性边界 | 镜像可能滞后，以官方仓库为准 |
| [vLLM-omni PD 分离文档](https://docs.vllm.tw/projects/vllm-omni/en/latest/configuration/pd_disaggregation) | vLLM Omni 文档；2026-12-30 访问 | PD 分离的部署依赖示例 | 单一项目示例，不当作通用默认 |
| [拼多多 AI Infra 研发工程师岗位](https://career.muc.edu.cn/front/zwxx.jspa?xqzwId=37665&zpxxId=31784) | 高校就业网转载；标注 2026-07-14 发布 | 行业能力需求信号 | 单一岗位，不引用薪酬/缺口宣传 |
| [猎聘 AI Infra 工程师职位页](https://m.liepin.com/a/82582199.shtml) | 猎聘；页面标注 12 月 15 日更新 | 行业能力需求信号 | 招聘广告，非行业标准调查 |


## 第二轮补充检索（同日，针对简介遗漏）

检索日期：2026-12-30。目的：在第一轮修改后，进一步核对 2026 年 AI Infra 领域与课程/岗位关注点，判断简介是否遗漏重要能力，并只补充书稿已有章节支撑的内容。

- 检索词：
  - 2026 AI infrastructure trends training inference agents power cooling
  - 2026 AI Infra 工程师 招聘 训练平台 推理平台 调度 成本 稳定性 岗位职责
  - 2026 AI infrastructure course syllabus GPU clusters distributed training inference serving
  - 2026 AI data center GPU rack power cooling density official blog
  - RL post-training infrastructure rollout reward serving training inference colocation 2026
- 补充来源与可支持结论：
  1. **MLSysBook Vol II: Scaling Machine Learning Systems**（Harvard / MIT Press 2027，页面显示 2026-11-24 更新，v0.3.3；https://mlsysbook.ai/vol2/ ，访问 2026-12-30）：目录按 Fleet 物理基础设施/网络/存储、分布式 ML/容错/编排、生产能力与有效工作/推理/边缘/运营生命周期、安全/健壮性/环境可持续性组织。支持简介突出“容量要转化为有效工作”、物理设施与能耗、生产运营生命周期；不能据此证明某种编排提升学习效果，也不照搬其目录结构。
  2. **UC Berkeley Scalable AI Fall 2026 课程页**（https://scalable-ai.eecs.berkeley.edu/F2026/ ，访问 2026-12-30）：覆盖 Roofline、MoE/长上下文、并行、数据整理、SFT/RL 后训练、vLLM/TRT-LLM/SGLang/Dynamo 推理引擎、context engineering 与安全护栏；页面显示的侧重在计算/扩展，未重点覆盖供电与冷却。支持简介把 RL 后训练、推理引擎边界和多模态负载列为任务画像；不能把课程安排当作普遍行业标准，也不据此加入内核/算子实现承诺。
  3. **Hugging Face TRL AsyncGRPO 文档**（main，页面列 v1.21.0 等近期版本；https://huggingface.co/docs/trl/main/async_grpo_trainer ，访问 2026-12-30）：文档说明异步 GRPO 将 rollout 生成与训练解耦，背景 worker 通过 vLLM 服务流式生成、梯度更新并行；生成与训练使用不同 GPU，按 `weight_sync_steps` 同步权重；用 `max_staleness`、自适应 vLLM KV-cache 负载限制与 `max_concurrent_rollouts` 限流；支持工具/环境/agent 训练，并报告 rollout、batch、MFU、tokens/s 等指标。可支持简介 A01 中“RL 后训练要同时维持 rollout 生成、奖励服务和训练更新”的负载画像；文档中的具体参数、约束（如 FSDP2、无 DeepSpeed 等）属于当前版本实现，不写入简介。
  4. **NVIDIA 800 VDC 博客**（2026-08-11；https://blogs.nvidia.cn/?p=95498 ，访问 2026-12-30）：厂商文章讨论机架功率密度、配电架构和供电瓶颈，提出 800 VDC 与后续路线。可支持“供电、冷却与功率密度是 AI Infra 的现实约束”这一主题；属于供应商技术路线与主张，未独立验证，简介不引用具体功率、日期或性能数字。
  5. **招聘页面**（第二轮：BOSS 直聘多个 AI Infra 岗位页面，如 https://www.zhipin.com/job_detail/0e70fc86828e66b40nd-0t26FldW.html 、https://www.zhipin.com/job_detail/ea1118e33e20b48b0nB63dy6F1FX.html ，访问 2026-12-30；另有中文媒体数据中心趋势文章 http://tech.ce.cn/xxfw/202601/t20260108_2689821.shtml ，2026-01-08）：岗位描述反复出现平台化交付、监控告警/日志追踪/发布回滚/故障演练、GPU/CPU/网络/存储资源与成本治理、跨团队协作、训练与推理平台建设、稳定性治理；可支持简介补充“平台入口、模板、自助服务与反馈”“故障演练与发布回滚”等内容。招聘广告与媒体文章属于行业信号/厂商观点，不引用薪资、人才缺口或预测数字，也不作为能力标准。
- 对照书稿确认可补充且已有支撑的落点：第 6.4 节（RLHF/GRPO rollout 与奖励服务）、第 6.9 节（多模态预处理与数据路径）、第 7.7 节（供电、冷却、维护空间）、第 15.10 节（自建/云上弹性/混合供给比较）、第 30.10 节（多地域、数据边界）、第 52.19 节（Web/CLI/SDK 与自助体验）、第 60.9 节（能耗口径）及第 2 章 Platform Engineering。
- 本轮未加入的内容：CUDA/算子与编译器内部实现、模型并行算法推导、推理引擎内核、具体云厂商价格/合同、国产芯片适配、TEE/机密计算等。这些或超出本册“平台与资源层”定位，或当前书稿/本轮检索不足以支撑，不能为了追热点写入承诺。


## 第三轮扩展检索：按完整 AI Infra 范围补齐（2026-12-30）

用户纠偏（本册原话第 3 条）：本册定位是 AI Infra，不是“平台与资源层”；CUDA/算子/编译器内部实现、模型并行推导、推理引擎内核、云厂商具体价格、国产芯片适配、TEE/机密计算等只要属于 AI Infra，就应纳入简介覆盖。以下为扩大检索后的来源和边界；本轮仍只把可核对到的内容写进简介与总纲，不把厂商宣传、课程营销或第三方报价表写成普遍结论。

### 检索词与来源范围

- 检索词（节选）：AI infrastructure landscape 2026 layers GPU cluster training inference serving observability security；AI Infra 技术栈 全景；Machine Learning Systems textbook table of contents accelerators kernels distributed training serving；AI infrastructure roadmap courses GPU programming compilers distributed systems serving 2026；CUDA C++ Programming Guide；Triton/CUTLASS/FlashAttention；XLA/TorchInductor/TVM/MLIR；Megatron Core parallelism；DeepSpeed ZeRO；PyTorch FSDP；vLLM PagedAttention/speculative decoding；SGLang；TensorRT-LLM；NVIDIA Dynamo；Mooncake KV cache；AWS/GCP/Azure GPU pricing；华为昇腾 CANN；寒武纪 Neuware；海光 DCU DTK/ROCm；摩尔线程 MUSA；AMD ROCm；Intel TDX；AMD SEV-SNP；NVIDIA Confidential Computing/attestation；Confidential Containers。
- 检索日期：2026-12-30。平台：WebSearch（lite）与 WebFetch；部分查询遇到 503，已完成可用结果核验，未把失败查询当作已查证。

### 来源与可支持主张

1. **AI Infra 全景与教材视角**
   - [NVIDIA AI Infrastructure](https://perspectives.nvidia.com/ai-infrastructure)（NVIDIA，页面显示 2026-09-17 更新；访问 2026-12-30）：厂商视角把 AI 基础设施描述为硬件、互联、网络与软件协同的生态，区分训练与推理，并提到低精度、KV cache 编排、TensorRT-LLM/NIM 等。仅用于确认“培训、推理、互联、软件栈”同属 AI Infra 议题；厂商效率与产品主张不写入简介。
   - [Machine Learning Systems](https://mlsysbook.ai/)、[Scaling Machine Learning Systems](https://mlsysbook.ai/vol2/)（Harvard/MIT Press，卷 I 2026、卷 II 2027 预览，页面显示 2026-11/12 更新）：卷 I 覆盖系统基础、加速器/内核/分布式/部署等；卷 II 按 Fleet 物理基础设施、分布式 ML/容错/编排、生产能力与有效工作/边缘、责任（安全/可持续性）组织。支持本册按“硬件—系统—内核/并行—平台—治理”的全栈方式组织；不把教材目录当成本册目录。
   - [AI Infra 学习路线（百度智能云文章）](https://cloud.baidu.com/article/9971334)（第三方教程/营销文章，访问 2026-12-30）：给出“前置—CUDA 编程与算子优化—分布式训练—推理与部署”的课程式划分，提到 SM/Warp/Block/Grid、合并访存、FlashAttention、Triton/TVM/XLA/TensorRT、KV Cache、PagedAttention、量化、投机解码等。仅作为课程划分与术语覆盖线索，不作为技术事实或效果证据。
   - [OpenMLSys 分布式训练章节](https://openmlsys.github.io/v1/chapter_distributed_training/index.html)（开放教材，页面日期 2026-10-26）：用于确认分布式训练属于机器学习系统教材核心主题；不单独作为具体实现结论。

2. **GPU 编程、算子、内核与编译器**
   - [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)（NVIDIA，中文镜像页版本 12.8；访问 2026-12-30）：说明 CUDA kernel、线程/块/网格、共享内存、执行配置、内存层次、CUDA Graph 等；支持简介 B01/B02 的编程模型与存储层次表述。
   - [Triton 文档](https://triton-lang.org/)（Triton 项目，镜像站访问）：面向 GPU 的并行编程语言与编译器，可写自定义 DNN kernel，并支持基准/验证；支持 B02/B04 中 Triton 作为 kernel 语言/编译器示例。
   - [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/efficient_gemm.html)（NVIDIA，4.8.0 文档）：按 threadblock/warp/instruction 层次分块，利用共享内存复用与 Tensor Core；支持 B02 的 tiling/Tensor Core 分层思想。
   - [FlashAttention 论文](https://arxiv.org/abs/2205.14135)（Dao 等，2022；访问 2026-12-30）：IO-aware 的精确注意力，通过 tiling 减少 HBM 与片上 SRAM 之间读写；支持 B02 的 IO-aware kernel 优化示例；不把论文中的实验加速比外推到任意模型/硬件。
   - [OpenXLA XLA 文档](https://openxla.org/xla)（OpenXLA，访问 2026-12-30）：跨框架、跨后端的机器学习编译器，包含优化 pass、自动分区与 MLIR；支持 B04 的图编译/多后端表述。
   - [PyTorch torch.compile AOT 文档](https://docs.pytorch.org/docs/stable/)（PyTorch 文档中文镜像访问到 2.14 文档）：描述图追踪、Inductor 代码生成、Triton 内核编译与 autotuning、编译产物保存；该 AOT 功能页面标注实验性。支持 B04 中编译流程及版本/回退边界，不把编译优化等同必然更快。
   - [Megatron Core Parallelism Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)（NVIDIA，页面日期 2026-11-20）：张量并行、流水线并行、上下文/序列并行、专家并行等组合策略；支持 D03。
   - [DeepSpeed ZeRO 教程](https://www.deepspeed.ai/tutorials/zero/)（DeepSpeed，访问 2026-12-30）：ZeRO 阶段 1/2/3 对优化器状态、梯度、参数分区与 offload；支持 D02。
   - [PyTorch FSDP 文档](https://docs.pytorch.org/docs/stable/fsdp.html)（PyTorch，访问 2026-12-30）：在数据并行 worker 间分片模块参数；支持 D02。具体 API/版本变化快，简介只写机制层面。

3. **推理引擎、KV 缓存与调度**
   - [vLLM PagedAttention 论文](https://arxiv.org/abs/2309.06180)（Kwon 等，2023-09 提交）：用分页式 KV cache 管理减少碎片与冗余，提升 LLM serving 的批处理能力；支持 F02/F03。
   - [vLLM 投机解码文档](https://docs.vllm.ai/en/latest/features/speculative_decoding)（vLLM，访问 2026-12-30，中文镜像）：列出基于模型的投机方法（EAGLE、MTP、draft 等）与 n-gram/后缀方法，说明其收益依赖 QPS/负载；支持 F04，强调不是所有场景都加速。
   - [SGLang GitHub](https://github.com/sgl-project/sglang)（SGLang 项目，访问 2026-12-30）：面向 LLM、多模态、diffusion、Agent 工作负载与 RL rollout 的开源推理框架；支持 F02/F05；未在简介中声称特定性能数字。
   - [TensorRT-LLM Paged Attention, IFB, and Request Scheduling](https://nvidia.github.io/TensorRT-LLM/features/paged-attention-ifb-scheduler.html)（NVIDIA，页面日期 2026-12-20）：分页 KV cache、in-flight batching 与请求调度；支持 F02/F05。
   - [NVIDIA Dynamo](https://www.nvidia.com/zh-tw/ai/dynamo)（NVIDIA 产品页，访问 2026-12-30）：分布式推理框架，支持 disaggregated serving、LLM-aware routing、KV cache to storage、AIConfigurator/AIPerf；支持 F03/F05 与趋势议题；页面中的性能倍数为厂商基准主张，不写入简介。
   - [Mooncake 文档](https://kvcache-ai.github.io/Mooncake/)（Mooncake 项目，访问 2026-12-30）：跨节点张量传输、跨实例 KV cache 共享、PD 分离；支持 F03 的 KV 传输/卸载/多级缓存。

4. **云计费与价格口径**
   - [AWS EC2 On-Demand Pricing](https://aws.amazon.com/ec2/pricing/on-demand/)、[GCP Compute VM pricing](https://cloud.google.com/compute/gpus-pricing)（跳转到 VM instance pricing 页面）、[Azure Linux VM pricing](https://azure.microsoft.com/en-us/pricing/details/virtual-machines/linux/)（访问 2026-12-30）：页面分别列出按需/按秒计费、Spot/可中断、预留实例或 Savings Plan、承诺使用折扣（1/3 年）等计费选项；存储磁盘、出网流量、支持等另行计费。支持 J02 中“不可只比每 GPU 小时标价，且价格随区域/合同/时间变化”的表述。具体价格未写入简介；部分页面为动态报价，且曾有第三方汇总（gpuseeker）列出具体$/GPU-hour，因非官方且时效强，仅作线索、不采用其数字。
   - 说明：简介写“云厂商具体价格/报价比较”这一能力主题，并要求记录日期、区域、机型、币种、承诺与来源；不在静态简介中固化价格，这符合证据与时效边界，而不是把价格排除出 AI Infra。

5. **国产加速器、异构算力与软件栈**
   - [华为昇腾 CANN 文档](https://www.hiascend.com/cann/document)（页面显示 CANN 9.3.0-beta.2，2026/12/07 更新）：CANN 为昇腾 AI 处理器异构计算架构，列出 Ascend C、CATLASS、毕昇编译器、PTO、算子库、HCCL 通信库/通信算子、性能/精度/内存分析工具等；支持 A06/A05/并行通信相关表述，不引用其性能。
   - [寒武纪 Cambricon NeuWare](https://www.cambricon.com/index.php?a=lists&c=index&catid=71&m=content)（寒武纪官网，访问 2026-12-30）：面向 MLU 的软件栈与开发平台，覆盖训练、推理、编译、通信、调优、集群与运维，提到 BANG 语言；支持 A06。
   - [海光 Hygon HPC Stack](https://developer.sourcefind.cn/codes/hpc-hub/hygon-hpc-stack/-/tree/093a1baad39e7a5171ad5b919dc56816cfe181b1)（海光开发者代码托管，访问 2026-12-30）：DCU 软件栈 DTK 26.04-rc4 兼容 ROCm 6.3.3，C86 CPU 工具链与 HPC 软件包；支持 A06 中“异构软件栈/兼容层需按版本核对”。
   - [AMD ROCm 软件](https://www.amd.com/zh-cn/products/software/rocm.html)（AMD 官网，访问 2026-12-30）：开放式 GPU 软件栈，包含编程模型、工具、编译器、库和运行时，支持 HIP 迁移既有 GPU 应用；支持 A06/B01。
   - [摩尔线程 MUSA 开发者平台](https://developer.mthreads.com/)（摩尔线程，访问 2026-12-30）：MUSA SDK、TorchMUSA、vLLM-MUSA、SGLang-MUSA、性能工具与 PD 分离/异构混部白皮书入口；支持 A06 中“国产软件栈工具链覆盖与版本核对”，不引用白皮书性能数字。
   - 以上仅能支持“不同加速器有各自编程/编译/通信/工具链，迁移要按版本和算子覆盖核验”；不能支持“某国产卡等价或优于某型号”的结论。

6. **TEE、机密计算与机密容器**
   - [NVIDIA 机密计算](https://www.nvidia.com/zh-cn/data-center/solutions/confidential-computing)（NVIDIA，访问 2026-12-30）：第三代机密计算，保护推理/微调中的模型权重、数据和提示词，支持 Hopper/Blackwell/Rubin、机密裸机/机密容器/机密 VM、硬件根认证与远程证明；厂商给出“性能接近非加密部署”等主张，未独立验证，简介不引用具体百分比。
   - [NVIDIA Hopper GPU Attestation 示例](https://docs.nvidia.com/attestation/quick-start-guide/latest/attestation-examples/hopper_single_gpu.html)（NVIDIA CSP 文档，访问 2026-12-30）：H100 在 CC 模式下的远程证明示例与 JWT/EAT 流程；支持 I05 中“远程证明”概念。
   - [Intel TDX 说明](https://www.intel.com/content/www/cn/zh/support/articles/000097227.html)（Intel，访问 2026-12-30）：硬件强制的信任域/机密 VM，内存加密、受控接口、远程认证；支持 I05。
   - [AMD SEV](https://www.amd.com/en/developer/sev.html)（AMD，访问 2026-12-30）：基于 VM 的机密计算，SEV-ES/SEV-SNP 的内存加密与完整性保护；支持 I05。
   - [Confidential Containers 文档](https://confidentialcontainers.org/docs/)（CNCF Incubating 项目，访问 2026-12-30）：将 Pod 运行在机密 VM 中，提供远程证明与密钥分发；列出 Intel TDX、AMD SEV-SNP、IBM Secure Execution、海光 CSV/DCU、NVIDIA Hopper/Blackwell 等硬件/加速器支持矩阵；支持 I05 中“机密容器/硬件支持矩阵随版本变化”。
   - 只写“TEE/机密计算保护使用中的数据与模型、依赖证明/密钥/硬件支持且有性能与运维代价”；不把它写成对侧信道、软件漏洞或业务错误的全面免疫。

7. **其他相关核对**
   - **可观测性/分布式训练**：既有记录已覆盖 OpenTelemetry GenAI 语义约定仍在演进、TRL AsyncGRPO 的 rollout/weight sync/staleness 等；本轮再核对 SGLang 支持 RL rollout、Dynamo KV cache to storage，用于支撑简介中的 RL/Agent/缓存专题。
   - **GPU 集群系统与硬件健康**：NVIDIA perspectives 页提到故障隔离、checkpoint、集群恢复、fabric 等；只作议题佐证。NVIDIA DCGM、Nsight、NCCL 等具体工具在既有书稿与研究中已有引用；本轮未额外运行或复测。
   - **法律/合规/价格**：招聘页、厂商博客、媒体预测（如数据中心电力密度文章 http://tech.ce.cn/xxfw/202601/t20260108_2689821.shtml，2026-01-08）只作为议题与行业信号，不引用其预测/宣传数字作为本册结论。

### 对简介与设计层的决定

- 将简介的结构从“平台与资源层”扩展为完整 AI Infra 版图：硬件与物理设施、GPU 编程/算子/编译器、集群网络存储调度、分布式训练与并行策略、训练平台/后训练基础设施、推理平台与推理引擎、数据/模型/评估/Agent 资产、可观测性与可靠性、安全/隐私/合规/TEE、成本/云/FinOps、系统设计与前沿。
- 简介补充了算子/kernel/编译器、并行推导、推理引擎内部机制、云定价与 FinOps、国产/异构软件栈、TEE/机密计算等条目与判断条件；本次不改写 63 章正文，但会在 progress 中列出当前章节覆盖与缺口。
- 与用户纠偏一致：不再以“超出台阶/范围”为由排除 AI Infra 主题；只保留“证据/版本/安全边界”的限制（例如不引用未核实的厂商数字、不把具体云价固化、不声称未验证的硬件等价性）。


## 第四轮扩展检索：覆盖面补全（2026-12-30）

用户追加要求（本册原话第 4 条）：继续扩大联网范围，把简介覆盖面做到全面。本轮重点找的是第三轮之后仍未覆盖的跨层内容：集群交付/基础设施自动化、数据编排与湖仓/特征/向量资产、多模态数据、推理网关/统一 API、性能基准/压测/性能回归、在线质量管理、Agent 沙箱与工具协议、隐私增强、边缘/端侧/具身与物理 AI、私有化/多云、标准互操作与参考架构。

### 检索词与来源

- 检索词（节选）：AI infrastructure stack layers 2026 training inference data orchestration observability security；AI infrastructure engineer skills 2026 job description platform deployment CICD IaC Kubernetes Slurm；LLM data infrastructure lakehouse feature store vector database pipeline orchestration 2026；LLM serving benchmark load testing observability 2026 vLLM benchmark generator；LLM gateway AI gateway routing authentication quota billing observability infrastructure；AI infrastructure edge on-device physical AI robotics deployment 2026；privacy enhancing technologies AI training inference differential privacy federated learning secure aggregation；GPU cluster provisioning PXE MAAS BMC firmware management AI infrastructure；MLPerf Inference Training benchmark official MLCommons；Kubernetes Gateway API Inference Extension official documentation；gVisor Kata Containers Firecracker official docs；Feast feature store official docs；Apache Iceberg Delta Lake official docs；Apache Airflow Argo Workflows official docs；NVIDIA AI infrastructure reference architecture data center network storage scheduling official。
- 检索日期：2026-12-30。平台：WebSearch（lite）与 WebFetch；个别查询 503，未把失败当已查证。

### 来源与可支持结论

1. **集群交付、运维与平台自动化**
   - [AI 基础设施工程师招聘页](https://m.liepin.com/job/1987287077.shtml?pgRef=c_h5_city_search_page%3Ac_h5_city_search_job_listcard%402_87287077%3A1%3Agw.9dc6167f-610530058)（猎聘，页面显示 2026-12-10 更新；访问 2026-12-30）：职责包括 IDC/本地机房/混合云 Linux 自动化部署与容量、GPU 压测验收/驱动 CUDA 环境/ECC/NVLink/PCIe/Xid 故障定位、NVMe/RAID/NFS/Lustre、Docker/containerd、Slurm/Kubernetes 配额与隔离、CI/CD（Jenkins/GitLab CI/GitHub Actions）、Prometheus/Grafana/Loki/Alertmanager/DCGM Exporter、SSO/OIDC/LDAP、堡垒机、VPN/SD-WAN、防火墙策略、Ansible/Terraform。支持简介中 C07/C08、E09、H01、I01、K02 的运维自动化/身份/网络/工具链条目；单一招聘广告只作行业信号，不当作所有岗位的完整职责或能力标准。
   - [From bare metal to a 70B model: infrastructure set-up and scripts](https://www.generallyintelligent.ai/research/70b-infrastructure)（Generally Intelligent/Imbue 工程记录，访问 2026-12-30）：描述 BMC、PXE/MAAS、BIOS/网络配置、裸机到 GPU 集群的装机流程；支持 C08 集群交付/裸机自动化。属于较早的工程经验记录，具体脚本/硬件流程不代表所有集群。
   - [NVIDIA 企业参考架构](https://www.nvidia.cn/technologies/enterprise-reference-architecture)（NVIDIA，访问 2026-12-30）：把计算、东西向/南北向网络、存储、软件栈、可观测性（如 Prometheus/Grafana）和部署指南组合为参考架构；支持 K05/K06/C08 中“参考架构、部署与可观测性蓝图”；属于厂商参考设计，不是跨厂商标准。
   - [Argo Workflows 文档](https://argo-workflows.readthedocs.io/en/release-4.0)（CNCF Graduated 项目，release 4.0 页面，访问 2026-12-30）：Kubernetes 上的容器原生工作流引擎，支持 DAG、ML 管线、数据处理、CI/CD；支持 G01/E09 工作流编排。

2. **数据平台、湖仓、特征/向量资产与多模态数据**
   - [Apache Iceberg 文档](https://iceberg.apache.org/docs/1.9.2/schemas/)（Apache Iceberg 1.9.2，访问 2026-12-30）：表格式、schema 演进与字段 ID 跟踪；支持 G01 中湖仓表格式/版本与 schema 演进。
   - [Databricks 参考架构（Azure）](https://docs.azure.cn/zh-cn/databricks/lakehouse-architecture/reference)（Microsoft/Databricks 文档，访问 2026-12-30）：覆盖数据源、摄入（批/流）、转换、服务、分析、存储、目录/血缘/访问控制、Feature Serving、Vector Search、模型服务与机器/生成式 AI 流程；支持 G01/G02/G06 的数据/特征/向量/治理一体化；属于厂商参考架构，不把它当作唯一标准。
   - [MongoDB 与 Feast 集成文档](https://www.mongodb.com/docs/atlas/ai-integrations/feast/)（MongoDB 文档，访问 2026-12-30）：解释 Feast FeatureStore 的在线/离线存储、物化（materialization）、时间点历史特征查询与在线低延迟检索；支持 G02 中特征存储在线/离线一致性与训练/推理特征一致性；产品集成文档不代表所有特征平台的实现。
   - [腾讯云开发者文章：Agent 时代的数据栈/多模态数据湖/元数据治理](https://cloud.tencent.cn/developer/article/2648195)（社区/厂商文章，访问 2026-12-30）：讨论 Agent 驱动数据访问、机器可读元数据、多模态数据平台、Agent-aware 数据治理；仅作为议题信号，不引用其断言作为普遍事实；支持 G01/G07 增加多模态与 Agent 数据治理角度。

3. **推理网关、统一 API 与 LLM 网关**
   - [介绍 Gateway API 推理扩展（Kubernetes 文档 v1.35 静态快照）](https://v1-35.docs.kubernetes.io/zh-cn/blog/2025/06/05/introducing-gateway-api-inference-extension)（Kubernetes SIG Network/文档，2025-06-05 博客；访问 2026-12-30）：LLM 请求长时、资源密集、带状态；推理扩展在 Gateway API 上提供模型感知路由、InferencePool/InferenceModel、按请求重要性、基于实时模型指标负载均衡、安全发布等目标；支持 F06/F09/C05 中推理网关/统一入口/模型感知路由；项目版本相关，不能假定所有集群已部署。
   - [Higress AI Gateway](https://higress.cn/)（Higress 项目/阿里云商业版页面，CNCF Sandbox 项目；访问 2026-12-30）：AI 网关统一接入 LLM API、MCP 工具与 Kubernetes 推理工作负载，涉及 Token 治理、模型 Fallback、缓存、内容过滤、权限/可观测与 Gateway API 推理扩展（Model Gateway）；支持 F09/G05/I04 中 AI/LLM/MCP 网关、Token 配额、缓存与安全过滤；产品页属厂商示例，不把其能力/性能当行业标准。
   - [LiteLLM 文档/博客页](https://litellm.ai/)（LiteLLM 项目页面/镜像，访问 2026-12-30）：说明 LLM proxy 的预算窗口、预算 fallback、模型路由与成本跟踪；仅作为 LLM 网关常见能力的示例，支持 F09/J01 的配额/预算/路由/成本归集表述。

4. **压测、基准与性能回归**
   - [vLLM 基准测试 CLI 文档](https://vllm.ooos.top/benchmarking/cli)（vLLM 文档镜像，访问 2026-12-30）：vllm bench serve 支持在线/离线、ShareGPT/自定义数据集、输入输出分布、并发等参数，并报告吞吐、延迟等指标；支持 H07/F01/K05 中的压测工具、负载分布与固定条件要求；镜像可能滞后，具体参数以官方版本文档为准。
   - [MLCommons Benchmarks / MLPerf](https://mlcommons.org/benchmarks/)（MLCommons，访问 2026-12-30）：MLPerf 目标是公平比较系统、加速进展、强制可复现、服务商业与研究并保持低成本参与；支持 K06/H07 中公共基准与可复现/公平比较边界；具体分数依赖硬件、软件、模型与规则版本，不把榜单当成本项目性能。
   - [Kubernetes Gateway API 推理扩展](https://v1-35.docs.kubernetes.io/zh-cn/blog/2025/06/05/introducing-gateway-api-inference-extension) 还说明推理路由与运行指标/发布结合；支持 F09/F07 中网关到引擎的协同。

5. **沙箱、运行时隔离与 Agent 工具安全**
   - [GKE Sandbox 文档](https://clouddocs-dot-devsite-v2-prod.appspot.com/kubernetes-engine/docs/concepts/sandbox-pods?hl=zh-tw)（Google Cloud/Kubernetes Engine 文档，访问 2026-12-30）：gVisor 在用户态实现 Linux 内核 API/syscall 子集；MicroVM（Kata Containers + Cloud Hypervisor）提供独立 guest 内核；两者在隔离级别、系统调用兼容、启动时间、CPU/内存开销上不同；支持 I04/C05 中沙箱/运行时隔离及代价；具体平台支持与版本需核对。
   - 既有书稿第 14/24/38/43/56/60 章提到沙箱/隔离/Agent 安全；本轮补充将其提升为平台级能力项（I04/I07/G05），但未改正文。

6. **隐私增强与协作训练**
   - [Decentralised, Collaborative, and Privacy-preserving Machine Learning for Multi-Hospital Data](https://www.arxiv.org/pdf/2402.00205)（Fang 等，arXiv 2402.00205，2024；访问 2026-12-30）：综述/讨论差分隐私（DP）、联邦学习（FL）、安全聚合/协作训练在隐私保护中的作用与边界；支持 I07 中 DP/FL/安全聚合作为隐私增强技术的定位；属于研究文献，具体实现与性能不直接外推到所有场景。
   - 隐私计算（同态加密等）作为广义安全/隐私技术纳入简介视野；不声称本册已对所有技术做性能对比；需在后续内容中控制范围与证据等级。

7. **边缘、端侧、具身与物理 AI**
   - [Tencent Cloud and IO-AI Announce Strategic Partnership to Build Cloud–Edge Embodied AI Solutions](https://io-ai.tech/en/news/tencent-cloud-io-ai-cloud-edge-embodied-ai-partnership)（新闻稿，2026-02-09；访问 2026-12-30）：提到具身智能依赖大规模真实世界数据、仿真训练、云边协同和数据处理/训练/部署；作为产业趋势信号，支持 K04/A07 中边缘/具身/云边协同的表述；新闻稿不用于判断技术成熟度或性能。
   - [MLSysBook](https://mlsysbook.ai/)（访问 2026-12-30）：页面列出 Volume III Agentic Machine Learning Systems、Volume IV Physical AI 处于筹备中；支持把 Agentic 与物理 AI 作为前沿议题纳入简介，但明确是 in preparation，不当作已成熟标准。
   - 既有书稿第 60.5 节覆盖边缘推理与云边协同；本轮补充设备管理/OTA/数据回传/具身仿真等平台视角。

8. **标准、互操作与参考架构**
   - [OpenXLA](https://openxla.org/xla)、[ONNX/ONNX Runtime（正文既有引用）]、[OpenTelemetry](https://opentelemetry.io/docs/specs/semconv/gen-ai/)、[Gateway API 推理扩展](https://v1-35.docs.kubernetes.io/zh-cn/blog/2025/06/05/introducing-gateway-api-inference-extension)、[MLCommons](https://mlcommons.org/benchmarks/)、OCI 镜像（容器事实标准，正文既有环境章节）等共同支持 K06 中“镜像/模型格式/遥测/API/网关/工具协议/基准”的互操作视野；各标准/项目版本演进快，简介只列主题和证据边界，不固化字段/版本。

### 本轮对简介与总纲的增补

- 简介能力清单新增 12 项：A07（边缘/端侧/云边协同）、B08（算子库/框架/运行时生态）、C08（集群交付/IaC）、D08（训练框架与弹性调度协同）、E09（平台自动化/CI-CD/CT/GitOps/工作流编排）、F09（推理网关/统一 API/多形态服务）、G07（多模态与非结构化数据平台）、H07（压测/基准/性能回归）、H08（在线质量/漂移/反馈监控）、I07（隐私增强与协作训练）、J07（私有化/离线/多云治理）、K06（标准/互操作/基准体系）；并把 G01/G02/G04/G05、H01/H06、I01/I04/I06、K01/K02/K04/K05、C02/C03/C05/C07、F01/F03/F08 等补入数据编排、表格式、特征/向量、LLM 网关、沙箱、身份网络、边缘/具身、AI+HPC、参考架构等细节；能力项从 72 增至 84。
- 证据表补“数据与资产”“平台与自动化”行；责任边界表补数据/知识库异常、性能压测/基准异常、Agent 工具/沙箱越权行；术语表各表补对应工具/标准/方法；阅读路径补数据编排、多模态、压测/性能回归、TEE/隐私增强、平台自动化、FinOps 指引。
- 总纲内容版图同步补：边缘/端侧与云边协同、算子/数学/通信库、PTQ/QAT/GPTQ/AWQ/SmoothQuant/FP4、NVMe-oF/Lustre/GPFS、BMC/PXE/MAAS/IaC、框架生态与弹性训练、CI/CD/CT/GitOps、离线批量/异步/网关、数据编排/流计算/表格式/特征向量/多模态/标注合成、压测/性能 CI/在线质量、隐私增强、私有化/多云/气隙、标准互操作/参考架构/边缘具身/HPC 等。


## 第五轮扩展检索：热点与基础层补全（2026-12-30）

用户再次强调 AI Infra 是重要的 LLM 热点领域（本册原话第 5 条），要求继续扩大联网范围、把覆盖面做到全面。本轮补的是系统/分布式基础、AI/LLM 特有安全与治理、生成式媒体推理、对外模型/算力服务单位经济，以及几个跨层基础主题。

### 新增来源与可支持结论

- **Linux/系统基础与性能工具**：[Linux kernel BPF/libbpf program types 文档](https://www.kernel.org/doc/html/v6.3/bpf/libbpf/program_types.html)（kernel.org，v6.3 文档，访问 2026-12-30）列出 cgroup 设备/网络/socket 等 BPF 程序类型；[Kubernetes 容器运行时文档](https://kubernetes.io/docs/setup/production-environment/container-runtimes/)（访问 2026-12-30）说明 CRI、containerd/CRI-O 等运行时与 cgroup 驱动；[etcd v3.7 FAQ](https://etcd.org.cn/docs/v3.7/faq/) 说明 etcd 为分布式系统提供一致性键值/协调服务与 quorum/Raft 机制；这些支持 A08/A09 中 Linux/cgroup/NUMA/eBPF/perf、CRI/CNI/CSI/OCI、分布式协调/一致性的基础表述。具体内核/版本能力以目标系统为准。
- **OS/分布式基础**：在既有容器/网络/存储章节之外，把进程/线程/CPU 亲和性、NUMA、页缓存/大页、cgroup/namespace、文件系统与 I/O、网络中断、RPC/消息队列/幂等/背压/限流、一致性/协调、部分失败/故障模型作为系统基础纳入 A08/A09；不把这些写成只属于某个框架/产品。
- **AI/LLM 特有安全与治理**：
  - [OWASP Top 10 for LLM Applications 官方仓库](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/README.md)（OWASP GenAI Security Project，页面标注当前版本 2026，2026-08-04 发布；访问 2026-12-30）：面向 LLM 应用与生成式 AI 的风险警示清单，更新排序、范围、示例、缓解与框架映射。支持 I08 中提示注入/越狱、敏感信息泄露、数据/模型投毒、供应链、过度代理、输出处理、模型窃取/资源耗尽等风险主题；不把清单逐项当作本册已实现内容。
  - [NIST AI Risk Management Framework (AI RMF 1.0)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf)（NIST AI 100-1，2023-01；访问 2026-12-30）：AI 风险管理框架；支持 I08 中风险评估/治理主题，作为框架示例，不当作唯一合规标准。
  - [ISO/IEC 42001 说明](https://www.iso.org/insights/iso-42001-explained)（ISO 官方说明页；通过搜索摘要读取，页面访问 2026-12-30 遇到 Cloudflare 验证，未直接读取全文）：AI 管理体系标准的要求/指南，适用于开发、提供或使用 AI 系统的组织；支持 I08 中 AI 管理体系/治理框架示例；版本/全文需以 ISO 官方发布为准。
  - 具体治理/合规要求依地区、行业、组织和合同不同；简介只列主题与判断边界，不给出合规结论或法律意见。
- **生成式媒体/多模态推理**：既有研究已核对 SGLang 支持 LLM/VLM/diffusion/图像视频音频生成、vLLM 多模态输入等；本轮在 F10/K04 补“扩散/视频/音频/图像生成”的预处理、去噪步数、分辨率/帧数、媒体路径与显存/带宽/时延/成本口径；不把文本 token 指标套用到媒体生成，不引用未验证的厂商性能数字。
- **对外模型/算力服务与 MaaS/Token Factory**：既有研究/云计费资料、SGLang/DeepInfra 等行业页面提到推理云/Token 工厂的按 token/按流量服务模式；简介 J08 只写计量计费、配额/SLA、多租户隔离、成本归因、容量预留/超卖风险等平台必备问题，不引用市场预测或公司宣称的 token 量。
- **CXL/内存池化与硅光/CPO**：[CXL 官方站点](https://cxl.org/)（访问 2026-12-30）说明 Compute Express Link 是基于 PCIe 物理层的开放高速互联，支持 CPU 与 GPU/FPGA/内存扩展器/智能 I/O 之间的缓存一致性与内存池化/分层内存；[NVIDIA 硅光技术](https://www.nvidia.com/zh-cn/networking/products/silicon-photonics/)（NVIDIA，访问 2026-12-30）介绍共同封装光学（CPO）交换机与硅光技术；仅作为 K04 前沿硬件/互联与 A03 的扩展议题，不引用厂商的功耗/时延倍数主张。
- **容器运行时与云原生协调**：Kubernetes 容器运行时文档（CRI/containerd/CRI-O/cgroup）、Kubernetes Gateway API 推理扩展、Kubernetes DRA 文档、Confidential Containers 文档已在前面轮次记录；A08/A09 将其放到系统/云原生基础层统一说明。

### 本轮对简介与总纲的增补

- 简介新增 5 个能力项：A08（Linux/OS 与性能工具）、A09（分布式系统与云原生基础）、F10（多模态与生成式媒体推理）、I08（AI/LLM 特有威胁、红队与治理）、J08（对外模型/算力服务与单位经济）；能力项从 84 增至 89。
- 补深 B07（自动并行/分布式编译）、C04（多集群/多云/混合调度与联邦）、F04（tokenizer/采样/约束解码/结构化输出/流式）、F09、G04（评测污染/数据泄漏/golden set/评分器一致性）、G05（Agent 执行沙箱/凭证代理/审批/任务队列）、K04（CXL/内存池化、硅光/CPO、绿色/碳感知调度）。
- 证据表、责任边界表、术语表补：LLM 安全/提示注入行，cgroup/eBPF/CRI/CNI/CSI/OPA/Kyverno/etcd/RPC/队列/幂等/背压，采样/约束解码，扩散/视频/音频生成，评测污染/golden set/LLM-as-judge，Agent 沙箱/凭证代理/审批，OWASP LLM Top 10/NIST AI RMF/ISO 42001/模型卡/数据卡，AIOps 异常检测/根因/自动修复，MaaS/Token Factory，CXL/CPO/绿色调度等。
- 总纲内容版图同步增补：Linux/OS/性能工具、分布式系统/云原生基础、自动并行/分布式编译、多集群调度、评测污染/评分器一致性、AI/LLM 特有威胁/治理框架、MaaS/Token Factory、CXL/CPO/绿色调度等。


## 第六轮扩展检索：AI Infra 全量知识点地图（2026-12-30）

用户原话（本册原话第 6 条）：当前只以简介为核心，不受总纲等影响；但凡是 AI Infra 领域知识点都要列到简介中，做“大而全”的覆盖面，其他事情后再说。本轮按“查全领域知识点”而非“对齐现有书稿”来补充。

### 新增来源与可支持结论

- **OpenMLSys《机器学习系统：设计和实现》第 2 版目录**（[中文仓库 README](https://github.com/iphyer/openmlsys-zh/blob/main/README.md)，第 2 版 9 章，访问 2026-12-30）：第 1 章导论/架构；第 2 章编程接口与计算图（张量抽象、自动微分、图表示与执行）；第 3 章 AI 加速器与编程（GPU 架构、CUDA/Triton/CUTLASS）；第 4 章 AI 编译器与运行时（IR、图优化、算子生成与运行时）；第 5 章数据处理系统（数据加载、数据管道、分布式数据处理）；第 6 章训练系统（单机/分布式训练、并行与优化）；第 7 章模型服务（推理优化、在线服务、模型管理）；第 8 章强化学习系统（RL 管道、环境交互与系统设计）；第 9 章大规模 GPU 集群管理（GPU 调度、资源管理）。支持简介新增 B09（编程接口/计算图）、D06（RL/Agentic RL 系统）、G01（数据处理管线）、C04（GPU 集群管理）以及知识点全景的分类；教材目录不定义所有系统实现。
- **MLSysBook Vol I / Vol II 内容结构**（[Vol I](https://mlsysbook.ai/vol1/)、[Vol II](https://mlsysbook.ai/vol2/)，页面显示 2026-11-24 更新，Vol I v0.8.3、Vol II v0.3.3；访问 2026-12-30）：Vol I 四部分为 foundations（deployment paradigms、ML lifecycle、data engineering）、development（neural computation、architectures、execution frameworks、training）、optimization（data selection、model compression、hardware acceleration、benchmarking）、deployment（model serving、operations、responsible engineering）；Vol II 四部分为 The Fleet（数据中心基础设施、高带宽网络 fabric、可扩展存储）、Distributed ML（collective communication、parallelism、fault tolerance、fleet orchestration）、The Fleet in Production（容量转化为有效工作、training→serving、edge、运营生命周期）、The Responsible Fleet（security、robustness、environmental sustainability、responsible engineering）。支持知识点全景中数据工程、模型压缩、基准/性能验证、运维生命周期、边缘、安全/健壮性/可持续性等层次；教材的组织方式不代表本册必须照搬。
- **中文 AI Infra Course（ZJtoast，19 课）**（[GitHub 仓库](https://github.com/ZJtoast/AI-Infra-Course)，访问 2026-12-30）：课程目录包括 Transformer 单层计算量与显存、GPU 微架构/Tensor Core、GPU 分块算子/PTX/DeepGEMM、Nsight 性能剖析、FlashAttention/SageAttention 与算子融合、集合通信/NCCL/RDMA、量化/INT4/FP8/FP4/PTQ/QAT/Muon、长上下文/MLA/稀疏注意力/状态复用、推理服务指标/KV 分页/连续批处理、引擎执行/CUDA Graph/前缀树、PD 分离/KV 传输/首词交付、推测解码/前缀验证、训练显存/激活重计算/卸载、DDP/ZeRO/FSDP/分布式检查点、多维并行/张量布局/DeviceMesh、MoE 路由/专家并行/AllToAll/Grouped GEMM、Agentic RL 训练系统/轨迹/策略版本/异步采样、训练数据管线/检查点/调度/有效 token/恢复点/作业放置、长上下文服务与训练平台的系统设计。支持简介知识点全景加入这些长尾知识点；属社区课程，具体实现/数值以原始论文/官方文档为准。
- **《Efficient Training of Large Language Models on Distributed Infrastructures: A Survey》**（Duan 等，[arXiv:2407.20018](https://export.arxiv.org/pdf/2407.20018)，访问 2026-12-30，仅读取摘要页）：覆盖 AI 加速器、网络、存储、调度、并行策略、计算/通信/内存优化与长期可靠性；支持知识点全景对分布式训练基础设施/并行/可靠性范围的划分。
- **《Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization》**（Jiang 等，[arXiv:2607.08057](https://arxiv.org/abs/2607.08057)，访问 2026-12-30，仅读取摘要页）：从系统行为视角组织 KV cache 工作，摘要提到执行与调度（时间维）、放置与迁移（空间维）、表示（压缩/量化等）等维度；支持 F03 中 KV cache 生命周期/压缩/迁移/调度议题；具体方法/收益不引用摘要外的数字。
- **经典 ML/推荐基础设施**：
  - [Scaling Distributed Machine Learning with the Parameter Server](https://www.usenix.org/system/files/conference/osdi14/osdi14-paper-li_mu.pdf)（Li 等，OSDI 2014，访问 2026-12-30）：参数服务器用于分布式机器学习的参数/状态管理与通信；支持 G08 中参数服务器/大规模模型状态的基础概念（历史文献，不代表当前所有方案）。
  - [Software-Hardware Co-design for Fast and Scalable Training of Deep Learning Recommendation Models](https://research.facebook.com/publications/software-hardware-co-design-for-fast-and-scalable-training-of-deep-learning-recommendation-models)（Meta 研究页，Neo/ZionEX，访问 2026-12-30）：大规模推荐模型使用 table-wise/row-wise/column-wise/data parallelism 的 4D 并行以及 hybrid kernel fusion、缓存、压缩与硬件协同；支持 G08 中推荐系统 Embedding 表/稀疏特征/专用基础设施的知识点；属于特定公司/系统实践，不外推为通用性能。
- **模型权重格式**：[Hugging Face Diffusers 模型格式文档](https://huggingface.co/docs/diffusers/zh/using-diffusers/other-formats)（访问 2026-12-30）说明 safetensors、ckpt 等权重文件/目录格式与加载；支持 G03/知识点全景中的权重序列化与格式兼容边界。

### 本轮增补

- 简介新增 **B09 模型编程接口与计算图**、**G08 传统 ML/推荐/搜索基础设施**，能力清单从 89 增至 **91 项**；补深 D06（多轮 Agentic RL、轨迹/策略版本/异步采样/经验回放）、E06（HPO/AutoML/Optuna/Ray Tune/Katib）、G01（MinHash/SimHash 去重、去污染、数据配比）、H05（自动化异常检测/根因辅助/自动修复审批）。
- 新增独立章节 **“AI Infra 知识点全景清单（大而全查漏）”**，按 12 个领域列出大量知识点：硬件/数据中心/物理设施；GPU 编程/算子/编译器/性能分析；训练/分布式/RL 系统；集群调度/资源管理/云原生/自动化；数据平台/数据链路；模型/实验/评估/Agent 资产；推理平台/引擎/推理加速；可观测性/可靠性/SRE/性能工程；安全/隐私/合规/机密计算/AI 治理；成本/云/FinOps/能耗/可持续性；平台工程/MLOps/LLMOps/系统设计；边缘/端侧/具身/物理 AI/HPC/前沿标准化。简介现约 4.2 万字符、91 个能力编号 + 12 类知识点全景。
- 按用户要求本轮不再改动总纲/目录/正文；此前总纲内容版图是否需要同步 B09/G08/知识点全景，留待后续处理。

### 校验

- 简介：表格列数一致；内部链接 `目录.md` 有效；A–K 91 个能力编号唯一（A9/B9/C8/D8/E9/F10/G8/H8/I8/J8/K6）；12 个知识点全景小节齐全；`git diff --check` 通过。
- 未改正文/目录/总纲；未运行 GPU/集群/引擎/训练/基准实验；课程/论文/厂商页面/社区文章均只按其实际支持范围引用。


## 第七轮修订（2026-12-30，用户反馈后）

用户指出：不需要单独的“大而全清单”，简介第一部分（A–K 能力清单）已经承担覆盖 AI Infra 知识点/能力的作用。

- 已从 `book-23-ai-infra/简介.md` 删除独立章节“AI Infra 知识点全景清单（大而全查漏）”及其 12 个领域列表；保留第一部分 A–K 能力清单作为覆盖主体。
- 将原清单中尚未进入第一部分的少量术语/示例折入对应能力项与术语表：B02（FlashDecoding、SageAttention、DeepGEMM、TMA、persistent kernel、autotune）、A07（CoreML/TFLite/ONNX Runtime Mobile/llama.cpp）、A04/J05（PUE/水耗/碳排）、C02（HCCL）、C07/H02（RAS/SDC/功耗封顶）、D01（Muon 等优化器）、D02（ZeRO-Infinity、FSDP2）、D03（Ring Attention、DeepSpeed-Ulysses、Grouped GEMM）、D08（DeviceMesh）、F04（Medusa）、F05（LMDeploy、llama.cpp、ONNX Runtime、OpenVINO）、G03（safetensors/ckpt）及对应术语表行。
- 简介现保留 91 个 A–K 能力编号，约 3.2 万字符；表格列数、编号唯一性、链接、`git diff --check` 重新校验。


## 第八轮检索：AI Infra 岗位定位与角色补全（2026-12-30）

用户原话（本册原话第 8 条）：继续扩大联网范围补充简介覆盖面，让所有从事 AI Infra 的读者都能在简介中找到自己的定位；不要单独列“大而全术语清单”，只扩增简介已有部分。

### 新增来源

- [NVIDIA-Certified Professional: AI Infrastructure 认证考试学习指南（中文 PDF）](https://images.nvidia.cn/aem-dam/zh_cn/Solutions/training/certification/nvt-certification-study-guide-ncp-ai-infrastructure-zhCN-4831050-web.pdf)（NVIDIA，访问 2026-12-30）：列出 AI 基础设施岗位职责与考试主题：AI 工厂服务器/系统部署和验证、网络拓扑、BMC/OOB/TPM、功耗和散热、固件升级、BlueField DPU、线缆/收发器/信号质量、MIG 分区、OS/容器/驱动/NGC CLI、Slurm/Base Command/Pyxis/Enroot/Run:ai 等集群编排、HPL/NCCL 等压力/基准/老化测试、存储验证、硬件/软件/存储性能故障排查、组件更换、集群健康/资源/性能监控、访问/工作负载管理与安全。支持岗位表新增“硬件/加速器/系统工程师”“AI 工厂/集群交付与硬件运维工程师”“网络/存储工程师”，并支持 C08/A02/I02/H07 补入 BMC/OOB/TPM、线缆/收发器、HPL/NCCL 压测/老化、存储初始化、组件更换等；厂商认证指南只代表 NVIDIA 认证范围，不是跨行业统一岗位标准。
- [Principal Site Reliability Engineer, NVIDIA](https://jobs.nvidia.com/careers/job/893398590984)（NVIDIA 招聘页，访问 2026-12-30）：描述 SRE 覆盖分布式系统、网络、云基础设施、Kubernetes、数据库、容量管理、持续交付、可观测性、自动化与可靠性工程；支持岗位表中 SRE/可靠性/可观测性角色的范围；招聘页属于单一岗位描述，不代表所有组织。
- [招聘 AI 岗位有哪些?热门职位及发展前景解析](https://irenshi.cn/p/392716)（第三方招聘信息文章，访问 2026-12-30）：按平台层/模型层/应用层/治理层给出 AI 岗位概览（MLOps/ML 平台、数据工程师、AI 基础设施、LLM 工程师、AI 安全/隐私、模型评测/数据治理、AI 成本治理/FinOps 等）；仅作为岗位分类线索，不引用其中薪资/营销性表述，也不作为行业权威分类。
- 既有岗位资料（本记录前几轮记录的猎聘/BOSS/高校就业网招聘页）支持训练平台、推理平台、安全、成本、运维等角色；本轮将其归纳为 16 类岗位定位表。

### 本轮简介修订

- 将“谁来判断”表扩为 16 类岗位/角色定位表（算法/模型、算子/编译器/性能、硬件/加速器/系统、AI 工厂/集群交付与硬件运维、网络/存储、分布式训练/训练框架、训练平台/MLOps/LLMOps、推理平台/推理引擎、数据平台/数据工程、评估/基准/质量、安全/合规/隐私/机密计算、SRE/可靠性/可观测性、成本/FinOps/容量/采购、技术负责人/架构师、边缘/端侧/具身/物理 AI、经典 ML/推荐/搜索），并在表前点明“AI Infra 多工种协作、按岗位找到定位再读 A–K 能力清单”。
- 扩写既有 A–K 条目，不新增独立清单：A02 补 GPU 板卡/服务器形态与供电散热；C08 补 OOB/TPM、线缆/收发器、存储初始化、HPL/NCCL 压测/老化与验收；D05 补训练确定性/跨硬件数值对齐；E05 补跨并行拓扑重分片/续训兼容性；F01 补 reasoning 多候选/验证器/工具调用/预算；F09 补 SSE/WebSocket/gRPC 协议；G04 补 RAG/Agent 评估（依据、引用、幻觉、工具/任务成功率）；I02 补固件/启动链/TPM 安全启动。
- 未新增大而全术语清单或独立大全章节；未改总纲/目录/正文。


## 第九轮检索：量化/加速与岗位/工程细节补全（2026-12-30）

用户原话（本册原话第 10 条）：同意继续扩增，并问“量化、加速算 AI Infra 吗”。结论：**算**。量化是模型压缩与低精度部署/训练的核心技术，推理/训练加速贯穿算子、内核、编译器、框架、引擎、调度、缓存、网络与硬件协同；两者都属于 AI Infra 的核心范围，且与模型算法交叉，但在部署/基础设施侧有独立的系统问题（精度/质量、硬件支持矩阵、内核/引擎实现、显存/吞吐/延迟、成本）。本轮据此加强现有简介相关条目与判断示例，并补入上轮列出的剩余细分项。

### 新增来源

- [Model Compression and Inference Acceleration for Large Language Models: A Survey](https://arxiv.org/abs/2612.27335)（Huang 等，arXiv:2612.27335，2026-12-16 提交；访问 2026-12-30，仅读摘要页）：从统一部署视角综述模型压缩与推理加速，提出 request-level latency/memory 框架，连接 serving systems 与九类方法：quantization、pruning、distillation、low-rank decomposition、efficient architectures、prompt and visual-token compression、KV-cache optimization、speculative decoding、adaptive computation。支持简介 B03/F04 和“量化/加速属于 AI Infra”的结论；不引用摘要外的效果数字。
- [A Target-Centric Survey of Quantization-Aware Training](https://arxiv.org/pdf/2608.29667)（Song 等，arXiv:2608.29667；访问 2026-12-30，读 PDF 前部）：区分 PTQ 与 QAT；说明低比特下权重/激活离群值与精度退化、QAT 用假量化训练适配等；支持 B03 的 PTQ/QAT、校准、误差分析表述；具体方法与结果不超出所读范围外推。
- [vLLM 量化文档（镜像）](https://docs.vllm.tw/en/latest/quantization)（vLLM 文档镜像，访问 2026-12-30）：列出 AutoAWQ、BitsAndBytes、GPTQModel、LLM Compressor（FP8 W8A8、INT4 W4A16、INT8 W4A8、INT8 W8A8）、NVIDIA Model Optimizer、AMD Quark、在线量化、KV cache 量化、TorchAO 等格式与 GPU/CPU 硬件兼容矩阵；支持 B03/F04 的“量化格式/内核/硬件/版本匹配”边界；镜像可能滞后，以目标版本为准。
- [通过训练后量化优化 LLM 的性能和准确性（NVIDIA 技术博客）](https://developer.nvidia.com/zh-cn/blog/optimizing-llms-for-performance-and-accuracy-with-post-training-quantization/)（NVIDIA，访问 2026-12-30）：介绍 PTQ、FP8/FP4/NVFP4、SmoothQuant/AWQ/AutoQuantize 校准及与 TensorRT-LLM/vLLM/SGLang 集成；支持量化方法在推理栈中的位置；厂商性能/精度主张不作为普遍结论。
- [PyTorch FSDP2 教程（镜像）](https://docs.pytorch.ac.cn/tutorials/intermediate/FSDP_tutorial.html)（PyTorch 文档镜像，访问 2026-12-30）：FSDP2 用 DTensor 表示分片参数、支持无通信分片 state dict、meta-device 初始化、float8 all-gather、QLoRA NF4 等；页面说明 FSDP1 已废弃/归档；支持 D02/D07（FSDP2/DTensor/低精度集成）。
- [Megatron Core ModelParallelConfig 文档（0.15.0）](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/apidocs/core/core.model_parallel_config.html)（NVIDIA，访问 2026-12-30）：tensor_model_parallel_size（层内切分）、pipeline_model_parallel_size（层间切分）、virtual_pipeline_model_parallel_size（interleaved pipeline 改善性能）等；支持 D03 的流水线调度/interleaved pipeline 术语。
- [NVIDIA SHARP 文档 Rev 3.8.0](https://docs.nvidia.com/networking/display/nvidia-scalable-hierarchical-aggregation-and-reduction-protocol-sharp-rev-3-8-0.0.pdf)（NVIDIA，访问 2026-12-30）：Scalable Hierarchical Aggregation and Reduction Protocol，支持与 NCCL/Open MPI 集成、动态树/预留等；支持 C02 中网内归约/SHARP 术语。
- 说明：DVC/LakeFS、HNSW/IVF/PQ/DiskANN、SPIFFE/SPIRE 等作为常见工具/术语示例补入简介；本轮部分官方页检索遇到 503/524，未逐一打开原文，仅按通用术语示例使用，不写具体行为/性能结论。

### 本轮简介修订

- 回答“量化、加速是否 AI Infra”：在“怎样判断一套基础设施方案是否合适”新增“量化、剪枝、蒸馏或推理加速方法，用了就一定更快吗？”判断段，明确九类压缩/加速方法作用于不同层，需看模型、硬件、内核/引擎、输入分布、质量、显存/吞吐/延迟与成本。
- 补深 B03（FP64/FP32/TF32/BF16/FP16/FP8/INT8/INT4/FP4/MXFP4/NVFP4/NF4，PTQ/QAT/GPTQ/AWQ/SmoothQuant/AutoQuantize、校准/离群值/误差/精度、硬件支持矩阵）、F04（量化/剪枝/蒸馏/低秩分解/高效结构/自适应计算/视觉与提示 token 压缩、投机解码、多 LoRA、约束解码等）；更新术语表第 5 组为九类压缩/加速方法及取舍。
- 补入上轮清单中的工程细节：A02（SXM/OAM/VRM/PSU/retimer/内存通道/散热）、A03（CXL）、A04（PDU/UPS/ATS/柴发/冷板/浸没式液冷）、B01（CUDA streams/events/cooperative groups/grid clusters/统一内存/zero-copy/PTX/SASS）、B02（稀疏 Tensor Core/结构化稀疏/warp divergence/指令组合）、B04（LLVM/MLIR/StableHLO/TorchInductor/torch.compile/TVM Ansor/AutoTVM/TensorRT/ONNX Runtime/OpenVINO）、B05（CUPTI/NVTX/DCGM/NVML/Amdahl）、C02（NVLS/SHARP/网内归约/多轨/自适应路由）、C06（排队论/Little 定律/峰值与冗余系数）、D03（GPipe/1F1B/interleaved/zero-bubble）、D06（PPO/DPO/GRPO/RLVR/RLAIF）、E05（跨拓扑重分片续训）、F01（p95/p99/排队论/Little 定律）、F03（不同注意力/状态架构的 KV 结构、Mooncake/LMCache 示例）、G01（Robots/版权/许可、DVC/LakeFS、BPE/SentencePiece、LSH）、G02（DiskANN、OCR/RAG 解析）、G03（模型卡/数据卡）、G05（function calling/MCP）、H02（NVML/CUPTI）、H05（可用性 9 数/MTBF/MTTR）、H06（RPO/RTO/业务连续性）、I01（SPIFFE/SPIRE/PKI/HSM）、I04（模型水印/指纹）、术语表相应扩充。
- 岗位表新增 3 类角色：AI 解决方案/交付架构师、AI 平台产品经理/开发者体验负责人、模型/数据合规与审计负责人；岗位表共 19 类。
- 未新增独立清单；未改总纲/目录/正文。简介当前 91 个 A–K 编号、19 类岗位、约 3.6 万字符。


## 第十轮分组审视（2026-12-30）

用户指出需要审视分组是否足够，并批评量化此前未被主动纳入。根据前九轮已记录的课程/教材/综述/岗位资料（OpenMLSys 第 2 版 9 章、MLSysBook Vol I/II、AI Infra Course 19 课、arXiv:2612.27335 压缩与加速综述、vLLM 量化文档、NVIDIA 认证指南等），将简介的能力部分重组为 13 组、103 项：

- 新增 C．模型、注意力与工作负载基础（C01–C05）；
- 新增 D．模型压缩、量化与推理/训练加速（D01–D07）；
- 原 C–K 依次改为 E–M，组内编号顺序保留；
- 同时把岗位表提示改为 A–M，导语改为 13 组能力。

本轮没有新的联网检索；分组依据是前九轮已核对的资料与用户反馈，未新增来源。


## 第十一轮分组重构：拆 I 组、新增平台工程组、逐组扩增（2026-12-30）

用户确认拆 I 组并新增平台工程组，继续丰富简介作为全书核心锚点。依据前九轮来源（OpenMLSys、MLSysBook、AI Infra Course、arXiv 综述、vLLM/NVIDIA/PyTorch 文档、招聘/认证指南等）完成 15 组 122 项重构与逐组增补；本轮没有新的联网检索。具体迁移和新增条目见 `progress/book-23-ai-infra/2026-12-30-intro-rewrite.md` 第十四节。


## 第十四轮评估检索（2026-12-30）

用户要求评估当前简介还能否继续完善、还有哪些维度/方面可以新增。本轮为评估做了一次小范围趋势扫描，仅作维度发现，不把厂商/媒体主张写入简介。

- 跨数据中心/广域网训练：检索到 [无问芯穹：国内首例 300 亿参数大模型超 4000 公里跨域混训技术解析](https://www.infinigence-ai.com/duoyiyigou/210.html)（厂商技术文章，提到 2026-03 现网跨 DC 训练验证、WAN 上数据并行梯度同步带宽瓶颈、流水线并行/网络感知调度等）；仅说明“跨数据中心/广域网训练与调度”是可补充维度，文中加速倍数/案例数据不引用。
- 具身/物理 AI 与设备基础设施：检索到 [迈向批量交付，机器人企业的设施管理正迎来哪些变化](https://www.cet.com.cn/cms/show-10689071.html)（媒体/产业报道，2026-12；提到机器人批量交付、真机训练场、中试/维护/设施管理等）；仅说明具身/物理 AI 的仿真数据、设备车队与运维基础设施是可补充维度，不引用出货量/产能数字。
- 另有“实时音视频 Agent 基础设施”“AI 工厂供电冷却”等查询遇 503，未完成核验，不据此新增结论。
- 结论：现简介已覆盖主要技术栈；继续完善的方向更适合作为少量新维度（实时交互/具身边缘、跨 DC 训练、组织/治理/评测科学等），而不是继续堆叠具体产品或术语；是否新增由用户确认后再改简介。


## 第十五轮：新增维度补充（2026-12-30）

用户同意按评估继续补充。新增联网核对来源：LLMRTC 文档（开源实时语音/视频 AI Agents SDK，WebRTC + 音视频流 + VAD + STT/LLM/TTS + orchestrator）、FSG 技术文章（物理 AI/嵌入式固件需遵循 IEC 61508、ISO 26262、IEC 62304 等功能安全/工具链要求）、IDC 云选型文章（从买资源到买能力，多维评估基础设施/数据/AI/生态/服务/安全/成本），以及上一轮检索到的无问芯穹跨 DC 训练文章与机器人设施管理报道；模型风险/独立验证相关检索遇 503，未引用具体法案/数字，按通用治理概念写入。上述均为厂商/媒体/搜索来源，只作维度与术语依据，不引用性能、出货量或排名宣称。

### 本轮增补

- 新增 **P．实时交互、具身边缘与物理 AI 基础设施**（P01 实时语音/视频与流式 Agent、P02 具身/物理 AI 仿真/数据/训练、P03 设备车队/端侧/云边、P04 功能安全与运行保障）。
- 折入现有分组的新条目：F10 跨数据中心/广域网训练与多地域协同；J07 性能评测与基准科学；K07 AI Infra 组织/人才/运营机制；M10 许可证/IP/合规/模型风险治理；N10 供应商评估/采购/ROI；O07 新兴硬件与设施观察清单。
- 岗位表新增“实时交互/音视频与多模态 Infra 工程师”“AI 采购/供应商与法务负责人”，岗位表共 21 类；术语表补跨 DC 训练、WebRTC/VAD/ASR/TTS、许可证/模型风险、功能安全标准、组织运营、RFP/POC/采购、基准科学、CXL/CPO/新计算范式等行；阅读路径加“实时交互与具身/物理 AI”。
- 简介现为 A–P **16 组、132 个能力编号、21 类岗位**，约 4.35 万字符；未新增独立清单。


## 第十六轮：Agent/行业/边缘等二级维度补全（2026-12-30）

用户确认继续补充。本轮少量核对来源：Google Cloud 文档的 A2A 端点说明（Agent2Agent 协议，页面提到 A2A protocol 版本 0.3.0、HTTP+JSON 端点/Agent 注册与调用）、ROS 2 DDS/Domain ID 文档（默认中间件 DDS、域隔离/端口范围）、PPA 相关报道（TotalEnergies 与 Google 数据中心供电协议，仅作能源采购议题示例）。这些均为厂商文档/新闻来源，只作术语与维度依据，不引用具体协议兼容范围、装机量或交易数字。

### 本轮增补

- 新增 **Q．Agent 系统与智能体基础设施**：Q01 运行时/持久化执行、Q02 协议/身份/工具生态（function calling、MCP、A2A 等）、Q03 记忆/上下文/知识状态、Q04 评测/仿真/训练环境、Q05 可观测/治理/成本。
- 折入现有分组：A11 绿色数据中心与能源运营；G09 交互式开发与调试平台；J08 开放标准/互操作与评测治理；K08 遗留系统迁移与平台现代化；L10 组织文化/事故运营与值班机制；N11 算力与硬件供应链运营；O08 行业化与受监管部署；O09 技术雷达/实证方法与前沿跟踪；P05 机器人/实时边缘工程细节（ROS2/DDS、RTOS、PTP、传感器标定/回放、安全 PLC/看门狗等）。
- 岗位表新增“Agent 系统/运行时工程师”，共 22 类；术语表补 Agent 运行时/A2A/MCP/记忆/评测、交互式开发环境、行业监管/主权 AI、遗留迁移、ROS2/DDS/RTOS/PTP、PPA/液冷/PUE/碳排、算力供应链/折旧、技术雷达/证据分级/开放标准等行；阅读路径增加“Agent 系统与行业落地”。
- 简介现为 A–Q **17 组、146 个能力编号、22 类岗位**，约 4.63 万字符；未新增独立清单。


## 第十七轮边界调整：移除 Q 组 Agent 系统（2026-12-30）

用户指出 Agent 已有单独书册，质疑是否需要在 AI Infra 简介中单列 Agent 分组。结论：Agent 与 AI Infra 的关系在于承载其运行的基础设施层（推理服务、资源/调度、上下文/状态、执行沙箱、trace、权限、成本），Agent 方法/Harness/工具协议（MCP/A2A）/记忆分别由第 17/20/22/26 册主讲；因此移除 Q 组、对应岗位/术语行，并把 J05 与跨册关系收敛到基础设施边界。具体记录见 progress 第十七节。本轮没有新联网检索。


## 第十八轮最终查漏与收尾评估（2026-12-30）

用户要求最后联网评估是否还能扩充，无则结束简介。检索 GTC 2026“能源—芯片—基础设施—模型—应用”五层框架/全栈协同/每瓦 token 产出、云上 AI Infra 全链路阶段、AI factory 平台分层参考架构、AI 基础设施云原生/SRE 岗位要求（K8s、CI/CD、FinOps、AIOps/LLM 辅助运维、合规）等来源（部分为媒体/招聘/云厂商内容，仅作维度信号）。据此补了 3 处小缺口：A12 全栈协同设计与每瓦效率（tokens/瓦、tokens/焦耳、extreme co-design、内存墙）、K04 的 AI factory 平台分层（系统平台/数据-AI 工程平台/生产平台/开放生态）、L05 的 LLM/编程 Agent 辅助告警根因/变更评审/故障自愈验证；术语表补 tokens/瓦、全栈协同设计与内存墙行。随后检查未再发现影响 AI Infra 主干版图的新维度；其余多为具体产品、版本或行业细枝末节。简介阶段到此收尾，后续如需要再随书稿与版本更新。

