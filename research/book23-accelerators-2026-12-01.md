# 第二十三册：GPU、NPU、TPU 与加速器选型证据

## 研究问题与范围

- 研究日期：2026-12-01。
- 问题：如何在不依赖某一代硬件规格的前提下解释 GPU、NPU、TPU 和 AI ASIC 的概念层级，以及计算、内存、互联和软件栈如何共同影响工作负载。
- 范围：GPU 编程/执行模型、TPU 系统架构、NPU 命名实例、GPU 软件栈与 Roofline 分析、训练状态内存组成。此记录支撑第3章基础介绍，不替代第4章显存/互联专题、第5章训练效率指标或后续硬件容量规划研究。
- 检索入口：NVIDIA CUDA Programming Guide、Google Cloud TPU architecture、Intel AI hardware、AMD ROCm、NVIDIA Nsight Compute、PyTorch/Hugging Face training memory documentation、Berkeley/Stanford GPU course materials。

## 主要发现与边界

1. **GPU 编程模型不等于所有 GPU 的物理实现细节。** [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)以 CPU host 与 GPU device 的异构编程模型说明 kernel、thread、block、grid 和 SM；文档同时指出物理布局会随架构变化。适合解释 NVIDIA CUDA GPU 的编程抽象，不应把 SM、warp 等名称当成所有厂商的通用硬件分类。
2. **TPU 是 Google 的特定产品家族与系统架构。** [Cloud TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)说明 TPU 是 Google 设计的机器学习 ASIC，包含 MXU 等矩阵运算单元，并将 HBM、slice、ICI、topology 和数据中心互联纳入系统。该在线页面覆盖多个代际，具体单芯片单元数和带宽依代际变化；基础章只用稳定概念，不抄单代参数。
3. **NPU 是厂商产品语境中的标签。** [Intel AI hardware](https://www.intel.com/content/www/us/en/learn/ai-hardware.html)以 Intel Core Ultra 平台为例，将 CPU、GPU 和 NPU 描述为不同 AI 工作单元。该例说明一种集成式 NPU 产品语境，但不足以定义所有厂商 NPU 的架构、能效、产品边界或软件兼容性。
4. **软件栈是加速器可用性的组成部分。** [ROCm 10.2.0 文档](https://rocm.docs.amd.com/en/latest/about/what-is-rocm.html)将 ROCm 描述为 AMD GPU 加速计算的软件栈，包含 runtime、compiler、性能/系统工具和优化库；[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)描述 NVIDIA 的并行编程模型及相应软件接口。软件支持随硬件、框架版本与算子变化，不能仅凭芯片峰值判断迁移成本。
5. **计算峰值和数据供给共同约束 kernel 表现。** [Nsight Compute Profiling Guide 的 Roofline 说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)用 peak performance、memory bandwidth 和 arithmetic intensity 描述计算上限与带宽上限，并提供已测 kernel 的 achieved value。Roofline 是分析特定 kernel 的简化模型，不自动预测端到端训练或服务性能；dtype、缓存层级、测量方法和实际算子路径会影响结果。
6. **训练显存不等于权重显存。** [PyTorch optimizer memory tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)展示 forward/backward 中 activation 与梯度、optimizer state 的分配过程；[Transformers model memory anatomy](https://huggingface.co/docs/transformers/main/model_memory_anatomy)按权重、optimizer state、梯度、activations 组织训练内存讨论。具体 bytes/parameter 会依精度、优化器、并行和激活策略而变，本章不使用单一常数作为容量承诺。
7. **教学组织可从任务与性能上限出发。** [Berkeley Scalable AI Lecture 2 (Spring 2026)](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf)以硬件 ceiling、Roofline 和 transformer bottleneck 组织性能理解；[Stanford CS336 GPU lecture](https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)将 GPU 架构、内存层次和 Roofline 纳入模型性能课程。它们用于选择教学顺序，不证明某种编排已在本书读者中验证有效。

## 正文可支持的判断

- GPU、NPU、TPU 和 AI ASIC 处在不同抽象层级，不能当作完全互斥、定义统一的产品类别；TPU 是 Google 特定家族，NPU 标签依厂商与产品语境。
- 选型至少要对齐 workload、计算精度与吞吐、设备内存、数据带宽、芯片间通信、软件支持、供给/成本和运维约束。
- 对某个 kernel 而言，Roofline 可帮助判断计算与内存带宽上限；它不是模型系统实际 performance 的保证。
- 训练与推理的状态、内存和通信模式不同。训练通常还需要处理反向传播状态和优化器状态；推理则需关注权重、KV cache、并发与延迟目标。具体占比依模型和实现而定。
- 估算和选型应依硬件 generation、精度、并行方式、框架版本和目标工作负载验证，不能把峰值参数直接换算成端到端收益。

## 未验证或不可外推

- 本轮未在任何 GPU、NPU 或 TPU 上运行 microbenchmark、模型训练或推理，不报告实测性能。
- 未建立云租用与自建集群的总拥有成本模型；实际选择需基于本地需求、资源可得性、利用率、合规和运维成本核算。
- 未形成完整的厂商间 NPU/ASIC 分类；正文须避免把单一厂商的产品说明推广为行业通则。
- 具体算力、显存、带宽、精度和互联参数会随 generation 与配置变化；如后续章节需要数值，必须固定型号、精度、版本和来源。

## 来源索引

| 来源 | 作者/机构与版本 | 阅读位置 | 用途与边界 |
| --- | --- | --- | --- |
| [CUDA Programming Guide: Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) | NVIDIA；CUDA Programming Guide Release 13.2，访问于 2026-12-01 | Heterogeneous Systems / GPU Hardware Model | NVIDIA CUDA host/device、kernel 与 GPU 抽象；不外推为所有 GPU 的物理结构 |
| [TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) | Google Cloud；在线系统架构文档，访问于 2026-12-01 | How TPUs work / TPU system architecture | TPU ASIC、MXU、HBM、slice、ICI、topology；数值按代际变化 |
| [Artificial Intelligence Hardware](https://www.intel.com/content/www/us/en/learn/ai-hardware.html) | Intel；在线说明页，访问于 2026-12-01 | CPU/GPU/NPU overview | Intel 平台 NPU 的产品语境示例；不是通用 NPU 定义 |
| [What is ROCm?](https://rocm.docs.amd.com/en/latest/about/what-is-rocm.html) | AMD ROCm 10.2.0 文档 | Overview / ROCm Core SDK | AMD GPU 软件栈组件；兼容范围随版本变化 |
| [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | NVIDIA；在线 profiler 文档，访问于 2026-12-01 | Roofline Charts | Roofline 概念、kernel achieved value 与分析边界 |
| [Optimizer step in backward pass](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html) | PyTorch Tutorials 2.15.0+cu132 | Memory allocation across forward, backward and optimizer | 训练期间 activation、gradient、optimizer state 的分配示例；具体使用随模型/策略变化 |
| [Model memory anatomy](https://huggingface.co/docs/transformers/main/model_memory_anatomy) | Hugging Face Transformers；main 文档，访问于 2026-12-01 | Training and inference memory categories | 权重、梯度、优化器状态与 activations 的概念分解；数值依配置 |
| [All About Performance, Lecture 2](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf) | UC Berkeley Scalable AI course staff；Spring 2026 | Learning goals / Roofline | 计算/带宽 ceiling 的教学组织样本；不证明普遍教学效果 |
| [What makes ML workloads fast?, Lecture 5](https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf) | Stanford CS336 course staff；Spring 2025 | GPU and Roofline slides | 模型性能课程的硬件组织样本；非厂商性能承诺 |

## 2026-12-08 正文精修补充核验

本轮围绕“一个团队如何为微调与在线推理选型”复核技术事实、解释材料和基准方法。正文采用明确标为教学设定的客服助手任务，不报告该任务的实测性能或成本。

1. **编程抽象和产品名称仍需限定到具体来源。** [CUDA Programming Guide 的编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)继续说明 host/device、kernel、SM 与 thread block 等 CUDA 抽象，并指出真实硬件布局会随架构变化。[Google Cloud TPU 架构文档](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)覆盖不同 TPU 代际的 TensorCore/MXU 等组成；代际参数不能互换。[Intel AI hardware](https://www.intel.com/content/www/us/en/learn/ai-hardware.html)用于举 Intel 产品中的 NPU 例子，不足以定义全行业 NPU。
2. **软件栈需作为可运行性检查的一部分。** [AMD ROCm 10.2.0 文档](https://rocm.docs.amd.com/en/latest/about/what-is-rocm.html)仍把 ROCm 描述为包含 runtime、compiler、工具与优化库的 AMD GPU 软件栈；本章以此与 CUDA 作为厂商栈示例，不推断两者兼容性或迁移成本。具体判断须锁定设备与软件版本。
3. **Roofline 只支撑 kernel 级分析。** [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)定义 Roofline 的 peak performance、memory bandwidth、arithmetic intensity 与 achieved value；当前 [Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/)建议从最小但具代表性的 workload 开始，避免孤立解释单一指标，及时重测并以绝对 kernel duration 核验优化。Profiler 收集配置也可能影响测量，因此不能把 profiler 图当端到端服务结论。
4. **训练显存由多类状态共同构成，比例依配置变化。** 当前 [Hugging Face GPU memory usage](https://huggingface.co/docs/transformers/main/model_memory_anatomy)将训练内存分为权重、optimizer states、gradients、activations、临时 tensor 和额外开销，并明确指出 batch/sequence 长度等会改变激活占用。该链接当前指向 main 文档，页面提示该版本需要源码安装，并列出 v5.27.0 为稳定版；正文只采用状态类别与配置相关性，不把页面示例的 bytes/parameter 推广为普适值。[PyTorch optimizer memory tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)提供另一种实现层面的内存追踪示例。
5. **真实性能评估必须固定任务、输入和计时边界。** [PyTorch Benchmark 教程](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html)当前文档为 PyTorch 2.15.0+cu132，指出简单计时若不等待 CUDA 完成，可能只测到 kernel launch；warmup、设备同步、重复测量与统计方式会影响结果。[MLPerf Inference: Datacenter](https://mlcommons.org/benchmarks/inference-datacenter/)当前页面列出按标准负载生成器、请求情景、指标、模型/数据集/质量目标组织的比较，并公开软件、系统和加速器信息。它提供受控 benchmark 的设计参照，不能替代目标服务的请求分布与 SLO 测量。
6. **教学组织样本。** [Stanford CS336 Spring 2025 GPU lecture](https://cs336.stanford.edu/spring2025-lectures/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)先讲硬件/内存层次，再引入 Roofline 与 GPU 工作负载表现，作为“先建图景、后看上限”的课程组织样本；它不证明该组织对所有读者的学习效果。

### 本轮新增与收窄的正文判断

- 将加速器选型组织成 workload → 可运行性/容量 → 局部瓶颈 → 代表性端到端评估 → 运营核算的工程路径。
- 将训练与在线推理作为两个独立 workload 评估；不以其中一类的表现代表另一类。
- Roofline 式中计算上限、内存带宽与算术强度的单位相容；该式只作指定 kernel 与内存边界的简化上限，不预测模型或服务性能。
- 基准对比应固定模型、输入、精度、软件、拓扑、请求模式、质量和测量边界。公开 benchmark 的结果范围由其规定情景限定。
- 本轮未运行 GPU/NPU/TPU 微基准或模型任务；未计算云租用和自建硬件的 TCO；未验证该教学情境的设备配置与性能数字。
