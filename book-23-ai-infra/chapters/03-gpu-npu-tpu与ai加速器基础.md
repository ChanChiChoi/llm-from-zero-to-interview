# 第 3 章 GPU、NPU、TPU 与 AI 加速器基础

大模型的矩阵计算常由加速器执行，但“买一张算力更高的卡”并不能自动缩短训练或推理时间。程序能否映射到设备，数据能否及时供给，设备间能否交换状态，现有软件能否支持模型，都会影响最终结果。

本章建立一个不依赖单代产品规格的判断框架：先看工作负载，再看计算、内存、互联和软件栈，最后用匹配的基准测量验证。目标是知道该比较什么，不是背一份芯片型号表。

## 3.0 本讲范围与资料

本章讨论加速器的基本概念和选型维度，不给厂商产品排名，不计算某种设备对任意模型的加速比。GPU、TPU、NPU 等产品的架构、精度、容量和软件支持会随代际与配置变化；如需要具体规格，必须固定型号、精度和资料版本。

[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) 用 CPU host 与 GPU device 的编程模型解释计算任务如何启动并行 kernel；[Cloud TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) 描述 Google TPU 的矩阵单元、HBM 和片间互联；[AMD ROCm 文档](https://rocm.docs.amd.com/en/latest/about/what-is-rocm.html) 和 [NVIDIA CUDA 文档](https://docs.nvidia.com/cuda/cuda-programming-guide/)可用于观察不同厂商的软件栈。它们说明的是各自产品和接口，不是所有加速器的统一实现。

## 3.1 从模型工作负载看加速器

Transformer 中有大量矩阵乘法、向量计算和数据搬运。例如注意力和 MLP 使用矩阵运算，激活函数与归一化也需要读取、变换和写回张量。加速器的作用是让适合并行的计算在专用硬件上执行，同时减少计算等待数据的时间。

在 CUDA 的编程模型里，CPU 是 host，GPU 是 device：host 代码准备数据、启动设备计算并协调结果，device kernel 由许多线程并行执行。这个模型能帮助读者理解“CPU 负责发起和协调，GPU 承担适合并行的工作”，但实际系统也会将更多计算和调度逻辑放到设备侧；不同架构的物理组织不完全相同。[CUDA Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

因此，比较加速器之前先描述任务：是大规模训练、微调、在线生成、离线批量推理、embedding，还是端侧模型？模型结构、精度、批量、上下文长度和并行方式不同，瓶颈也可能不同。

## 3.2 GPU、NPU、TPU 与 ASIC 代表不同层级的名称

这些名称不是严格互斥、定义统一的四种产品。

| 名称 | 可以怎样理解 | 要避免的误解 |
| --- | --- | --- |
| GPU | 可编程并行处理器类别；厂商和代际会提供不同计算单元、内存与互联 | NVIDIA 的 SM、warp 等术语属于 CUDA/GPU 架构语境，不是所有 GPU 的通用物理结构 |
| NPU | 厂商使用的 Neural Processing Unit 产品标签；具体产品可能是集成式单元或其他形态 | 仅凭 NPU 名称无法确定架构、精度、性能、产品边界或软件接口 |
| TPU | Google 的 Tensor Processing Unit 产品家族，面向机器学习工作负载；官方系统文档描述 MXU、HBM、ICI、slice 和 topology 等组成 | TPU 是具体产品家族名称，不是所有张量处理器的通用类别 |
| ASIC | Application-Specific Integrated Circuit，描述按特定用途设计的芯片实现方式 | ASIC 与 GPU/TPU/NPU 不总是互斥类别；TPU 本身就是 Google 的 ML ASIC |

例如，Google 的 TPU 文档将 TPU 描述为机器学习 ASIC，并说明系统会组合矩阵乘法单元、向量/标量单元、HBM 和 ICI；不同 TPU 代际的单元数和拓扑并不相同。[Google Cloud TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm)

NPU 的含义要回到具体厂商和产品语境。Intel 对 Core Ultra 平台的介绍把 CPU、GPU 和 NPU 描述为协同处理 AI 工作的组件；这是该平台的产品解释，不能推广为所有 NPU 的通用设计。[Intel: AI hardware](https://www.intel.com/content/www/us/en/learn/ai-hardware.html)

## 3.3 决定可用性能的硬件与软件维度

选型时至少需要同时看以下维度：

| 维度 | 要问的问题 | 为什么重要 |
| --- | --- | --- |
| 计算能力 | 在目标精度和算子下，理论峰值是多少？模型主要计算能否映射到设备？ | 峰值受精度、指令路径和矩阵形状影响，不等于应用实测速度 |
| 设备内存容量 | 权重、临时张量、训练状态或推理 cache 能否容纳？ | 放不下会限制模型规模、批量或上下文长度，或需要分片、卸载等额外策略 |
| 内存带宽与数据复用 | 计算单元能否及时获得数据？数据是否能在片上复用？ | 计算速度再高，如果数据供给不足，算力也可能闲置 |
| 设备间互联 | 多卡间的通信拓扑、带宽和通信软件是否匹配并行方案？ | 张量/流水线并行和分布式训练会跨设备传递状态；拓扑影响通信成本 |
| 精度与数值能力 | 目标 dtype 是否由硬件和软件支持？数值误差能否满足任务要求？ | 精度会影响吞吐、显存占用和数值行为，需要结合具体模型验证 |
| 软件栈 | 框架、编译器、算子库、通信库和 profiler 是否支持需要的路径？ | 不支持的算子或调试能力会增加迁移、开发和维护成本 |
| 供给与运营 | 设备能否按计划取得？成本、功耗、合规和团队维护能力如何？ | 选型要落到长期运行和故障处理，而非只看单芯片参数 |

CUDA 是 NVIDIA 的并行计算平台和编程模型；ROCm 是 AMD 面向 GPU 加速计算的软件栈，包含运行时、编译器、工具和优化库。[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)、[AMD ROCm: What is ROCm?](https://rocm.docs.amd.com/en/latest/about/what-is-rocm.html) 因此，迁移到另一种加速器时要核对的不只是模型代码能否导入，还包括实际算子、编译器、collective communication、性能分析和故障排查路径。

## 3.4 用 Roofline 理解计算与带宽上限

峰值算力只描述计算单元在特定条件下的上限。一个 kernel 还要从内存层级取得数据。Roofline 模型把计算上限、内存带宽和 arithmetic intensity（算术强度）放在一起，用来初步判断一个 kernel 更接近计算受限还是数据带宽受限。

```math
P_{\mathrm{attainable}} \leq \min\left(P_{\mathrm{peak}},\ I \times B_{\mathrm{mem}}\right)
```

其中：

- $P_{\mathrm{peak}}$ 是所选精度和计算路径下的峰值，单位为 FLOP/s。
- $I$ 是算术强度，即每搬运 1 byte 数据对应的运算量，单位为 FLOP/byte。
- $B_{\mathrm{mem}}$ 是指定内存边界的带宽，单位为 byte/s。
- $P_{\mathrm{attainable}}$ 是该简化模型给出的性能上限，不是实际模型性能保证。

如果算术强度低，数据带宽可能成为限制；如果足够高，计算峰值才可能成为主要限制。NVIDIA Nsight Compute 的 Roofline 资料也强调，应将已测 kernel 的 achieved value 与相应计算、带宽边界对照；分析需选择匹配的操作类型和内存层级。[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

Roofline 只分析特定 kernel 和指定测量条件。它不会自动包括模型运行时调度、多个 kernel 之间的开销、跨机通信、数据读取、编译器行为或请求排队。要判断整个训练或推理系统，仍需对目标 workload 进行端到端测量。

## 3.5 训练与推理的资源画像不同

| 观察点 | 训练 | 推理 |
| --- | --- | --- |
| 主要执行 | 前向计算、反向传播、梯度处理和参数更新 | 处理输入并生成输出；自回归生成还需重复执行 decode |
| 内存状态 | 权重之外还可能保存梯度、优化器状态和反向传播需要的 activations | 权重、请求状态及生成期间的 KV cache 等；具体实现可不同 |
| 通信与 I/O | 分布式训练需要同步或传递模型状态，也需要数据供给和 checkpoint | 多卡模型需要按并行方案通信；在线服务还受到请求流量、排队和输出节奏影响 |
| 常见目标 | 训练时间、有效吞吐、扩展效率、作业稳定性 | 首 token 延迟、输出速度、并发、持续吞吐和单位服务成本 |

训练显存不等于权重显存。PyTorch 的内存优化教程展示了 forward/backward 中 activation、gradient 和 optimizer state 的分配；Hugging Face 的模型内存说明也把这些状态与推理所需内容分开讨论。实际占用依优化器、精度、激活保存策略、并行方式和框架实现变化，不能用单个“每参数字节数”代替完整估算。[PyTorch optimizer memory tutorial](https://docs.pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)、[Hugging Face model memory anatomy](https://huggingface.co/docs/transformers/main/model_memory_anatomy)

推理同样不能只看峰值算力。长上下文、多并发可能增加 KV cache 和数据移动；prefill 与 decode 也可能呈现不同的计算特征。具体限制需要结合第4章的显存与互联知识、第5章的效率指标，以及目标模型的实测结果判断。

## 3.6 做一个可验证的加速器选型

一份有用的评估计划可以按下面顺序组织：

1. **描述 workload**：模型结构、参数规模、输入/输出长度、批量或并发、训练阶段或推理模式。
2. **固定运行条件**：硬件型号和代际、精度、框架与驱动版本、软件库、拓扑、并行方案和数据类型。
3. **先做容量与兼容性检查**：权重、训练状态或 cache 是否能容纳；需要的算子、通信和模型变体是否可运行。
4. **按目标逐层测量**：用 kernel microbenchmark 观察局部算力/带宽，再用代表性训练或推理 workload 评估端到端结果。
5. **记录运营约束**：设备可得性、成本、功耗、数据合规、维护能力和迁移/回退方案。

比较云上资源与自建集群时，也要使用团队自己的负载、利用率、可得性和运维成本进行核算。本章不设统一的盈亏阈值。

一张选型表至少应包含：任务与目标、设备规格来源、软件兼容状态、测量方法、实测结果、失败条件和负责人。没有固定运行条件的性能数字不能直接用于横向结论。

## 3.7 面试问题与练习

### 问题一：为什么不能只按峰值 TFLOPS 选择加速器？

回答应说明峰值依赖精度与计算路径，还要核对内存容量、带宽、设备互联、软件支持和实际 workload。最后指出需要在匹配配置下测量，而不是从峰值直接推导真实速度。

### 问题二：怎样初步判断一个算子受计算还是内存限制？

可以先根据操作量和数据搬运量估算算术强度，再用 Roofline 对照对应精度下的计算上限和带宽上限。随后用 profiler 的实测结果验证；Roofline 的判断只针对该 kernel 和测量边界。

### 问题三：GPU、NPU、TPU 可以怎么比较？

先确认这些名字代表的层级不同：GPU 是处理器类别，NPU 依厂商语境而定，TPU 是 Google 的产品家族，ASIC 是实现方式。再把 workload、软件栈、内存、互联、成本和运维条件放到同一张表里比较。

### 练习一：为训练任务设计选型表

选择一个模型训练任务，列出精度、单机或多机拓扑、显存需求、通信方案、框架和算子支持、检查点 I/O、性能目标与测量方法。将纸面规格和实测结果分开记录。

### 练习二：解释推理服务吞吐不高

假设设备峰值算力很高，但服务结果不理想。至少提出计算路径、内存带宽、KV cache、batching、请求排队、通信和 runtime 等假设，并为每个假设列出需要的测量证据。

### 练习三：比较云上与自建资源

根据指定的使用量、资源可得性、合规要求和运维人力列出总成本项目。说明还缺哪些数据才能做决定，不要只按小时单价作结论。

## 3.8 本章小结

1. AI 加速器面向适合并行的计算，但数据搬运、内存和软件支持共同决定实际可用性能。
2. GPU、NPU、TPU 和 ASIC 不是四个完全互斥、定义统一的类别；需要回到具体产品、架构和软件接口。
3. 计算峰值、内存容量/带宽、互联、精度、软件栈和运营成本都应结合 workload 评估。
4. Roofline 可用来理解特定 kernel 的计算/带宽上限，不能代替端到端基准。
5. 训练与推理占用不同状态、执行不同工作，硬件选型要按目标任务和实测条件进行。

下一章继续讨论设备内存与互联路径，解释 HBM、PCIe、NVLink、NVSwitch 等如何影响数据移动。
