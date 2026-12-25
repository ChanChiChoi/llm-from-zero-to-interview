# 第 23 册第 5 章：训练效率指标研究记录

- 检索日期：2026-12-01
- 研究问题：GPU utilization、内存活动、tokens/s、step time、MFU、HFU、扩展效率与 goodput 各自测量什么；如何避免单位、FLOPs、时间窗口、重叠和 padding 口径混淆。
- 研究范围：指标定义、估算方法、官方监控/Profiler 字段及其边界、教学组织。检索了官方文档、同行评审论文和 2026 年课程材料。未读取仓库 PDF，未构建 PDF。

## 主要发现

1. NVML 的 GPU utilization 是过去采样周期内至少一个 kernel 在 GPU 上执行的时间百分比；采样周期依产品可在约 1/6 秒到 1 秒之间变化。它不表示 SM 或 Tensor Core 接近满载。NVML memory utilization 是设备全局内存发生读写的时间百分比，不是 framebuffer 已占用容量。
2. DCGM 将 SM、tensor pipe、设备内存活动、NVLink/PCIe 字节速率等作为不同 profiling 指标；其中活动量是时间窗口平均值，不能把一个值解释成计算单元占用和带宽峰值的统一百分比。指标可用性受硬件、驱动、权限与采样窗口影响。
3. PaLM 论文将 MFU 定义为观测到的 token 吞吐相对于按模型所需前向/反向 FLOPs 与系统峰值 FLOPs 得出的理论最大吞吐。其 dense decoder-only 近似为每 token 6N matmul FLOPs，不含重计算；论文也给出可加的 self-attention FLOPs。分母必须是相同精度/运算路径下的峰值，模型结构、有效 token 和测试窗口都影响结果。
4. 同一 PaLM 论文指出，HFU 常用来估算设备执行 FLOPs 与峰值之比并可包含 rematerialization，但硬件 FLOPs 总量依赖系统和实现，分析计算与硬件计数器方法也不同；额外 FLOPs可能用于省显存，却不一定提高 token 吞吐。作者因此认为 HFU 不是稳定且有意义的 LLM 训练效率比较指标，并提出 MFU。正文应保留 HFU 术语解释，但不能把 HFU 越高写成越有效。
5. Megatron-LM 论文说明 FLOPs 估算取决于 Transformer 结构、序列长度和是否把 activation recomputation 计入；“6N”只适合作为简化估算抓手，不是任意架构精确 FLOPs 公式。
6. 单步中 CPU 数据准备、kernel、通信、优化器和 checkpoint 可能异步或互相重叠。逐组件 duration 求和会重复计算；端到端 elapsed、时间线和关键路径暴露应分开。通信的跨 rank/stream 累计时长也不能直接当作墙钟通信等待。
7. 训练效率最终要回到训练正确且有进展的有效 token 和 loss。step 内 MFU 与整段 job 的 wall-clock goodput 解决不同问题；若把墙钟停顿同时纳入 MFU 的时间分母与 goodput 乘数，会重复惩罚，应声明边界。
8. PyTorch Profiler 可采集 CPU/CUDA operator/kernel 时间、输入 shape、内存和 trace；Nsight Systems 可展示系统级活动和 GPU/通信时间线。Megatron Core 2026 nightly 提供自己的 step_duration、tokens_per_sec、throughput_tflops、loss、grad_norm、skipped_iters 等指标，但其文档明确训练没有统一的 OTel metric standard，字段归属 export rank 且按 log interval 发出；不可把单一实现当行业定义。

## 来源与证据边界

### NVIDIA NVML API Reference Guide 6.20 — nvmlUtilization_t

- URL：<https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html>
- 支持：GPU utilization 与 memory utilization 的采样窗口定义、不同产品的采样周期范围。
- 边界：NVIDIA NVML 字段语义，不代表所有厂商工具同名字段完全相同；它不是计算吞吐或带宽的直接度量。

### NVIDIA DCGM Feature Overview

- URL：<https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html>
- 支持：SM、tensor activity、memory bandwidth activity、NVLink/PCIe bandwidth 等分字段定义及平均窗口语义。
- 边界：GPU/驱动支持情况与字段可用性不同；profiling counter 可能需要更高权限，不能把一个活动百分比解释为“峰值算力利用率”。

### PaLM: Scaling Language Modeling with Pathways, JMLR 2023

- URL：<https://www.jmlr.org/beta/papers/v24/22-1144.html>
- 支持：MFU 定义、6N decoder-only 近似、attention FLOPs 可选项、peak matmul throughput 计算例子；说明 HFU 的硬件 FLOPs 受实现和计数方法影响，并可能包括 rematerialization；作者认为 HFU 不适合作为一致的效率指标。
- 边界：PaLM 具体报告值只描述其模型、TPU v4、batch、throughput 和测量方式；正文仅复用方法，不把该数值当目标。

### Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM, SC 2021

- URL：<https://arxiv.org/abs/2104.04473>
- 支持：Transformer 前向/反向 FLOPs 估算、序列长度和注意力项、activation recomputation 的计算成本，以及 parallelism、microbatch 与通信对吞吐的影响。
- 边界：论文使用的架构、设备和实现是特定实验；不是所有 decoder/MoE/multimodal 模型的精确公式或当前设备性能数据。

### PyTorch Profiler recipe and API

- Recipe URL：<https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe>
- API URL：<https://docs.pytorch.org/docs/stable/profiler.html>
- 支持：CPU、CUDA activity，operator/kernel 时间、shape、memory 与 trace 功能；当前 recipe 标示 2026-07 更新，stable profiler API 标示 2026-09 更新。
- 边界：观察 API 的能力不等同于自动根因分析；trace 采样范围、warmup、CUPTI 可用性和 profiler 开销会影响结果。

### NVIDIA Nsight Systems User Guide

- URL：<https://docs.nvidia.com/nsight-systems/UserGuide/index.html>
- 支持：系统级时间线、CUDA/CPU/GPU 活动和 GPU Metrics；GPU IO throughput 可包括 PCIe、NVLink、GPU memory bandwidth，活动数据需和时间线一起解释。
- 边界：支持平台、权限、指标集与进程归因能力因设备/版本不同；采集本身不是训练质量判断。

### NVIDIA Megatron Core Metrics (Nightly documentation)

- URL：<https://docs.nvidia.com/megatron/metrics>
- 支持：当前实现的 step duration、tokens/s、TFLOP/s/GPU、loss、grad norm、skipped iterations 和 memory 指标示例；指标按 log interval 发布，并在 export rank 导出。
- 边界：文档指向 nightly 版本，版本会更新；Megatron 明确这是项目级命名空间，不是行业标准。

### NVIDIA Megatron Core — Communication Optimization

- URL：<https://docs.nvidia.com/megatron/moe>
- 支持：训练通信可与计算重叠，通信阶段/CPU gaps 等需通过 profiling 识别后针对性优化。
- 边界：产品栈特定功能和配置示例，不推广为任意模型/框架可用的参数。

### UC Berkeley Scalable AI, Fall 2026

- 课程主页：<https://scalable-ai.eecs.berkeley.edu/F2026/>
- Lecture 8：<https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture8.pdf>
- 支持：把 MFU、指定训练精度下的每卡峰值 FLOPs、每 token FLOPs、集群 GPU 数与训练期间墙钟 goodput 组合，解释 tokens/day 与 job wall-clock progress；指出数据加载等待、checkpoint、evaluation、失败重启和调度会损失 wall-clock progress。
- 边界：课程材料提供教学组织与量纲关系，goodput 的具体定义仍需由训练系统明确；不作为某项运行性能测量。

## 对章节修订的影响

- 将 GPU utilization 从“GPU 忙碌程度”细化为具体工具字段的采样语义，并将它与 SM 活跃、memory bandwidth、显存占用和 MFU 分开。
- 删除简单地把 dataloader、H2D、forward、backward、communication、checkpoint 等时间相加的公式，改用统一墙钟窗口与 timeline critical path。
- MFU 使用带模型 FLOPs/token、有效 tokens/s、GPU 数和相同精度 peak 的公式，且将 6N 明确为简化假设。
- HFU 改为方法相关、不可单独排名的术语说明；不再声称更高 HFU 代表更好训练效率。
- 将 scaling efficiency 分成固定总工作量和固定每卡工作量的口径；通信 ratio 只用关键路径暴露，不能加总重叠阶段。
- 删除虚构审计评分、硬门槛与大段 toy Python demo，改为指标选择表、可复现的测量记录、假设案例和练习。

## 2026-12-08 正文精修补充核验

本轮重新核对正文涉及的指标定义、采样边界和工程观测方式。下列资料用于复核第 5 章讲解，不代表在本地集群运行过测量。

1. [NVML API Reference Guide 6.20 — `nvmlUtilization_t`](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html) 将 GPU utilization 定义为采样窗口内至少有一个 kernel 执行的时间比例；采样周期随产品不同，文档范围约为 1/6 秒至 1 秒。memory utilization 描述设备全局内存读写活动时间，不是已分配显存容量。该语义只适用于对应 NVML 字段。
2. [NVIDIA DCGM Feature Overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html) 将 SM、Tensor、DRAM、PCIe 和 NVLink 等活动作为不同字段；活动值是窗口测量而非通用的峰值算力百分比，SM active 也可能包含等待内存的 warp。字段可用性与工具、硬件、驱动和权限有关。
3. [PaLM, JMLR 2023](https://www.jmlr.org/papers/volume24/22-1144/22-1144.pdf) 复核了 MFU 的有效模型 FLOPs 与硬件峰值关系、dense decoder-only 的约 $6N$ matmul FLOPs/token 近似及其不含 self-attention 项的边界。论文认为 HFU 会受到重计算和实现/计数方法影响，不能作为跨系统统一排名。
4. [UC Berkeley Scalable AI Fall 2026 Lecture 8](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture8.pdf) 用训练运行时的 goodput 解释有效 tokens/day 与墙钟停顿的关系，列举数据等待、评估、checkpoint、失败恢复与调度等损耗。各系统必须明确 training time 的口径；若吞吐已经按完整 wall-clock 窗口计算，不应再次乘 goodput。
5. [PyTorch Profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)、[Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) 和 [Megatron Core metrics](https://docs.nvidia.com/megatron/metrics) 核验了当前工具可见的 operator/kernel、CPU/GPU timeline 和项目指标字段。工具视图不自动等于根因；Megatron 字段是具体项目的日志口径，不是行业标准。

边界：公式结果依赖模型结构、精度、有效 token 规则、峰值规格和测量窗口。本轮没有获取目标集群 trace、计数器或 benchmark 结果；章节中的训练面板和故障过程是用于教学的假设情境。
