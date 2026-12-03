# 第 5 章 GPU 利用率、MFU、HFU 与训练效率指标

训练平台要回答的不只是“GPU 忙不忙”，还要知道训练是否按预期推进、硬件活动是否转化成有效模型计算、停顿发生在哪里，以及不同规模下的吞吐变化是否值得付出更多资源。单项指标只能回答其中一个问题，必须和工作负载、统计窗口、模型质量一起解释。

## 5.0 本章范围与资料

本章讨论训练效率的测量口径，不设通用 MFU 目标或 GPU 利用率门槛。GPU 利用率、显存活动、SM 活动、MFU、HFU 和 wall-clock goodput 不是同一个量；监控字段会随硬件、驱动、工具版本、采样窗口和统计层级变化。

[NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)定义了该工具 GPU 与 memory utilization 字段的采样含义；[NVIDIA DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)列出 SM、Tensor Core、设备内存、NVLink 与 PCIe 等不同 profiling 指标。[PaLM 论文](https://www.jmlr.org/beta/papers/v24/22-1144.html)给出 MFU 定义，并解释 HFU 的局限；[PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe)和 [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)展示如何观察 CPU、GPU、kernel 与系统活动。以上是特定工具或论文的口径，实际报告应标明版本和测量方法。

## 5.1 先区分训练结果、有效计算与设备活动

| 问题 | 可观察的量 | 它不能单独证明什么 |
| --- | --- | --- |
| 训练是否有进展且结果正确？ | 有效训练 token、loss/验证指标、跳过的 optimizer step、训练稳定性 | GPU 忙不代表 loss 正常或模型确实在学习 |
| 训练每单位时间推进多快？ | tokens/s、每小时或每天处理的有效 token、完整训练时间 | 吞吐数字不说明模型质量、token 口径或资源成本 |
| 计算有多少对应模型需要的运算？ | MFU 及其 FLOPs/token 和硬件峰值来源 | MFU 不是 GPU 硬件计数器，也不是训练质量指标 |
| 设备当前在做什么？ | GPU/kernel 活动、SM/Tensor Core 活动、显存读写、PCIe/NVLink 流量 | 设备活动不能直接指出等待原因或端到端瓶颈 |
| 多卡扩展是否合算？ | strong/weak scaling 效率、rank 时间分布、通信关键路径 | 单卡和多卡吞吐只有在工作量和配置口径明确时才可比较 |

分析时先声明要回答哪一行的问题，再选相应指标。把所有数字合成一个“训练效率分数”会丢失指标之间的差异，也容易让人误把设备活动当成训练进展。

## 5.2 GPU 利用率具体测量什么

以 NVIDIA NVML 为例，GPU utilization 表示采样周期中有一个或多个 kernel 在 GPU 上执行的时间比例。NVML 说明采样周期会依产品在约 1/6 秒到 1 秒之间变化。[NVML API Reference](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)

这个百分比不能解释为 SM 或 Tensor Core 达到了同等比例的计算能力。一个 kernel 可能只使用部分计算单元，或以较低效率运行；采样窗口也可能把短时空档平均掉。因此，较高的 GPU utilization 说明采样窗口内有 kernel 在执行，不等于这些 kernel 快、有效或接近硬件峰值。

还要区分以下几个常被混为一谈的字段：

| 指标 | 典型含义 | 容易产生的误读 |
| --- | --- | --- |
| GPU utilization | 采样周期内至少一个 kernel 执行的时间比例 | 把它当成 SM/计算吞吐达到峰值的比例 |
| Memory utilization（NVML） | 采样周期内设备全局内存发生读写的时间比例 | 把它当成已使用显存容量比例 |
| Memory used / framebuffer used | 当前已分配或占用的设备内存容量 | 把容量占用当成显存带宽利用率 |
| SM / Tensor activity（DCGM） | 指定时间窗口内相关计算管线的活动计数或比例 | 不注明管线、设备和统计窗口就横向比较百分比 |
| Device memory bandwidth activity（DCGM） | 设备内存读写活动的 profiling 指标 | 仅凭该值就推断 kernel 的端到端性能 |

DCGM 将 SM 活动、Tensor Core 活动和 DRAM 活动分别列出，且说明这些值是某段时间内的平均量。[DCGM Feature Overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html) 因而，“GPU 利用率 90%”只是一条线索。要了解设备在忙什么，需对照具体活动指标和时间线。

## 5.3 tokens/s、step time 与 wall-clock goodput

对一个明确的测量窗口，训练吞吐可写成：

```math
Q_{\mathrm{tokens}}=\frac{N_{\mathrm{valid}}}{T_{\mathrm{wall}}}
```

其中，$N_{\mathrm{valid}}$ 是该窗口实际参与训练目标的 token 数，$T_{\mathrm{wall}}$ 是同一边界内的墙钟时间。报告时需注明统计的是全局还是单卡吞吐、是否扣除 padding token、是否包括 warmup、数据等待、评估和 checkpoint。部分系统统计被执行的 token 位置，另一些按非 padding token 统计；没有 token 口径的 tokens/s 不适合直接比较。

step time 可用指定窗口的墙钟耗时除以完成的训练步数估算，但要说明窗口从何时开始、何时结束、是否包含启动和同步。数据预取、通信计算重叠、异步 checkpoint 等会让不同阶段同时发生，组件耗时不能不加区分地相加：

```mermaid
sequenceDiagram
    participant H as 主机
    participant G as GPU
    participant C as 通信
    participant S as 存储
    par 数据预取
        H->>H: 准备下一批数据
    and GPU 计算
        G->>G: 前向与反向计算
    and 梯度通信
        G->>C: 交换梯度或分片
    end
    par 后台保存
        G->>S: checkpoint 异步写出
    and 后续训练
        G->>G: 继续执行后续计算
    end
```

图只表示时间阶段可能重叠，不是特定任务的实测结果。要找端到端耗时，应测量完整训练窗口；要找停顿位置，则在 profiler 时间线上找关键路径和等待区间。不能把每个 rank、每个 stream 或后台任务的 duration 简单求和，因为它们可能并行。

还可以把 step 内效率和整段作业的有效进展分开。若 $Q_{\mathrm{active}}$ 是训练正在推进时测得的吞吐，且 $g$ 是 wall-clock 中实际用于推进训练的比例，可粗略写成：

```math
Q_{\mathrm{wall}} \approx g \times Q_{\mathrm{active}}
```

课程资料常把 $g$ 称为 goodput，用来表示数据等待、checkpoint、评估、失败重启或调度等对墙钟时间的影响。[UC Berkeley Scalable AI Fall 2026](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture8.pdf)采用了这类分解。各系统需明确“训练推进时间”的边界；如果 tokens/s 已按包含这些停顿的完整墙钟窗口计算，就不要再乘一次 goodput。

## 5.4 MFU：估算模型有效 FLOPs 相对硬件峰值

MFU（Model FLOPs Utilization）衡量实测 token 吞吐对应的模型有效 FLOPs，相对于同一组加速器理论峰值 FLOPs 的比例。对于集群级吞吐，可写成：

```math
\mathrm{MFU} =
\frac{Q_{\mathrm{tokens}}\times F_{\mathrm{model/token}}}
{G\times P_{\mathrm{peak}}}
```

- $Q_{\mathrm{tokens}}$：明确窗口内的全局训练 token/s。
- $F_{\mathrm{model/token}}$：模型完成一个有效 token 的前向与反向所需 FLOPs 估算。
- $G$：参与统计的加速器数量。
- $P_{\mathrm{peak}}$：每个加速器在所选精度和计算路径下的峰值 FLOPs/s。

PaLM 论文对 dense decoder-only Transformer 给出约 $6N$ matmul FLOPs/token 的简化估算，其中 $N$ 是参数量；论文也说明可以增加随层数、头数、head dimension 和序列长度变化的 self-attention FLOPs 项。[PaLM Appendix B](https://www.jmlr.org/beta/papers/v24/22-1144.html) 因此 $6N$ 是量级近似，不是所有 Transformer、MoE、稀疏或多模态模型的精确公式。应说明模型结构、attention 是否计入、有效 token 如何计数、是否排除重计算，以及峰值规格对应的 precision 和 operation type。

MFU 是由公式和吞吐估算出来的指标，不是“GPU 上直接读到的 FLOPs 百分比”。如果 FLOPs/token、dtype 峰值、GPU 数或时间窗口不一致，结果就不可比。MFU 高不证明 loss 正常；MFU 低也不能单独指出原因。检查异常值时先核对单位、token 计数、模型 FLOPs 和峰值来源，而不是套用统一门槛。

## 5.5 HFU：术语、估算方式与可比性限制

HFU（Hardware FLOPs Utilization）在一些论文里表示硬件实际执行的 FLOPs 相对理论峰值的比例。若采用这种约定，可写作：

```math
\mathrm{HFU} =
\frac{Q_{\mathrm{tokens}}\times F_{\mathrm{executed/token}}}
{G\times P_{\mathrm{peak}}}
```

此处 $F_{\mathrm{executed/token}}$ 可能包含 activation rematerialization（为节省显存而重算前向激活）等实现额外运算。它可以通过解析估算或硬件计数器得到；这两种方法的边界也可能不同。

PaLM 作者指出，硬件实际执行多少 FLOPs 会随模型实现、编译器和计数方法变化；重计算会增加硬件 FLOPs，却不保证训练吞吐更高。因此论文认为 HFU 不适合作为一致的 LLM 训练效率比较指标，并以不计重计算的 MFU 作为更便于跨系统比较的口径。[PaLM Section 4.1](https://www.jmlr.org/beta/papers/v24/22-1144.html)

所以读到 HFU 数字时，先问分子由什么得到、是否包括重计算、使用分析还是硬件计数、分母采用哪种精度的峰值。高 HFU 可能表示设备执行了更多运算，并不自动意味着训练更快或更有效；优化目标应回到有效 token 吞吐、训练质量和总墙钟时间。

## 5.6 多卡扩展效率与通信暴露

扩展效率必须先说明工作量怎样随 GPU 数变化：

- **Strong scaling：**固定总模型工作量或 global batch，把它分给更多 GPU。可用 $E_{\mathrm{strong}}=T_1/(nT_n)$ 描述理想线性加速的比例，其中 $T_1$ 与 $T_n$ 分别为 1 卡和 $n$ 卡完成相同工作量的耗时。
- **Weak scaling：**保持每卡工作量近似不变，增加 GPU 时也扩大总 batch 或总工作量。可用 $E_{\mathrm{weak}}=Q_n/(nQ_1)$ 比较吞吐是否随 GPU 数接近线性增长，其中 $Q_n$ 与 $Q_1$ 是相同每卡工作量下的全局吞吐。

strong scaling 和 weak scaling 回答不同问题。weak scaling 扩大 global batch 可能改变优化轨迹和收敛行为；strong scaling 会减少每卡工作量，并可能让 kernel 粒度或通信比例变化。比较时要报告模型、精度、token 量、global/per-GPU batch、并行方式与软件版本。Megatron-LM 的研究展示了通信、microbatch 和并行配置都会改变大模型训练吞吐，不存在脱离工作负载的单一扩展效率值。[Megatron-LM SC 2021](https://arxiv.org/abs/2104.04473)

多卡通信也要看暴露在关键路径上的等待，而不是把所有 rank 的通信事件时长相加。若能按 timeline 识别 step 中未被计算隐藏的通信时间，可计算相对于 step wall time 的比例；否则应直接报告通信事件和 timeline，不要把粗略的 $T_{\mathrm{comm}}/T_{\mathrm{step}}$ 当精确总开销。分布式同步时还应看 rank 耗时分布，因为慢 rank 可能拖住其他 rank。

## 5.7 把数据供给、checkpoint 和 rank 差异纳入分析

| 现象 | 可收集的证据 | 判读时要注意 |
| --- | --- | --- |
| GPU 周期性空闲 | dataloader 等待、CPU 预处理、host-device 复制的时间线 | 预取可能隐藏一部分数据准备时间；看实际暴露在 GPU 关键路径上的等待 |
| GPU 有 kernel 活动，但吞吐低 | operator/kernel 时间、shape、memory 和 SM/Tensor/DRAM activity | 小 kernel、访存受限或 launch 开销是待验证假设，不是由利用率直接得出的根因 |
| 多卡同步时整体变慢 | 每个 rank 的 step 时间分布、通信 timeline、并行组和拓扑 | 集体通信的跨 rank 汇总 duration 不等于墙钟阻塞时间 |
| step time 周期性变长 | checkpoint/eval 区间、存储写出、后台 I/O 和训练暂停时间 | 区分应用暂停与异步写入完成时间；降低保存频率会影响可恢复点和失败后的重训量 |
| 高吞吐伴随 loss 或数值异常 | loss、梯度范数、跳过的 step、数据与精度配置 | 性能指标需与训练有效性一起判断 |
| MFU 与 HFU 差距较大 | 重计算策略、padding、硬件 FLOPs 计数/估算方式 | 额外硬件 FLOPs 不等于有效训练进展 |

测量到原因后再选择干预。例如，数据阶段落后可能需要数据局部性或缓存；通信暴露可能需要调整并行策略或重叠；checkpoint 暂停可能要优化保存路径和频率。每项改变都可能增加内存、通信、恢复复杂度或影响收敛，需在相同训练目标下复测。

## 5.8 建立可解释的训练效率观测面板

面板按“问题—指标—口径”组织，比堆满图表更有用：

| 问题 | 面板内容 | 记录口径 |
| --- | --- | --- |
| 训练是否在有效推进 | loss/验证指标、有效 token 数、tokens/s、跳过的 step | 训练 run、数据版本、token 计数规则和全局/单卡范围 |
| step 为什么变长 | step wall time、CPU/GPU timeline、kernel、复制、通信和 checkpoint 区间 | warmup、记录步数、同步点和包含的阶段 |
| GPU 正在做什么 | NVML utilization、SM/Tensor/DRAM activity、显存容量、PCIe/NVLink 流量 | 工具版本、设备类型、指标定义和采样周期 |
| 多卡为何没有扩展 | strong/weak scaling、每 rank step time、通信关键路径 | 固定或明确 global batch、每卡 batch、token 数与并行方式 |
| 某次配置能否复现 | MFU 公式、FLOPs/token、峰值来源、模型/框架/驱动版本 | 记录 MFU 是否计 attention、padding、重计算及测量窗口 |

PyTorch Profiler 可查看 CPU/CUDA activity、operator 时间、shape、memory 与 trace；Nsight Systems 可观察系统级时间线；DCGM/NVML 提供硬件字段；Megatron Core 的当前文档列出 step duration、tokens/s、TFLOP/s/GPU、loss、grad norm 和 skipped iterations 等实现指标。[Megatron Core Metrics](https://docs.nvidia.com/megatron/metrics)明确这些字段属于 Megatron 的项目命名空间，并按 log interval 在 export rank 发布；训练指标没有统一的行业字段标准。使用任何面板，都应保存指标定义、run ID、版本和统计窗口。

## 5.9 案例：GPU 利用率高，训练有效吞吐却偏低

假设监控显示 GPU utilization 较高，但有效 tokens/s 没达到团队对该模型的预期。单看这两个值无法判断问题出在计算、内存、通信、padding 还是测量口径。

先核对 workload、global batch、有效 token 规则和统计窗口，并确认 loss 与 skipped-step 状态正常。然后从端到端窗口和稳定训练 step 分别看 tokens/s，确认是否有较长的启动、评估、checkpoint 或故障恢复时间。再用 PyTorch Profiler 或 Nsight Systems 观察 GPU kernels、CPU launch、数据复制、通信和后台活动的时间关系。

如果时间线显示 kernel 在执行，继续结合 operator 形状、SM/Tensor/DRAM activity 和 MFU 估算判断计算管线或数据访问是否匹配预期；如果同步阶段落在关键路径上，则对照 rank 分布、通信组和拓扑；如果窗口里出现间歇性空档，则检查数据等待、checkpoint 和调度事件。每个解释都应形成“证据—假设—单项改动—同口径复测”的闭环。此案例不给通用的高低阈值，也不预设某一种根因。

## 5.10 面试问题与练习

### 问题一：GPU utilization 和 MFU 有什么区别？

回答应说明，NVML GPU utilization 是采样窗口内至少一个 kernel 执行的时间比例；MFU 是用模型所需 FLOPs、有效 token 吞吐和对应硬件峰值计算出的比值。前者是设备活动字段，后者是有明确公式假设的效率估算，两者不能互相替代。

### 问题二：为什么 HFU 高不一定代表训练更有效？

解释 HFU 在一些论文中会计入硬件实际执行的额外运算，例如重计算；这些运算可能节省显存，却不增加有效 token。PaLM 还指出 HFU 对实现和计数方式敏感，因此要先说明口径，并回看吞吐、MFU 和训练正确性。

### 问题三：怎样比较 1 卡和多卡训练的扩展效率？

先声明固定的是总工作量还是每卡工作量，再选择 strong 或 weak scaling 的公式。接着固定模型、精度、global/per-GPU batch、数据与软件配置，报告耗时/吞吐、rank 分布、通信暴露和 loss 变化。

### 练习一：为一个训练任务计算 MFU

列出模型 FLOPs/token 的来源、有效 tokens/s、GPU 数和对应精度的 peak FLOPs/s。注明是否计入 attention、padding token 或重计算；最后写出至少两种会使计算结果不可比的条件。

### 练习二：设计一次训练变慢排查

从完整 wall-clock tokens、稳定 step time、GPU/SM/DRAM 活动、CPU/CUDA timeline、通信关键路径、rank 差异和 checkpoint 事件中选择所需指标。对每个假设标出证据来源与反证，不以 GPU utilization 直接判定根因。

### 练习三：比较 Strong 与 Weak Scaling

给出固定总 token 工作量和固定每卡 token 工作量两种试验计划。说明它们对应的公式、global batch 变化、需要记录的训练质量指标，以及为什么不能把两种结果放在同一条效率曲线上直接比较。

## 5.11 本章小结

1. GPU utilization 是带采样周期的设备活动字段，不是计算吞吐、MFU 或训练正确性的同义词。
2. tokens/s 和 step time 必须写清有效 token、统计范围与墙钟窗口；异步或重叠阶段不能无条件相加。
3. MFU 由模型 FLOPs、token 吞吐和对应精度的硬件峰值估算；6N 只适用于特定 dense decoder-only 近似。
4. HFU 的计数口径依实现而变，可能把重计算计入分子；不应把它当作通用排名或独立优化目标。
5. 多卡扩展要区分 strong/weak scaling，并把 rank skew、通信暴露、数据供给、checkpoint 与 loss 一起看。
6. 运行效率面板要记录指标定义、工具版本、时间窗口和工作负载条件。

下一章转向任务画像，比较预训练、SFT、RLHF、评估、推理和 Agent 的资源路径与平台需求。
