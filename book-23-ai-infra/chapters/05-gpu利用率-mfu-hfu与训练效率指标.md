# 第 5 章：GPU 利用率、MFU、HFU 与训练效率指标

假设训练团队查看一项运行任务：GPU utilization 很高，但每天处理的有效 token 比计划少；loss 看起来还在正常下降。是 GPU 不够快，还是监控数字被误读了？这两个现象本身都不能回答。我们要把它们放进一份训练运行记录里，逐层确认模型有没有正常进展、任务每秒推进多少、设备正在做什么、计算效率怎样，以及墙钟时间花在了哪些停顿上。

本章沿这份记录来学习指标。场景只用于说明判断步骤，没有实际阈值或性能结果。

## 5.0 本章范围与资料

本章介绍训练质量、有效 token 进展、GPU 活动、MFU、HFU、扩展效率和 wall-clock goodput。它们回答不同问题，不合成一个通用“训练效率分数”，也没有适用于所有模型和硬件的 MFU 门槛。

[NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)是 NVIDIA GPU utilization 字段的定义实例；[DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)展示设备级 profiling 字段；[PaLM 论文](https://www.jmlr.org/papers/volume24/22-1144/22-1144.pdf)定义 MFU 并讨论 HFU 的可比性问题；[Megatron-LM 论文](https://arxiv.org/abs/2104.04473)提供训练 FLOPs 与并行配置的研究实例。PyTorch Profiler、Nsight Systems 和 Megatron Core 指标文档则用于说明当前工具各自能看到什么，不把某个实现字段当成统一行业标准。

## 5.1 先区分训练结果、有效计算与设备活动

先把运行面板上的问题分成几层：

| 想知道什么 | 先看什么 | 不能由它单独推出什么 |
| --- | --- | --- |
| 训练是否在正确推进 | loss/验证指标、有效 token、跳过的 optimizer step、训练是否稳定 | GPU 忙不证明模型学对了，loss 下降也不自动证明数据和评估没有问题 |
| 任务推进得有多快 | tokens/s、step time、tokens/day、完整任务的墙钟时间 | 单看吞吐不知道统计了哪些 token、停顿或资源成本 |
| 设备在做什么 | GPU/kernel 活动、SM/Tensor/DRAM 活动、显存容量占用、PCIe/NVLink 流量 | 活动值不能直接指出具体根因或端到端瓶颈 |
| 计算效率如何 | MFU 估算；必要时解释 HFU 的统计方法 | 公式结果不是硬件计数器读数，也不是训练质量指标 |
| 多卡是否值得 | strong/weak scaling、rank 时间分布、通信关键路径 | 工作量和配置不一致时，单卡、多卡数字不能直接比较 |

回到开头的任务：loss 和有效 token 先回答“有没有有效进展”；wall-clock 吞吐回答“进展速度”；GPU 活动回答“设备有没有在执行工作”；MFU 才尝试回答“执行的模型计算与硬件峰值相比如何”。先分清这几层，才知道下一步该找什么证据。

## 5.2 GPU 利用率具体测量什么

以 NVIDIA NVML 为例，GPU utilization 是过去采样窗口中，至少有一个 kernel 在 GPU 上执行的时间比例。该窗口会随产品变化，NVML 文档给出的范围约为 $1/6$ 秒到 $1$ 秒。[NVML API Reference](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)

所以高 GPU utilization 表示采样窗口里 kernel 在运行，不表示 SM 或 Tensor Core 持续满负荷做有效计算。小 kernel、部分计算单元工作、等待内存等情况都可能伴随较高的“有 kernel 在执行”时间比例。

还要把几个容易混淆的字段拆开：

| 指标 | 典型含义 | 不要把它当成 |
| --- | --- | --- |
| NVML GPU utilization | 采样窗口内至少一个 kernel 执行的时间比例 | 峰值 FLOPs 的使用比例 |
| NVML memory utilization | 采样窗口内设备全局内存发生读写的时间比例 | 已占用显存的容量比例 |
| framebuffer/memory used | 当前分配或占用的设备内存容量 | 显存带宽利用率 |
| DCGM SM activity | 采样窗口中 SM 上至少一个 warp 活跃的时间比例 | warp 正在有效执行计算的比例 |
| DCGM Tensor/DRAM activity | 相应管线或设备内存活动字段 | 可跨硬件直接比较的统一峰值百分比 |

DCGM 特别提醒，SM activity 中的“active”也可能包括等待内存请求的 warp；字段还是时间窗口内的平均值。[DCGM Profiling Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html) 因此，开头案例里的“GPU utilization 很高”只是线索。还要看有效吞吐、具体活动字段、时间线和训练质量，才能判断设备忙在什么地方。

## 5.3 tokens/s、step time 与 wall-clock goodput

训练吞吐可以从一个明确的窗口开始定义：

```math
Q_{\mathrm{tokens}} = \frac{N_{\mathrm{valid}}}{T_{\mathrm{wall}}}
```

$N_{\mathrm{valid}}$ 是该窗口内真正参与训练目标的 token 数，$T_{\mathrm{wall}}$ 是同一边界里的墙钟时间。报告时要说明这是全局还是单卡吞吐、是否扣除 padding token、窗口是否包含 warmup、数据等待、评估和 checkpoint。`tokens/s` 没有这些口径，就不一定能和另一项训练任务比较。

step time 是同一统计窗口的墙钟时间除以完成的训练步数。它不一定等于 dataloader、kernel、通信和保存时间的简单总和，因为这些阶段可能同时发生：

```mermaid
sequenceDiagram
    participant H as 主机
    participant G as GPU
    participant C as 通信
    participant S as 存储
    par 数据准备
        H->>H: 为后续训练步准备数据
    and 训练计算
        G->>G: 前向、反向与优化器更新
    and 跨卡通信
        G->>C: 交换梯度或模型分片
    end
    par 后台保存
        G->>S: 按保存策略写 checkpoint
    and 后续计算
        G->>G: 继续推进训练
    end
```

图只表示数据准备、计算、通信或异步 checkpoint 在某些配置下可能重叠，不是某个训练任务的实际时间线。要找端到端耗时，测完整窗口；要找具体停顿，再在 profiler 时间线上辨认没有被计算隐藏的关键路径。各 rank、stream 或后台任务的 duration 可能重叠，不能全部相加当作 wall time。

还可以把“训练正在推进时的速度”和“整段墙钟时间的有效推进”分开。如果 $Q_{\mathrm{active}}$ 是训练推进期间的吞吐，$g$ 是整段墙钟时间里真正推进训练的比例，可以用下面的关系做粗略估算：

```math
Q_{\mathrm{wall}} \approx g \times Q_{\mathrm{active}}
```

课程材料用 goodput 描述这类墙钟进展折损：数据加载停顿、checkpoint、评估、故障重启和调度会占用时间。[UC Berkeley Scalable AI Fall 2026](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture8.pdf)支持这种教学分解，但各系统仍需说明 `training time` 的计算边界。如果 `tokens/s` 本来就按完整墙钟窗口统计，就不要再乘一次 $g$，否则会把停顿重复计算。

## 5.4 MFU：估算模型有效 FLOPs 相对硬件峰值

MFU（Model FLOPs Utilization）把实际 token 吞吐换算成模型完成所需的 FLOPs，再与硬件理论峰值比较。先把这一步的逻辑讲清：

1. 取得明确窗口内的全局有效 token 吞吐。
2. 估算模型每处理一个有效 token 的前向与反向 FLOPs。
3. 用两者相乘，得到模型有效计算的 FLOPs/s。
4. 除以参与训练的所有加速器在相同精度与计算路径下的峰值 FLOPs/s。

公式可以写为：

```math
\mathrm{MFU} = \frac{Q_{\mathrm{tokens}} \times F_{\mathrm{model/token}}}{G \times P_{\mathrm{peak}}}
```

$Q_{\mathrm{tokens}}$ 是全局 `tokens/s`；$F_{\mathrm{model/token}}$ 是每个有效 token 所需的模型 FLOPs 估算；$G$ 是 GPU 数；$P_{\mathrm{peak}}$ 是每张 GPU 在对应精度和运算路径下的峰值 FLOPs/s。分子、分母单位都是 FLOPs/s。

PaLM 论文给出一个常见简化：对于 dense decoder-only 模型，前向约为 $2N$、反向约为 $4N$，所以每个 token 的 matmul FLOPs 约为 $6N$，其中 $N$ 是参数量。这个近似不含 self-attention 项；attention 的额外 FLOPs 会随层数、头数、head dimension 和序列长度变化。[PaLM Appendix B](https://www.jmlr.org/papers/volume24/22-1144/22-1144.pdf)

这不是所有模型的精确公式。MoE、稀疏计算、多模态结构、padding 计数和重计算都会影响估算。报告 MFU 时写清模型结构、attention 是否计入、有效 token 规则、峰值规格的 precision 和时间窗口。MFU 是按公式算出的估计值，不是 GPU 直接报告的“模型计算利用率”；它不能替代 loss 或验证指标。

## 5.5 HFU：术语、估算方式与可比性限制

HFU（Hardware FLOPs Utilization）有时用于表示设备实际执行的 FLOPs 占硬件峰值的比例。若采用这种定义，可写成：

```math
\mathrm{HFU} = \frac{Q_{\mathrm{tokens}} \times F_{\mathrm{executed/token}}}{G \times P_{\mathrm{peak}}}
```

$F_{\mathrm{executed/token}}$ 可能包括 activation rematerialization（为节省显存而重算激活）等额外运算。硬件 FLOPs 可以用分析估算，也可以用硬件计数器统计；不同实现和统计方法可能得出不同值。

PaLM 作者据此指出 HFU 不是一致、可靠的 LLM 训练效率比较指标：编译器或实现变化可能改变执行的运算数；重计算会增加 FLOPs，却可能是为了容纳更大的 batch，从而提高有效 token 吞吐。训练系统的目标是更快、更可靠地推进有效 token，不是执行尽量多的运算。[PaLM Section 4.1](https://www.jmlr.org/papers/volume24/22-1144/22-1144.pdf)

读到 HFU 时，先问清楚分子怎么得到、是否计入重计算、使用什么计数工具和峰值口径。不要把 HFU 单独当作排名，也不要把 HFU 数值更高解释成模型训练更有效。

## 5.6 多卡扩展效率与通信暴露

比较单卡和多卡时，先说明 GPU 数量增加后，工作量如何变化。

- **Strong scaling** 固定总工作量。相同模型和 token 总量分给更多 GPU，比较完成时间。可用 $E_{\mathrm{strong}} = T_1/(n T_n)$ 表示相对理想线性加速的效率，$T_1$ 是单卡完成该工作量的时间，$T_n$ 是 $n$ 卡完成同一工作量的时间。
- **Weak scaling** 固定每卡工作量。GPU 数量增加时也按比例增加总工作量，比较全局吞吐。可用 $E_{\mathrm{weak}} = Q_n/(n Q_1)$ 表示相对理想线性吞吐扩展的效率，$Q_n$ 和 $Q_1$ 分别是 $n$ 卡和单卡吞吐。

两种实验不能直接混在一条曲线上比较。strong scaling 下每卡工作量会变小；weak scaling 通常会增大 global batch，可能改变训练轨迹与收敛行为。Megatron-LM 的实验也显示，并行切分和 microbatch 会共同改变通信量、kernel 形状和空等时间；论文中的硬件数字只属于其报告的模型与系统配置。[Megatron-LM](https://arxiv.org/abs/2104.04473)

多卡通信要看暴露在 step 关键路径上的等待，不要把所有 rank 的通信事件 duration 相加。若 profile 能确认通信未被计算覆盖，可报告这段 exposed communication time 相对 step wall time 的比例；若无法可靠界定暴露时间，就报告 timeline 和 rank 分布，不要用累计通信 duration 充当端到端通信开销。

## 5.7 把数据供给、checkpoint 和 rank 差异纳入分析

训练跑得慢时，先根据现象选证据，不要只看 GPU utilization：

| 现象 | 要找的证据 | 常见误读或代价 |
| --- | --- | --- |
| GPU 周期性空闲 | dataloader wait、CPU 预处理和 host-device 拷贝的 timeline | 预取可能已经隐藏一部分耗时；关注真正暴露在关键路径上的等待 |
| GPU 有 kernel，tokens/s 仍低 | operator/kernel 时间、输入 shape、SM/Tensor/DRAM activity | 低吞吐可能来自小 kernel、数据访问或计算形状；GPU activity 本身不能定因 |
| 多卡同步时 step 变长 | 各 rank step 分布、通信 timeline、并行组与拓扑 | 跨 rank 通信 duration 汇总不等于墙钟等待；慢 rank 可能拖住其他卡 |
| step time 周期性变长 | checkpoint/eval 区间、写入完成时间、训练是否暂停 | 降低保存频率可能减少停顿，但会增加故障后丢失的工作量 |
| tokens/s 高，loss 或数值异常 | loss、验证指标、梯度范数、跳过的 step、数据与精度配置 | 性能高不代表训练正确；恢复过程也可能重复或漏掉数据 |
| MFU 与 HFU 差距明显 | 重计算策略、padding、FLOPs 估算和硬件计数方法 | 两者口径不同，差距不能直接归结为“计算浪费” |

每个解释都应形成“观测证据—待验证假设—单项改动—同口径复测”。数据供给、通信重叠、保存策略和 rank 均衡的改动可能增加存储、内存、通信或恢复成本；确认吞吐变化时也要回看训练质量。

## 5.8 建立可解释的训练效率观测面板

一张面板应按团队要回答的问题组织，而不是把能采到的指标全部堆上去：

| 面板要回答的问题 | 推荐记录内容 | 必须固定或注明的口径 |
| --- | --- | --- |
| 训练是否有进展 | loss/验证指标、有效 token、tokens/s、skipped optimizer steps | run ID、数据版本、token 规则、全局或单卡范围 |
| step 为什么变长 | step wall time、CPU/GPU timeline、kernel、复制、通信和 checkpoint 区间 | warmup、记录窗口、同步点、包含阶段 |
| GPU 正在做什么 | NVML utilization、DCGM SM/Tensor/DRAM activity、显存容量、PCIe/NVLink 流量 | 工具版本、硬件、指标定义、采样周期和权限 |
| 多卡扩展是否有效 | strong/weak scaling、每 rank step time、通信关键路径 | 模型、global/per-GPU batch、有效 token、精度和并行方式 |
| MFU/HFU 是否可解释 | FLOPs/token、峰值来源、重计算口径、计算方法 | 公式版本、attention/padding 处理、模型结构和测量窗口 |

PyTorch Profiler 可展示 CPU/CUDA operator、kernel、shape、memory 与 trace；Nsight Systems 可观察系统级 CPU/GPU 时间线；DCGM/NVML 提供设备字段。不同工具的采样和计数口径不同，profiling 还可能有权限、硬件支持和工具互斥限制，部署前应核对目标环境的版本文档。[PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)、[Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)、[DCGM Profiling Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)

Megatron Core Nightly 示例提供 `step_duration_ms`、`tokens_per_sec`、`throughput_tflops`、`loss`、`grad_norm` 和 `skipped_iters` 等项目指标；它们按 `--log-interval` 发布，并且只在 export rank 发出。该文档明确说明训练没有统一的 OTel 指标标准，所以记录 run ID、配置版本和指标定义，比记一个字段名更重要。[Megatron Core Metrics](https://docs.nvidia.com/megatron/metrics)

## 5.9 案例：GPU 利用率高，训练有效吞吐却偏低

回到开头的假设任务：GPU utilization 很高，每天有效 token 却少于计划，loss 没有明显异常。项目工程师可以按以下顺序回应：

1. **确认同一件事在被比较。** 固定模型、数据、global batch、精度、token 计数规则和统计窗口；记录 loss、验证指标和 skipped-step 状态，确认训练仍有效。
2. **拆开 step 内速度和整段墙钟进展。** 看稳定 step 的有效 tokens/s，再看包含 warmup、数据等待、评估、checkpoint、故障恢复和调度的 tokens/day 或完整作业时间。明确是否已经把停顿纳入吞吐。
3. **看 timeline，再解释利用率。** 用 profiler 区分 CPU 数据准备、kernel、通信、同步和 checkpoint。若 GPU 有 kernel 但有效 FLOPs 估算偏低，再检查 operator shape、SM/Tensor/DRAM activity；若通信暴露在关键路径上，检查 rank 分布和通信组；若出现空档，检查数据和保存阶段。
4. **按假设做一项改动并复测。** 例如数据等待暴露时先调整预取；若 rank 时间不均，则先查数据分配或并行组；若 checkpoint 阻塞训练，则评估保存路径。保持原模型和测量口径，比较吞吐、墙钟时间与 loss。

此案例没有阈值和虚构 benchmark 结果。结论应是“哪些证据支持哪种解释、还需要什么测量”，而不是由 GPU utilization 单值宣布根因。

## 5.10 面试问题与练习

### 5.10.1 问题一：GPU utilization、memory utilization 和 MFU 有什么区别？

回答时先说明具体来源：NVML GPU utilization 是采样窗口内有 kernel 执行的时间比例；NVML memory utilization 是设备全局内存读写活动时间比例；MFU 则是用模型所需 FLOPs、有效 token 吞吐和对应硬件峰值计算出的估算。三者不能互相替代，也不单独说明训练质量。

### 5.10.2 问题二：为什么 HFU 高不一定说明训练更快？

HFU 可能把 activation rematerialization 等额外硬件运算计入分子。这些运算可能换取显存空间或更大 batch，但不直接等于更多有效 token。还要说明 HFU 的实现与计数方法敏感性，并回看 tokens/s、wall-clock 时间和训练质量。

### 5.10.3 问题三：如何比较 1 卡和多卡训练的扩展效率？

先说明固定的是总工作量还是每卡工作量，再分别使用 strong 或 weak scaling 口径。随后固定模型、精度、global/per-GPU batch、数据和软件配置，报告耗时或吞吐、rank 分布、通信暴露及 loss 变化。

### 5.10.4 练习一：为一项训练任务计算 MFU

列出 $F_{\mathrm{model/token}}$ 的来源、有效 tokens/s、GPU 数和同一精度下的每卡 peak FLOPs/s。说明 attention、padding、MoE 或重计算如何处理，再写出至少两种会使结果不可比的条件。

### 5.10.5 练习二：设计一次训练变慢排查

为数据等待、低效 kernel、通信暴露、rank skew 和 checkpoint 停顿各列一项支持证据、一项反证和一次复测方式。说明哪些 duration 会重叠，不能直接相加。

### 5.10.6 练习三：比较 Strong 与 Weak Scaling

分别设计固定总 token 工作量和固定每卡 token 工作量的测量。列出对应公式、global batch 的变化、训练质量指标，以及为何两条结果不能放在同一条件下直接排名。

## 5.11 本章小结

“GPU 很忙”只是设备活动线索。先确认 loss 和有效 token 代表训练在正确推进，再统一 tokens/s、step time 和 wall-clock 的窗口；之后用 MFU 估算有效模型计算，用 HFU 解释实际 FLOPs 的口径差异；多卡问题则区分扩展条件、rank skew 和关键路径上的通信暴露。

面试时要能说明每个数字如何取得、能支持什么判断、还不能证明什么。下一章会按预训练、SFT、RLHF、评估、推理和 Agent 任务画像，解释不同 workload 为什么需要不同资源。

## 5.12 证据与教学边界

PaLM 论文用于 MFU 定义、$6N$ 简化近似和 HFU 限制；Megatron-LM 只支持其研究中的 FLOPs 估算与并行配置影响，不外推成当前硬件性能。NVML 与 DCGM 用于 NVIDIA 指标语义，PyTorch Profiler、Nsight Systems、Megatron Core 仅作具体工具实现示例。Berkeley Fall 2026 课程支持 MFU、goodput 和墙钟进展的教学组织，不证明通用学习效果。本章没有在目标集群运行 profile 或 benchmark；公式均为需固定模型、precision、token 和时间口径的估算。来源与版本范围见[本章研究记录](../../research/book-23-ai-infra/book23-training-efficiency-2026-12-01.md)。

## 本章面试题

**Q1：GPU utilization、MFU、HFU 与有效吞吐有什么区别？**
回答要点：GPU utilization 是设备忙碌/时间占比（可能包含等待/低效 kernel）；MFU 是模型有效 FLOPs 相对硬件峰值（通常按模型/硬件口径）；HFU 按实际执行硬件 FLOPs/峰值估算；有效吞吐是完成的有效 token/样本/step 速率。四个指标分母/含义不同，不能互换。

**Q2：为什么 GPU utilization 高不代表训练有效率高？**
回答要点：设备可能在做低效算子、padding、重计算、同步/通信等待、重复数据或低精度/小 kernel；utilization 只看是否占用，不看有效工作/吞吐/扩展。需结合 MFU、step time、tokens/s、stall/通信比例和任务质量。

**Q3：tokens/s、step time 与 wall-clock goodput 如何区分？**
回答要点：tokens/s 是吞吐，step time 是单次迭代时间，wall-clock goodput 是含故障/暂停/数据等待/checkpoint 等后单位墙钟时间的有效完成量。训练比较应固定 micro/micro-batch、序列长度、并行和硬件，报告端到端/有效吞吐与成本。

**Q4：MFU 怎样估算，有哪些口径差异？**
回答要点：MFU≈模型每 token/step 的有效 FLOPs ÷ 训练时间 ÷ 硬件峰值（或按设备数/时钟）。模型 FLOPs 常只计主要矩阵乘/attention，忽略 softmax/激活/重算/通信；硬件峰值按精度/稀疏/时钟口径不同，跨论文/设备需核对。

**Q5：HFU 的术语和比较限制是什么？**
回答要点：HFU 常用实际执行 FLOPs（含重算/低效实现）除以峰值估算，不同团队定义不同（是否含激活/attention/通信/稀疏/利用率）。没有统一公式，引用时说明包含项、精度、硬件峰值和时间口径；不能和 MFU 直接横比排名。

**Q6：多卡扩展效率与通信暴露怎样测量？**
回答要点：比较 1→N 卡在相同全局 batch/模型/序列或强/弱扩展定义下的吞吐/step 时间/成本；计算通信时间占比/理想线性上界、collective 字节/算法、并行切分和气泡。区分强扩展（固定问题）与弱扩展（问题随卡增），报告效率与绝对吞吐。

**Q7：数据供给、checkpoint 和 rank 差异如何拖低效率？**
回答要点：数据读取/preprocess/shuffle 慢会让 GPU 等输入；checkpoint 同步/异步写会占 I/O/停顿；某个 rank 慢/负载不均会导致 collective 等待。需按 step 分解：计算/通信/输入/checkpoint/同步/其余，区分全局与单 rank。

**Q8：如何建立可解释的训练效率面板？**
回答要点：分层指标：端到端 tokens/s/step time/成本、MFU/HFU/GPU busy、计算/通信/数据/checkpoint 时间、队列/失败/重试/恢复、各 rank/节点吞吐与显存、通信字节/带宽、模型/数据/配置版本。分母/口径固定，可下钻到 rank/trace。

**Q9：案例：GPU 利用率高但有效吞吐低，怎样分析？**
回答要点：看每步有效 tokens/FLOPs/MFU、kernel 类型/时长、重计算/低精度/通信等待、数据 pipeline 是否喂入无效/重复样本、grad accumulation/批设置、故障恢复和 checkpoint；用 profile/timeline 找热点，改一个变量并回归有效吞吐/质量。

**Q10：一段完整训练示例中，MFU 公式怎样手算？**
回答要点：先算每 token/step 模型有效 FLOPs（如 6ND 训练规则或按层精确计，考虑 attention/序列），乘有效 tokens/批/step 得有效 FLOPs；除以 step 墙钟时间得有效 FLOPs/s，再除以设备数×峰值得 MFU。说明公式简化、精度/稀疏、重算/通信和硬件峰值口径，并与 tokens/s、利用率对照。
