# 第 5 章 GPU 利用率、MFU、HFU 与训练效率指标

本章帮助读者从单项设备指标转向端到端训练进展：定义统一的 tokens/s、step time、GPU 活动、MFU、HFU、goodput 与扩展效率口径，能把运行目标、有效计算、硬件观测和训练正确性联系起来。重点说明指标各自回答什么问题、统计窗口与估算方法会怎样改变结果；本章不设通用 MFU 阈值、验收门槛或假定所有平台都提供同名指标。

## 5.0 本章范围与资料

界定训练效率指标的测量口径，不设通用门槛；注明 NVML、DCGM、PaLM 与 profiler 文档各自支持的定义和测量边界。

## 5.1 先区分训练结果、有效计算与设备活动

以模型质量/训练稳定性、有效 token 进展、每步时间、GPU/内存活动、通信与 I/O 暴露以及扩展效率组织指标层次。说明单一硬件忙碌度无法表达模型学得是否正确，也不能代替端到端时间和资源成本。

## 5.2 GPU 利用率具体测量什么

使用 NVIDIA NVML 的 GPU utilization 作为具体例子：采样窗口内有一个或多个 kernel 执行的时间比例；区分该量与 SM/ Tensor Core 活跃度、显存带宽利用、显存容量占用以及 MFU。指出 NVML memory utilization 表示设备内存读写活动时间，不是已使用显存占比；采样周期、设备、驱动、MIG 和监控栈会影响字段可见性和解释。

## 5.3 tokens/s、step time 与 wall-clock goodput

将 tokens/s 定义为明确统计窗口内实际处理的有效 token 数除以墙钟时间，分别说明按非 padding token、全局/单卡、训练步内/全任务窗口统计时的差异。定义 step time 需要声明 warmup、同步、数据等待、评估和 checkpoint 是否计入；用时间线说明异步数据加载、通信重叠和 checkpoint 可能同时发生，不能无条件把各组件耗时相加。引入 goodput 说明运行期间真正推进训练的墙钟比例，并区分 step 内效率和整段作业有效进展，避免重复计算停顿。

## 5.4 MFU：估算模型有效 FLOPs 相对硬件峰值

根据 PaLM 对 MFU 的定义，用模型所需前向/反向 FLOPs 与实测 token 吞吐估算有效模型 FLOP/s，再除以对应精度和运算路径的集群峰值。给出 dense decoder-only 的 (6N) FLOPs/token 作为带有假设的量级近似，说明注意力、模型结构、有效 token 定义和峰值来源要明确；MFU 是模型/硬件/窗口口径下的估算，不是硬件计数器读数，也不是训练正确性或质量指标。

## 5.5 HFU：术语、估算方式与可比性限制

说明 HFU 在相关论文中通常计入硬件实际执行的额外 FLOPs，例如 activation rematerialization；但如何统计硬件 FLOPs 会依实现和方法变化，额外计算也不必然让任务更快。结合 PaLM 对 HFU 可比性问题的明确讨论，建议把它作为需解释口径的辅助术语，而不是跨系统效率排名或优化目标；需要报告时说明计算是否来自分析估算或硬件计数器、包含哪些额外运算。

## 5.6 多卡扩展效率与通信暴露

分别说明固定总工作量的 strong scaling 与固定每卡工作量的 weak scaling，并给出各自适用的时间或吞吐比较关系。解释比较时需固定或声明 global batch、有效 token 数、模型、精度和软件条件。对通信时间，区分所有 rank/stream 的累计时长与处在关键路径上的暴露时间；通信与计算重叠时不能简单相加。

## 5.7 把数据供给、checkpoint 和 rank 差异纳入分析

用证据表覆盖 dataloader 等待、host-device 拷贝、GPU 间通信、存储/checkpoint、负载不均、padding 与重计算等可能原因。区分指标是在 CPU、单 GPU、rank、job 还是 cluster 层统计；checkpoint 同时观察训练暂停和后台写入/持久化完成，避免为了吞吐降低保存安全性。

## 5.8 建立可解释的训练效率观测面板

按问题组织模型 loss/有效 tokens、step time 与吞吐、GPU/SM/内存活动、MFU 估算、通信与 I/O、rank 分布和 checkpoint。用 NVML/DCGM、PyTorch profiler、Nsight Systems 与一个 Megatron 指标实现作工具例子，说明工具字段和采样周期依版本、硬件与配置而变；记录 run ID、工作负载、硬件/软件版本、窗口和公式版本，避免将某个产品字段当成标准定义。

## 5.9 案例：GPU 利用率高，训练有效吞吐却偏低

给出一个不带虚构生产阈值的假设案例，要求读者先固定输入和测量窗口，再用训练吞吐及 loss 确认目标进展，以 profiler 时间线观察 kernel、通信、数据与 checkpoint 阶段，再基于 MFU 和 rank 分布形成可检验假设。案例展示如何区分低效 kernel、重计算、padding、同步或 I/O，不预设单一根因。

## 5.10 面试问题与练习

要求读者解释 GPU utilization、memory utilization、MFU、HFU、goodput 的差异；为可比的 MFU 计算列出 FLOPs 与峰值口径；说明 strong/weak scaling 的工作量条件；设计能识别 overlap 和 rank skew 的训练面板。重点评价测量边界、公式假设和排查逻辑，不要求背固定行业阈值。

## 5.11 本章小结

收束核心原则：先定义目标进展和时间窗口，再区分设备活动、模型有效计算与硬件实际运算，补充墙钟 goodput、通信/I/O 关键路径、rank 分布和 loss 正确性。衔接下一章的任务画像，解释不同训练与推理工作负载会改变资源需求。

## 证据与教学边界

PaLM 论文用于定义 MFU 并说明 HFU 的可比性限制；Megatron-LM 用于说明 FLOPs 估算与重计算的依赖；NVML/DCGM 用于校正设备活动与内存指标语义；PyTorch profiler、Nsight Systems 和 Megatron Core 指标只作当前工具实现示例；UC Berkeley Scalable AI 课程用于组织 MFU、goodput 与墙钟进展的教学关系。研究证据见 [book23-training-efficiency-2026-12-01.md](../../../research/book23-training-efficiency-2026-12-01.md)。
