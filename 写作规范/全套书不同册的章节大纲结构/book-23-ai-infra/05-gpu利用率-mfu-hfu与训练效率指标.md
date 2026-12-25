# 第 5 章：GPU 利用率、MFU、HFU 与训练效率指标 章节大纲

## 本章中心思想

假设训练团队查看一项运行任务：GPU utilization 很高，但每天处理的有效 token 比计划少；loss 看起来还在正常下降。是 GPU 不够快，还是监控数字被误读了？

## 小节中心思想与知识范围

## 5.0 本章范围与资料

中心思想：本章介绍训练质量、有效 token 进展、GPU 活动、MFU、HFU、扩展效率和 wall-clock goodput。它们回答不同问题，不合成一个通用“训练效率分数”，也没有适用于所有模型和硬件的 MFU 门槛。

## 5.1 先区分训练结果、有效计算与设备活动

中心思想：先把运行面板上的问题分成几层：

## 5.2 GPU 利用率具体测量什么

中心思想：以 NVIDIA NVML 为例，GPU utilization 是过去采样窗口中，至少有一个 kernel 在 GPU 上执行的时间比例。该窗口会随产品变化，NVML 文档给出的范围约为 $1/6$ 秒到 $1$ 秒。

## 5.3 tokens/s、step time 与 wall-clock goodput

中心思想：训练吞吐可以从一个明确的窗口开始定义：

## 5.4 MFU：估算模型有效 FLOPs 相对硬件峰值

中心思想：MFU（Model FLOPs Utilization）把实际 token 吞吐换算成模型完成所需的 FLOPs，再与硬件理论峰值比较。先把这一步的逻辑讲清：

## 5.5 HFU：术语、估算方式与可比性限制

中心思想：HFU（Hardware FLOPs Utilization）有时用于表示设备实际执行的 FLOPs 占硬件峰值的比例。若采用这种定义，可写成：

## 5.6 多卡扩展效率与通信暴露

中心思想：比较单卡和多卡时，先说明 GPU 数量增加后，工作量如何变化。

## 5.7 把数据供给、checkpoint 和 rank 差异纳入分析

中心思想：训练跑得慢时，先根据现象选证据，不要只看 GPU utilization：

## 5.8 建立可解释的训练效率观测面板

中心思想：一张面板应按团队要回答的问题组织，而不是把能采到的指标全部堆上去：

## 5.9 案例：GPU 利用率高，训练有效吞吐却偏低

中心思想：回到开头的假设任务：GPU utilization 很高，每天有效 token 却少于计划，loss 没有明显异常。项目工程师可以按以下顺序回应：

## 5.10 面试问题与练习

中心思想：回答时先说明具体来源：NVML GPU utilization 是采样窗口内有 kernel 执行的时间比例；NVML memory utilization 是设备全局内存读写活动时间比例；MFU 则是用模型所需 FLOPs、有效 token 吞吐和对应硬件峰值计算出的估算。

### 5.10.1 问题一：GPU utilization、memory utilization 和 MFU 有什么区别？

中心思想：回答时先说明具体来源：NVML GPU utilization 是采样窗口内有 kernel 执行的时间比例；NVML memory utilization 是设备全局内存读写活动时间比例；MFU 则是用模型所需 FLOPs、有效 token 吞吐和对应硬件峰值计算出的估算。

### 5.10.2 问题二：为什么 HFU 高不一定说明训练更快？

中心思想：HFU 可能把 activation rematerialization 等额外硬件运算计入分子。这些运算可能换取显存空间或更大 batch，但不直接等于更多有效 token。

### 5.10.3 问题三：如何比较 1 卡和多卡训练的扩展效率？

中心思想：先说明固定的是总工作量还是每卡工作量，再分别使用 strong 或 weak scaling 口径。随后固定模型、精度、global/per-GPU batch、数据和软件配置，报告耗时或吞吐、rank 分布、通信暴露及 loss 变化。

### 5.10.4 练习一：为一项训练任务计算 MFU

中心思想：列出 $F_{\mathrm{model/token}}$ 的来源、有效 tokens/s、GPU 数和同一精度下的每卡 peak FLOPs/s。说明 attention、padding、MoE 或重计算如何处理，再写出至少两种会使结果不可比的条件。

### 5.10.5 练习二：设计一次训练变慢排查

中心思想：为数据等待、低效 kernel、通信暴露、rank skew 和 checkpoint 停顿各列一项支持证据、一项反证和一次复测方式。说明哪些 duration 会重叠，不能直接相加。

### 5.10.6 练习三：比较 Strong 与 Weak Scaling

中心思想：分别设计固定总 token 工作量和固定每卡 token 工作量的测量。列出对应公式、global batch 的变化、训练质量指标，以及为何两条结果不能放在同一条件下直接排名。

## 5.11 本章小结

中心思想：“GPU 很忙”只是设备活动线索。先确认 loss 和有效 token 代表训练在正确推进，再统一 tokens/s、step time 和 wall-clock 的窗口；之后用 MFU 估算有效模型计算，用 HFU 解释实际 FLOPs 的口径差异；多卡问题则区分扩展条件、rank skew 和关键路径上的通信暴露。

## 5.12 证据与教学边界

中心思想：PaLM 论文用于 MFU 定义、$6N$ 简化近似和 HFU 限制；Megatron-LM 只支持其研究中的 FLOPs 估算与并行配置影响，不外推成当前硬件性能。

## 本章面试题

中心思想：本节提供机制、估算、配置/协议、故障/安全、容量/成本、系统设计和证据边界题目，并给回答要点。
