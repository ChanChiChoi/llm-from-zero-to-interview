
# 第 22 章 训练容错：节点失败、通信失败、OOM 和自动重试

## 章节契约
- 目标：把训练故障处理设计成有证据的分类、恢复、终止和用户反馈流程。
- 前置：第 20 章日志/事件，第 21 章 checkpoint。
- 后续：第 23 章训练数据供给。
- 读者应能：区分容器/Pod/Job/worker-group/平台 attempt 的重试边界；诊断 node/GPU/NCCL/OOM/data/checkpoint/numeric failures；定义有预算的 retry 和恢复检查。
- 组织原则：按“故障证据 → 影响范围 → 可恢复动作 → 训练状态验证”组织；去掉绝对错误清单、任意重试次数、阈值和 GPU-hours 覆盖指标。

## 结构与知识范围

### 22.0 故障处理的目标

训练任务遇到故障时，平台需要判断故障影响了什么、有哪些证据、能否恢复以及用户需要采取什么动作。标记为 `failed` 或重新创建进程，都不足以证明训练状态已恢复。

### 22.1 先区分不同重启和重试层

这些动作的对象、计数和状态都不同。Kubernetes 的 retry 不会替应用恢复 optimizer 或数据游标；`torchrun` 重新启动 worker group 也要求训练代码自行从 checkpoint 加载进度。

### 22.2 节点和 GPU 故障

节点故障可能表现为 Pod Unknown/Failed、worker 失联、设备不再可见或系统事件。单个 rank 退出后，其余 rank 也可能因 collective 等待而报超时。

### 22.3 通信和 NCCL 故障

NCCL 文档建议从 diagnostics 和系统检查开始缩小范围，再调整通信参数；其 diagnostics 可验证部分实际通信路径，但不能覆盖应用代码所有状态或未来通信。先运行相应诊断并保留输出，再依据结果采取措施。

### 22.4 OOM：先辨认是哪一层内存

PyTorch 的 `memory_allocated` 反映活跃张量占用，`memory_reserved` 反映 caching allocator 管理的内存；缓存会在 `nvidia-smi` 中表现为进程仍占用显存。PyTorch memory snapshot 主要跟踪 PyTorch allocator 管理的分配，不保证涵盖直接 CUDA API 或第三方绑定的全部显存。

### 22.5 数据、存储和 checkpoint 故障

数据路径不存在、权限不足或版本解析失败通常是确定性问题，应在预检或首次访问时清楚失败。瞬时网络或对象存储错误可能适合有界重试。

### 22.6 数值不稳定与应用错误

loss/gradient 出现 NaN 或 Inf、梯度异常增大或训练指标突然改变，可能来自数据、精度、优化器、代码或恢复状态。应保存发生时间和 step、相关配置快照、worker 日志及最近健康 checkpoint，并区分已确认根因和待验证假设。

### 22.7 Retry 策略与预算

是否重试不是只看错误名称。平台需结合失败阶段、错误证据、最近 checkpoint、数据和权限状态、资源是否可替换及重试代价。

### 22.8 节点隔离与重试准确性

节点/设备隔离会影响其他任务，应由足够证据支撑。平台可以结合 GPU/驱动诊断、内核和 kubelet 事件、设备消失、网络错误以及跨任务重复症状提高置信度；用户代码异常、OOM 或 checkpoint 不兼容不能直接作为硬件故障证明。

### 22.9 故障报告

明确证据边界比给出没有依据的单一“根因”更有助于用户排查。

### 22.10 处理流程示例

本节围绕明确假设的工作负载分析设计选择和运行结果；示例用于说明推理过程，不外推为生产默认配置。

### 22.11 面试回答结构

本节围绕本章核心机制组织回答要点，要求把问题目标、系统职责、证据和工程取舍联系起来。

### 22.12 练习

本节用具体工作负载检查读者能否应用本章机制，并说明前提、证据和适用边界。

### 22.13 本章小结

训练容错需要先厘清故障证据和恢复边界。容器重启、Pod replacement、worker group restart 和平台 attempt 不等价；任何一层重启都不自动证明训练进度已恢复。

## 验收边界
- 区分 kubelet container restart、Job Pod retry、torchrun worker-group restart 和平台新 attempt。
- 重试判断基于根因证据与恢复能力；原样重试确定性配置错误或 OOM 通常无价值。
- 监控趋势、显存比例、heartbeat、loss 连续性不设置适用于所有任务的统一硬阈值。
- PyTorch memory snapshot 的可见范围有限，不等同于全部 CUDA/device memory。
- GPU/node 隔离不因用户代码错误直接触发，避免平台误隔离。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-training-fault-tolerance-2026-12-02.md)。
