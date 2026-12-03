# 第 45 章 训练故障定位：loss 异常、hang、OOM、通信慢和 I/O 慢

本章教读者从训练作业症状走到可验证的根因假设。主线以作业阶段、最早停止推进的 rank、step/batch、资源/通信/存储证据和运行版本为锚点，逐层缩小范围。训练容错和 checkpoint 基础由第21、22章承接；本章侧重故障发生时怎样诊断。

PyTorch、NCCL 和集群行为随版本、拓扑与部署而异。文中仅把官方文档中的诊断功能作为明确标版本的例子；不提供未经验证的通用阈值、生产环境开关组合或“改一个环境变量就会修复”的结论。

## 45.0 本章范围：从训练症状到可验证的根因

区分训练质量、作业进度、设备资源、通信和数据供给等故障类别，解释它们可能互相造成表象。读者应知道何时需要算法/数据排查、何时进入分布式系统和存储诊断。

## 45.1 建立故障时间线与证据基线

从作业提交、排队、启动、最后成功 step、错误发生、重试和恢复事件重建时间线。记录 job/run、rank、node、step、代码/配置/数据版本、日志与状态；在修改参数或重启前保存最早异常和现场。

## 45.2 Loss spike 与训练质量退化

区分短期 mini-batch 波动、聚合口径变化、持续趋势、train/eval 分歧和真实训练不稳定。检查数据批次、有效 token/样本数、目标/mask、学习率、优化器、模型/词表配置与版本差异；不用固定相对变化阈值作为根因判定。

## 45.3 NaN/Inf 与数值异常

追踪第一个非有限值出现于输入、forward、loss、梯度还是 optimizer 更新；保留触发 step 和可复核 batch，检查 precision、动态 loss scaling、自定义算子及值域。以 PyTorch anomaly detection 为具体调试例子，并注明其可能减慢执行，不作为长期训练设置。

## 45.4 Loss 不下降与参数未更新

先确认有效样本与 loss mask，再确认预期参数有梯度、optimizer.step 真的发生、学习率和冻结配置符合预期。小样本 overfit 可作为局部验证手段，但不是所有任务的完整正确性证明；需区分没有学习信号、梯度为零和更新链路未执行。

## 45.5 Hang、straggler 与最早异常 rank

定义“作业状态仍在运行但进度停止”，通过 heartbeat、last step、每 rank 最后操作、worker 和节点状态找最早异常点。区分某个 rank 先退出/阻塞、数据 worker 卡住、collective 次序/shape 不一致与网络通信故障。PyTorch distributed debug 能提供一致性检查的版本特定例子。

## 45.6 OOM：先分内存域和发生阶段

先识别 GPU device memory、CPU RAM、pinned memory、shared memory 或 checkpoint/storage 阶段，再定位 forward/backward/optimizer/eval/communication 等生命周期阶段。区分 PyTorch allocator allocated/reserved 与设备整体使用；PyTorch memory snapshot 看不到直接由 CUDA API 或 NCCL 等外部库分配的全部显存。

## 45.7 通信慢与 collective 故障

区分通信耗时升高、rank 间计算不平衡、collective 未对齐和网络/拓扑错误。比较同一 step 的 per-rank 时间、collective 类型与 tensor shape、首次异常、拓扑/接口状态及 NCCL 日志；先按 NCCL 官方诊断层次检查 GPU、网络、runtime 和日志，再评估调优参数，不将 timeout rank 自动认作根因。

## 45.8 慢 step 与 GPU 利用率低

用对齐的 profiler/timeline 区分数据等待、CPU dispatch、GPU kernel、同步/通信、保存和评估。解释异步执行、重叠与同步点为何让阶段时间不能随意相加；使用针对性采样窗口，考虑 profiler 对运行开销的影响。

## 45.9 数据与 I/O 慢

沿样本读取、解压/解码、tokenize/transform、worker queue、共享内存和 host-to-device transfer 拆分耗时。比较 GPU 等待与数据等待证据，定位小文件、远端存储、CPU preprocessing、缓存和 worker 配置；worker 数量需按工作负载、CPU、存储位置和内存约束调优。

## 45.10 Checkpoint 与恢复后异常

检查保存的各阶段、manifest/完成标记、权重和优化器等运行状态、校验结果、存储路径与恢复日志。恢复后对照 global step、scheduler、precision/loss scaler、RNG、数据 sampler/cursor、并行拓扑和版本；指出特定 checkpoint 格式对跨 PyTorch 版本兼容性不作通用保证。

## 45.11 比较代码、配置、数据与环境

将异常 run 与正常基线按 code commit、镜像/依赖、超参、并行策略、模型/数据版本、tokenizer、硬件拓扑和启动配置对照。逐项标出测量口径也发生变化的部分，避免把数据集或评估流程变化误判为训练回归。

## 45.12 最小复现与受控实验

固定必要的代码、配置、数据修订和触发 batch，逐步缩小样本、rank、节点或算子范围。说明单机复现失败不排除分布式时序问题；每轮只改变可解释的因素，比较现象是否随假设改变。

## 45.13 贯穿场景：一个 rank 卡在数据供给，其他 rank 等待 collective

按时间顺序组合作业事件、step/heartbeat、rank 日志、loader 状态、NCCL 诊断、数据/存储指标和最近版本变更，区分可观察事实、候选原因和验证动作。展示 collective timeout 可以是下游症状，之后如何修复数据等待并验证恢复。

## 45.14 常见误区

纠正“最后报错的 rank 就是根因”“GPU 利用率低就加 batch”“OOM 只靠减 batch”“NCCL timeout 必然是网络”“只加载权重就完成训练恢复”“单卡跑通就证明多机无问题”等简化判断。

## 45.15 面试讨论

要求候选人排查一次 loss NaN、多机 hang、OOM 或 step time 回归；回答需要先保护现场，指出证据采集顺序和根因分层，再提出最小验证实验、影响面和恢复办法。

## 45.16 练习

设计一个异常训练 run 的证据时间线；区分 NaN 出现阶段；分析 CUDA OOM 记录与设备总显存不一致；定位 collective timeout 的最早异常 rank；分解 data wait 与 profiler trace；检查 checkpoint 恢复状态；设计不会混淆数据/配置差异的最小复现。

## 45.17 小结

归纳故障定位的路径：先确认现象和影响，保存现场；按时间和 rank 找最早异常；用版本、step、batch 和资源信号建立因果假设；通过受控实验验证；在恢复后检查状态连续性并记录证据边界。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-training-fault-diagnosis-2026-12-02.md)。
