# 第 8 章 Debug 与 Profiling

深度学习工程能力的一大分水岭，不是能不能把模型跑起来，而是模型出问题时能不能快速定位。

## 8.0 本章范围与资料
本章参考已核对 PyTorch 官方 torch.autograd.detectanomaly / setdetectanomaly、CUDA semantics、CUDA memory management、torch.cuda.memoryallocated / memoryreserved、t

## 8.1 Debug 的基本原则
遇到训练问题时，不要一上来改模型结构或调学习率。更稳的顺序是：

### 8.1.1 从一个 batch 沿训练路径找第一个异常
假设你接手一个 causal LM 训练任务：loss 偶尔变成 NaN，训练速度也比上周慢。

## 8.2 打印 tensor 元信息
很多 bug 一打印 tensor 元信息就能定位。

## 8.3 Shape debug
Shape 错误是最常见的 PyTorch bug。

## 8.4 Dtype debug
Dtype 错误常见于 embedding、loss、mask 和混合精度。

## 8.5 Device debug
Device mismatch 是另一个高频错误。

## 8.6 NaN 和 Inf debug
NaN 是训练中最危险的问题之一。先判断 NaN 出现在：

## 8.7 anomaly detection
PyTorch 提供 anomaly detection，能帮助定位 backward 报错来源。

## 8.8 梯度 debug
loss 不下降时，先确认梯度是否存在。

## 8.9 hook 调试中间激活
如果怀疑某一层输出异常，可以用 forward hook。

## 8.10 OOM debug
OOM 需要区分是“瞬间峰值太高”还是“显存持续增长”。

## 8.11 DataLoader 性能 debug
GPU 利用率低，不一定是模型慢，可能是 DataLoader 没能及时产出 batch。

## 8.12 性能 profiling 的基本思路
性能优化前要先 profiling。不要凭感觉优化。

## 8.13 torch.profiler 入门
PyTorch 提供 torch.profiler 用于分析 CPU/GPU 时间。

## 8.14 常见性能瓶颈

### 8.14.1 小 batch 导致 GPU 利用率低
小 batch 下 GPU 可能吃不满。解决思路：

### 8.14.2 DataLoader 慢
解决思路：

### 8.14.3 CPU-GPU 拷贝慢
解决思路：

### 8.14.4 通信慢
分布式中常见。解决思路：

### 8.14.5 `torch.compile` 的正确性与性能核验
torch.compile 把可捕获的 PyTorch 计算交给编译路径执行。

## 8.15 训练结果异常的系统排查

### 8.15.1 loss 不下降
排查：

### 8.15.2 train loss 降，val loss 不降
可能原因：

### 8.15.3 训练很快但效果很差
可能原因：

## 8.16 分布式 debug
分布式问题最重要的是确认每个 rank 的状态。

## 8.17 一个实用 debug checklist
遇到训练异常，可以按这个顺序查：

## 8.18 一个最小可复现 bug 的写法
当你遇到复杂 bug，最有效的方法是构造最小复现。

## 8.19 最小可运行 debug/profiling 审计 demo
下面这个 demo 在 CPU 上即可运行。它把本章的核心检查点串起来：tensor 元信息、causal LM shift loss 对齐、finite 检查、forward hook、梯度范数、optimizer 参数覆盖、简单 step 计时，以及可选的 torch.profiler 入口。

## 8.20 常见误区
1. 一看到 loss 不下降就改模型结构，不先查数据和 loss。

## 8.21 小练习
1. 写一个 debugtensor 函数，打印 shape、dtype、device 和 contiguous 状态。

## 8.22 资料与证据边界
本章关于调试、异常检测、CUDA 计时、Profiler 和性能调优的 API 语义，优先依据 PyTorch 官方资料：

## 8.23 本章总结
Debug 和 profiling 的核心是把问题分层。

## 本章面试题
8 道题，每题含问题与回答要点；覆盖 shape/状态/手算、代码与故障定位、实验设计与工程边界。
