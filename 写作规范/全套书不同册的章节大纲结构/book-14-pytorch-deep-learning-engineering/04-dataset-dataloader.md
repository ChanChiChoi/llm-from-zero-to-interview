# 第 4 章 Dataset 与 DataLoader

Dataset 和 DataLoader 是 PyTorch 里把“原始数据”变成“可训练 batch”的核心组件。

## 4.0 本章范围与资料
本章以 PyTorch 官方 torch.utils.data、Dataset、IterableDataset、DataLoader、default collate、sampler、DistributedSampler、worker seed、workerinitfn、pinmemory、persi

## 4.1 为什么数据管线很重要
很多训练问题表面看像模型问题，根因其实在数据管线。

### 4.1.1 样本、batch 和有效监督的约束
先拿两个 token 序列检查一批数据里“模型看到了什么、实际要预测什么”。

## 4.2 Dataset 的两种基本范式
PyTorch 里最常见的是两类 Dataset：map-style dataset 和 iterable-style dataset。

### 4.2.1 map-style Dataset
map-style Dataset 必须能按 key 取样；

### 4.2.2 iterable-style Dataset
iterable-style Dataset 适合流式数据或无法预先知道总长度的数据。

## 4.3 一个最小可训练文本 Dataset
大模型训练里最常见的数据结构不是单个数值，而是 token 序列。

## 4.4 DataLoader 解决什么问题
DataLoader 负责把 Dataset 取出的样本变成训练循环可直接消费的 batch。

## 4.5 batch 是怎么拼起来的
如果样本结构简单，DataLoader 默认会尝试把样本堆成张量。

## 4.6 collate_fn：batch 组装的关键
collatefn 接收一个样本列表，输出一个 batch。

### 4.6.1 变长序列 padding
最常见的做法是把一个 batch 里所有序列 pad 到同样长度。

### 4.6.2 labels 的 padding
监督学习时 labels 也可能需要 padding。

### 4.6.3 一个更完整的 collate_fn
代码片段，静态审阅，未运行。

## 4.7 padding 的方向和坑
padding 不只是“补零”，还要注意方向。

### 4.7.1 right padding
右侧 padding 最常见：

### 4.7.2 left padding
左侧 padding 常见于某些生成推理场景：

### 4.7.3 常见坑
1. padding token 被算进 loss。

## 4.8 packing：把多个短样本拼进一个长序列
除了 padding，还有一种提高 token 利用率的方法叫 packing。

### 4.8.1 为什么需要 packing
如果 batch 中很多样本都很短，单纯 padding 会浪费大量计算。

### 4.8.2 简化 packing 示例
代码片段，静态审阅，未运行。

### 4.8.3 packing 的风险
1. 样本边界要处理清楚。 2. labels 和 mask 要正确切分。

## 4.9 shuffle、sampler 和 batch_sampler
DataLoader 里控制“怎么取样”的几个概念容易混淆。

### 4.9.1 shuffle
对 map-style Dataset，shuffle=True 会让 DataLoader 选择随机采样顺序；

### 4.9.2 sampler
sampler 决定“按什么顺序取样本索引”。

### 4.9.3 batch_sampler
batchsampler 直接产出一批索引，而不是单个索引。

## 4.10 按长度分桶：减少 padding 浪费
语言模型训练里，长度差异很大时常用 bucket sampler。

## 4.11 DataLoader 的性能参数
几个最常见的参数：

### 4.11.1 num_workers
numworkers 决定用多少个子进程并行读数据。

### 4.11.2 pin_memory
pinmemory=True 可以让 CPU 内存页锁定，通常有助于加快数据拷贝到 GPU。

### 4.11.3 persistent_workers
persistentworkers=True 可以让 worker 在多个 epoch 间保持存活，减少反复启动开销。

### 4.11.4 prefetch_factor
prefetchfactor 控制每个 worker 预先加载多少个 batch。

## 4.12 分布式训练中的数据切分
多卡训练时，不能让每张卡都看到完全一样的数据顺序，否则等于重复训练。

## 4.13 一个完整的数据管线例子
把 A、B 两条样本沿着程序的调用顺序走一遍，能看到每个组件负责什么。

## 4.14 常见 bug 与排查顺序

### 4.14.1 collate_fn 报错
常见原因：

### 4.14.2 数据加载特别慢
常见原因：

### 4.14.3 每个 epoch 顺序都一样
常见原因：

### 4.14.4 loss 异常偏小
常见原因：

### 4.14.5 多卡训练样本重复
常见原因：

## 4.15 最小可运行 DataLoader 审计 demo
下面把 4.1.1 的 A、B 样本扩展为六条变长序列：前两条仍是 [11,12,13,14] 和 [21,22]，其余四条用于展示长度分桶和 rank 切分。

## 4.16 从数据异常反推管线问题
数据管线的排查应从“单样本、单 batch、单 epoch、全分布式”逐层扩大。

### 4.16.1 单样本 contract
先固定几个样本，检查字段是否齐全、token 是否为整数、长度是否在允许范围内、空样本如何处理、label 是否与输入共享同一 tokenizer 和版本。

### 4.16.2 单 batch contract
检查每个字段的 shape、dtype、device、有效 token 数和 padding 位置。

### 4.16.3 单 epoch contract
记录样本 id、有效 token 数、padding ratio、空/异常样本数和 batch 等待时间。

### 4.16.4 全训练 contract
再观察吞吐、GPU 利用率、CPU 利用率、内存峰值、异常样本重试和 epoch 边界。

## 4.17 常见误区
1. 以为 Dataset 要负责 batch 组装。

## 4.18 章末练习
1. 写一个 Dataset，返回文本和长度两个字段。

## 4.19 资料与证据边界
本章接口事实固定按 PyTorch 2.15 官方文档核验。

## 4.20 本章总结
Dataset 负责单样本逻辑，DataLoader 负责 batch 组装和并行加载，collatefn 负责把变长或复杂样本整理成训练可用的张量结构。

## 本章面试题
8 道题，每题含问题与回答要点；覆盖 shape/状态/手算、代码与故障定位、实验设计与工程边界。
