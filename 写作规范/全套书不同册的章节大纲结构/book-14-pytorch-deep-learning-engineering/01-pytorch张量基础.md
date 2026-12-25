# 第 1 章 PyTorch 张量基础

假设我们要训练一个合同助手，手上有两条已经分词的请求。

## 1.0 本章范围与资料
本章以 PyTorch 2.15 官方文档为 API 语义的主要依据，参考张量属性、广播、torch.matmul、torch.bmm、torch.einsum、Tensor.view、torch.reshape、Tensor.contiguous、Tensor.expand、torch.nn.Li

## 1.1 Tensor 是什么
代码状态：本节局部片段静态审阅，未运行。

### 1.1.1 语言模型的 shape contract
我们沿同一批两条合同助手请求走一遍模型。分词后第一条有四个有效 token，第二条有三个；

## 1.2 Shape 是第一优先级
代码状态：本节局部片段静态审阅，未运行；后面的手算样例附有独立执行记录。

## 1.3 Dtype：精度、性能和数值稳定性
代码状态：本节局部片段静态审阅，未运行。

## 1.4 Device：显式管理设备
代码状态：本节局部片段静态审阅，未运行。

## 1.5 创建 Tensor 的常用方式
代码状态：本节局部片段静态审阅，未运行。

## 1.6 索引与切片
代码状态：本节局部片段静态审阅，未运行。

## 1.7 Broadcasting：自动扩展维度
代码状态：本节局部片段静态审阅，未运行。

## 1.8 unsqueeze、squeeze 和 expand
代码状态：本节局部片段静态审阅，未运行。

## 1.9 matmul：大模型里最常见的计算
代码状态：本节局部片段静态审阅，未运行。

## 1.10 bmm、mm 和 matmul 的区别
代码状态：本节局部片段静态审阅，未运行。

## 1.11 einsum：把维度关系写清楚
代码状态：本节局部片段静态审阅，未运行。

## 1.12 reshape、view 和 flatten
代码状态：本节局部片段静态审阅，未运行。

## 1.13 transpose、permute 和 contiguous
代码状态：本节局部片段静态审阅，未运行。

## 1.14 Stride：理解 contiguous 的关键
代码状态：本节局部片段静态审阅，未运行。

## 1.15 cat 和 stack
代码状态：本节局部片段静态审阅，未运行。

## 1.16 mask 的常见写法
代码状态：本节局部片段静态审阅，未运行。

## 1.17 in-place 操作的风险
代码状态：本节局部片段静态审阅，未运行。

## 1.18 调试 Tensor 的实用清单
代码状态：本节局部片段静态审阅，未运行。

## 1.19 最小可运行 PyTorch 张量审计 demo
下面的 CPU/GPU 自适应 demo 沿用 1.1.1 的两条输入 [[1,5,9,2,0],[1,7,8,0,0]]，把 shape 表里的对象落到实际张量上。

## 1.20 一个完整的张量审计过程
代码状态：audittensor 片段静态审阅，未运行；

## 1.21 章末练习

### 练习一：shape contract
给定 B=3、T=17、dmodel=768、H=12、V=32000，写出 embedding、Q/K/V、attention score、合并多头和 LM loss flatten 后的 shape。

### 练习二：广播方向
构造 scores: [2, 4, 5, 5] 和 paddingmask: [2, 5]，分别写出 key mask 与 query mask 的广播形状。

### 练习三：layout 与复制
创建一个 [2, 3, 4] tensor，交换两个维度后比较 view、reshape 和 contiguous().view 的行为。

### 练习四：dtype 和取值
让一个浮点 tensor 经过 .long() 后作为 embedding 索引。

### 练习五：mask 的有限值
构造一个 query 没有任何合法 key 的 attention 行，比较使用 -inf 和有限大负数时 softmax 的结果。

### 练习六：cat、stack 与 padding
给出三个不同长度的 token 序列，设计一个 collate 函数返回 padded ids、attention mask 和 labels mask。

### 练习七：端到端审计
运行本章 demo，把 numheads、padding 位置和 dtype 至少各改一次。

## 1.22 资料与证据边界
本章优先依据 PyTorch 2.15 官方 API 和说明文档：

## 1.23 本章小结
沿着两条请求从 token ID 走到 loss，PyTorch 张量基础最终要形成这些工程判断：

## 本章面试题
8 道题，每题含问题与回答要点；覆盖 shape/状态/手算、代码与故障定位、实验设计与工程边界。
