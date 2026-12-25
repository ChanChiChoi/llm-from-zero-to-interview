# 第 2 章 Autograd 与反向传播

Autograd 是 PyTorch 把数学公式变成可训练模型的核心机制。

## 2.0 本章范围与资料
本章以 PyTorch 2.15 官方 Autograd 文档为 API 语义依据，参考 automatic differentiation、autograd mechanics、torch.autograd.grad、Tensor.backward、Tensor.detach、torch.nogr

## 2.1 为什么需要 Autograd
训练的实际问题是：模型答错以后，怎样知道每个参数该往哪个方向改、要改多少？

### 2.1.1 计算图、局部导数与参数更新
继续刚才的单样本。模型先计算预测值 $\hat y=wx+b$，再用半平方误差 $L=\frac12(\hat y-y)^2$ 衡量它离目标多远。

## 2.2 动态计算图：前向时构建，反向后释放
PyTorch 使用动态计算图，也常被称为 define-by-run。

## 2.3 requires_grad 决定是否跟踪梯度
在第 2.1 节的训练例子里，输入 x 和目标 target 是已知数据，模型参数 w、b 才是要训练的对象。

## 2.4 叶子张量、非叶子张量和 .grad
沿用线性模型例子：w 和 b 是直接创建的训练参数，属于叶子张量；

## 2.5 backward 做了什么
回到第 2.1 节那次线性模型训练：前向得到 loss=4.5，手算得到 w 的梯度是 -6、b 的梯度是 -3。

## 2.6 梯度会累积，不会自动清零
回到第 2.1 节的 w、b：第一次 loss.backward() 后，.grad 分别是 -6 和 -3。

## 2.7 detach：切断计算图
detach() 会返回一个与原 tensor 共享数据、但不再连接当前计算图的新 tensor；

## 2.8 no_grad 和 inference_mode
torch.nograd() 用于关闭梯度记录，常用于验证和推理：

## 2.9 in-place 操作为什么容易破坏反向传播
PyTorch 中以下划线结尾的操作通常是 in-place 操作，例如：

## 2.10 常见 Autograd 报错与定位方法

### 2.10.1 grad 是 None
常见原因：

### 2.10.2 loss 不下降
loss 不下降不一定是 autograd 问题，但可以先排除几类梯度问题。

### 2.10.3 backward through graph a second time
常见原因：

### 2.10.4 element does not require grad
典型报错：

## 2.11 autograd.grad、二阶梯度和高阶求导
除了 loss.backward()，PyTorch 还提供 torch.autograd.grad，用于直接返回某些输入的梯度，而不是累积到 .grad 上。

## 2.12 hook：观察和修改梯度
hook 可以在反向传播时观察梯度，常用于 debug。

## 2.13 训练循环里的正确顺序
标准训练 step 通常是：

## 2.14 大模型工程中的 Autograd 边界
在大模型训练里，autograd 问题通常不只出现在简单的 loss.backward()，而是出现在模块边界和工程优化里。

### 2.14.1 LoRA 和参数冻结
LoRA 微调时，常见目标是只训练 adapter 参数：

### 2.14.2 梯度检查点
Gradient checkpointing 会在 forward 时不保存部分中间激活，backward 时重新计算它们，以计算换显存。

### 2.14.3 混合精度和 GradScaler
混合精度训练中，autograd 仍然负责求导，但部分 forward/backward 以 fp16/bf16 执行。

### 2.14.4 分布式训练
在 DistributedDataParallel 中，每个 rank 前向和反向自己的 mini-batch。

## 2.15 最小可运行 Autograd 审计 demo
下面用一个 demo 同时检查标量梯度、向量输出的外部梯度、leaf / non-leaf、retaingrad、梯度累积、detach、nograd、optimizer 训练顺序和缺失梯度排查。

## 2.16 Debug 清单
遇到梯度问题时，可以按下面顺序查：

## 2.17 从现象到根因：一份梯度审计路径
Autograd 的知识只有在遇到异常时才真正变成工程能力。

### 2.17.1 参数的梯度为 `None`
先问这个参数是否应该参与当前 loss。被冻结的参数、条件分支没有执行的模块、只在另一个任务头中使用的参数，都可能合法地没有梯度；

### 2.17.2 梯度有值但 loss 不下降
这时不能继续只盯着 Autograd。需要检查梯度的方向和尺度、学习率、标签与 mask、参数是否真的被 step 更新、数据是否重复，以及模型是否处于 train() 模式。

### 2.17.3 第二次 backward 报错
先确认是不是在同一张图上重复反传。多个 loss 如果共享同一份 forward 结果，可以把它们按目标权重合成为一个标量后一次 backward；

### 2.17.4 loss 不需要梯度
loss.item() 之后重新包装一个 torch.tensor(..., requiresgrad=True) 不会恢复原图。

### 2.17.5 梯度出现 NaN 或 Inf
先定位第一个出现非有限值的模块，再检查输入范围、softmax / log / 除法、学习率、混合精度缩放和 mask。

## 2.18 常见误区
1. 以为 model.eval() 会关闭梯度。它不会，关闭梯度要用 nograd() 或 inferencemode()。

## 2.19 小练习
1. 写一个标量函数 y = x 3 + 2 x，用 autograd 验证在 x=2 时的梯度。

## 2.20 资料与证据边界
本章关于 Autograd 行为、上下文管理器和 API 参数的描述，优先依据 PyTorch 官方资料：

## 2.21 本章总结
Autograd 的核心是动态计算图和链式法则。PyTorch 在 forward 时记录可求导操作，在 loss.backward() 时沿图反向传播，把梯度累积到叶子参数的 .grad 上。

## 本章面试题
8 道题，每题含问题与回答要点；覆盖 shape/状态/手算、代码与故障定位、实验设计与工程边界。
