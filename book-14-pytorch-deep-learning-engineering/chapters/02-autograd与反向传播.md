# 第 2 章：Autograd 与反向传播

Autograd 是 PyTorch 把数学公式变成可训练模型的核心机制。你写 `loss.backward()` 时，PyTorch 会沿着前向计算留下的计算图，从 loss 反向追踪到模型参数，自动计算每个参数的梯度。

很多人能写训练代码，但一遇到梯度为 `None`、显存莫名增长、`Trying to backward through the graph a second time`、`one of the variables needed for gradient computation has been modified by an inplace operation` 这类问题，就不知道从哪里查。原因通常不是反向传播公式不会，而是没有真正理解 PyTorch 的动态计算图、叶子张量、梯度累积、`detach`、`no_grad` 和 in-place 操作之间的关系。

本章目标不是重新推导所有神经网络反向传播公式，而是把 PyTorch Autograd 在工程里的工作方式讲清楚：哪些 tensor 会记录梯度，计算图什么时候创建和释放，为什么梯度会累积，为什么推理阶段要关掉梯度，什么时候应该 `detach`，什么时候不该 `detach`，以及如何排查训练脚本里的梯度问题。

## 2.0 本章范围与资料

本章以 PyTorch 2.15 官方 Autograd 文档为 API 语义依据，参考 automatic differentiation、autograd mechanics、`torch.autograd.grad`、`Tensor.backward`、`Tensor.detach`、`torch.no_grad`、`torch.inference_mode`、anomaly detection、`Optimizer.zero_grad`、activation checkpointing、AMP 和 DDP 文档，并结合前序数学基础与张量基础。版本化文档给出公开接口边界，不代表其他版本、设备或自定义算子的行为；文末列出可直接核验的资料入口。

本章只聚焦 PyTorch Autograd 的工程主线：动态计算图、链式法则、`requires_grad`、叶子张量、`.grad`、`backward`、vector-Jacobian product、梯度累积、`zero_grad`、`detach`、`no_grad` / `inference_mode`、in-place 风险、`autograd.grad`、hook、训练循环顺序和梯度 debug。它不展开完整自动微分理论、CUDA backward kernel、`torch.func`、分布式 autograd 或编译器级图优化；这些主题需要单独讨论。文中的数值实验是教学构造，性能和显存结论仍需在目标硬件、版本和 batch 配置上复测。

## 2.1 为什么需要 Autograd

训练的实际问题是：模型答错以后，怎样知道每个参数该往哪个方向改、要改多少？先把一次训练缩成一个能手算的小例子：输入是 $x=2$，目标值是 $y=5$，当前线性模型参数为 $w=1,b=0$，所以预测值是 $2$，和目标相差 $3$。下面会沿着“预测—误差—梯度—参数更新”看 Autograd 做了哪一段工作。

真实大模型把这个过程扩展到 embedding、attention、MLP、归一化和大量参数上。如果每个算子都手写反向传播，几乎不可维护。Autograd 记录实际执行的前向操作，再按链式法则计算梯度；优化器随后读取梯度并更新参数。这两步相关，但职责不同。

这就是 PyTorch 训练代码通常长这样：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(input_ids)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

> **代码状态：代码片段，静态审阅，未运行。**

`zero_grad()` 清掉上一轮留在参数上的梯度；前两行执行前向计算，`backward()` 触发反向传播，`step()` 使用本轮梯度更新参数。实际代码通常在下一轮 forward 前清梯度；完整顺序见第 2.13 节。

### 2.1.1 计算图、局部导数与参数更新

继续刚才的单样本。模型先计算预测值 $\hat y=wx+b$，再用半平方误差 $L=\frac12(\hat y-y)^2$ 衡量它离目标多远。这里的半平方误差是为了让手算更简洁的教学目标，不是声称它是所有任务的 loss。

| 阶段 | 代入本例 | 结果 | 这一步回答什么 |
| --- | --- | --- | --- |
| 前向预测 | $\hat y=1\times2+0$ | $2$ | 当前参数给出了什么预测？ |
| 计算损失 | $L=\frac12(2-5)^2$ | $4.5$ | 预测和目标相差多少？ |
| 损失对预测的梯度 | $\frac{\partial L}{\partial\hat y}=\hat y-y$ | $-3$ | 预测往哪边变能减小损失？ |
| 损失对权重的梯度 | $\frac{\partial L}{\partial w}=(\hat y-y)x$ | $-6$ | 权重变化如何影响预测？ |
| 损失对偏置的梯度 | $\frac{\partial L}{\partial b}=\hat y-y$ | $-3$ | 偏置变化如何影响预测？ |

这些数不是 Autograd 的内部节点名称，而是沿这条计算链得到的局部量。图可以简写成：

~~~text
x, w ──乘法──┐
              ├─加偏置──> 预测 y_hat ──与目标比较──> loss
b ────────────┘
目标 y ──────────────────────────────────────────┘
反向：loss 的梯度依次经过平方误差、加法、乘法，回到 w 和 b
~~~

链式法则说的是：沿一条路径往回走时，把每个局部导数相乘。对权重 $w$，本例中是“损失对预测的变化”乘“权重对预测的影响”：

~~~math
\frac{\partial L}{\partial w}
=\frac{\partial L}{\partial\hat y}
\frac{\partial\hat y}{\partial w}
=(\hat y-y)x=-3\times2=-6
~~~

偏置以 $1$ 倍进入预测，因此 $\partial L/\partial b=(\hat y-y)\times1=-3$。真实网络有很多层，但每个可微操作只需提供局部导数，Autograd 就能沿前向实际经过的图把它们组合起来。模型参数的梯度记为 $g_\theta=\partial L/\partial\theta$。

本例两个参数的梯度都是负数。梯度下降会从参数中减去“学习率乘梯度”，所以 $w$、$b$ 都增加，预测值也随之升高并靠近目标 $5$；负号说明的是当前局部方向，不是要求参数取负值。

梯度告诉优化器该往哪边走，但 `backward()` 本身不会改参数。以学习率 $\eta=0.1$ 做一次 SGD 更新：

~~~math
\theta_{\mathrm{new}}=\theta-\eta g_\theta
~~~

所以 $w$ 从 $1$ 变成 $1-0.1\times(-6)=1.6$，$b$ 从 $0$ 变成 $0-0.1\times(-3)=0.3$。新预测为 $1.6\times2+0.3=3.5$，半平方误差降为 $\frac12(3.5-5)^2=1.125$。这个单步变化是教学构造，只用于看清梯度如何影响参数，不是对真实模型训练效果的保证。

下面的代码把同一条链交给 PyTorch：`backward()` 计算并累积梯度，`step()` 才更新参数。

```python
import torch

x = torch.tensor(2.0)
target = torch.tensor(5.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
optimizer = torch.optim.SGD([w, b], lr=0.1)

optimizer.zero_grad(set_to_none=True)
prediction = w * x + b
loss = 0.5 * (prediction - target).square()
loss.backward()
print({
    "prediction": prediction.item(),
    "loss": loss.item(),
    "w_grad": w.grad.item(),
    "b_grad": b.grad.item(),
})
optimizer.step()
print({"w": w.item(), "b": b.item()})
```

> **代码状态：代码片段，静态审阅，未运行。**

标量 loss 对自身的初始梯度默认是 $1$。如果反向传播的输出是向量，则需要给 `backward(gradient)` 提供外部梯度；它指定要计算哪个向量-雅可比积（vector-Jacobian product，$v^TJ$），不是要求框架显式构造完整 Jacobian。第 2.5 节会用一组数字走完这类计算。

普通训练中，模型参数是叶子张量，`backward()` 把梯度累积到它们的 `.grad`；中间 tensor 默认不保留 `.grad`。累积、`detach()`、梯度模式和计算图生命周期不是同一个操作，后面分别讲清：第 2.2–2.4 节看图和叶子，第 2.6 节看梯度累积，第 2.7–2.9 节看截断、关图和原地修改。

## 2.2 动态计算图：前向时构建，反向后释放

PyTorch 使用动态计算图，也常被称为 define-by-run。意思是：代码每执行一次前向，就根据实际执行路径构建一张新的计算图。

前向操作只有在梯度模式开启且有输入需要梯度时才会进入反向图；每次迭代都会根据本次实际运行路径重新建立图。见 [PyTorch 2.15 Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html)。

回到上一节的线性模型。每次前向都会把乘法、加法和误差计算连成一张图；`loss.grad_fn` 可以看到 loss 是由哪个反向操作产生的，随后反向会把梯度送回 `w` 和 `b`：

```python
import torch

x = torch.tensor(2.0)
target = torch.tensor(5.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
prediction = w * x + b
loss = 0.5 * (prediction - target).square()

print(loss)          # tensor(4.5000, grad_fn=<MulBackward0>)
print(loss.grad_fn)  # 记录 loss 由什么反向函数产生

loss.backward()
print(w.grad)  # tensor(-6.)
print(b.grad)  # tensor(-3.)
```

> **代码状态：代码片段，静态审阅，未运行。**

这里输入 `x` 和目标 `target` 是常量，`w`、`b` 是需要训练的叶子张量。只要梯度模式开启且可求导操作的输入中有需要梯度的张量，相关操作就会被 Autograd 记录；`loss` 因而带有 `grad_fn`，反向后梯度落到 `w.grad` 和 `b.grad`。这就是前向图与上一节数值轨迹的一一对应。

动态计算图的特点是：

1. 每次 forward 都会重新构图。
2. Python 控制流可以自然参与建图，例如 `if`、`for`、递归。
3. backward 默认会释放中间激活和计算图，节省显存。
4. 如果需要对同一张图反向多次，必须显式指定 `retain_graph=True`，但工程中应谨慎使用。

例如：

```python
x = torch.tensor(2.0, requires_grad=True)
y = x * x

y.backward()
y.backward()  # RuntimeError
```

> **代码状态：代码片段，静态审阅，未运行。**

第二次 `backward()` 会报错，典型信息是：

```text
Trying to backward through the graph a second time
```

原因是第一次反向传播后，PyTorch 已经释放了计算图中保存的中间结果。通常正确做法不是随手加 `retain_graph=True`，而是重新执行一次 forward：

```python
x = torch.tensor(2.0, requires_grad=True)

y = x * x
y.backward()

x.grad = None
y = x * x
y.backward()
```

> **代码状态：代码片段，静态审阅，未运行。**

`retain_graph=True` 适用于确实需要从同一张图上做多次 backward 的场景，例如某些多 loss 分开反传、梯度惩罚、二阶梯度实验。但在普通训练循环里，如果加它只是为了让报错消失，往往会造成显存持续增长。

把一次训练 step 的图和梯度分开看，能避免把“清梯度”“反向”“更新参数”误认为同一件事：

| 时点 | 计算图状态 | 叶子参数 `.grad` 状态 |
| --- | --- | --- |
| `zero_grad(set_to_none=True)` | 不创建或释放计算图 | 将已优化参数的梯度置为 `None` |
| 本轮 forward | 梯度模式开启且有输入需梯度时记录本轮图 | 通常还没有本轮反向贡献 |
| 本轮 `backward()` | 使用前向保存值；默认结束后释放本轮反向所需状态 | 把本轮梯度加到现有 `.grad` |
| `optimizer.step()` | 读取梯度并更新参数，不会替你建立新图 | 梯度仍保留，直至再次清理或覆盖 |
| 下一轮 forward | 根据更新后的参数和实际执行路径重建新图 | 若未清理，下一轮 `backward()` 仍会继续累积旧值 |

表中也能看出，反向传播后的梯度和计算图有不同生命周期：默认释放图不等于清空 `.grad`；清空 `.grad` 也不能恢复已经释放的图。

## 2.3 requires_grad 决定是否跟踪梯度

在第 2.1 节的训练例子里，输入 `x` 和目标 `target` 是已知数据，模型参数 `w`、`b` 才是要训练的对象。给参数设置 `requires_grad=True` 后，Autograd 会记录依赖它们的可微运算；这样 loss 才能把梯度传回参数。

```python
import torch

x = torch.tensor(2.0)
target = torch.tensor(5.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

prediction = w * x + b
loss = 0.5 * (prediction - target).square()
print(x.requires_grad, target.requires_grad)  # False False
print(w.requires_grad, b.requires_grad)       # True True
print(loss.requires_grad)                     # True

loss.backward()
print(w.grad, b.grad)  # tensor(-6.), tensor(-3.)
```

> **代码状态：代码片段，静态审阅，未运行。**

只要一个操作的输入中有 tensor 需要梯度，并且这个操作本身可求导，输出通常也会带上 `requires_grad=True`。

对模型参数来说，`requires_grad=True` 通常由 `nn.Parameter` 自动设置：

```python
import torch.nn as nn

linear = nn.Linear(4, 2)

for name, param in linear.named_parameters():
    print(name, param.requires_grad)
```

> **代码状态：代码片段，静态审阅，未运行。**

输出一般是：

```text
weight True
bias True
```

如果要冻结某些参数，可以设置：

```python
for param in model.backbone.parameters():
    param.requires_grad = False
```

> **代码状态：代码片段，静态审阅，未运行。**

冻结参数后，这些参数不会累积梯度，也不会被优化器更新。微调大模型时，常见做法是冻结 base model，只训练 LoRA adapter 或某些 head；或者先冻结底层，再逐步解冻。

需要注意：冻结参数不等于整段 forward 都不建图。如果后续仍有可训练参数依赖这些中间结果，PyTorch 仍可能需要保留部分计算用于梯度传递。真正的推理阶段应该使用 `torch.no_grad()` 或 `torch.inference_mode()`。

## 2.4 叶子张量、非叶子张量和 .grad

沿用线性模型例子：`w` 和 `b` 是直接创建的训练参数，属于叶子张量；`prediction` 和 `loss` 是运算结果，属于非叶子张量。理解这一区别，就能看懂为什么 `backward()` 后参数有 `.grad`，而中间结果默认没有。

简单说：

1. 用户直接创建、且没有由其他可求导操作产生的 tensor，通常是叶子张量。
2. `nn.Parameter` 是叶子张量。
3. 由计算产生的中间结果通常是非叶子张量。
4. 默认只有叶子张量的 `.grad` 会在 `backward()` 后被保留下来。

用同一条计算链确认：

```python
import torch

x = torch.tensor(2.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
prediction = w * x + b
loss = 0.5 * (prediction - 5.0).square()

print(w.is_leaf, b.is_leaf)             # True True
print(prediction.is_leaf, loss.is_leaf) # False False

loss.backward()

print(w.grad, b.grad)              # 有值
print(prediction.grad)             # 默认是 None，并可能出现 warning
```

> **代码状态：代码片段，静态审阅，未运行。**

这不是 `y` 没有梯度，而是 PyTorch 默认不保存非叶子张量的 `.grad`。原因很直接：中间激活太多，如果都保存 `.grad`，显存会爆。

如果确实想观察某个中间 tensor 的梯度，可以使用 `retain_grad()`：

```python
import torch

x = torch.tensor(2.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
prediction = w * x + b
prediction.retain_grad()
loss = 0.5 * (prediction - 5.0).square()

loss.backward()

print(prediction.grad)  # tensor(-3.)
```

> **代码状态：代码片段，静态审阅，未运行。**

因此，看到中间 tensor 的 `.grad is None` 时，不能立即把它诊断为“没有梯度”。先区分三个问题：梯度是否沿图流过、框架是否为该中间结果保留了 `.grad`、以及这个 tensor 是否仍然活在反向所需的图里。只有在需要观察数值时才调用 `retain_grad()`；大模型中不应对大量激活无差别调用它，否则调试本身会显著增加显存。

这一区分对应 PyTorch 的规则：默认只把叶子张量的梯度累积到 `.grad`，非叶子张量上的梯度作为计算中间量使用。见 [Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html) 与 [`Tensor.retain_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.retain_grad.html)。

## 2.5 backward 做了什么

回到第 2.1 节那次线性模型训练：前向得到 `loss=4.5`，手算得到 `w` 的梯度是 `-6`、`b` 的梯度是 `-3`。`loss.backward()` 做的就是沿刚才执行过的乘法、加法和损失计算反向传递这些局部影响，并把结果累积到叶子参数的 `.grad`。它不更新 `w`、`b`，参数变化要等优化器的 `step()`。

标量 loss 可以直接调用 `backward()`，因为 PyTorch 默认从“loss 对自身的梯度为 1”开始：

~~~math
\frac{\partial L}{\partial L}=1
~~~

因此第 2.1.1 节的 `loss.backward()` 不需要额外参数。`backward()` 根据前向时创建的图完成求导；`optimizer.step()` 再读取 `.grad` 执行更新。可以把两者理解为“算出本轮改动方向”和“应用本轮改动”，不要把它们混成一个操作。

如果反向传播的起点不是标量，而是一个向量，就要说明每个输出收到多少上游梯度。比如 `y=x.square()` 产生三个输出，向量 `upstream` 给出这三个输出各自的权重：

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x.square()
upstream = torch.tensor([1.0, 2.0, 3.0])

weighted_total = (y * upstream).sum()
weighted_total.backward()
print(x.grad)  # tensor([ 2.,  8., 18.])
```

> **代码状态：代码片段，静态审阅，未运行。**

把三个加权输出相加得到标量，再对它求导，结果等价于直接把 `upstream` 传给 `y.backward(upstream)`。也就是说，上游梯度说明每个输出对后续目标贡献多大；它不是用来修改前向输出的数值。

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x.square()
upstream = torch.tensor([1.0, 2.0, 3.0])
y.backward(upstream)
print(x.grad)  # tensor([ 2.,  8., 18.])
```

> **代码状态：代码片段，静态审阅，未运行。**

本例中 $y=[1,4,9]$，对各输入的局部导数是 $[2,4,6]$；逐项乘上上游梯度 $[1,2,3]$，得到 $[2,8,18]$。PyTorch 通常不显式构造完整 Jacobian，而是直接计算这个向量-雅可比积（vector-Jacobian product，$v^TJ$）。

`backward()` 会把得到的梯度累积到叶子张量的 `.grad`；标量输出可以省略上游梯度，非标量输出需要提供形状匹配的梯度。见 [PyTorch 2.15 `Tensor.backward` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html)。

## 2.6 梯度会累积，不会自动清零

回到第 2.1 节的 `w`、`b`：第一次 `loss.backward()` 后，`.grad` 分别是 `-6` 和 `-3`。如果还没清零就对下一个样本反向，第二个样本贡献的梯度会加到第一次的结果上。这样既可能是忘记清理造成的 bug，也可以是主动把多个 micro-batch 的梯度合起来；关键是先决定自己要算“和”还是“平均”。

先用两个样本看累积。两次反向都使用当前相同的参数，第二个样本的梯度会直接加到第一次的结果上：

```python
import torch

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

input1, target1 = torch.tensor(2.0), torch.tensor(5.0)
loss1 = 0.5 * (w * input1 + b - target1).square()
loss1.backward()
print(w.grad, b.grad)  # tensor(-6.), tensor(-3.)

input2, target2 = torch.tensor(1.0), torch.tensor(2.0)
loss2 = 0.5 * (w * input2 + b - target2).square()
loss2.backward()
print(w.grad, b.grad)  # tensor(-7.), tensor(-4.)，两次贡献相加
```

> **代码状态：代码片段，静态审阅，未运行。**

这就是训练循环里要明确清梯度时机的原因：

```python
for batch in dataloader:
    optimizer.zero_grad()

    logits = model(batch["input_ids"])
    loss = criterion(logits, batch["labels"])

    loss.backward()
    optimizer.step()
```

> **代码状态：代码片段，静态审阅，未运行。**

如果训练循环忘记 `zero_grad()`，下一批的梯度就会叠加到上一批的梯度上，再一起用于更新参数；这变成了非预期的累积，可能改变更新方向和幅度。

但梯度累积也可以被主动利用。比如显存只能放下小 batch，但想模拟大 batch：

```python
accum_steps = 4
num_batches = len(dataloader)
optimizer.zero_grad(set_to_none=True)

for step, batch in enumerate(dataloader):
    group_start = (step // accum_steps) * accum_steps
    group_size = min(accum_steps, num_batches - group_start)

    logits = model(batch["input_ids"])
    loss = criterion(logits, batch["labels"])
    (loss / group_size).backward()

    is_full_group = (step + 1) % accum_steps == 0
    is_last_batch = step + 1 == num_batches
    if is_full_group or is_last_batch:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
```

> **代码状态：已验证（2026-11-09；Python 3.12.9、PyTorch 2.12.0+cpu；CPU）。**

这里的简化代码假设 DataLoader 可用 `len()`，一个累积组内的每个 micro-batch 具有相同的有效样本/目标数，并在最后一个不满 `accum_steps` 的组按实际组大小归一化。如果序列长度不同、padding 被忽略，或 loss 使用不同 reduction，按 micro-batch 均值再除以组大小仍可能改变 token 权重。

以 token-level 交叉熵为例，真正想要的平均梯度通常是：

~~~math
g=\frac{\sum_{k=1}^{K}\sum_{i\in\mathcal{T}_k} \nabla_\theta \ell_{k,i}}
{\sum_{k=1}^{K}|\mathcal{T}_k|}
~~~

其中 `\mathcal{T}_k` 是第 `k` 个 micro-batch 的有效 token 集合。若每个 micro-batch 先做 `mean`，再简单除以 `K`，得到的是“每个 micro-batch 的平均损失等权”，不一定是“所有有效 token 等权”。更精确的实现可以累计 unreduced loss 和有效 token 数，最后按总 token 数归一化；或者保证每个 micro-batch 的有效 token 数相同，并把这个假设写进数据管道。

这一区别在语言模型训练中不是形式主义：长序列和短序列混合时，错误 reduction 会改变 token 的相对权重；参数维度较高时，它还可能改变梯度方向，随后影响学习率、梯度裁剪阈值和不同 run 的可比性。

一个四 token 的构造例子可以看出“micro-batch 等权”和“token 等权”不是同一目标。令单个 token 的损失为 $\ell(\theta;y)=\frac12(\theta-y)^2$，取 $\theta=0$。micro-batch A 只有目标 $y=2$，其损失均值梯度是 $\theta-y=-2$；micro-batch B 有三个目标 $[0,0,0]$，其损失均值梯度是 $0$。若把两个 micro-batch 的均值等权平均，结果是 $(-2+0)/2=-1$。若四个 token 等权，四个梯度的总和为 $-2$，除以总 token 数 $4$ 得 $-0.5$。差别来自归一化分母：前者按 micro-batch 数归一化，后者按有效 token 数归一化。

下面用同一输入计算两种梯度。`loss_sum` 保留每个 token 的损失和，反向前除以整个累积组的 token 数；真实语言模型代码中的有效 token 数应排除 padding、`ignore_index` 等未参与目标的 token，并覆盖最后一个不满的累积组。

```python
import torch

targets_by_microbatch = [
    torch.tensor([2.0]),
    torch.tensor([0.0, 0.0, 0.0]),
]

theta_equal_microbatch = torch.tensor(0.0, requires_grad=True)
for targets in targets_by_microbatch:
    local_mean = 0.5 * (theta_equal_microbatch - targets).square().mean()
    (local_mean / len(targets_by_microbatch)).backward()

theta_equal_token = torch.tensor(0.0, requires_grad=True)
valid_token_count = sum(targets.numel() for targets in targets_by_microbatch)
for targets in targets_by_microbatch:
    loss_sum = 0.5 * (theta_equal_token - targets).square().sum()
    (loss_sum / valid_token_count).backward()

print({
    "equal_microbatch_gradient": float(theta_equal_microbatch.grad),
    "equal_token_gradient": float(theta_equal_token.grad),
})
```

> **代码状态：已验证（2026-11-09；Python 3.12.9、PyTorch 2.12.0+cpu；CPU）。**

预期输出中的梯度分别是 `-1.0` 和 `-0.5`。累积期间可以对每个 micro-batch 的 loss sum 分别反向，关键是都使用同一个全组分母，再只做一次 `optimizer.step()`。

更推荐的清梯度写法是：

```python
optimizer.zero_grad(set_to_none=True)
```

> **代码状态：代码片段，静态审阅，未运行。**

PyTorch 2.15 中 `set_to_none=True` 是默认值；它通常减少梯度缓冲区占用，并可能略微提高速度，但 `None` 和全零 tensor 的含义不完全相同：没有收到梯度的参数仍是 `None`，优化器也可能跳过该参数的这一步更新。手写梯度处理逻辑应分别判断两种状态，不能把 `None` 一律当作零。此处代码只适用于每个 micro-batch 有相同有效目标数的均值损失；遇到不同 token 数时，按上面的损失和/总有效 token 数归一化。见 [PyTorch 2.15 `zero_grad` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)。

## 2.7 detach：切断计算图

`detach()` 会返回一个与原 tensor 共享数据、但不再连接当前计算图的新 tensor；它不是复制操作，后续对共享存储的原地修改也可能改变原 tensor。见 [PyTorch 2.15 `Tensor.detach` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach.html)。

```python
x = torch.tensor(2.0, requires_grad=True)
y = x * 3
z = y.detach()

print(y.requires_grad)  # True
print(z.requires_grad)  # False
```

> **代码状态：代码片段，静态审阅，未运行。**

如果后续 loss 只依赖 `z`，梯度不会再传回 `x`：

```python
x = torch.tensor(2.0, requires_grad=True)
y = x * 3
z = y.detach()
loss = z * z

# loss.backward()  # 会报错，因为 loss 不需要梯度
```

> **代码状态：代码片段，静态审阅，未运行。**

常见使用场景：

1. 日志记录时把 tensor 从图里拿出来，避免保留整张计算图。
2. 生成样本、缓存 hidden states、更新指标时不需要梯度。
3. 某些算法需要阻断一条分支的梯度，例如 target network、stop-gradient、对比学习里的某些 teacher 分支。
4. RNN 或长序列训练中做 truncated backpropagation through time。

典型日志写法：

```python
loss_value = loss.detach().item()
```

> **代码状态：代码片段，静态审阅，未运行。**

或者：

```python
metrics["loss"] += loss.item()
```

> **代码状态：代码片段，静态审阅，未运行。**

`.item()` 会把单元素 tensor 转成 Python 数字，也会脱离计算图。不要把带图的 `loss` 直接长期放进 list：

```python
losses = []

for batch in dataloader:
    loss = compute_loss(batch)
    losses.append(loss)  # 风险：可能保留每一步的计算图
```

> **代码状态：代码片段，静态审阅，未运行。**

更安全的是：

```python
losses.append(loss.detach().cpu())
```

> **代码状态：代码片段，静态审阅，未运行。**

或只保存数值：

```python
losses.append(loss.item())
```

> **代码状态：代码片段，静态审阅，未运行。**

`detach` 的风险也很大：如果误用在模型输出、loss 或中间 hidden states 上，梯度会被切断，导致参数不更新或部分模块学不到东西。

共享数据意味着 `detach()` 不是 `clone()`。下面两个对象不再通过 Autograd 传递梯度，但它们仍可能指向同一存储；如果对 detached view 做原地修改，原 tensor 的数值也可能改变：

```python
x = torch.arange(3.0, requires_grad=True)
y = x.detach()
y.add_(10)
assert torch.equal(x, torch.tensor([10.0, 11.0, 12.0]))
```

> **代码状态：代码片段，静态审阅，未运行。**

如果既要切断计算图，又要隔离后续写入，应使用 `x.detach().clone()`。在日志和缓存路径中，`detach().cpu()` 只解决梯度连接和设备占用；是否需要 `clone()` 取决于缓存对象之后是否可能被原地修改。

## 2.8 no_grad 和 inference_mode

`torch.no_grad()` 用于关闭梯度记录，常用于验证和推理：

```python
model.eval()

with torch.no_grad():
    logits = model(input_ids)
    probs = torch.softmax(logits, dim=-1)
```

> **代码状态：代码片段，静态审阅，未运行。**

在 `no_grad` 作用域里，即使输入或参数 `requires_grad=True`，新产生的结果也不会被 autograd 记录。这样可以：

1. 减少显存占用。
2. 跳过 Autograd 的记录与调度开销；实际吞吐是否提升仍要测量。
3. 避免验证阶段误保留计算图。

这条规则针对普通运算的结果，不适用于所有创建 Tensor 的工厂函数：显式接受 `requires_grad` 参数的工厂函数不受 `no_grad` 影响，`torch.nn.Parameter` 也是如此。例如在该上下文里新建的 `nn.Parameter(torch.rand(10))` 仍会有 `requires_grad=True`。这能避免把创建模型参数误认为普通推理计算。见 [PyTorch 2.15 `no_grad` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html)。

`torch.inference_mode()` 比 `no_grad()` 更严格：它除了不记录反向图，还关闭 view tracking 和版本计数等额外跟踪。由此减少的开销是否转化为实际速度收益，取决于具体模型和工作负载，应通过基准测量确认：

```python
model.eval()

with torch.inference_mode():
    logits = model(input_ids)
```

> **代码状态：代码片段，静态审阅，未运行。**

实际选择时可以按后续用途判断：

1. 结果只用于解码、评估或写盘，且确定不会进入 Autograd 记录路径时，可以用 `torch.inference_mode()`。
2. inference mode 中创建的 Tensor 不能直接参与之后被 Autograd 记录的计算；若确实要把结果作为训练输入，应在上下文外 `clone()`，并验证完整路径。
3. 上下文中创建的 Tensor 后续可能参与反向计算时，`torch.no_grad()` 更宽松；训练阶段不要用它包住需要求导的 forward。
4. 两种上下文都不会替代 `model.eval()`，两者控制的是不同状态。

`model.eval()` 和 `torch.no_grad()` 不是一回事：

1. `model.eval()` 影响 dropout、batch norm 等模块行为。
2. `torch.no_grad()` 影响 autograd 是否记录计算图。

验证时通常两个都要用。推理上下文的限制和实际收益应按目标路径检查；如果难以保证 inference tensor 不会进入 Autograd 区域，优先使用 `no_grad()`。见 [PyTorch 2.15 `inference_mode` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html)：

```python
model.eval()
with torch.no_grad():
    val_loss = evaluate(model, val_loader)
model.train()
```

> **代码状态：代码片段，静态审阅，未运行。**

## 2.9 in-place 操作为什么容易破坏反向传播

PyTorch 中以下划线结尾的操作通常是 in-place 操作，例如：

```python
x.add_(1)
x.relu_()
x.masked_fill_(mask, 0)
```

> **代码状态：代码片段，静态审阅，未运行。**

in-place 操作会直接修改原 tensor 的数据。它可能更省内存，但也可能破坏 autograd 需要保存的中间值。

典型报错：

```text
one of the variables needed for gradient computation has been modified by an inplace operation
```

直觉上，反向传播需要用前向时的某些值计算梯度。如果你在 backward 之前把这些值原地改掉，PyTorch 就无法保证梯度正确。

示例：

```python
x = torch.randn(4, requires_grad=True)
y = x * 2
z = y * y

y.add_(1)  # 修改了反向传播可能需要的中间值
loss = z.sum()
loss.backward()
```

> **代码状态：代码片段，静态审阅，未运行。**

并不是所有 in-place 操作都会报错，也不是所有带下划线的操作都绝对不能用。但在训练代码里，尤其是刚开始写模型时，建议优先使用非 in-place 版本：

```python
x = x + 1
x = torch.relu(x)
x = x.masked_fill(mask, 0)
```

> **代码状态：代码片段，静态审阅，未运行。**

Transformer 实现中还要特别注意 mask。以下构造中 `future_mask=True` 明确表示“这是要屏蔽的未来位置”；`masked_fill` 会把这些位置替换成负无穷。形状为 `[T,T]` 的 mask 可广播到 `[B,H,T,T]` 的分数张量：

```python
future_mask = torch.triu(
    torch.ones(T, T, dtype=torch.bool, device=scores.device),
    diagonal=1,
)
scores = scores.masked_fill(future_mask, float("-inf"))
```

> **代码状态：已验证（2026-11-09；Python 3.12.9、PyTorch 2.12.0+cpu；CPU）。**

`diagonal=1` 保留对角线和下三角，因此在 $T\geq1$ 时每个 query 至少能看见当前位置，不会因因果 mask 本身形成全屏蔽行。此处的 `True` 约定是 `masked_fill` 要替换的位置；它不能直接套到其他 attention API 的布尔 mask 上，必须查对应接口的定义。

比下面这种写法更安全：

```python
scores.masked_fill_(causal_mask, float("-inf"))
```

> **代码状态：代码片段，静态审阅，未运行。**

因此，是否使用 in-place 不能由方法名末尾的下划线单独决定，而要看三个条件：这个 tensor 是否还会被其他分支读取，反向函数是否需要它的旧值，以及原地修改是否真的带来可测量的收益。Autograd 会用版本计数检测被保存用于反向的值是否后来遭到修改；即使没有报错，也不代表原地写法省下了可观显存。官方文档因此不建议在没有明确内存压力和实测收益时普遍采用 in-place。最稳妥的开发顺序是先用非原地写法验证数值和梯度，再用小规模梯度回归与显存测量评估是否值得改成 in-place。见 [PyTorch 2.15 Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html#in-place-operations-with-autograd)。

## 2.10 常见 Autograd 报错与定位方法

### 2.10.1 grad 是 None

常见原因：

1. 参数没有参与 loss 计算。
2. 参数的 `requires_grad=False`。
3. 中间某处用了 `detach()`、`.item()`、`torch.no_grad()` 切断计算图。
4. 你查看的是非叶子 tensor 的 `.grad`。
5. 优化器里没有包含这个参数。
6. 分支逻辑导致某个模块在当前 batch 没有被调用。

排查代码：

```python
for name, param in model.named_parameters():
    if param.requires_grad and param.grad is None:
        print("missing grad:", name)
```

> **代码状态：代码片段，静态审阅，未运行。**

如果某些参数长期没有梯度，要检查 forward 路径和 loss 是否真的依赖它。

### 2.10.2 loss 不下降

loss 不下降不一定是 autograd 问题，但可以先排除几类梯度问题。下面是单设备模型上的全局 L2 梯度范数；每个参数的平方和先相加，再开平方。它与“逐参数范数相加”不同，也只在最后取一次 Python 数值：

```python
total_squared_norm = None
for param in model.parameters():
    if param.grad is not None:
        grad = param.grad.detach().float()
        term = grad.square().sum()
        total_squared_norm = (
            term if total_squared_norm is None else total_squared_norm + term
        )

global_grad_norm = (
    float(total_squared_norm.sqrt())
    if total_squared_norm is not None
    else None
)
print("global_grad_l2_norm", global_grad_norm)
```

> **代码状态：已验证（2026-11-09；Python 3.12.9、PyTorch 2.12.0+cpu；CPU）。**

如果梯度全是 0 或 `None`，可能是图断了、loss 写错、mask 把所有 token 都忽略了、学习率过小、激活饱和或初始化有问题。对 `reduction="mean"` 的分类 loss，还要先统计有效目标数量；全量 `ignore_index` 时有效分母为零，若该版本或实现返回 `NaN`，应先按空监督分母排查，不能解释为梯度消失。

如果梯度是 `nan` 或 `inf`，要检查学习率、混合精度、loss scale、softmax 前是否出现极端值、mask 是否产生全 `-inf` 行。

### 2.10.3 backward through graph a second time

常见原因：

1. 对同一个 loss 调用了两次 `backward()`。
2. 多个 loss 共用同一张计算图，但分开 backward 时没有保留图。
3. 循环里保存了带图 tensor，并在后续 step 重复参与计算。

可能修复：

1. 重新 forward 后再 backward。
2. 把多个 loss 加起来一次 backward：`(loss1 + loss2).backward()`。
3. 如果确实需要多次 backward，再考虑 `retain_graph=True`。
4. 对跨 step 保存的状态使用 `detach()`。

### 2.10.4 element does not require grad

典型报错：

```text
element 0 of tensors does not require grad and does not have a grad_fn
```

常见原因：

1. loss 是在 `torch.no_grad()` 里算出来的。
2. loss 经过 `.item()` 变成 Python 数字后又包装回 tensor。
3. 模型输出被 `detach()` 了。
4. 所有参与计算的 tensor 都不需要梯度。

错误写法：

```python
loss_value = loss.item()
loss = torch.tensor(loss_value, requires_grad=True)
loss.backward()
```

> **代码状态：代码片段，静态审阅，未运行。**

这样新建的 `loss` 已经和原模型计算图没有关系，即使能 backward，也不会更新模型参数。

## 2.11 autograd.grad、二阶梯度和高阶求导

除了 `loss.backward()`，PyTorch 还提供 `torch.autograd.grad`，用于直接返回某些输入的梯度，而不是累积到 `.grad` 上。

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3

grad_x = torch.autograd.grad(y, x)
print(grad_x)  # (tensor(12.),)
```

> **代码状态：代码片段，静态审阅，未运行。**

如果要继续对梯度求导，需要 `create_graph=True`：

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3

grad_x = torch.autograd.grad(y, x, create_graph=True)[0]
grad2_x = torch.autograd.grad(grad_x, x)[0]

print(grad_x)   # tensor(12., grad_fn=...)
print(grad2_x)  # tensor(12.)
```

> **代码状态：代码片段，静态审阅，未运行。**

常见场景包括：

1. 梯度惩罚。
2. 元学习。
3. 隐式优化。
4. 某些物理信息神经网络。
5. 研究二阶优化或 Hessian 相关性质。

高阶梯度会显著增加显存和计算开销。大模型训练主流程中很少直接使用完整二阶梯度，更多是使用一阶优化器，或者用近似方法估计曲率信息。

`torch.autograd.grad` 返回梯度张量，不把它们累加到输入的 `.grad`；相对地，`backward()` 面向叶子张量的 `.grad` 累积。`create_graph=True` 会为导数本身继续构图；`retain_graph` 默认跟随 `create_graph`，通常无需手动设为 `True`。若用 DDP，标准路径依赖参数 `.grad` 累积，不能直接把 `autograd.grad` 当作同一条路径的替代品。见 [PyTorch 2.15 `autograd.grad` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html) 和 [DDP 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。

## 2.12 hook：观察和修改梯度

hook 可以在反向传播时观察梯度，常用于 debug。

```python
def print_grad(grad):
    print("grad mean:", grad.mean().item())

x = torch.randn(4, requires_grad=True)
y = (x * x).sum()

handle = x.register_hook(print_grad)
y.backward()
handle.remove()
```

> **代码状态：代码片段，静态审阅，未运行。**

对模型参数也可以注册 hook：

```python
for name, param in model.named_parameters():
    if param.requires_grad:
        param.register_hook(lambda grad, name=name: print(name, grad.norm().item()))
```

> **代码状态：代码片段，静态审阅，未运行。**

hook 的用途：

1. 查看某层梯度是否为 0、`nan` 或异常大。
2. 定位梯度从哪一层开始消失或爆炸。
3. 对单个 Tensor 的梯度做 mask 或特定变换。

Tensor hook 在计算该 Tensor 的梯度时运行，可以返回一个新梯度供后续反向使用，但不应原地修改传入的 `grad`。`print_grad` 中的 `.item()` 若作用于 CUDA Tensor 会把数值带回 CPU 并触发同步，因此只适合小规模 debug，不应放进每步长期运行的训练 hook。见 [PyTorch 2.15 `Tensor.register_hook` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.register_hook.html)。

单个参数上的 hook 无法独立计算“所有参数拼接后的全局范数”，所以不应把它当作全局梯度裁剪的替代品。训练代码里的全局裁剪仍应放在 `backward()` 之后、`optimizer.step()` 之前，使用显式的 `clip_grad_norm_`。hook 会让梯度路径变得隐蔽，降低代码可读性，也可能引入性能开销；优先用清晰的 forward/loss 写法和显式日志，hook 更适合作为临时 debug 或有明确定义的逐 Tensor 变换。

## 2.13 训练循环里的正确顺序

标准训练 step 通常是：

```python
model.train()

for batch in train_loader:
    optimizer.zero_grad(set_to_none=True)

    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)

    logits = model(input_ids)
    loss = criterion(logits, labels)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
```

> **代码状态：代码片段，静态审阅，未运行。**

关键点：

1. `zero_grad` 通常放在 forward 前，避免旧梯度残留。
2. forward 和 loss 计算必须在梯度开启的环境里。
3. `backward` 后参数的 `.grad` 才有值。
4. gradient clipping 要放在 `backward` 后、`optimizer.step` 前。
5. `optimizer.step` 后参数发生更新。
6. 日志记录时用 `loss.item()` 或 `loss.detach()`。

验证循环则不同：

```python
model.eval()
total_loss = 0.0

with torch.no_grad():
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids)
        loss = criterion(logits, labels)
        total_loss += loss.item()

model.train()
```

> **代码状态：代码片段，静态审阅，未运行。**

如果验证时忘记 `no_grad()`，结果通常仍然正确，但会构建计算图，导致显存更高、速度更慢。如果还把验证 loss tensor 存起来，可能造成显存持续增长。

## 2.14 大模型工程中的 Autograd 边界

在大模型训练里，autograd 问题通常不只出现在简单的 `loss.backward()`，而是出现在模块边界和工程优化里。

### 2.14.1 LoRA 和参数冻结

LoRA 微调时，常见目标是只训练 adapter 参数：

```python
for name, param in model.named_parameters():
    param.requires_grad = "lora" in name
```

> **代码状态：代码片段，静态审阅，未运行。**

排查时要确认：

1. 冻结的 base 参数 `requires_grad=False`。
2. LoRA 参数 `requires_grad=True`。
3. 优化器只包含可训练参数。
4. LoRA 分支确实参与 forward。

```python
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
```

> **代码状态：代码片段，静态审阅，未运行。**

### 2.14.2 梯度检查点

Gradient checkpointing 会在 forward 时不保存部分中间激活，backward 时重新计算它们，以计算换显存。它仍然依赖 autograd，但改变了中间激活的保存策略。

直觉：

1. 普通训练：forward 保存激活，backward 直接使用。
2. checkpoint：forward 少保存激活，backward 重新执行部分 forward。

它用部分重算换取更少的激活保存，代价是额外计算；显存是瓶颈时，释放出的空间可用于尝试更长序列或更大 batch，实际收益要在目标模型和硬件上测量。

版本边界也会影响它与其他 Autograd API 的配合：PyTorch 2.15 要求显式传入 `use_reentrant`，并推荐 `use_reentrant=False`。非重入实现会记录前向图、支持 `torch.autograd.grad`，且可在所需激活重算完成后提前停止；重入实现则在 `no_grad` 下运行 checkpoint 前向并有不同限制。选择哪一种应按训练结构验证，不要省略参数而依赖未来默认值。检查点位置、显存账本和复算代价在[第六章《混合精度与显存优化》](06-混合精度与显存优化.md)继续展开。见 [PyTorch 2.15 activation checkpoint 文档](https://docs.pytorch.org/docs/2.15/checkpoint.html)。

### 2.14.3 混合精度和 GradScaler

混合精度训练中，autograd 仍然负责求导，但部分 forward/backward 以 fp16/bf16 执行。fp16 容易出现 underflow，因此常和 loss scaling 配合。

典型 AMP 训练结构：

```python
scaler = torch.amp.GradScaler("cuda")

for batch in train_loader:
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(batch["input_ids"])
        loss = criterion(logits, batch["labels"])

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
```

> **代码状态：代码片段，静态审阅，未运行。**

这里梯度裁剪前要先 `unscale_`，否则裁剪的是被 scale 过的梯度。bf16 动态范围更大，很多大模型训练中不一定需要 GradScaler。

若 AMP 再叠加梯度累积，同一有效 batch 的梯度应保持相同 scale；等所有 micro-batch 的梯度累积完，再对该 optimizer 调一次 `unscale_`，之后裁剪、`step` 和 `update`。不能每个 micro-batch 都先 unscale，也不要在有效 batch 尚未结束时更新 scaler。精度和显存策略在[第六章《混合精度与显存优化》](06-混合精度与显存优化.md)继续展开。见 [PyTorch 2.15 AMP examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)。

### 2.14.4 分布式训练

在 DistributedDataParallel 中，每个 rank 前向和反向自己的 mini-batch。反向传播过程中，DDP 会通过 autograd hook 在梯度 ready 时触发 all-reduce，把各 rank 的梯度同步。

工程上常见问题：

1. 某些参数在某些 rank 没参与 forward，导致梯度同步异常。
2. 条件分支让不同 rank 走了不同计算路径。
3. 梯度累积时忘记使用 `no_sync()`，导致每个 micro-step 都同步，性能变差。
4. 手动 `detach` 或 `no_grad` 切断了需要同步的参数梯度。

这些内容会在后续分布式训练章节展开，本章只需要记住：DDP 的梯度同步也是挂在 autograd 反向过程上的。

使用 DDP 做梯度累积时，`no_sync()` 要同时包住未同步 micro-step 的 forward 和 backward；离开上下文后的第一次 forward-backward 会执行同步。DDP 公开文档也明确说明，标准 DDP 依赖参数梯度累积到 `.grad`，不支持直接用 `torch.autograd.grad` 代替。这里仅界定 Autograd 与 DDP 的接口边界，rank 间有效 token 归一化、数据分片和通信过程留给[第七章《分布式训练入门》](07-分布式训练入门.md)。见 [PyTorch 2.15 DDP 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。

## 2.15 最小可运行 Autograd 审计 demo

下面用一个 demo 同时检查标量梯度、向量输出的外部梯度、leaf / non-leaf、`retain_grad`、梯度累积、`detach`、`no_grad`、optimizer 训练顺序和缺失梯度排查。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(13)

# 1. Scalar backward: y = x^3 + 2x, dy/dx at x=2 is 14.
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3 + 2 * x
y.backward()
scalar_grad = float(x.grad)

# 2. Vector-Jacobian product: y = x^2, v=[1,2,3].
vjp_x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
vjp_y = vjp_x ** 2
vjp_y.backward(torch.tensor([1.0, 2.0, 3.0]))
vjp_grad = vjp_x.grad.detach().tolist()

# 3. Leaf / non-leaf and retain_grad.
leaf = torch.tensor(3.0, requires_grad=True)
middle = leaf * 4
middle.retain_grad()
out = middle ** 2
out.backward()
leaf_grad = float(leaf.grad)
middle_grad = float(middle.grad)
middle_is_leaf = middle.is_leaf

# 4. Gradients accumulate unless cleared.
accum = torch.tensor(1.0, requires_grad=True)
(accum * 2).backward()
first_grad = float(accum.grad)
(accum * 3).backward()
second_grad = float(accum.grad)
accum.grad = None
(accum * 3).backward()
after_clear_grad = float(accum.grad)

# 5. detach cuts graph on that branch.
base = torch.tensor(2.0, requires_grad=True)
tracked = base * 5
stopped = tracked.detach()
detach_loss = tracked + stopped
detach_loss.backward()
detach_grad = float(base.grad)

# 6. Minimal training loop with optimizer and zero_grad.
model = nn.Linear(2, 1)
inputs = torch.randn(16, 2)
true_w = torch.tensor([[2.0], [-3.0]])
targets = inputs @ true_w + 0.5

optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
loss_trace = []
grad_norm_trace = []

for _ in range(8):
    optimizer.zero_grad(set_to_none=True)
    pred = model(inputs)
    loss = F.mse_loss(pred, targets)

    loss.backward()
    grad_norm_terms = [
        p.grad.detach().norm(2)
        for p in model.parameters()
        if p.grad is not None
    ]
    grad_norm = (
        torch.stack(grad_norm_terms).norm(2).item()
        if grad_norm_terms
        else 0.0
    )
    optimizer.step()

    loss_trace.append(round(float(loss.detach()), 4))
    grad_norm_trace.append(round(grad_norm, 4))

# 7. no_grad / eval: validation should not build graph.
model.eval()
with torch.no_grad():
    val_pred = model(inputs)
    val_loss = F.mse_loss(val_pred, targets)
model.train()

missing_grad = []
for name, param in model.named_parameters():
    if param.requires_grad and param.grad is None:
        missing_grad.append(name)

report = {
    "scalar_grad": round(scalar_grad, 3),
    "vjp_grad": [round(v, 3) for v in vjp_grad],
    "leaf_nonleaf": {
        "middle_is_leaf": middle_is_leaf,
        "leaf_grad": round(leaf_grad, 3),
        "middle_grad_after_retain": round(middle_grad, 3),
    },
    "grad_accumulation": {
        "first": round(first_grad, 3),
        "second_without_clear": round(second_grad, 3),
        "after_clear": round(after_clear_grad, 3),
    },
    "detach": {
        "base_grad": round(detach_grad, 3),
        "expected_only_tracked_branch": 5.0,
    },
    "training": {
        "loss_trace": loss_trace,
        "grad_norm_trace": grad_norm_trace,
        "final_loss": round(float(val_loss), 4),
        "val_requires_grad": val_loss.requires_grad,
        "missing_grad_after_last_step": missing_grad,
    },
    "checks": {
        "scalar_grad_ok": abs(scalar_grad - 14.0) < 1e-6,
        "vjp_grad_ok": [round(v, 3) for v in vjp_grad] == [2.0, 8.0, 18.0],
        "nonleaf_grad_retained": middle_grad == 24.0,
        "grad_accumulates": second_grad == first_grad + 3.0,
        "detach_blocks_one_branch": detach_grad == 5.0,
        "training_loss_decreases": loss_trace[-1] < loss_trace[0],
        "no_grad_validation": val_loss.requires_grad is False,
    },
}

print(report)
```

> **代码状态：已验证（2026-11-09；Python 3.12.9、PyTorch 2.12.0+cpu；CPU）。**

这段代码的关键点：

1. 标量 `backward()` 默认使用 `dL/dL=1`。
2. 向量输出必须传入外部梯度，本质是 vector-Jacobian product。
3. 非叶子 tensor 默认不保留 `.grad`，调用 `retain_grad()` 后才能观察。
4. `.grad` 默认累积，清空后再 backward 才是当前图的梯度。
5. `detach()` 只切断被 detach 的分支，未 detach 的分支仍能反传。
6. 验证阶段 `no_grad()` 下的 loss 不应继续挂在计算图上。
7. 真实训练通常用 optimizer 更新参数，而不是在图里手动构造新 tensor。

## 2.16 Debug 清单

遇到梯度问题时，可以按下面顺序查：

1. `loss.requires_grad` 是否为 `True`。
2. `loss.grad_fn` 是否为 `None`。
3. 关键参数的 `requires_grad` 是否为 `True`。
4. `loss` 是否真的依赖目标参数。
5. 是否误用了 `detach()`、`.item()`、`no_grad()`。
6. 是否对同一张图 backward 了多次。
7. 是否忘记 `optimizer.zero_grad()`。
8. 是否在 `backward()` 前做了破坏计算图的 in-place 操作。
9. 是否把非叶子 tensor 的 `.grad is None` 误判成没有梯度。
10. optimizer 是否包含了需要训练的参数。
11. 梯度中是否出现 `nan` 或 `inf`。
12. 分布式训练中各 rank 是否走了相同的参数使用路径。

常用检查代码：

```python
print("loss requires_grad:", loss.requires_grad)
print("loss grad_fn:", loss.grad_fn)

for name, param in model.named_parameters():
    if param.requires_grad:
        grad_status = None if param.grad is None else param.grad.norm().item()
        print(name, grad_status)
```

> **代码状态：代码片段，静态审阅，未运行。**

如果怀疑有 in-place 问题，可以临时开启 anomaly detection：

```python
torch.autograd.set_detect_anomaly(True)
```

> **代码状态：代码片段，静态审阅，未运行。**

或者：

```python
with torch.autograd.detect_anomaly():
    loss.backward()
```

> **代码状态：代码片段，静态审阅，未运行。**

它会让 PyTorch 尝试报告导致 backward 出错的前向位置，但会明显降低速度，只适合 debug，不适合长期训练开启。

## 2.17 从现象到根因：一份梯度审计路径

Autograd 的知识只有在遇到异常时才真正变成工程能力。下面不把问题压缩成固定答法，而是沿着“现象—假设—实验—结论”的顺序组织排查。

### 2.17.1 参数的梯度为 `None`

先问这个参数是否应该参与当前 loss。被冻结的参数、条件分支没有执行的模块、只在另一个任务头中使用的参数，都可能合法地没有梯度；它们和“计算图被意外切断”不是同一个问题。然后依次检查 `requires_grad`、`loss.grad_fn`、forward 中是否出现 `detach` / `item` / `no_grad`，最后确认优化器持有的参数对象就是模型当前使用的对象。

可以把参数分成三类记录：

```python
for name, param in model.named_parameters():
    if not param.requires_grad:
        status = "frozen"
    elif param.grad is None:
        status = "trainable_without_grad"
    elif not torch.isfinite(param.grad).all():
        status = "non_finite_grad"
    else:
        status = "gradient_ready"
    print(name, status)
```

> **代码状态：代码片段，静态审阅，未运行。**

如果某个参数只在少数 batch 参与计算，不能用单个 batch 的 `None` 就下结论；应该在固定窗口内统计它参与 forward 的次数、非零梯度次数和更新次数。

### 2.17.2 梯度有值但 loss 不下降

这时不能继续只盯着 Autograd。需要检查梯度的方向和尺度、学习率、标签与 mask、参数是否真的被 `step` 更新、数据是否重复，以及模型是否处于 `train()` 模式。一个很有效的隔离实验是让模型在很小的数据集上过拟合：如果连几十个样本都无法稳定降低训练 loss，优先检查 forward、loss、参数更新和数据对齐；只有这个实验通过后，才有意义讨论泛化或数据规模。

还要区分“梯度存在”和“参数发生变化”。在 `optimizer.step()` 前后记录一份参数快照，可以识别学习率为零、参数不在优化器、误用了新的参数对象或梯度被清空在错误位置等问题：

```python
before = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
    if param.requires_grad
}
optimizer.step()
changed = {
    name: not torch.equal(before[name], param.detach())
    for name, param in model.named_parameters()
    if name in before
}
print(changed)
```

> **代码状态：代码片段，静态审阅，未运行。**

### 2.17.3 第二次 backward 报错

先确认是不是在同一张图上重复反传。多个 loss 如果共享同一份 forward 结果，可以把它们按目标权重合成为一个标量后一次 backward；跨 step 保存的 hidden state 要按算法意图 `detach()`；只有确实需要从同一张图求多个导数时才考虑 `retain_graph=True`，并评估它带来的激活保存成本。`retain_graph=True` 让图继续可用，不会自动解决 loss 定义错误，也不会替你清理跨 step 的引用。

### 2.17.4 loss 不需要梯度

`loss.item()` 之后重新包装一个 `torch.tensor(..., requires_grad=True)` 不会恢复原图。正确修复是沿着 loss 的来源回溯，找到最早切断图的操作，并让原始计算结果直接进入 backward。若只是要记录数值，把 `.item()` 放在日志边界，而不是放在 loss 计算链路中。

### 2.17.5 梯度出现 NaN 或 Inf

先定位第一个出现非有限值的模块，再检查输入范围、softmax / log / 除法、学习率、混合精度缩放和 mask。anomaly detection 能帮助报告反向异常的前向来源，但它增加开销，不能代替对数值范围和边界样本的长期监控。对 attention 来说，要专门测试空 key 集合、极长序列和全 padding 行；对 loss 来说，要统计有效 token 数，防止分母为零。

## 2.18 常见误区

1. 以为 `model.eval()` 会关闭梯度。它不会，关闭梯度要用 `no_grad()` 或 `inference_mode()`。
2. 以为 `loss.item()` 后还能反向传播。`.item()` 得到的是 Python 数字，已经脱离计算图。
3. 以为 `.grad is None` 就一定没有梯度。中间 tensor 默认不保留 `.grad`。
4. 以为 `retain_graph=True` 是解决 backward 报错的常规方案。多数时候应该重新 forward 或修正图复用逻辑。
5. 以为冻结参数后整个 forward 都不建图。如果后面还有可训练参数，仍可能需要保留部分图。
6. 以为 in-place 一定更好。它可能省一点内存，但会增加 autograd 风险。
7. 以为梯度累积只要多次 backward 就行。通常还要按累积步数缩放 loss，并控制 optimizer step 的频率。
8. 以为手动 `param = param - lr * grad` 能更新模型参数。这样可能创建新 tensor 而不是更新原参数，正确做法是 optimizer 或在 `no_grad` 下原地更新参数数据。

## 2.19 小练习

1. 写一个标量函数 `y = x ** 3 + 2 * x`，用 autograd 验证在 `x=2` 时的梯度。
2. 构造一个两层 MLP，打印每个参数的 `requires_grad`、`is_leaf` 和 backward 后的梯度范数。
3. 故意在训练循环中去掉 `optimizer.zero_grad()`，观察 loss 和梯度范数变化。
4. 写一个例子保存每一步的 `loss` tensor 到 list，再改成保存 `loss.item()`，比较显存或对象引用差异。
5. 在一个中间激活上调用 `retain_grad()`，观察它的 `.grad`。
6. 把验证循环分别写成只用 `model.eval()`、只用 `no_grad()`、两者都用，解释差异。
7. 构造一个误用 `detach()` 导致某层参数没有梯度的例子，并用 `named_parameters()` 排查。

## 2.20 资料与证据边界

本章关于 Autograd 行为、上下文管理器和 API 参数的描述，优先依据 PyTorch 官方资料：

1. [PyTorch 2.15 Autograd 用户指南](https://docs.pytorch.org/docs/2.15/autograd.html)
2. [PyTorch 2.15 Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html)
3. [`torch.autograd.grad`](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html)
4. [`torch.autograd.backward`](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.backward.html)
5. [`Tensor.detach`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.detach.html)
6. [`torch.no_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html)
7. [`torch.inference_mode`](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html)
8. [`Optimizer.zero_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)
9. [Activation checkpointing](https://docs.pytorch.org/docs/2.15/checkpoint.html)
10. [Automatic Mixed Precision](https://docs.pytorch.org/docs/2.15/amp.html)
11. [DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)
12. [`Tensor.retain_grad`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.retain_grad.html)
13. [`Tensor.register_hook`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.register_hook.html)
14. [Automatic Mixed Precision examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html)

官方文档可以说明 API 的语义和限制，但不能替代目标模型上的梯度回归、显存测试和分布式复测。尤其是 checkpoint、AMP、DDP、in-place 和 inference mode 的成本与边界，会随 PyTorch 版本、后端、硬件和具体模型路径变化。本章完整 demo 仅证明一组教学断言在标明的 CPU 环境可运行，不是对 PyTorch 2.15、GPU 或所有配置的性能保证。

## 2.21 本章总结

Autograd 的核心是动态计算图和链式法则。PyTorch 在 forward 时记录可求导操作，在 `loss.backward()` 时沿图反向传播，把梯度累积到叶子参数的 `.grad` 上。默认情况下，计算图在 backward 后释放，梯度不会自动清零，中间 tensor 的 `.grad` 不会被保留。

工程上最重要的不是背 API，而是知道 autograd 的边界：`requires_grad` 决定是否追踪梯度，`detach` 会切断某个 tensor 的图连接，`no_grad` 和 `inference_mode` 会关闭一段代码的建图，in-place 操作可能破坏反向传播，`retain_graph=True` 不能滥用。

如果能稳定回答“这个 loss 是否依赖这个参数”“这段代码有没有建图”“这个 tensor 是叶子还是中间结果”“梯度为什么是 None”“验证为什么要关梯度”，就已经具备了写训练脚本和排查大部分 PyTorch 梯度问题的基础。

## 本章面试题

**Q1：Autograd 的动态计算图怎样工作？前向和反向各发生什么？**
回答要点：前向时对 requires_grad 为真且 grad mode 开启的操作记录算子/输入依赖和反向函数，形成本次 forward 的动态图；backward 从标量输出反向传播上游梯度，按链式法则/向量—雅可比积计算各中间/叶子梯度，默认释放中间 saved tensors/图（除非 retain_graph/create_graph）。动态意味着每次 forward 根据实际 Python 路径重建图，控制流/形状/设备不同可能改变图；推理用 no_grad/inference_mode 避免构建图。要能说明一个计算节点（如 y=xW+b、loss=CE）梯度 shape/来源，以及图只在本次迭代有效。

**Q2：requires_grad、叶子/非叶子张量、.grad 和 backward 的关系是什么？**
回答要点：requires_grad=True 的浮点张量会追踪梯度；叶子张量（通常模型参数）默认把梯度累积到 .grad，非叶子中间张量默认不保存 .grad（需要 retain_grad 才保留）；backward() 对标量或给定 grad 的非标量输出反向，梯度累加到叶子 .grad。梯度会累积而非覆盖，所以每步需 optimizer.zero_grad()（或 set_to_none=True）；detach 产生共享数据但断开图的张量；对非标量输出调用 backward 要传同 shape 的 grad。检查 grad 是 None/形状/数值/是否叶子，不要以为所有中间张量都能直接 .grad。

**Q3：梯度累积和 loss 归一化怎样保持一次更新等价？**
回答要点：若 micro-batch 的 loss 是各自平均，直接 backward 多次会让梯度被 micro-batch 数量/不等长 token 数平均错；应先对所有 micro-batch 的有效 token loss 求和，再除以整个有效 batch 的有效 token 总数（或按全局分母缩放），或在决定好累积窗口后统一归一化。梯度累积只是把有效 batch 拆分省显存，optimizer step/zero_grad/裁剪/scheduler 在窗口结束后执行；DDP 下还要结合 world size/global token 分母与 no_sync，不能每个 micro-batch 都 step/更新统计；丢弃最后不完整窗口也要明确分母/损失权重。

**Q4：detach、no_grad、inference_mode 有什么区别？各自边界是什么？**
回答要点：detach 返回与原张量共享存储但 requires_grad=False/断开图的视图，适合截断梯度/保存日志，但原地修改共享数据仍会影响原张量；no_grad 上下文关闭梯度记录，范围内普通运算不建图，但工厂函数显式 requires_grad=True/Parameter 仍可创建需梯度的张量；inference_mode 进一步针对推理禁用 autograd 相关机制/生成 inference tensor，推理更省但 inference tensor 在后续需梯度计算中可能受限。验证通常同时用 model.eval()+no_grad/inference_mode，但若把 inference tensor 保留到训练/autograd 路径需谨慎；释放/脱离图、clone/转换为普通 tensor 要验证。

**Q5：为什么 in-place 操作容易破坏反向传播？实际应怎样取舍？**
回答要点：反向可能需要前向保存的张量/旧值；in-place 修改被保存用于 backward 的张量会触发版本计数错误或使梯度算错，尤其是 view/共享存储、残差/激活复用、原地 mask/ReLU/归一化等。多数情况下先写非原地版本验证数值/梯度，再在明确显存/性能收益、确认没有其他分支依赖旧值、并检查版本计数/梯度正确后改用原地；不要因为 API 名字带下划线或“省内存”就默认使用。可用 clone/out-of-place 替代、减少同时保留的激活，或通过 activation checkpointing 换取显存。

**Q6：autograd.grad、backward、高阶导数和 hook 各适合什么？有哪些限制？**
回答要点：backward() 把梯度累加到叶子 .grad，适合标准训练；autograd.grad(outputs, inputs, grad_outputs=...) 返回指定输入的梯度、不累加到 .grad，可对中间变量/多输出/高阶导数使用；create_graph=True 会为导数构图求高阶导，retain_graph 常跟随/按需设置。Tensor/module hook 可观察/修改梯度或中间激活，但 hook 中 .item()/同步/原地改 grad 会影响性能/正确性；梯度 hook 返回新 grad 而非原地修改，注意训练每步反复触发。DDP 标准路径依赖参数 .grad 累积，不能用 autograd.grad 随替；高阶/复杂 hook 要小规模对照数值梯度。

**Q7：Autograd 与 activation checkpointing、AMP GradScaler、DDP 的边界是什么？**
回答要点：activation checkpointing 在前向丢弃部分激活、反向重算，需考虑 RNG/随机性/use_reentrant 行为，并保证重算图与输出一致；GradScaler 缩放 loss/梯度防 fp16 下溢，unscale 后才可裁剪，按有效 batch/accumulation 更新 scaler，不能每个 micro-batch 提前 unscale/update；DDP 依赖参数 .grad 累积，no_sync 要包住未同步的 forward+backward，离开后下一次同步；FSDP/DDP 与 compile/checkpoint 组合需验证 collective 顺序/参数状态。每项都要验证输出/梯度/显存/通信/恢复，不应只把 API 开关打开就认为正确。

**Q8：grad 为 None、loss 不下降、NaN/梯度爆炸或恢复后异常，怎样按证据排查？**
回答要点：先确认 loss/输入/labels/有效 token 与是否连接到参数（requires_grad/叶子/detach/冻结/没用上的分支），打印关键 grad 是否 None/shape/范数/NaN 和参数更新前后；区分数据/标签/mask、loss 归一化/零分母、学习率/优化器、AMP/GradScaler/裁剪顺序、in-place/版本错误、模型初始化/结构、checkpoint/恢复。用最小 batch/单层/固定种子和数值梯度/参考实现定位；一次改一个因素，保留 grad/loss/参数变化与版本记录，不盲目降学习率/加 clip 掩盖根因。修复后多步/多 seed/真实数据/显存回归。
