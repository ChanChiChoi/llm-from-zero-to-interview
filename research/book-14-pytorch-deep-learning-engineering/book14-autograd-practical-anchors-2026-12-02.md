# 第十四册 Autograd API 语义核验（2026-12-02）

本条仅记录本轮核对到的 PyTorch API 语义和证据边界，不记录章节审阅状态或正文改写决定。

## 核验问题

- 标量与向量输出调用 `backward()` 时分别需要什么输入？梯度写到哪里？
- 动态计算图、叶子张量和中间张量的梯度保存规则是什么？
- `no_grad`、`inference_mode`、原地操作和 activation checkpointing 的适用边界是什么？
- `autograd.grad` 和标准 DDP 参数梯度路径是否可互换？

## 官方文档证据

- **PyTorch 2.15 `Tensor.backward`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.backward.html)。标量输出可省略 `gradient`；非标量输出需要指定与输出相匹配的上游梯度。未指定输入时，反向梯度累积到参与该输出计算的叶子张量 `.grad`。`retain_graph=True` 在多数情况下无需手动设置。该接口说明 Autograd 如何接收反向起点，不替调用方证明 loss 或梯度方向符合训练目标。
- **PyTorch 2.15 Autograd mechanics**：[官方说明](https://docs.pytorch.org/docs/2.15/notes/autograd.html)。前向执行时建立表示梯度计算的图；每次迭代从头构图，因此实际执行的 Python 控制流决定本轮图。默认叶子张量的梯度会被累积；非叶子 tensor 的 `.grad` 默认不保留，需要显式 `retain_grad()` 才能查看。部分运算会保存前向值供 backward 使用；原地写入可能覆盖这些值，版本计数用于检测部分不安全修改。文档不支持“任何原地操作都必然报错”或“没有报错即可证明工程语义正确”的概括。
- **PyTorch 2.15 `torch.no_grad`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.no_grad.html)。普通运算在该上下文中产生的结果不记录 Autograd 历史；显式接受 `requires_grad` 的工厂函数是例外，`nn.Parameter` 也可能仍为 `requires_grad=True`。
- **PyTorch 2.15 `torch.inference_mode`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad_mode.inference_mode.html)。它比 `no_grad` 更严格，会关闭 view tracking 和版本计数；该模式中创建的 tensor 不能用于之后由 Autograd 记录的计算。文档建议在难以保证该边界时考虑 `no_grad`，实际速度收益需按具体路径测量。`eval()` 与梯度模式是不同控制。
- **PyTorch 2.15 `torch.autograd.grad`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html)。该函数返回指定输入相对于输出的梯度结果，适用于有目标地取得梯度；它与把梯度累积到叶子 `.grad` 的 `backward()` 用途不同。高阶求导需要按需构造导数计算图，并承担额外成本。
- **PyTorch 2.15 activation checkpointing**：[官方文档](https://docs.pytorch.org/docs/2.15/checkpoint.html)。checkpoint 以反向时重算部分前向换取少保存激活；`use_reentrant` 应显式传递，文档推荐 `use_reentrant=False`，两种实现的限制并不相同。
- **PyTorch 2.15 DistributedDataParallel**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。标准 DDP 使用参数 `.grad` 梯度累积路径，不支持直接以 `torch.autograd.grad()` 代替；某些配置可用 bucket 与反向计算重叠通信，但具体性能需要目标配置测量。

## 证据边界

以上是 PyTorch 2.15 版本化官方文档给出的接口语义。它们不能代替自定义算子、具体模型、分布式配置或硬件上的梯度回归和性能验证。线性模型的输入、目标、参数、loss 与向量梯度均为便于手算的教学构造，不代表真实训练任务的数据分布、优化效果或推荐超参数。
