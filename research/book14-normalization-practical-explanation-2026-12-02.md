# Transformer 归一化：PyTorch 2.15 语义核对

**检索日期：** 2026-12-02  
**平台：** PyTorch 2.15 官方 API 文档。  
**检索范围：** LayerNorm 的统计维度、方差口径和仿射参数；RMSNorm 的计算维度、缩放参数和 `eps=None` 的默认值。

## 已核对的 API 事实

| 主题 | 文档支持的事实 | 教学边界 |
| --- | --- | --- |
| LayerNorm | [PyTorch 2.15 `LayerNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html) 对 `normalized_shape` 对应的最后若干维计算均值与标准差；方差采用有偏估计，等价于 `torch.var(..., correction=0)`；启用逐元素仿射时，scale 初始为 1、bias 初始为 0；训练和评估都使用当前输入统计量。 | 归一化维度由 `normalized_shape` 决定。Transformer 常对 hidden 最后一维归一化，但不能把这个用法推广为所有输入布局。 |
| RMSNorm | [PyTorch 2.15 `RMSNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.RMSNorm.html) 在最后 `D` 维计算均方根并乘逐元素 scale；默认没有 bias。`eps=None` 时使用 computation/opmath type 的 machine epsilon：fp16、bf16、fp32 输入使用 fp32 epsilon，fp64 输入使用 fp64 epsilon。 | 显式设置 `eps` 的手写实现与 API 默认值可能不同。相同模块名不能证明 epsilon、计算 dtype 或所有边界行为相同。 |

## 数值例子的适用条件

对输入 `[3,4]`，若 scale 为 `[1,1]`、LayerNorm bias 为 `[0,0]`，并先忽略 epsilon，则 LayerNorm 用 `correction=0` 得到均值 3.5、方差 0.25 和约 `[-1,1]` 的归一化结果。RMSNorm 的均方根为 `sqrt(12.5)`，输出约 `[0.8485,1.1314]`。此例只帮助读者看到“减均值并缩放”与“只按均方根缩放”的操作差别；使用显式 epsilon 后舍入会略有变化，也不能据此推断训练稳定性或速度优劣。

以上资料核对的是 PyTorch 2.15 API 定义。具体模型的 Norm 类型、epsilon、计算精度、残差位置和 checkpoint 兼容性，仍应以该模型的配置与实现为准。
