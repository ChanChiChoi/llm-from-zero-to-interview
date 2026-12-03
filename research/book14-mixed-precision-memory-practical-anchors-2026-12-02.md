# 第十四册第六章：混合精度与显存估算的实践锚点

检索日期：2026-12-02；检索平台为 Web。检索词包括 `PyTorch autocast model parameter dtype`、`AdamW foreach optimizer memory`、`CUDA memory OOM training stage`、`PyTorch mixed precision performance compute-bound memory-bound` 和 `training pipeline debugging optimizer step`。研究问题：怎样解释参数存储、autocast 计算精度、优化器状态和训练峰值显存之间的关系，并据 OOM 发生阶段选择排查方向。文档/API 语义固定核对 PyTorch 2.15；具体 GPU 峰值、吞吐和效果仍需目标环境测量。

## 核心证据

| 来源 | 本章采用的结论 | 证据边界 |
| --- | --- | --- |
| [PyTorch 2.15 Automatic Mixed Precision](https://docs.pytorch.org/docs/2.15/amp.html) | autocast 按算子选择计算 dtype；官方训练示例以默认 dtype 创建 model 和 optimizer。AMP 不等于自动把参数对象改成 FP16/BF16。FP16 GradScaler 在更新前 unscale，可因非有限梯度跳过更新，scale 也可能低于 1。 | 支持固定版本 AMP 语义和示例，不代表所有训练框架都采用相同参数/状态存储方案。 |
| [PyTorch 2.15 AMP examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html) | 梯度累积时，一个有效 batch 内保持 loss scale 不变，所有 micro-batch 完成后再 unscale、裁剪和更新。 | 支持 API 顺序；不替代对具体 loss 分母和数据 mask 口径的检查。 |
| [PyTorch 2.15 AdamW API](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) | CUDA `foreach` 实现为了 tensor-list 中间量，峰值内存通常比逐 tensor for-loop 多约一份参数大小；`foreach=False` 可作为显存与速度对照。 | 这是指定版本 API 文档对相应实现路径的说明；不能推广到 `fused`、其他 optimizer 或不同版本，最终峰值需实测。 |
| [PyTorch v2.15.0 Adam 实现](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/optim/adam.py) | 有梯度的参数首次更新时惰性初始化 step、动量和方差状态；模型权重成功加载不代表第一次 optimizer step 一定放得下。 | 固定到该代码版本的实现证据；其他 optimizer 和版本应重新核对。 |
| [PyTorch 2.15 CUDA memory management](https://docs.pytorch.org/docs/2.15/notes/cuda.html#memory-management) | `allocated` 表示仍被 tensor 使用的分配，`reserved` 是 caching allocator 管理的总量；`empty_cache()` 释放未使用缓存给其他应用，不释放仍活跃的 tensor。 | 读数定义不直接诊断泄漏或碎片；需固定 workload 和阶段，并结合峰值/快照判断。 |
| [PyTorch 2.15 activation checkpointing](https://docs.pytorch.org/docs/2.15/checkpoint.html) | checkpoint 用 backward 重算换取较少保存的激活；优先显式使用 `use_reentrant=False`，重算路径必须与前向一致。 | 具体显存收益和耗时受重算范围、模型与 kernel 影响，不能仅从 API 说明推出固定比例。 |
| [FlashAttention 原论文](https://arxiv.org/abs/2205.14135) | 分块 attention 减少 HBM 与片上 SRAM 之间的数据移动并避免朴素路径物化完整注意力矩阵；稠密 self-attention 仍保留随序列长度平方增长的计算项。 | 论文算法机制不等于当前硬件上的固定峰值或吞吐收益。 |
| [What Every User Should Know About Mixed Precision Training in PyTorch](https://pytorch.org/blog/what-every-user-should-know-about-mixed-precision-training-in-pytorch/) | PyTorch 维护者总结不同精度的实践选择；性能收益受计算/带宽瓶颈影响，FP16/BF16 实测速度也可能不同。 | 文中的历史硬件实验不能推广成当前硬件的加速比；本章只采用收益依赖 workload 的定性结论。 |
| [Hugging Face Course: Debugging the training pipeline](https://huggingface.co/docs/course/chapter8/4) | 用分阶段的训练调试路径检查数据、batch、模型调用、optimizer step 和 evaluation；有助于读者把错误定位到具体链路。 | 教学资料支持其展示的调试顺序，不是 PyTorch 实现行为或所有 OOM 的根因证明。 |

## 显存账本的教学计算

以下是基于存储假设的字节算术，不是实测结果：

- 10 亿参数；默认 FP32 参数、FP32 梯度、Adam 的两个 FP32 状态：每参数约 16 bytes，合计 16 GB（十进制），约 14.90 GiB。名义 16 GiB 卡只剩约 1.10 GiB，尚未计入激活、workspace、运行时、其他进程和分配器峰值。
- 10 亿参数；BF16 参数与梯度、两个 FP32 Adam 状态：每参数约 12 bytes，合计 12 GB，约 11.18 GiB。若另有 FP32 master copy，应再计入。
- 两种 16 位浮点格式用于等量张量存储时都占 2 bytes/元素；FP16 与 BF16 的选择仍受数值范围、尾数精度、硬件 kernel 和训练结果影响。
- 常规 PyTorch autocast 示例保留默认模型参数 dtype；因此 BF16 autocast 小模型不能被用来证明“参数显存已经减半”。章节中的独立估算器是明确采用 BF16 参数/梯度和 FP32 Adam 状态的合成账本。

逐阶段观测是下一步：只加载模型权重、forward、backward、第一次 optimizer step、恢复训练 checkpoint 与 validation 的内存变化可能由不同账目主导。减小 micro-batch 主要影响激活峰值，不会直接减少参数或 Adam 状态；若第一次 optimizer step 峰值突出，应同时核对状态惰性初始化与 optimizer 执行路径。混合精度的速度和显存收益不由格式位宽单独决定，应按固定 workload、设备和精度组合测量。

## 未验证边界

未在目标 GPU 上测量任何显存、速度或质量差异；`14.90 GiB` 和 `11.18 GiB` 是注明 dtype 假设的容量换算，不包含 allocator、workspace、激活、框架缓存、分片或 offload。章节 CPU demo 的模型参数/optimizer 配置和估算器假设不同，二者不能互相解释为实测。PyTorch 2.15 以外版本需核对文档和源码。
