# 优化训练工程讲解的研究证据（2026-12-02）

用于第十三册第四章正文精修。本次重点核验 PyTorch 2.15 的 AMP 梯度累积/裁剪、AdamW 更新和 optimizer state 映射说明；原始算法结论仍绑定论文的定义和实验假设。

## 证据记录

| 主题 | 来源与版本 | 等级 | 可支持的结论 | 边界 |
| --- | --- | --- | --- | --- |
| Adam | Kingma & Ba, *Adam: A Method for Stochastic Optimization*, arXiv:1412.6980，2014 | A：原始论文 | 支持一阶矩、平方梯度移动平均、偏差修正和该论文给出的更新规则 | 论文算法不保证对所有模型、精度、数据和调参都优于其他优化器 |
| AdamW | Loshchilov & Hutter, *Decoupled Weight Decay Regularization*, arXiv:1711.05101，2017 | A：原始论文 | 支持将 weight decay 从 Adam 的梯度矩更新中解耦的算法定义及论文所测实验 | 论文实验结果不自动推广到任意模型、参数分组和超参数 |
| AdamW API | PyTorch 2.15 `torch.optim.AdamW` 文档 | A：官方版本文档 | 该版本伪代码显示先按参数做 decoupled decay，再更新矩；decay 不累积进 momentum/variance | API 语义绑定 2.15；foreach、fused、精度和设备配置的数值与性能仍需目标环境验证 |
| AMP 裁剪与累积 | PyTorch 2.15 AMP examples | A：官方版本文档 | scaled gradients 在检查/修改前需 unscale；`unscale_` 应在一个有效 batch 的梯度累积完成后、每个 optimizer step 前调用一次；scaling 和累积粒度要一致 | 具体循环仍取决于多个 optimizer、分布式归约和框架封装；章节未运行代码 |
| optimizer state 映射 | PyTorch 2.15 optimizer 文档 | A：官方版本文档 | optimizer checkpoint 按参数组和参数顺序建立 state 映射；改模型结构或参数分组时需显式检查 names/mapping | state_dict 可加载成功不等于业务语义上的参数状态必然匹配；定制映射需按实际模型验证 |
| 可复现性 | PyTorch 2.15 reproducibility 文档 | A：官方版本文档 | 文档不保证跨 PyTorch release、commit、平台或 CPU/GPU 的完全可复现；固定随机种子和确定性选项只能限制部分差异 | 跨设备/软件环境的恢复验收应使用声明的容差和目标硬件，不应承诺 bitwise identity |
| 大 batch 与 warmup | Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*, arXiv:1706.02677，2017 | A：原始论文 | 支持论文所测 ImageNet/ResNet-50 设定中的线性缩放和 warmup 实验 | 不能把该视觉任务上的实验直接当成 LLM token batch 的固定缩放法则 |
| sharpness 参数化边界 | Dinh et al., *Sharp Minima Can Generalize For Deep Nets*, arXiv:1703.04933，2017 | A：原始论文 | 支持论文展示的 ReLU 网络重参数化可改变参数空间 sharpness、而保持函数表示的论证 | 该结果约束对参数空间 sharp/flat 的解释；不意味着曲率诊断对优化故障没有价值 |

## 核验入口

- [Adam 原论文](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay 原论文](https://arxiv.org/abs/1711.05101)
- [PyTorch 2.15 AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)
- [PyTorch 2.15 AMP examples：裁剪与累积](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html#gradient-clipping)
- [PyTorch 2.15 optimizer state](https://docs.pytorch.org/docs/2.15/optim.html#how-to-utilize-named-parameters-to-load-optimizer-state-dict)
- [PyTorch 2.15 reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)
- [Goyal et al. 原论文](https://arxiv.org/abs/1706.02677)
- [Dinh et al. 原论文](https://arxiv.org/abs/1703.04933)

核验日期：2026-12-02。章节中的所有数值轨迹均为教学构造，不作为公开训练报告或调参建议。
