# 第十四册第五章训练循环讲解与机制证据（2026-12-02）

本记录支撑《第五章：训练循环工程》的正文重组。讲解主支架是一个有两个 micro-batch 的 causal LM 更新窗口：有效目标数分别为 4 和 16，micro-batch mean loss 分别为 2 和 1。所有数字均为教学构造，用于区分分母、梯度累积、更新边界与验证聚合；不表示实际训练效果、推荐超参数或吞吐收益。

## 证据与使用边界

| 主题 | 一手来源 | 来源支持的判断 | 边界 |
| --- | --- | --- | --- |
| Token 级梯度累积分母 | [Hugging Face Transformers 团队：Fixing Gradient Accumulation](https://huggingface.co/blog/gradient_accumulation)；[Transformers gradient accumulation 文档](https://huggingface.co/docs/transformers/en/grad_accumulation) | 对变长 token 任务，应将累积窗口中的 loss 总和除以同一窗口中实际计入目标的 token 数；逐 batch mean 的简单平均可能改变训练目标。因果语言模型的目标数须与 shift 后 labels 对齐。 | 博客记录特定 Trainer 实现问题与修复过程；Transformers 版本、模型内置 loss、自定义 loss 和 Trainer 配置会影响具体契约。原生 PyTorch 代码仍需自己确认 sum 与 denominator。 |
| Cross entropy 的 mean 口径 | [PyTorch 2.15 CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) | 对未加类别权重且忽略项已排除的类别索引目标，mean reduction 按有效目标数平均；类别权重存在时，分母按目标权重和定义。 | 自定义 reduction、多任务 loss 或模型封装可能改动分子与分母；不得只凭 `outputs["loss"]` 名称推断其口径。 |
| 梯度裁剪 | [PyTorch 2.15 clip_grad_norm_](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html) | 全局范数按所有参数梯度合并后的范数计算；梯度被原地修改，返回值是裁剪前总范数；`error_if_nonfinite=True` 会在总范数非有限时抛错。 | API 定义不决定合理裁剪阈值；阈值、触发比例及训练质量须结合模型和任务观察。 |
| optimizer 与 scheduler 顺序 | [PyTorch 2.15 optimizer 文档：How to adjust learning rate](https://docs.pytorch.org/docs/2.15/optim.html#how-to-adjust-learning-rate) | 通常先由 backward 得到梯度并执行 `optimizer.step()`，之后再推进常规学习率 scheduler；若 scheduler 在 optimizer 更新前调用，可能跳过调度表的首个值。 | 不同 scheduler 的时间单位可以是 optimizer step、epoch 或验证指标；必须让计数口径与项目所选 scheduler 一致。旧版本调用约定也需单独核对。 |
| checkpoint 恢复 | [PyTorch 保存与加载模型教程](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)；[PyTorch 2.15 Optimizer.load_state_dict](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.load_state_dict.html) | 继续训练时除了模型参数，还要保存并恢复 optimizer 状态；epoch/step 等进度也需可追踪。参数组顺序、scheduler 初始化/加载顺序和数据进度会影响恢复后的下一步。 | 教程示例不是完整的数据游标/多 worker 断点协议。能加载 state dict 不等于能从中断处严格复现整个数据与随机轨迹。 |
| 训练示例的讲解支架 | [PyTorch optimizer 文档](https://docs.pytorch.org/docs/2.15/optim.html)；[PyTorch Saving and Loading Models tutorial](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) | 官方示例可支持 backward → optimizer update 的最小路径与模型/optimizer checkpoint 的职责区分；章节进一步用一条具体窗口贯穿这些局部 API。 | 官方示例不构成真实企业训练案例；章节没有引用未经核验的生产收益或性能数字。 |

## 本章使用的教学演算

- micro-batch A：4 个有效目标、mean loss 2，因此 loss sum 为 8。
- micro-batch B：16 个有效目标、mean loss 1，因此 loss sum 为 16。
- token 等权窗口：loss sum 为 24，分母为 20，平均 loss 为 1.2；两个 micro-batch 等权则为 1.5。
- 按 token 等权进行反向传播时，窗口内两批各自的 loss sum 都按同一分母 20 缩放；模型只返回 mean loss 时，按 `mean_loss × valid_count / 20` 缩放。
- 这组数值没有给定模型参数、逐 token 梯度或设备环境，因此不能计算实际梯度向量，也不能推出训练质量或运行速度。

核验日期：2026-12-02。
