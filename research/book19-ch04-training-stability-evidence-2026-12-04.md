# 第十九册第四章：训练稳定性与恢复的证据记录（2026-12-04）

## 研究范围

本轮核对 loss spike、数值异常、梯度裁剪与 AMP、DDP loss 归一化、Trainer checkpoint 恢复以及相关 Adam/有限精度研究。研究用于说明公开实现和论文范围，不把其配置转成普遍推荐阈值。

## 核验结果

| 主张 | 证据与支持范围 | 边界 |
| --- | --- | --- |
| anomaly detection 可为 backward 失败打印创建该节点的 forward traceback；`check_nan=True` 可在 backward 产生 NaN 时抛错；启用后会显著拖慢运行 | [PyTorch 2.15 autograd 文档](https://docs.pytorch.org/docs/2.15/autograd.html#anomaly-detection) | 不会替代在输入、logits、loss、梯度、参数和 optimizer state 等边界做检查 |
| AMP 梯度累积应先保留缩放后的梯度直至 effective batch 完成，再 unscale、检查/裁剪、step；GradScaler 遇到 Inf/NaN 可跳过 optimizer 更新 | [PyTorch 2.15 AMP examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html) | 具体更新跳过与 scaler 调整须检查当前 optimizer、scaler 和调度器；单次 overflow 不自动表示 checkpoint 已损坏 |
| `clip_grad_norm_` 对所有指定参数的梯度合并计算范数并原地裁剪，返回总范数；`error_if_nonfinite=True` 可让非有限总范数抛错 | [PyTorch 2.15 `clip_grad_norm_` API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html) | 裁剪能限制一次更新，不解释梯度为什么持续异常；项目应保留裁剪前范数 |
| DDP 默认 reducer 在 rank 间 all-reduce 并平均梯度 | [PyTorch DDP 设计说明](https://docs.pytorch.org/docs/2.15/notes/ddp.html) | 全局 token mean 的局部缩放是根据默认梯度平均和各 rank denominator 推导出的工程结论；有自定义通信 hook、框架额外缩放或非 token-mean loss 时应重新推导 |
| Hugging Face Trainer `save_only_model=True` 仅保存权重，不保存 optimizer/scheduler/RNG；resume 文档区分 `ignore_data_skip=True/False` 的数据位置行为 | [Trainer 参数文档](https://huggingface.co/docs/transformers/main_classes/trainer#resuming-training)、[恢复训练教程](https://huggingface.co/docs/transformers/trainer_recipes#resume-training) | 滚动 `main` 文档，记录访问日为 2026-12-04；不能替自定义 sampler、worker RNG 和外部数据游标证明连续恢复 |
| PyTorch Distributed Checkpoint 支持在其 state representation/API 范围内按不同训练拓扑重分片；文档不承诺跨 PyTorch 版本 state_dict 向后兼容 | [PyTorch 2.15 Distributed Checkpoint](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) | 重分片或加载成功不证明 optimizer trajectory、数据顺序或数值结果与中断运行等价 |
| Adam 的 loss spike 可关联自适应二阶矩/预条件器内部动态；某些论文机制来自特定理论和实验设置 | [Molybog 等（2023）](https://arxiv.org/abs/2304.09871)、[Bai 等（2026，ICML 2026）](https://arxiv.org/abs/2506.04805v2) | 只增加可检验假设；不能从单条曲线认定 Adam 是根因，也不能搬用论文超参 |
| 输出头有限精度误差与迟发 spike 的关系在特定长时训练实验中被研究 | [Chen 等（2026）预印本 v2](https://arxiv.org/abs/2610.38277)；论文报告 28M–1.4B 参数模型、较高学习率和远超计算最优 token horizon 的实验 | 预印本尚非普遍机制证明；该训练条件与常规生产 SFT/预训练不完全相同。只把 BF16/FP32 输出头误差作为晚发异常时的研究探针 |

## 工程推论

- 要比较跨 rank 的 token-mean loss，应保留每个 rank 的 loss numerator 和实际 denominator，再对全局 numerator 与 denominator 分别求和。简单平均 rank mean 会在 token 数不同时改变权重。
- loss spike 的可操作入口是第一次异常 step、batch ID 和同一 checkpoint 下的控制对照。窗口中位数与离差仅辅助描述偏离程度；窗口为空或离差为零时不加伪分母。
- 有效 labels 原始计数不自动等于最终参与 loss 的目标数，须按实际模型头 shift、loss reduction 与忽略规则核对。
- 没有本次训练的已验证策略时，gradient norm、loss delta、rank range 和 overflow 应作为测量/事件记录，不擅自生成通用通过阈值。

## 教学例子的边界

正文 step 8420–8423、loss/梯度/RL 数值、rank 统计和 4.17 审计策略都是标明的教学构造值。它们说明如何追踪证据，不代表实际生产案例、默认阈值或推荐训练配方。

