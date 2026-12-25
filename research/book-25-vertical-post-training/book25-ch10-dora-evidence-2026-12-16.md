# 第十章 DoRA 方法与 PEFT 实现证据（2026-12-16）

## 研究问题与边界

核对 DoRA 的权重幅度/方向分解、与 LoRA 的更新差别、实现成本和 PEFT 0.22.0 配置/加载边界，用于决定第25册第十章能否增加一条可与 LoRA 控制变量对照的实操分支。检索日期为 2026-12-16 UTC。论文和固定版本实现支持方法与 API 事实，不证明本项目的 Qwen 客服任务会改善，也不替代目标容器兼容性、资源、训练、评估或合并实测。

## 主要来源

| 来源 | 类型/版本 | 支持的决策或事实 | 适用边界 |
| --- | --- | --- | --- |
| Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/html/2402.09353) | 原始论文 arXiv v6，页面标注 2024-07-09 | 将预训练矩阵表示为列方向与幅度；幅度向量可学习，方向通过 LoRA 式低秩增量更新；第4.3节提出对列范数从梯度图 detach 以减少训练额外开销 | 实验限于论文所述 LLaMA、LLaVA、VL-BART 等模型和对应任务；其准确率、训练资源和收益不能外推到本项目；论文报告的 detach 消融数字只对应论文指定设置 |
| Hugging Face [PEFT v0.22.0 LoRA API](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora) | 固定版本官方 API 文档 | `LoraConfig.use_dora` 开关；文档称 DoRA 分解 magnitude/direction，方向由 LoRA 更新，幅度用独立可学习参数；v0.22.0 支持 Linear 和 Conv2D，未合并 DoRA 有相较纯 LoRA 更高的开销，推理可考虑合并权重；`adapter_names` 混合 adapter batch 功能不支持 DoRA | API 支持不等于任意模型模块、量化路径、目标硬件或具体 checkpoint 兼容；本文不把 QDoRA 纳入当前实现，也不依据文档开销提示预判本地延迟 |
| Hugging Face PEFT [`config.py` v0.22.0](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/config.py)、[`dora.py` v0.22.0](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/dora.py) 与 [`other.py` v0.22.0](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/other.py) | 固定 revision 源码 | `fan_in_fan_out` 默认值为 `False`；DoRA linear 路径按该标志选择是否转置权重，随后调用 `torch.linalg.norm(..., dim=1)`；转置辅助函数在标志为 `False` 时原样返回输入。普通 PyTorch `nn.Linear` 的存储矩阵为 `(out_features, in_features)`，所以 PEFT 此路径按存储行计算每个输出特征的范数，与论文把矩阵转置后按列向量写公式相对应 | 源码只证明该 revision 的实现路径；其他层的方向标志、具体模型注入、save/load、merge 和数值行为仍需在项目环境运行验证 |
| PyTorch [`torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) | 官方 API 文档 | 线性层 `weight` 形状为 `(out_features, in_features)`，前向为 $y=xA^T+b$；该张量形状支持解释 DoRA 论文列向量记号与框架存储行之间的转置映射 | 文档给出 API 张量约定，不证明用户目标容器中的具体 PEFT 模块注入或训练结果 |

## 方法机制核查

论文把矩阵权重按列写成幅度与单位方向的乘积：

```math
W = m\frac{V}{\|V\|_c}
```

其中每列分别归一化，`m` 保存每列的长度。DoRA 以冻结预训练矩阵 `W_0` 初始化 `V=W_0`、`m=\|W_0\|_c`，并以低秩 `BA` 更新方向分量：

```math
W' = \underline{m}\frac{W_0 + \underline{B}\underline{A}}{\|W_0 + \underline{B}\underline{A}\|_c}
```

这一区分说明 DoRA 的方向低秩参数与幅度向量是不同的可训练对象，不意味着其在所有任务都优于 LoRA。论文第4.3节说明 detach 范数会改变方向更新的梯度表达，同时报告其特定 LLaMA/VL-BART 实验中的训练显存消融；不能把这些百分比写成本项目预期收益。原论文解释合并后的 DoRA 权重不需额外推理路径；PEFT 文档提醒未合并 adapter 有额外推理开销，二者应按“合并权重”与“运行时 adapter”两种部署形态区分。

### 论文矩阵记号与 PyTorch 存储方向

DoRA 论文令 $W\in\mathbb{R}^{d\times k}$、$m\in\mathbb{R}^{1\times k}$，每列对应一个方向向量及其幅度。对普通线性层，可将论文矩阵看作 $W_{\mathrm{paper}}=W_{\mathrm{torch}}^{T}$：PyTorch `nn.Linear` 的 `weight` 为 `(out_features, in_features)`，而论文矩阵按 `(in_features, out_features)` 表示，因此一列对应框架张量的一行。PEFT v0.22.0 的 `DoraLinearLayer.get_weight_norm()` 按 `fan_in_fan_out` 决定是否先转置，再对 `dim=1` 求范数；`LoraConfig` 的 `fan_in_fan_out` 默认是 `False`，所以标准 `nn.Linear` 路径沿存储张量的行求范数，产出每个输出特征一个幅度。这解释了公式中的“按列”与代码中的 `dim=1` 并不矛盾。针对 GPT-2 `Conv1D` 等采用 `(fan_in, fan_out)` 存储的层，应遵循其标志和对应实现，不把普通 `nn.Linear` 的维度映射套用到所有层。[PyTorch `nn.Linear` 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)、[PEFT v0.22.0 DoRA 实现](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/dora.py)、[PEFT v0.22.0 `fan_in_fan_out` 配置](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/config.py)、[PEFT v0.22.0 转置辅助函数](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/other.py)

## 项目适配范围

- 以 `use_dora=True` 作为 PEFT 0.22.0 的 DoRA 接口；通过相同数据、底座、目标模块、rank、alpha、dropout、训练预算和评估对照 LoRA。
- 将 DoRA 与 QLoRA 分开；当前代码只实现原始精度底座上的 DoRA，不把 QDoRA、DeepSpeed/FSDP 或多卡适配写成已支持。
- 由于 DoRA 和 LoRA 的 PEFT 类型都为 `LORA`，仅校验 `peft_type` 不足以区别两种 adapter；训练元数据、adapter config、eval-only 与合并流程还需对齐 `use_dora`。
- 采用固定 PEFT 版本做受控比较，避免框架实现版本成为额外变量；报告资源、dev 行为、未合并与合并导出的差异，不将论文比较结果用作本项目结论。

## 未验证事项

- 当前锁定 Qwen 模型与 `all-linear` 目标集合中的实际注入结果。
- 用户目标容器里的 Python/PyTorch/CUDA/Transformers/PEFT 组合、DoRA preflight、训练、完整 dev、adapter 保存/加载/合并及比较器流程。
- DoRA 相对 LoRA 的训练时间、峰值显存、adapter 大小、推理延迟、行为质量及其对垂域/安全/人设回归的影响。
