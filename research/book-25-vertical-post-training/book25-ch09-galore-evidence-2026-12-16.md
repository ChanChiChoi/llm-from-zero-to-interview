# GaLore 用于全参数 SFT 的研究记录（2026-12-16）

## 问题与范围

本记录核对 GaLore 的训练对象、低秩投影/优化器状态机制、Transformers 集成接口和可复用包版本，为第25册第九章的 AdamW/GaLore 项目对照提供工程依据。聚焦标准 `galore_adamw` 路线，不把 LoRA、8-bit GaLore、Q-GaLore 或 layerwise GaLore 混成同一个实现。

## 来源与版本

1. Jiawei Zhao et al., [GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection](https://proceedings.mlr.press/v235/zhao24s.html), ICML 2024, PMLR 235:61121–61143。
2. 论文 HTML 版 [arXiv:2403.03507v2](https://arxiv.org/html/2403.03507)，版本日期 2024-06-02。机制、算法和超参数分别见论文第 3.3、4.1–4.4 节。
3. Hugging Face Transformers [Optimizers and schedulers](https://huggingface.co/docs/transformers/optimizers)，访问日期 2026-12-16。文档列出 `galore_adamw`、`galore_adafactor`、`galore_adamw_8bit`，`optim_target_modules`、`optim_args`，以及 `rank`、`update_proj_gap`、`scale`。
4. GaLore [官方 GitHub README](https://github.com/jiaweizzhao/GaLore)，访问日期 2026-12-16。README 给出 `galore-torch` 安装与 `rank`、`update_proj_gap`、`scale`、`proj_type` 参数示例，并将 layerwise weight update 作为进一步降低梯度驻留内存的独立技术。
5. [PyPI galore-torch](https://pypi.org/project/galore-torch/)，访问日期 2026-12-16。当前公开发布为 1.0，2024-03-15 上传；页面列出通用 Python wheel 与包文件哈希。项目依赖固定 `galore-torch==1.0`，并在目标 Python 环境通过 distribution metadata 核对版本。
6. GaLore 当前上游实现的 [`adamw.py`](https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/adamw.py) 与 [`galore_projector.py`](https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/galore_projector.py)，访问日期 2026-12-16。源码查看限定为当前 `master` 快照，未证明与 PyPI 1.0 wheel 字节完全相同。

## 核实到的技术事实

- GaLore 的目标是完整模型权重训练，同时压缩优化器状态。原论文将其与 LoRA 区分：LoRA 在冻结的预训练权重旁加入可训练低秩矩阵；GaLore 对权重梯度作低秩子空间投影，用低维梯度表示维护 Adam 等优化器统计量，再将更新映射回原权重。模型权重仍会完整更新，因此它不是 PEFT/LoRA。[PMLR 论文摘要](https://proceedings.mlr.press/v235/zhao24s.html)、[论文算法与 LoRA 区分](https://arxiv.org/html/2403.03507)
- 论文的一般形式可写为将 $G\in\mathbb{R}^{m\times n}$ 投到 $P^\top GQ$，在投影梯度上应用优化器，再将低秩更新映回原空间。为了减少投影矩阵自身的占用，论文标准 GaLore 算法按矩阵长宽方向只使用一个投影矩阵：$P^\top G$ 或 $GQ$。投影子空间周期性更新，常见参数是 rank $r$、更新间隔 $T$ 与缩放 α。更新过于频繁会增加 SVD 投影成本并影响优化器统计状态的连续性，更新过慢则可能留在不再重要的子空间；不能把单一 gap/scale 说成通用最优配置。[论文算法、子空间频率及超参数](https://arxiv.org/html/2403.03507)
- Transformers 公开集成通过 `optim="galore_adamw"` 选择优化器，`optim_target_modules` 选择模块名/regex，`optim_args` 传递 GaLore 的 rank、update gap 和 scale。文档说明目标线性层采用低秩分解，其余未匹配层仍由常规优化器更新。[Transformers GaLore 部分](https://huggingface.co/docs/transformers/optimizers)
- 当前 GaLore 上游 AdamW 源码在 per-parameter `optimizer.state` 中保存 projector，并在同一状态中维护 `exp_avg`/`exp_avg_sq`；projector 类把投影矩阵保存在实例属性。项目内存报告据此递归遍历 `optimizer.state` 与 GaLore 包对象属性。该源码观察来自浮动的 `master`，不能当作 PyPI 1.0 的固定内部 API；目标运行报告仍需核对是否成功统计到非空 projector Tensor storage。[GaLore AdamW 实现](https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/adamw.py)、[GaLore projector 实现](https://github.com/jiaweizzhao/GaLore/blob/master/galore_torch/galore_projector.py)
- GaLore 的内存收益不是总训练显存的保证。完整权重仍在，标准梯度仍需在反向传播中形成；激活、梯度、参数及投影矩阵/周期性 SVD 的临时内存也存在。论文报告的最高 65.5% optimizer-state memory reduction 来自指定的 LLaMA/C4 和 RoBERTa/GLUE 设置；8-bit GaLore 的更高节省是另一个组合配置。任何百分比不能外推为 Qwen2.5-1.5B 客服项目结果。[论文摘要与实验范围](https://proceedings.mlr.press/v235/zhao24s.html)、[论文内存测量](https://arxiv.org/html/2403.03507)
- 官方 GaLore 仓库把 layerwise weight updates 和 8-bit optimizer 作为可组合的后续工程技术；Hugging Face 将 `*_layerwise` 标为实验功能并注明单卡等限制。本章的第一轮对照不把 layerwise、8-bit 或量化投影混入标准 GaLore AdamW，以保持解释边界。[GaLore README](https://github.com/jiaweizzhao/GaLore)、[Transformers 文档](https://huggingface.co/docs/transformers/optimizers)

## 项目应用决定与证据边界

- 第25册已将 GaLore 纳入覆盖台账，须运行一次真实项目分支；是否将结果用于后续主线，由质量、optimizer-state Tensor storage、GPU 峰值、吞吐、耗时和失败边界决定。这是项目覆盖要求，不是上述研究论文的结论。
- 项目首轮固定 `galore-torch==1.0` 与 `optim="galore_adamw"`，匹配 `.*self_attn.*` / `.*mlp.*` 下的 `torch.nn.Linear`。实验参数 rank=64、scale=0.25、update gap=50 是 200-step 教学对照的起点，目标容器需先通过 Transformers 字段、包版本、目标模块和 rank 尺寸检查；不是从论文推出的通用推荐值。
- 受控比较固定为 assistant-only raw-action SFT 的 AdamW/GaLore 全参数分支，只允许优化器 treatment 字段变化。必须用新版 runner 重新生成 AdamW 对照，避免历史 run 的 runner/requirements hash 与新报告不匹配。各分支使用独立目录，不跨 optimizer 恢复。
- `optimizer_state_tensor_bytes` 只统计运行后从 `optimizer.state` 递归找到的唯一 Tensor storage；它不含参数、梯度、激活、Python 标量与瞬时 workspace。它是对状态张量存储的观测字段，不可替代 PyTorch 峰值 allocated/reserved 或整卡显存。
- 到本记录创建时，尚未在目标容器验证 Transformers 5.27.0 与 `galore-torch==1.0` 的组合，也没有运行模型、Trainer、CUDA、训练或完整 dev。实现兼容性、内存/吞吐变化和动作任务质量均未知；不得写成已测得结果。
