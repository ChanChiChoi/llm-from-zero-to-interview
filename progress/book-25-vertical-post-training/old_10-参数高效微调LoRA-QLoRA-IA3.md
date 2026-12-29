# 第十章：在同一训练任务里比较参数高效微调方法

第九章先用 Qwen2.5-1.5B Base 做全参数 raw-action SFT，并新增 Qwen2.5-0.5B-Instruct 自然语言 response SFT 支线。本章在前者上比较全参数、LoRA、DoRA、QLoRA、IA3、Prompt Tuning、Prefix Tuning 和经典 bottleneck Adapter；后者先保留同目标 LoRA adapter 支线以便接到 PPO。Prompt/Prefix 与 LoRA 系复用 PEFT 环境，经典 Adapter 因依赖要求单独建环境。两种任务使用独立数据与评估，不把动作名 JSON 和自然语言策略回复混在一个成绩表里。

这仍是 benchmark 事件复现任务：模型只在离线筛出的 `take_action` 行上，根据决策前历史预测下一条源记录里的 action name。它不是获批的客服动作建议、策略执行器或面向消费者的回复模型。人设与安全样本尚未并入本章训练；本章的 raw-action 分数不能代替后续人设、安全和通用能力评估。

## 10.1 先分清训练目标与更新哪些参数

SFT 指训练信号：输入一段上下文，示范一个希望模型复现的 completion，继续做 causal next-token loss。全参数 SFT、LoRA、DoRA、QLoRA、IA3、Prompt Tuning、Prefix Tuning 与经典 bottleneck Adapter 则说明参数怎样参与更新。把这些词放在同一层会产生误解：LoRA 不是另一种监督目标，DoRA 是基于 LoRA 参数化的更新方法，QLoRA 也不是一种新的对齐目标。Prompt Tuning 学输入 embedding 上的连续向量；Prefix Tuning 学注入注意力 KV 路径的向量；bottleneck Adapter 在 Transformer block 中插入小型降维/升维模块。我们可以对同一批 SFT 样本分别跑这些方案，再用完整 dev、错误样本和资源结果判断分支去留。

LoRA 的出发点是：下游任务适配可能不需要更新每个预训练参数。它冻结底座权重，在 Transformer 的指定线性层加入可训练低秩矩阵。若底座权重为 `W₀`，低秩增量写成 `ΔW = B A`，实际更新常用缩放后的 `W₀ + (α/r)BA`；`r` 是低秩维度，`α` 控制增量尺度。LoRA 原始论文用此方式降低可训练参数和优化器状态，同时保留底座权重。[LoRA 原始论文](https://arxiv.org/abs/2106.09685)

QLoRA 在 LoRA 之上再压缩冻结底座：加载 4-bit 量化权重，梯度经过量化底座计算并更新 LoRA 参数；底座权重本身保持冻结。QLoRA 论文提出 NF4、double quantization 和 paged optimizer 等内存方案。[QLoRA 原始论文](https://arxiv.org/abs/2305.14314) IA3 则用少量可学习向量缩放选定层的激活，不创建 LoRA 的低秩矩阵；它是另一种 PEFT 方法。[IA3 原始论文](https://arxiv.org/abs/2205.05638)

| 分支 | 底座权重 | 新增/可训练参数 | 本章要实测的关键差别 |
|---|---|---|---|
| 全参数 SFT | 全部更新 | 原模型参数 | 质量、训练成本和完整权重保存 |
| LoRA | 冻结，按原始精度加载 | 指定层中的低秩矩阵 | target modules、rank、adapter 加载与体积 |
| DoRA | 冻结，按原始精度加载 | 低秩方向更新与可学习幅度向量 | 与 LoRA 同预算下的行为/资源差异、未合并 adapter 开销与合并边界 |
| QLoRA | 冻结，4-bit 量化加载 | LoRA 低秩矩阵 | 底座量化数值、显存、kernel 兼容和部署精度 |
| IA3 | 冻结，按原始精度加载 | 选定激活路径的缩放向量 | 非 LoRA adapter 的注入范围、参数量与任务表现 |
| Prompt Tuning | 冻结，按原始精度加载 | 输入 embedding 前的可训练 soft prompt | virtual token 数、初始化、参数量与短样本下的任务表现 |
| Prefix Tuning | 冻结，按原始精度加载 | 各层注意力 KV 路径的可训练 prefix | prefix 参数化、GQA/cache 兼容、训练显存与推理行为 |
| 经典 bottleneck Adapter | 冻结，按原始精度加载 | Transformer block 内的降维/非线性/升维残差模块 | 注入位置、reduction factor、独立依赖和 adapter 加载 |

参数高效不等于零显存：底座的前向计算仍然存在，训练还要处理激活、梯度、优化器状态、临时张量和显存碎片。LoRA 主要减少可训练参数、梯度和优化器状态；QLoRA 进一步减少底座权重存储；梯度检查点则用额外重算换激活存储。遇到 OOM 时，要确认哪个部分占用内存，不能把“LoRA 参数很少”理解成模型训练必然能装进任意显卡。

我们先用相同的任务数据、同一固定底座 revision、assistant-only loss、seed、训练步数、batch 和优化器建立首轮对照。LoRA 与 QLoRA 的首轮都用 `all-linear`，这样能把差异集中在底座是否量化；DoRA 与 LoRA 保持 target、rank 和优化预算相同。Prompt/Prefix 与 LoRA 共享 PEFT 环境；Prefix Tuning 因 PEFT cache 路径不支持 gradient checkpointing，要显式关闭，因此比较时需记录训练协议差异。经典 bottleneck Adapter 使用独立的 Transformers 4.57.6 环境，与当前 PEFT/Transformers 5.27.0 结果只能先作为质量/成本参考。后续再单独改变 LoRA target/rank、soft prompt 初始化、virtual token 数或 Adapter reduction factor。脚本将最大序列长度默认设为 512，以匹配第九章 V100 候选命令；更换长度时所有相关分支都要一起改。首轮是工程起点，不代表每种方法已调到最佳。

## 10.2 LoRA：先确认注入位置，再谈 rank

`target_modules` 决定把低秩矩阵加到哪些层。常见起点是只注入 attention 的 `q_proj`、`v_proj`；更广的 `all-linear` 会覆盖 Transformer 中更多线性层。PEFT 将 `all-linear` 作为 QLoRA 风格的目标范围，也指出默认 LoRA 目标通常小于这个范围。[PEFT LoRA 文档](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora)

本脚本支持 `--lora-targets qv` 和 `--lora-targets all-linear`。为了和 QLoRA 首轮对照，先跑 `all-linear`。随后对同样的 LoRA 训练设置跑一条 `qv` 分支；如果 all-linear 质量更好，要一起检查它增加了多少可训练参数、adapter 磁盘大小、训练时间和峰值显存。结果是本项目当前基座与任务的观察，不是“越多模块一定越好”的普遍结论。

rank `r` 控制低秩子空间的宽度。提高 rank 通常会增加 adapter 参数量和优化容量；同时也会增加训练与存储成本。`alpha` 与缩放项相关，dropout 用在 LoRA 分支上作为正则化选择。不同模型、任务、数据量和训练预算可能需要不同组合；论文和他人的脚本不能直接给出本项目的最优 rank。先跑一个小配置看训练是否能正常更新，再只改变 rank 或学习率做受控对照。

安装本章依赖前，先使用第八、九章选定的 PyTorch CUDA wheel。`requirements-peft.txt` 不安装或替换 PyTorch，这是为了避免 pip 自动选错当前容器需要的 CUDA 版本。PEFT 0.22.0 要求 Python 3.11 或更新；Transformers 5.27.0 需要 PyTorch 2.6 以上。[PEFT 发布元数据](https://pypi.org/project/peft/0.22.0/)、[Transformers 5.27 依赖](https://github.com/huggingface/transformers/blob/v5.27.0/setup.py)

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-peft.txt
```

先在目标训练容器里运行 `nvidia-smi`，选定一张当前空闲的卡，再把它的容器内编号设给 `CUDA_VISIBLE_DEVICES`。下面的 `0` 只是示例编号；容器卡号不一定和宿主机一致。PEFT 预检复用第九章的运行时快照，会记录 PyTorch 是否能访问 CUDA、进程可见设备、卡型、计算能力、总显存和 `CUDA_VISIBLE_DEVICES`，另附一份带 UTC 时间戳的全局空闲显存快照。后者来自 PyTorch [`torch.cuda.mem_get_info`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.mem_get_info.html)，只代表采样时刻，不锁定显存或保证后续训练可行；开始训练前要重新查看目标容器的 `nvidia-smi`。宿主机 `nvidia-smi` 有卡，不能替代训练进程中的 `runtime.cuda_available=true` 检查；还要确认该卡资源符合本次设置。

再用 tokenizer 和数据预检，不加载底座参数、不做训练。该命令会检查数据 manifest、source split、chat template 前缀、监督 token 数、dev 子集和截断情况；若上一步还没生成 raw-event SFT 数据，先按第六、九章命令准备。模型已缓存时加 `--local-files-only` 可避免从 Hub 拉取文件；未缓存则去掉该参数并在可联网环境下载锁定 revision。正式命令显式设 `--precision fp16`；LoRA/IA3 若使用默认 `auto` 且 CUDA 不可见，会落到 CPU FP32，可能让运行很慢。显式 FP16 时，CUDA 不可用会在底座权重加载前报错。

`--preflight-only` 默认把 JSON 打到标准输出。加上 `--preflight-report` 可额外保存一份可回传的 JSON；路径必须是仓库、输入目录和训练输出目录之外的新文件，脚本不会覆盖旧报告。这样预检和正式训练可以共用同一个空 `--output-dir`，报告本身不会占住训练目录。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-v1 \
  --method lora \
  --lora-targets all-linear \
  --precision fp16 \
  --max-steps 200 \
  --eval-limit 256 \
  --preflight-only \
  --preflight-report /tmp/book25-peft-preflight/lora-alllinear-r8-v1.json \
  --local-files-only
```

预检清单通过后，移除 `--preflight-only`，保持其他参数一致，执行 LoRA 训练：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-v1 \
  --method lora \
  --lora-targets all-linear \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 \
  --eval-limit 256 \
  --local-files-only
```

`2e-5` 是为了让第一轮和现有全参数脚本从相近的学习率起点开始，不代表 PEFT 最佳学习率。PEFT 更新的参数化不同，若训练 loss 不下降、dev 指标无变化或结果退化，应先确认 mask、梯度和训练步数，再单变量尝试学习率，例如 `5e-5` 或 `1e-4`。别同时改 rank、target modules、学习率和数据，否则错误归因会变成猜谜。

脚本复用第九章的数据验证、chat template、截断策略、loss mask、generation 和错误预测格式。这可以避免每个分支悄悄使用不同的监督区域。输出目录里会有 Trainer checkpoint、`final_model/` adapter、tokenizer、`adapter_run_config.json`、`run-report.json` 和 dev predictions。adapter 目录是小型可迁移更新文件，不包含底座；部署时还需要同一底座及 revision。PEFT checkpoint 也会保存 adapter 配置，必须和基础模型配套加载。[PEFT checkpoint 格式](https://huggingface.co/docs/peft/v0.22.0/developer_guides/checkpoint)

## 10.3 DoRA：把权重幅度和方向分开更新

DoRA（Weight-Decomposed Low-Rank Adaptation）针对 LoRA 的一种参数化限制：普通 LoRA 用低秩增量直接改变权重，变化方向和每列的幅度被绑在同一个增量里。DoRA 将方向与幅度拆开，让低秩矩阵负责方向变化，再用一个可学习的幅度向量调整每列的长度。训练目标仍是同一份 SFT next-token loss；变化的是可训练参数如何表示权重。

按论文的矩阵记号，对权重矩阵的每一列先拆成长度与单位方向。DoRA 从冻结的底座权重开始，令低秩更新改变方向分量，并让幅度向量单独学习：

```math
W' = \underline{m}\frac{W_0 + \underline{B}\underline{A}}{\|W_0 + \underline{B}\underline{A}\|_c}
```

这里的范数按列计算，因此分母把每一列归一化；$m$ 为各列的可学习幅度，$BA$ 是低秩方向更新，带下划线的量参与训练，$W_0$ 保持冻结。为突出幅度/方向分解，公式把 LoRA scaling 吸收到低秩增量里；项目 PEFT 配置仍由 `lora_alpha` 和 `rank` 决定实际缩放。初始化时 $m$ 取底座每列的范数，低秩增量为零，于是初始有效权重仍等于 $W_0$。它和 LoRA 的关键差别是：LoRA 的一个低秩增量同时承担幅度与方向变化；DoRA 让两条变化路径可以分别调节。原论文用这一重参数化分析 DoRA 与全参数微调的更新模式，并在其特定 LLaMA、LLaVA、VL-BART 任务中报告结果；这些结果不能推断 Qwen 客服任务上的优劣。[DoRA 原始论文](https://arxiv.org/html/2402.09353)

对照训练代码时，要先对齐矩阵方向。论文把每个输出特征的权重向量放在矩阵的一列；PyTorch `nn.Linear` 把 `weight` 保存为 `(out_features, in_features)`，前向计算写作 $y=xW_{\mathrm{torch}}^T+b$。若记论文矩阵为 $W_{\mathrm{paper}}$、PyTorch 存储矩阵为 $W_{\mathrm{torch}}$，两者满足 $W_{\mathrm{paper}}=W_{\mathrm{torch}}^T$：论文中的一列就是源码张量中的一行。PEFT v0.22.0 的 `DoraLinearLayer.get_weight_norm()` 先按 `fan_in_fan_out` 决定是否转置，再沿 `dim=1` 求范数；当前 runner 没有覆盖该标志，PEFT 对普通线性层的默认值是 `False`，所以它计算每个存储行的范数，得到每个输出特征一个幅度。论文说“按列归一化”和源码对普通 `nn.Linear` 使用 `dim=1` 描述的是同一组向量，只是矩阵存储方向不同。若目标层采用 `(fan_in, fan_out)` 存储，要按 `fan_in_fan_out` 配置和具体模块重新确认；本项目实际注入层仍待目标容器核验。[PyTorch `nn.Linear` 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)、[PEFT v0.22.0 DoRA 实现](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/dora.py)、[PEFT v0.22.0 转置辅助函数](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/other.py)、[PEFT v0.22.0 `LoraConfig`](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/config.py)

用一列二维教学权重看这个区分：底座列向量 $(3, 4)$ 的长度是 $5$。如果方向更新后变成 $(2, 5)$，DoRA 先除以 $\sqrt{29}$ 得到单位方向，再由单独的幅度参数决定最后长度是 $5$、$6$ 或其他可训练值。这个玩具数值只说明参数化，不能代表项目训练结果。训练代码里的“方向”不是把矩阵旋转成单一角度，而是对每列权重做归一化后再学习低秩增量。

PEFT 0.22.0 在 LoRA 配置中通过 `use_dora=True` 打开此分支。项目 runner 对 DoRA 与 LoRA 共用底座、数据、target modules、rank、alpha、dropout 和优化预算；只将 `--method` 切为 `dora`，并在 preflight 记录 PEFT 版本及 `use_dora` API 是否存在。DoRA 和 LoRA 的 PEFT 类型都记为 `LORA`，因此 eval-only 与合并前必须再核对 adapter 配置里的 `use_dora`，避免把两类 adapter 误加载为同一种。当前实现使用原始精度底座；它没有把 DoRA 和 4-bit 量化组合成 QDoRA，QDoRA 是另一条需单独建立实验合同的支线。[PEFT v0.22.0 LoRA 配置](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora)、[PEFT v0.22.0 DoRA 实现](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/dora.py)

先以同一组参数做数据和依赖预检，再去掉 `--preflight-only` 运行短训练。两次命令都应使用同一份审核后的 raw-action SFT 输入和同一空输出目录；正式运行会保留训练报告和独立 adapter：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 --output-dir /tmp/book25-peft-runs/dora-alllinear-r8-v1 --method dora --lora-targets all-linear --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 --precision fp16 --max-steps 200 --eval-limit 256 --preflight-only --preflight-report /tmp/book25-peft-preflight/dora-alllinear-r8-v1.json --local-files-only
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 --output-dir /tmp/book25-peft-runs/dora-alllinear-r8-v1 --method dora --lora-targets all-linear --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 --precision fp16 --max-steps 200 --eval-steps 100 --save-steps 100 --batch-size 1 --gradient-accumulation-steps 8 --learning-rate 2e-5 --eval-limit 256 --local-files-only
```

DoRA 增加可学习幅度参数和权重归一化计算，因此它虽仍是 PEFT，训练和未合并推理也可能比纯 LoRA 更贵。论文中的训练优化会把列范数从梯度图中 detach；PEFT v0.22.0 实现也采用对应处理。部署前应比较 adapter 动态加载与合并导出的输出、延迟和内存：原论文称合并后不额外增加推理延迟，PEFT 文档则提醒未合并 DoRA adapter 有额外开销并建议推理时合并。DoRA 当前在该 PEFT 版本只支持 Linear 和 Conv2D 层；本项目 `all-linear` 的实际模块注入仍待目标容器验证。该版本还不支持以 `adapter_names` 在同一 batch 混合选择 DoRA adapter。DoRA 的额外成本、低 rank 时是否改善行为、是否值得合并，都由同合同实验回答，而不是沿用论文排名。[PEFT v0.22.0 LoRA 文档](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora)

## 10.4 QLoRA：量化底座但仍更新 LoRA

QLoRA 的核心不是“把训练结果保存成 4-bit”，而是在冻结的 4-bit 底座上训练 LoRA adapter。当前脚本按 PEFT 文档配置 NF4、double quantization 和 FP16 矩阵计算，并在训练前调用 `prepare_model_for_kbit_training`。NF4 和 double quantization 来自 QLoRA 方法；目标模块使用 `all-linear`。[PEFT 量化文档](https://huggingface.co/docs/peft/v0.22.0/developer_guides/quantization)

Qwen2.5-1.5B 的固定底座尚未在本章目标容器进行 4-bit 实跑。宿主机曾报告有 V100，但是否能用要看当前容器里 `torch.cuda.is_available()`、GPU 名称、PyTorch CUDA wheel、bitsandbytes 版本及实际加载。NVIDIA V100 的 compute capability 是 7.0；bitsandbytes 当前安装说明给出 CUDA 版 NVIDIA GPU CC 6.0+ 的支持条件，因此 V100 架构满足该项最低门槛，但这不能代替容器中的 CUDA kernel 与 PyTorch 组合验证。[NVIDIA Compute Capability](https://developer.nvidia.com/cuda/gpus/legacy)、[bitsandbytes 安装说明](https://huggingface.co/docs/bitsandbytes/installation)

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/qlora-alllinear-r8-v1 \
  --method qlora \
  --lora-targets all-linear \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --precision fp16 \
  --optimizer adamw_torch \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 \
  --eval-limit 256 \
  --local-files-only
```

这次 LoRA 与 QLoRA 首轮使用同一个 optimizer，减少一个变量。QLoRA 原论文也用 paged optimizer 缓解优化器状态的内存尖峰；本脚本把 `paged_adamw_32bit`、`paged_adamw_8bit` 留作独立可选配置。只有在基线完成后才用相同的 QLoRA run 参数、只替换 optimizer 再跑一次；这样才能分辨收益来自 4-bit 底座，还是优化器实现。若某个 bitsandbytes optimizer 在容器里报错，保留错误和版本信息，再按兼容性处理，不要把这个失败写成 QLoRA 原理失效。

4-bit 主要减少底座权重存储，不会同时消除长序列激活、临时算子内存或数据 batch。若仍 OOM，先保留 runner 写出的 `cuda-oom-failure-*.json`、原始 traceback、预检与目标机 `nvidia-smi`，按报告阶段定位发生在底座加载、adapter 注入、训练更新还是评估生成，再单独降低 `max-seq-length`、batch 或开启 gradient checkpointing；还不行再尝试 paged optimizer。side report 记录失败时能采集到的进程计数和设备显存，不替代完整失败现场。每次只改一个资源因素并另建输出目录，保留能够复现的失败记录。

## 10.5 IA3：非 LoRA PEFT adapter 实作

LoRA 用低秩矩阵表示可训练增量；IA3 使用可学习缩放向量调节指定路径中的激活。原始 IA3 工作针对少样本适配提出参数高效方案。[IA3 原始论文](https://arxiv.org/abs/2205.05638) 本章用它作为一个非 LoRA PEFT 方法的实操分支，不把它叫作经典 bottleneck adapter，也不根据“参数更少”直接判定它更合适。

PEFT v0.22.0 的 Qwen2 映射为 `q_proj`、`v_proj` 和 `down_proj`，其中 `down_proj` 作为 feed-forward module。脚本把该映射显式写入 IA3Config，避免依赖未经检查的默认模型识别；注入前后还应从日志中核对可训练参数确实大于零且远小于全部参数。PEFT 的不同架构映射可以不同，不能把这里的模块名字复制到所有模型。[PEFT v0.22.0 IA3 源码](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/constants.py)

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/ia3-v1 \
  --method ia3 \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 \
  --eval-limit 256 \
  --local-files-only
```

IA3 不是“更窄 rank 的 LoRA”。它的更新参数结构、支持的注入层和初始化机制不同，因此适合做方法路线比较；但如果它的学习率沿用 LoRA 起点后表现差，不能只凭一次失败淘汰，需查看梯度、优化曲线并尝试适配其参数规模的配置。IA3 是否进入后续 checkpoint 由项目实际 dev 结果与安全/能力评估决定。

## 10.6 完整 dev 复评、运行报告与错误检查

训练时使用稳定 hash 选出的 256 条 dev 子集，目的是快速发现程序错误和明显回归。候选方法比较和最终选择前，要分别对当前六个 PEFT adapter 做一次完整 dev 评估；经典 bottleneck Adapter 也必须用相同输入单独完整复评。评估输出放进新的目录，不覆盖训练目录或 adapter：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-dev-full \
  --method lora \
  --adapter-path /tmp/book25-peft-runs/lora-alllinear-r8-v1/final_model \
  --eval-only \
  --eval-limit 0 \
  --precision fp16 \
  --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 --output-dir /tmp/book25-peft-runs/dora-alllinear-r8-dev-full --method dora --adapter-path /tmp/book25-peft-runs/dora-alllinear-r8-v1/final_model --eval-only --eval-limit 0 --precision fp16 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/qlora-alllinear-r8-dev-full \
  --method qlora \
  --adapter-path /tmp/book25-peft-runs/qlora-alllinear-r8-v1/final_model \
  --eval-only \
  --eval-limit 0 \
  --precision fp16 \
  --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/ia3-dev-full \
  --method ia3 \
  --adapter-path /tmp/book25-peft-runs/ia3-v1/final_model \
  --eval-only \
  --eval-limit 0 \
  --precision fp16 \
  --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 --output-dir /tmp/book25-peft-runs/prompt-tuning-dev-full --method prompt_tuning --num-virtual-tokens 20 --adapter-path /tmp/book25-peft-runs/prompt-tuning-v1/final_model --eval-only --eval-limit 0 --precision fp16 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 --output-dir /tmp/book25-peft-runs/prefix-tuning-dev-full --method prefix_tuning --num-virtual-tokens 20 --adapter-path /tmp/book25-peft-runs/prefix-tuning-v1/final_model --eval-only --eval-limit 0 --precision fp16 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --model /tmp/book25-sft-assistant-only/final_model \
  --output-dir /tmp/book25-peft-runs/full-sft-dev-full \
  --eval-only \
  --eval-limit 0 \
  --max-seq-length 512 \
  --precision fp16 \
  --local-files-only
```

`preflight` 与最终 `run-report.json` 都包含目标 Python 进程的 runtime snapshot。最终报告还记录方法配置、脚本与依赖文件 hash、tokenizer 词表/后端/chat template/特殊 token 指纹、底座 revision、数据 manifest 与 train/dev hash、loss scope、最大序列长度、dev token 数和截断数、可训练参数数目、训练指标、generation metrics、峰值显存和模型工件 tree hash。比较器只接受完整 dev 生成评估：数据报告和生成指标都要标记 `all dev rows`，未使用 test，生成样本数与 dev 行数相同；它还会核对逐条预测文件的 SHA-256 和行数，并重新读取 adapter/checkpoint 目录计算 tree hash，发现报告生成后工件变动就拒绝比较。比较合同除任务、底座 revision、manifest、dev JSONL/lineage、loss scope、最大序列长度、dev token 数和截断数外，也包含 tokenizer 指纹、生成解码配置、assistant 结束 token 与最大新 token 数。Transformers 把 `do_sample`、`num_beams`、停止 token 和 `max_new_tokens` 作为生成控制项；这些条件变了，生成预测也可能变化，因此不能当成同一评估条件。[Transformers 文本生成配置](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

默认比较合同要求各分支的 loss scope 一致。若第九章要专门比较 full-sequence 与 assistant-only 目标，可加 `--allow-loss-scope-difference`；该选项核对训练样本数/选择、训练协议与 CUDA 评估环境，并只比较生成任务指标，不拿两种 scope 的 dev loss 排名。它不能替代同目标的全参数/PEFT 对照。

训练报告同时写入按训练输入顺序序列化的 `sample_id` 集合 SHA-256，字段为 `data.train_sample_ids_sha256`。这让比较器直接核对各分支实际选择的样本集合；`--eval-only` 仅在关联到与模型工件匹配的源训练报告时继承该 hash。旧训练报告如果没有此字段，不能用于匹配训练样本的横评，需要用当前 trainer 重新生成；代码和命令目前仍待目标容器运行。

方法横评还要确认训练分支确实看过同一批样本。MLflow 的数据集记录包含 digest 和 source lineage；Hugging Face Datasets 的 fingerprint 会把数据状态与后续变换纳入标识。[MLflow 数据集追踪](https://mlflow.org/docs/latest/ml/dataset/)、[Hugging Face Datasets 缓存与 fingerprint](https://huggingface.co/docs/datasets/v2.17.0/en/about_cache) 本项目不依赖这些平台，而是用 manifest、train JSONL/lineage hash、实际训练行数与 `max_train_samples` 做匹配：所有有 `current_run` 或 `linked_source_run` 血缘的分支必须完全一致，否则比较器拒绝出表。缺失源训练报告的分支会标成“未核验”，仍可展示完整 dev 指标，但只能作为质量参考，不能把它与有血缘分支说成同训练样本对照。

训练集相同也不代表训练预算相同。默认比较器还核对实际训练步数与配置上限、batch 和梯度累积、学习率、优化器、调度器及 warmup、weight decay、Adam 的 beta/epsilon、梯度裁剪、随机种子、gradient checkpointing、序列长度、实际 dtype，以及 Python/PyTorch/Transformers/Accelerate、CUDA runtime 和可见 GPU 配置。`TrainingArguments` 将这些训练时长、有效 batch、优化器与学习率调度设置作为独立参数；同一报告必须保存实际生效值，不能只靠启动命令回忆。[Transformers v5.27.0 TrainingArguments 源码](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/training_args.py) 项目显式指定 AdamW、Adam 参数、cosine 调度和 warmup，避免把库默认值当作实验合同；报告也记录实际完成步数。rank、target modules、量化配置、soft prompt 初始化/长度和 DoRA 参数化等是方法变量，不要求跨方法相同；同一 PEFT 对照组必须使用相同 PEFT 版本。经典 Adapter 使用不同 Transformers 版本，只能走显式质量/成本参考流程，不能列为同环境受控结果。

如果默认横评因训练协议或运行环境差异而拒绝，先查看报错中的各分支合同。需要做学习率、优化器或资源配置的单变量尝试时，可加 `--allow-training-protocol-difference` 生成质量/成本参考；输出会逐支展示协议 JSON，并明确标记这些结果不能直接归因于方法本身。使用该模式前应确认每个 run 只改变了本轮要研究的变量。它不能与 `--allow-loss-scope-difference` 合用；比较 full-sequence 与 assistant-only 时仍要求相同训练协议。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py \
  --report full_sft=/tmp/book25-peft-runs/full-sft-dev-full/run-report.json \
 --report lora=/tmp/book25-peft-runs/lora-alllinear-r8-dev-full/run-report.json \
  --report dora=/tmp/book25-peft-runs/dora-alllinear-r8-dev-full/run-report.json \
 --report qlora=/tmp/book25-peft-runs/qlora-alllinear-r8-dev-full/run-report.json \
  --report ia3=/tmp/book25-peft-runs/ia3-dev-full/run-report.json \
  --report prompt_tuning=/tmp/book25-peft-runs/prompt-tuning-dev-full/run-report.json
```

Prefix Tuning 因关闭 gradient checkpointing，与默认启用该选项的其他 PEFT run 不满足同训练协议合同。若目标机器内存允许，可把相关分支都用 `--no-gradient-checkpointing` 重跑后作严格对照；否则显式降级为质量/成本参考：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py \
  --allow-training-protocol-difference \
  --report lora=/tmp/book25-peft-runs/lora-alllinear-r8-dev-full/run-report.json \
  --report prefix_tuning=/tmp/book25-peft-runs/prefix-tuning-dev-full/run-report.json
```

新增 `selected_rows`、tokenizer 指纹和代码 provenance 字段后，旧版评估报告不能用于当前比较器；每个候选都要用更新后的脚本重新生成完整 dev 评估。旧训练报告若没有工件树 hash 和代码/依赖 hash，新评估仍可提供质量指标，但不能可靠关联旧训练时间和显存，表格会显示 `—`。

eval-only 报告不再读取训练样本，所以只有找到与当前 adapter/checkpoint、Base、数据、方法和代码匹配的源训练报告时，才会继承 `train_rows` 与 `max_train_samples` 等训练集选择信息。无法关联时训练资源显示 `—`，该微调分支标为“未核验”；基座评估单独标为“基座”，不参与训练样本匹配。有多条可核验训练分支时，比较器要求 manifest、train 文件及 lineage hash、样本数和样本上限相同。表格会展示训练样本血缘状态、训练样本数、exact action accuracy、macro-F1、JSON 有效率、可训练参数、训练峰值分配显存、训练用时和 adapter/checkpoint 目录大小。

比较器会为核验工件 hash 再顺序读取 adapter/checkpoint 目录，目录较大时这一步会耗时。若使用 `--eval-only` 生成完整 dev 报告，比较器只在全参 SFT checkpoint 路径、tree hash、代码/依赖 hash 及底座/数据身份匹配，或 adapter 路径/tree hash、代码/依赖 hash 及底座/数据/方法身份都匹配时引用训练耗时和显存；来源缺失或身份不匹配时显示 `—`，不把评估过程误报成训练成本。对全参 checkpoint 计算 tree hash 会额外顺序读取工件文件，耗时写在 `artifacts.checkpoint_hash_seconds`，不并入训练耗时。报告中的 SHA-256 用来识别本项目当前记录的字节树，不是签名或防篡改证明。

较好的 accuracy 不一定有较好的少数类表现；对照 `dev-action-predictions.jsonl` 中错分样本的 `sample_id`，按动作类别、上下文长度、历史角色和序列截断状态分组。评估目标是复现公开记录动作，不是策略有效性。需保留指标下降的样本和训练日志，不只留下最佳分支。

如训练在 step 100 保存后中断，重新构建同一训练配置，指向原输出目录中的 Trainer checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-v1 \
  --method lora \
  --lora-targets all-linear \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --resume-from-checkpoint /tmp/book25-peft-runs/lora-alllinear-r8-v1/checkpoint-100 \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --learning-rate 2e-5 \
  --local-files-only
```

续训必须沿用该分支的 method、数据 manifest、模型 revision、rank/target、优化器和训练参数。脚本拒绝在已有产物的输出目录上重新开新训练；resume 是复用该目录的唯一训练路径。若改动配置，建新 run 目录，避免把不同实验混写到同一 checkpoint。

## 10.7 Adapter 加载、合并与是否晋级

Adapter 是本章主要实验产物，能够与底座分开保存，也保留切换或回滚空间。独立部署需要同时提供兼容的底座 revision、adapter 文件、tokenizer/chat template 和加载配置。只有明确需要单体权重时才合并。合并前要检查 `adapter_run_config.json` 与 `adapter_config.json` 中的 PEFT type、底座和 revision；仓库脚本在元数据不匹配时停止，不让错误底座静默加载。

以下示例分别把 LoRA 与 DoRA adapter 合并为独立模型目录。合并目录不应覆盖原始 adapter；合并后再用全参数 SFT 脚本加载 merged model 做同一 dev 评估，并对比 adapter path 的指标和逐条预测。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_sft_peft_adapter.py \
  --adapter-path /tmp/book25-peft-runs/lora-alllinear-r8-v1/final_model \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --precision fp32 \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-merged

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --model /tmp/book25-peft-runs/lora-alllinear-r8-merged \
  --output-dir /tmp/book25-peft-runs/lora-alllinear-r8-merged-dev-full \
  --eval-only \
  --eval-limit 0 \
  --max-seq-length 512 \
  --precision fp16 \
  --local-files-only
```

DoRA 使用同一合并入口；输出放到新目录，之后照上一条命令的评估方式复测 merged model：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_sft_peft_adapter.py --adapter-path /tmp/book25-peft-runs/dora-alllinear-r8-v1/final_model --model Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --precision fp32 --output-dir /tmp/book25-peft-runs/dora-alllinear-r8-merged
```

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 --model /tmp/book25-peft-runs/dora-alllinear-r8-merged --output-dir /tmp/book25-peft-runs/dora-alllinear-r8-merged-dev-full --eval-only --eval-limit 0 --max-seq-length 512 --precision fp16 --local-files-only
```

`merge-report.json` 留有 adapter hash、底座 revision、合并精度、merged model hash 与用时。DoRA adapter 配置与训练报告都必须明确 `use_dora=true`；脚本会拒绝 PEFT 类型相同但 DoRA 标志不一致的目录。IA3 adapter 也可尝试同一合并脚本，最终要以 PEFT API 和运行结果确认。QLoRA adapter 的合并脚本会重新加载同 revision 的全精度原始底座再应用 adapter；量化训练中的计算误差与全精度底座并不相同，因此 merged QLoRA 权重与量化底座上动态加载的 QLoRA 模型可能数值不同。两条路径都要评估，不能假设 merge 只是无损包装。

评估和做决策时至少分开记录以下项目：

| 检查项 | 需要回答的问题 |
|---|---|
| 任务质量 | exact accuracy、macro-F1、JSON 格式率是否改善？哪类 action 仍然常错？ |
| 数据与监督 | manifest、split lineage、loss scope、dev 样本数是否和对照一致？ |
| 成本 | trainable parameters、峰值显存、训练时间、adapter/完整模型大小是多少？ |
| 可部署性 | 底座/adapter 版本能否配对加载？merged 与 unmerged 行为是否一致？ |
| 能力和安全回归 | 通用能力、人设、安全集合是否出现明显退化？本 raw-event 分数不能回答这一项。 |
| 分支结论 | 晋级为后续实验起点，还是归档淘汰？保留什么证据和原因？ |

表里的所有数值都由实际用户容器运行后填写。本稿和代码目前没有目标环境训练日志，因此不在这里预填模型指标、显存或耗时。若某个 PEFT 或经典 Adapter 分支未改善 raw-event dev 指标，也不能据此跳过偏好学习、安全训练或垂域人设；这些工具有各自需要的训练信号与评估目标。后续章节和本章边界会根据这轮真实运行中暴露的问题继续修订。

## 10.8 在自然语言 response SFT 上训练可接 PPO 的 LoRA adapter

第九章新增了一条独立的 `assistant_behavioral_response` 数据/训练支线。它和本章已有 raw-action 的参数高效更新方法不是同一目标；这里使用相同人工审核的 response split、固定 Qwen2.5-0.5B-Instruct 底座、模板、loss scope、训练协议和 dev 生成设置，对照 full response SFT 与 LoRA response SFT。样本仅有六个 synthetic family，实验可用于练完整工程接口，不能支持泛化或安全结论。

先按第九章用 `--method full` 训练全参数 response SFT；再确保数据已通过人工审核，用新输出目录训练 LoRA。LoRA 使用 `requirements-peft.txt` 中的 PEFT 版本，默认 all-linear、rank 8、alpha 16、dropout 0.05。Base revision、loss scope、已选训练样本、优化预算、精度、模板与 dev 生成设置都要一致；第九章和本节的默认参数就是共同的首轮合同。Base revision 也应与后续 0.5B RM/PPO policy 的计划保持一致：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-peft.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-response-sft-lora \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora \
  --lora-targets all-linear \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 1024 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100
```

全参与 LoRA 的训练报告都直接包含完整 dev 预测。待两支训练结束后，用比较器先核验合同，再生成同题盲化 A/B 包：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_behavioral_sft_runs.py packet \
  --data-dir /tmp/book25-response-sft-v2 \
  --full-report /tmp/book25-response-sft-full/run-report.json \
  --lora-report /tmp/book25-response-sft-lora/run-report.json \
  --output-dir /tmp/book25-response-sft-paired-dev-v1 \
  --seed 119
```

比较器要求 train/dev manifest、逐条 train sample ID hash、Base/revision、tokenizer、loss scope、序列长度、实际训练步数、优化器/调度器和关键超参、runner/依赖 hash、运行环境及完整 dev 输入/解码协议一致，并重算 adapter/checkpoint tree hash。优化器、scheduler、Adam 与梯度裁剪字段按 [Transformers v5.27.0 `TrainingArguments` 文档](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer)显式设定并写入报告。方法专属 PEFT 设置作为 LoRA 分支本身的变量保留。缺失或不一致时拒绝生成“受控对比”包；修复实验合同并重新运行，不能先看分数再解释差异。该脚本只用 dev，直接读取 `trained_and_scored` 报告；人工审核包和预测应留在仓库外。

把 `paired-review-packet.jsonl`、评分模板和两个 rubric 文件分别交给至少两名 reviewer；不要发送 `private-map.json` 或 `packet-manifest.json`。每条输入里的 A/B 顺序独立随机化，reviewer 分别给两份回答打适用维度分、标关键失败，并记录偏好、平局或“两者都不接受”。audit 输出逐项 paired 差异、family 分层、严重失败、偏好票和 reviewer 分歧；没有自动赢家或晋级阈值。六个合成 family 的 dev 结果只用于发现问题和流程练习。盲化同题比较借鉴了 Chatbot Arena 的匿名对战设计；相关研究讨论了候选顺序对 LLM judge 判断的影响，但不能据此声称随机顺序消除了人工评分偏差或本项目评分可靠。[Chatbot Arena 论文](https://arxiv.org/abs/2403.04132)、[MT-Bench/Chatbot Arena 研究](https://arxiv.org/abs/2306.05685)

reviewer 各自填写完整模板后，将文件放到私有目录并审计。工具要求每个样本至少有两名不同 reviewer 的记录，复核 packet、评分模板、rubric、run report、预测、训练产物和数据的 hash：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_behavioral_sft_runs.py audit \
  --packet-dir /tmp/book25-response-sft-paired-dev-v1 \
  --ratings /tmp/book25-response-sft-private/dev-reviewer-a.jsonl \
  --ratings /tmp/book25-response-sft-private/dev-reviewer-b.jsonl \
  --min-raters 2 \
  --output-dir /tmp/book25-response-sft-paired-dev-audit-v1
```

LoRA 训练报告必须显示 `target_mode=assistant_behavioral_response`、同一数据 manifest/base revision、严格小于全模型的可训练参数数，以及 adapter hash。若需独立复评 adapter，可在新的输出目录加载 adapter：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-response-sft-lora-dev \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora \
  --adapter-path /tmp/book25-response-sft-lora/final_model \
  --eval-only \
  --eval-split dev \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 1024
```

dev 盲评后先冻结模型和训练配置。holdout 只用于最终检查，不回流选型；用已冻结的候选及相同生成设置产出 holdout predictions，再按第十一章已有的单候选 packet 逐项复核。paired comparator 当前不接收 holdout。LoRA 的 `final_model/` 是 adapter，不包含完整底座；第十四章 PPO 会重新加载同 revision 底座并应用 adapter。对应 PPO 的 report/adapter 准入目前只完成代码接口，须等这条训练实跑与 RM/人工审核证据到齐后再执行。

## 10.9 Prompt Tuning 与 Prefix Tuning：学一段模型内部的软提示

Prompt Tuning 不更新底座，也不在模块里插入低秩矩阵；它训练一小段连续 embedding，作为 virtual tokens 放到输入 embedding 序列前。项目使用 PEFT `PromptTuningConfig` 和 20 个 virtual tokens，首轮从词表向量抽样初始化（`SAMPLE_VOCAB`），再用同一 raw-action SFT 数据训练。它不是把一段自然语言 system prompt 存进模型；训练产物是适配当前底座的 soft-prompt 参数。

Prefix Tuning 同样冻结底座，但学到的向量进入每一层注意力的 key/value 前缀。PEFT 的 `prefix_projection=True` 使用小型 FFN 作为训练参数化。PEFT v0.22.0 已针对 grouped-query attention 根据模型的 KV head 数调整 prefix 宽度；但这不保证本项目 Qwen2.5 revision 在目标容器一定注入成功，第一次需要看训练 warning/error，并在完整生成评估里确认行为。Prefix cache 路径不支持 gradient checkpointing；该分支必须传 `--no-gradient-checkpointing`，资源数据要与其他 PEFT 方法分开解释。[PEFT Prefix Tuning 文档](https://huggingface.co/docs/peft/v0.22.0/package_reference/prefix_tuning)、[PEFT v0.22.0 Prefix/GQA 实现](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/other.py)、[PEFT v0.22.0 checkpointing 边界](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/peft_model.py)

两种软提示方法的 adapter 都不能通过本章 `merge_sft_peft_adapter.py` 合并成原始底座矩阵；推理时需配对加载原始底座和对应 prompt/prefix。先对 Prompt Tuning 做数据预检，再按同一配置训练：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/prompt-tuning-v1 \
  --method prompt_tuning \
  --num-virtual-tokens 20 \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 \
  --eval-limit 256 \
  --preflight-only \
  --preflight-report /tmp/book25-peft-preflight/prompt-tuning-v1.json \
  --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/prompt-tuning-v1 \
  --method prompt_tuning \
  --num-virtual-tokens 20 \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 \
  --eval-limit 256 \
  --local-files-only
```

Prefix Tuning 用独立 run 目录，沿用同一底座、数据、seed、batch、优化器和预算；这里显式关闭 checkpointing：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_peft.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-peft-runs/prefix-tuning-v1 \
  --method prefix_tuning \
  --num-virtual-tokens 20 \
  --no-gradient-checkpointing \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-5 \
  --eval-limit 256 \
  --local-files-only
```

首轮固定 virtual token 数和初始化，记录可训练参数、训练曲线、参数/adapter 大小、峰值显存、完整 dev JSON 有效率、exact accuracy、macro-F1 和错误样本。若 soft prompt 几乎不更新，先确认目标参数有梯度、标签 mask 正确，再单独调整学习率或 token 数；Prompt Tuning、Prefix Tuning 的输出可作为失败分支存档，不因理论参数更少就晋级。LoRA 系与 Prompt Tuning 若使用相同训练协议，可进入常规比较器；Prefix Tuning 如不能统一 gradient checkpointing，则加 `--allow-training-protocol-difference`，把结果标成质量/成本参考。

## 10.10 经典 bottleneck Adapter：用隔离环境保留依赖边界

经典 bottleneck Adapter 在 Transformer block 中插入降维、激活、升维和残差连接；`reduction_factor` 控制中间瓶颈宽度。它和 IA3 不同：IA3 缩放已有激活路径，bottleneck Adapter 新增前馈小模块。此处使用 AdapterHub `BnConfig(mh_adapter=True, output_adapter=True, reduction_factor=16, non_linearity="relu")`，冻结底座，只训练 AdapterHub adapter。[Houlsby et al., 2019](https://arxiv.org/abs/1902.00751)、[AdapterHub bottleneck 方法说明](https://docs.adapterhub.ml/methods.html#bottleneck-adapters)

当前主 PEFT 环境锁定 Transformers 5.27.0；AdapterHub `adapters==1.3.0` 官方按 Transformers 4.57.6 构建，且 v1.2.0 支持列表明确列出 Qwen 2.5。因此本方法单独安装依赖，不要把 `requirements-bottleneck-adapter.txt` 和 `requirements-peft.txt` 安装到同一 Python 环境。PyTorch/CUDA 仍按目标机器单独安装；runner 会拒绝版本不匹配的 `adapters` 或 Transformers。官方支持列表不是本项目验证：本 runner 的 preflight 检查依赖、tokenizer、数据与合同，尚不加载完整模型注入 Adapter，首次训练仍可能暴露模型插件或保存/加载问题。[AdapterHub v1.2.0 Qwen 支持](https://github.com/adapter-hub/adapters/discussions/811)、[AdapterHub v1.3.0 Transformers 版本](https://github.com/adapter-hub/adapters/releases/tag/v1.3.0)

在隔离环境里先安装依赖并做数据预检：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-bottleneck-adapter.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_bottleneck_adapter.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-adapter-runs/bottleneck-r16-v1 \
  --reduction-factor 16 \
  --precision fp16 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --eval-limit 256 \
  --preflight-only \
  --preflight-report /tmp/book25-adapter-preflight/bottleneck-r16-v1.json \
  --local-files-only
```

预检完成后去掉 `--preflight-only` 与 `--preflight-report`，保持其他参数不变启动训练。AdapterHub 文档将 `1e-4` 作为常见起点，理由是模块随机初始化；这只是起始值，不代表本项目最优。AdapterTrainer 在 `trainer-state/` 保存 checkpoint，最终 `final_model/` 只保留 adapter、配置、tokenizer 和项目 lineage 文件。若中断，从 `trainer-state/checkpoint-*` 传入 `--resume-from-checkpoint`；不要复用已有 final adapter 的目录开始新训练。

训练时仍用 256 条稳定 hash dev 子集；adapter 保存后用新输出目录做完整 dev 复评：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_bottleneck_adapter.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-adapter-runs/bottleneck-r16-dev-full \
  --adapter-path /tmp/book25-adapter-runs/bottleneck-r16-v1/final_model \
  --eval-only \
  --eval-limit 0 \
  --precision fp16 \
  --local-files-only
```

该报告同样记录可训练参数、adapter hash、数据/样本 ID 血缘、完整 dev 预测、generation metrics、峰值显存和运行版本。与主 PEFT 环境结果比较时必须使用 `compare_sft_runs.py --allow-training-protocol-difference`；不同 Transformers/AdapterHub 环境的输出只能作为质量/成本参考。当前 runner 保留独立 adapter 和底座配对加载，没有配置 PEFT `merge_and_unload` 路径。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py \
  --allow-training-protocol-difference \
  --report lora=/tmp/book25-peft-runs/lora-alllinear-r8-dev-full/run-report.json \
  --report bottleneck_adapter=/tmp/book25-adapter-runs/bottleneck-r16-dev-full/run-report.json
```

经典 Adapter 不因加入目录就算完成。仍需目标容器完成依赖安装、模型注入、训练、断点续训或失败定位、adapter 加载、完整 dev 和错误复盘。若安装/模型兼容或报告对照显示它应拆出独立章节，再依据实际材料调整章节结构；本章目录仍是工作版本。
