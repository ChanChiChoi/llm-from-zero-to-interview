# 第十五章：用 DPO 直接优化偏好而不单独训练 Reward Model

第十二章把回答比较变成经审核的 `chosen` / `rejected` 偏好对；第十三章将偏好对训练成 Reward Model；第十四章再用 Reward Model 给 PPO 生成的回答打分。本章沿同一个客服流程建议项目实践另一条路线：直接用偏好对更新已经做过响应型 SFT 的策略模型。

项目现在缺的不是 raw-action 标签，而是对自然语言建议的偏好目标。例如同一个 prompt 下，一个回答把“客户说已发货”误写成“系统已确认运输”，另一个回答明确区分客户口述与系统证据。前者可作为 `rejected`，后者可作为 `chosen`，但必须经过第十二章的 rubric 审核。本仓库的九组 v0.2 手写 pilot 仍是 `pending_review`，没有训练资格；响应型 SFT 数据和 checkpoint 也仍待审批与用户机器运行。因此本章交付的是可复现的代码、锁定环境和条件式启动命令，不报告已经完成的 DPO 训练。

## 15.1 DPO 更新的对象与偏好目标

DPO 的训练样本是同一段 prompt $x$ 以及两个回答：偏好较高的 $y^+$ 和偏好较低的 $y^-$. 训练前已有一个经过 SFT 的策略模型作为起点，同时把该起点冻结为参考策略。每次取一个回答对，当前策略和参考策略分别计算两个回答的序列对数概率。DPO 关注的不是单独的回答概率，而是当前策略相对参考策略改变了多少，以及这种改变在 chosen 和 rejected 之间谁更大。

先把回答相对参考策略的隐式奖励写成：

~~~math
r_{\theta}(x,y)=\beta\left[\log \pi_{\theta}(y\mid x)-\log \pi_{\mathrm{ref}}(y\mid x)\right]
~~~

这里的 $\pi_{\theta}$ 是正在更新的策略，$\pi_{\mathrm{ref}}$ 是固定参考策略。$\beta$ 缩放 DPO 目标里的策略/参考策略 log-prob 差异，并控制策略偏离参考策略的程度。TRL 1.19.0 明确说明，较大的 beta 对应较小的 reference 偏离；项目中的具体影响仍要在固定数据和 SFT 起点上比较。[TRL 1.19.0 DPOConfig](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_config.py)给出这一参数语义。$\log \pi(y\mid x)$ 是给定 prompt 后整个回答 token 序列的对数概率，按回答 token 累加；prompt 本身不作为被偏好排序的 completion。TRL 记录的 `rewards/chosen` 和 `rewards/rejected` 就是这类相对参考策略的隐式奖励，不是 Reward Model 输出的业务分数。

一个回答对的 sigmoid DPO loss 是：

~~~math
\mathcal{L}_{\mathrm{DPO}}(\theta)=-\log\sigma\!\left(r_{\theta}(x,y^+)-r_{\theta}(x,y^-)\right)
~~~

优化器要让括号里的差变大：相对 SFT 参考策略，chosen 应当得到更高的隐式奖励，rejected 应当得到更低的隐式奖励，或者两者同时变化。因而一次更新不是给回答贴一个独立“好坏分数”，而是推动同一 prompt 下的相对排序。它可能通过压低 rejected 的相对概率来降低 loss；不能只看 chosen 概率是否上升，就判断训练是否按预期工作。[DPO 原论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)从带参考策略约束的奖励最大化出发，推导出可直接用偏好对优化策略的目标；推导依赖其偏好模型和策略参数化假设，不能理解为任意数据和项目设置下都与 PPO 结果相同。

从项目角度看，DPO 没有单独训练 Reward Model，也不需要在更新循环里不断采样新回答再送给 Reward Model 打分；这减少了 PPO 路线中的模型和在线 rollout 管线。但它仍然依赖经审核的偏好数据、一个明确的 SFT/参考起点、正确的 prompt 与 completion 边界，以及训练外的行为评估。DPO 不是“没有 reference 的偏好 SFT”，也不是“免数据质量问题”的捷径。

## 15.2 先把数据边界和参考模型固定

本项目把人工客服的多轮上下文、角色卡和当前安全规则放在 `prompt` 中；回答只放在 assistant completion 里。TRL 1.19.0 接收的对话偏好结构正是显式 `prompt`、`chosen` 和 `rejected`，并由对应 tokenizer 应用 chat template。[TRL 1.19.0 的数据格式](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)与 [DPOTrainer 文档](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)说明了这一输入形式。不能把两条完整对话都塞进 completion，也不能让 chosen 和 rejected 使用不同 system prompt 或不同决策时点上下文。

数据从第十二章人工审核后的 canonical 偏好文件生成，再沿用第十三章的同一 family 切分，保证 Reward Model、PPO 和 DPO 能对齐训练与验证样本。这里复用既有数据准备命令，而不是为 DPO 单独重新切分：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_reward_model_data.py \
  --canonical-input /tmp/book25-preferences-train-v02.jsonl \
  --output-dir /tmp/book25-reward-data-v02 \
  --validation-fraction 0.2 \
  --seed ch13-family-split-v01 \
  --min-annotators 1
~~~

该目录含 `train.jsonl`、`validation.jsonl` 和 `reward-dataset-manifest.json`。DPO 脚本检查 manifest、数据文件 hash、`assistant_behavioral_response` 目标模式、人类反馈来源、review 状态、reviewer 数、chosen/rejected 文本 hash、family 隔离和完全相同 prompt 的跨 split 泄漏。至少三个 family 只是当前脚本能形成 train 与 validation 的最低门槛，绝不代表数据量足够稳定训练或得出泛化结论。

本项目的响应型 SFT 起点固定为 `Qwen/Qwen2.5-0.5B-Instruct` 的同一 revision，可选两条实现：

| DPO 分支 | 初始策略与 reference | 适合回答的问题 |
| --- | --- | --- |
| 全参数 DPO | 第九章全参数 response SFT checkpoint；TRL 从训练开始前的策略状态建立 reference | 全参数更新能否在当前小模型和资源预算下跑通？质量、训练时间和显存怎样变化？ |
| LoRA DPO | 第十章 response SFT adapter；TRL 1.19.0 在 PEFT 模型中复制一份初始 adapter 作为冻结 `ref` adapter | 在同一 SFT adapter 上继续偏好更新，能否减少可训练参数和 optimizer state？ |

因此 DPO 不从 raw-action SFT 产物起跑。它也不能把通用 Instruct 模型误称成“同一 SFT 起点的对照”。LoRA reference adapter 的自动创建和初始权重拷贝是 TRL 1.19.0 的实现细节，代码固定在 [DPOTrainer v1.19.0 源码](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/dpo_trainer.py)；更换 TRL/PEFT 版本后必须重新核对。

序列长度需要在真正训练前审计。TRL 对话处理先用模型 chat template 渲染 prompt 与完整 prompt-answer，再比较 token common prefix 以确定 completion 从哪里开始；如果模板边界不匹配，部分 prompt token 会被算作 completion 或上下文与推理时不一致。[固定版本源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)显示了这段处理。本项目的 `train_dpo.py --preflight-only` 复用同一版本的 tokenization/common-prefix 逻辑，统计 prompt、两种 completion 及拼接后的长度；遇到边界不一致或超过 `--max-length` 的样本会报出 pair ID 并拒绝进入训练，不让 trainer 静默截断已审核回答。

## 15.3 运行 DPO 并留住可比较的证据

DPO 使用单独的 [requirements-dpo.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-dpo.txt)：PyTorch 仍按目标机器 CUDA wheel 单独安装，再安装固定依赖。这里锁 `trl==1.19.0`，与 PPO 第十四章的 `trl==1.9.0` 环境隔离，避免把两版 API 混在同一个训练环境里。

先对获批偏好数据和响应型 SFT LoRA adapter 做预检。预检仍需能加载 tokenizer，但不会加载训练模型权重或启动训练；输出只存放在仓库外：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dpo.txt
python3 -c "import torch, transformers, peft, trl, datasets; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__, trl.__version__, datasets.__version__)"

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --method lora \
  --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --data-dir /tmp/book25-reward-data-v02 \
  --output-dir /tmp/book25-dpo-lora-preflight-v01 \
  --max-length 1024 \
  --preflight-only
~~~

完成预检且确认提示、回答、family 和长度都符合审核合同后，在新目录启动一个短训练分支：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --method lora \
  --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --data-dir /tmp/book25-reward-data-v02 \
  --output-dir /tmp/book25-dpo-lora-v01 \
  --max-length 1024 \
  --max-steps 100 \
  --eval-steps 20 \
  --save-steps 20 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --beta 0.1 \
  --learning-rate 0.00001 \
  --seed 25015
~~~

全参数分支只需将 `--method lora --sft-adapter ...` 改为 `--method full --sft-model /tmp/book25-response-sft-full/final_model`，并换一个全新输出目录。它会从全参数 SFT checkpoint 初始化策略/reference，训练更多权重和 optimizer state；发生显存不足时，可以在确认质量目标不变的前提下先缩短序列、batch 或改跑 LoRA 分支，并保留失败日志。

默认学习率是本项目的起跑配置，不是推荐到所有任务的最优值：脚本将全参数初值设为 `1e-6`、LoRA 初值设为 `1e-5`，`beta` 初值为 `0.1`。固定版 TRL 配置说明了 beta 的 reference 偏离控制语义，并开放 reference log-prob 预计算以减少训练时保留 reference 模型的显存占用；预计算会增加训练前的数据遍历时间，且 reference 固定时才适用。[TRL 1.19.0 DPOConfig](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_config.py)列出当前参数边界。资源确实不足时可以在全参数命令加 `--precompute-ref-log-probs`，但先保留同样的数据和超参做对照。

预检输出目录先保存 `preflight-report.json`。实际训练运行还会保存 TRL 训练目录、最终 checkpoint/adapter、`model_lineage.json` 和 `run-report.json`；LoRA 分支另有 DPO adapter 配置。报告记录偏好 manifest 与 split hash、SFT 起点 hash、软件版本、参数、token 长度、训练日志、pairwise validation 指标、训练耗时和可用时的 CUDA 峰值显存。`trainer.train()` 或 `trainer.evaluate()` 执行期间的一般异常会写入 `failure-report.json`；其 phase 字段区分训练和偏好验证。[第九章共用的 OOM handler](../../projects-25-vertical-post-training/customer-support-workflow/scripts/cuda_oom_reporting.py)覆盖更早和更晚的阶段：当 PyTorch 抛出 `torch.cuda.OutOfMemoryError` 时，会尽力在输出目录写入唯一的 `cuda-oom-failure-<UTC时间>-<PID>.json`，记录 tokenizer/数据预检、底座加载、LoRA adapter 加载、DPOTrainer/reference 构造、训练、偏好验证、checkpoint 保存、资源采样或报告写入阶段，以及 Python/PyTorch/CUDA runtime、allocator backend/设置、当时可读取的 allocator 计数和设备显存。写出 OOM side report 后仍重新抛出原异常，保持失败退出和终端 traceback；异常后的 CUDA 诊断可能部分缺失，报告也不能替代完整 stdout/stderr、preflight 和失败前后的目标机 `nvidia-smi`。[PyTorch 2.10 的 OOM API](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.OutOfMemoryError.html)定义了这类设备内存异常。不要只把最终 adapter 复制走：没有报告就无法知道它从哪个 SFT 版本、哪版偏好数据和哪组配置产生。

## 15.4 训练曲线升高，不等于助手变好

TRL 日志中的 `rewards/chosen`、`rewards/rejected`、`rewards/margins` 和 `rewards/accuracies` 都来自策略/reference 概率比。margin 变大或 `rewards/accuracies` 变高，表示当前模型更符合这批 pair 的排序；它不能证明回答事实正确、权限安全、对多语言用户公平，也不能替代 blind human review。[TRL 日志指标定义](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)限定的是训练比较信号。

按下面的排查顺序复核：

1. **先看数据和 lineage。** 若 DPO 验证分数异常高，确认 train/validation 没有重复 prompt 或近邻 family 泄漏；检查候选是否来自同一个模型/模板、preferred/rejected 是否只差长度或礼貌措辞；再抽查人工理由码和 chosen/rejected hash。模型可能学到格式、拒答词、固定句式或候选来源，而不是 rubric 的真实偏好。
2. **确认 reference 和序列边界。** LoRA DPO 要从第十章 assistant-response adapter 开始。若不小心从原始 base 或 raw-action adapter 启动，得到的比较回答了错误问题。tokenizer/template 或截断规则错了，loss 仍可能下降，但被比较的 completion 不再是 reviewer 当时标注的文本。
3. **检查 chosen 与 rejected 两边怎样移动。** `rewards/margins` 上升可能来自偏好回答更可能，也可能来自拒绝回答被大幅压低。结合验证样本和后续独立生成，观察是否出现回答缩短、模板化、过度拒绝、只模仿关键词或通用能力退化。
4. **小范围改变一个训练因素。** 在同一数据 hash、SFT adapter、seed、序列长度和评估集上分开试 `beta`、学习率或停止步数；每个配置使用独立输出目录。不要同时换数据、reference 和 beta 后把变化归因给一个因素。
5. **回到人工偏好与行为评估。** 用未参与训练或调参的 prompts 生成回答，随机化候选展示、隐藏模型来源，按同版 rubric 盲评；分别看证据归因、人设、越权、helpfulness、安全替代和过度拒绝。该评估在第27章跨阶段统一比较中继续执行。

一项 DPO/PPO 对照研究在其测试任务中发现偏好数据质量、优化算法、奖励模型和额外策略 prompts 都会影响下游结果，且不同任务上 DPO 与 PPO 的相对表现并不相同。其数字只适用于论文所述数据、模型与设置；本项目不能从论文结果推断哪条路线会赢。[NeurIPS 2024 的拆解实验](https://proceedings.neurips.cc/paper_files/paper/2024/hash/404df2480b6eef0486a1679e371894b0-Abstract-Conference.html)支持的是“对比时要控制数据和其他因素”，不是“DPO 或 PPO 永远更优”。

## 15.5 和 PPO-RLHF 比什么，怎样作项目选择

| 项目环节 | DPO | 第十四章 PPO-RLHF |
| --- | --- | --- |
| 更新信号 | 人工审核的 chosen/rejected 回答对 | 已训练和审核过的 Reward Model 对策略采样回答打分 |
| 训练期间是否采样新回答 | 标准离线 DPO 直接读取固定偏好对 | PPO 需要 policy rollout，并将回答交给 RM/value 路线 |
| 独立奖励模型 | 训练循环不要求显式 RM | 需要独立 RM，并需审查其偏差、过优化和准入条件 |
| Reference | 需要固定的 reference policy；项目用响应型 SFT 起点 | 需要 reference/KL 控制；PEFT PPO 可沿用冻结 adapter 语义 |
| 主要工程压力 | pair 质量、reference/模板一致、beta 与过拟合、回答长度偏差 | RM 训练和审计、rollout/value/PPO 稳定性、多个模型共存及显存 |
| 适合本项目的试验问题 | 已有高质量离线比较，先验证轻量偏好更新能否改善服务建议 | 需要迭代采样优化、可用且经独立审计的 reward 信号，并愿承担额外训练链路 |

DPO 的工程简化不保证更快、更省显存或效果更好：全参数 DPO 同样可能需要策略和 reference 权重；LoRA 路线降低可训练参数，但每步还要比较 reference。若 chosen/rejected 稀少、噪声大、覆盖不到实际问题，简洁 loss 只会更直接地拟合不可靠偏好。PPO 也不是因为有 RM 就天然更安全；RM 是代理目标，策略可能学会钻代理指标的空子。两条路线都要按相同目标模式、SFT 起点、训练 family、独立人工 holdout、解码设置与审核 rubric 对齐比较。

本章的训练脚本只做偏好 pair 的验证，不自动生成盲评材料或批准 checkpoint 晋级。当前项目没有已经审批的偏好 split、response SFT checkpoint、容器运行日志或人工 holdout 比较；当这些输入准备好后，先完整保存 DPO 分支，再在第27章决定保留、淘汰或继续调参。即便 DPO 分支最终淘汰，它仍完成了偏好后训练方法的实操闭环，实验结论只对实际跑过的数据和环境成立。
