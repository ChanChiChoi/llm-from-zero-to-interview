# 第25册第16章：SLiC-HF 方法与实现核验

## 范围与检索

- 日期：2026-12-16。
- 问题：确认 SLiC-HF 的直接偏好目标、direct 与 sample-and-rank 两种反馈路径、序列长度口径、正则化目标，以及固定 TRL 版本中 `hinge` loss 是否可直接代替完整 SLiC-HF。
- 来源优先级：SLiC-HF 原论文、固定版本 Hugging Face TRL 文档、后续方法论文中的超参数范围。论文内的 Reddit TL;DR / T5 结果只支持其原实验，不能外推到客服任务。

## 核验结果

### 目标函数和数据路径

SLiC-HF 从 SFT 策略开始，直接校准同一 prompt 下正、负回答的序列似然。论文给出的具体目标包含 margin hinge 和一个 reference target 的交叉熵项：

~~~math
\mathcal{L}(\theta)=\max\!\left(0,\delta-\log P_{\theta}(y^{+}\mid x)+\log P_{\theta}(y^{-}\mid x)\right)-\lambda\log P_{\theta}(y_{\mathrm{ref}}\mid x)
~~~

其中 $\delta$ 是偏好间隔，$\lambda$ 控制参考目标的似然锚定。论文明确区分两条路径：

- **SLiC-HF-direct：** 直接使用已有的人类偏好对，不训练或运行额外 reward/ranking model；工程简单，但反馈数据可能来自不同模型，和当前 SFT 模型的生成分布有偏移。
- **SLiC-HF-sample-rank：** 先从 SFT policy 为 prompt 生成多个回答，再用 reward model 或 pairwise ranker 选正负样本；额外成本是候选生成与排序模型，但候选更接近当前策略的生成分布。

论文允许以 SFT 数据中的目标回答或 sample-and-rank 的最佳回答作为 $y_{ref}$。本项目目前的偏好草案没有逐 prompt 对齐的 SFT target，也没有已获批的模型候选；因此新增 runner 暂采用 `chosen` 作为 $y_{ref}$，对应 **SLiC-HF-direct 的项目适配**。它复用同一已审核 pair 的 chosen 做 NLL 锚点，不是原论文 sample-and-rank 复现，也不声称与作者实验数据合同等价。待数据审核和运行结果提供更合适的 SFT target 后，可扩展或改写该分支。

项目实现按序列累加 completion token log-prob，不做 SimPO 式长度平均；prompt token 不计入 chosen/rejected completion mask，结尾 EOS 纳入完成目标。报告显式保留 chosen/rejected token 长度、总序列 log-prob、margin hinge 与 chosen NLL，便于发现长度、模板边界和正则项权重的影响。

### 固定实现选择

TRL v1.19.0 的官方 DPO 文档把 `loss_type="hinge"` 描述为偏好 logit 的 hinge 目标；其 DPO 计算仍使用 policy/reference log-ratio。该接口本身没有 SLiC-HF 的 chosen/reference-target 交叉熵项，因此不能只改一个 loss 名称就声称运行了完整 SLiC-HF。项目新增独立 `transformers.Trainer`，复用固定 TRL 版本的 `selective_log_softmax` 计算目标 token log-prob，并直接实现论文 hinge 加 chosen-token NLL 目标。该接口、数值稳定性、训练 mask 和 GPU 行为都仍需在用户容器实跑确认。

### 超参数与边界

SLiC-HF 原论文报告其 T5 设置使用 margin 1.0、校准学习率 $10^{-5}$；可检索正文没有建立可复用到本项目的 $\lambda$ 默认值。2026 年 ICLR 的 logits-SAM 研究在 Pythia-2.8B/Mistral-7B 偏好任务中评估 SLiC-HF 时，测试过 $\lambda\in\{0.1,0.5,1.0,10.0\}$ 与多个 margin。它支持“$\lambda$ 应被显式比较”的工程判断，不提供 Qwen 客服任务的正确取值。runner 暂设 `$\lambda=0.1$` 为起跑配置，必须和 margin、学习率一起由独立 dev 与人审判断，不是论文最优值。

原论文的直接 off-policy 实验观察到 calibration loss 下降时平均回答长度仍持续上升；作者认为模型面对分布外回答可能造成这一现象，并以 ranking model / 人评选择 checkpoint。项目因此不能按训练 loss 单独选模型，要报告回答长度与长度切片，并用同一 dev prompts、相同解码、独立盲评选择；不得把论文的 TL;DR win rate 当作客服效果证据。

## 来源

1. Zhao et al., [SLiC-HF: Sequence Likelihood Calibration with Human Feedback](https://arxiv.org/abs/2305.10425)，方法式 (4)、direct 与 sample-rank 定义、正则目标和实验分析。
2. Hugging Face, [TRL v1.19.0 DPO Trainer](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)，输入合同、DPO loss、hinge loss 类型及其相对参考策略的口径。
3. Luo et al., [Sharpness-Aware Minimization in Logit Space Efficiently Enhances Direct Preference Optimization](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1c47189241c250b50cbc371384b3a1-Abstract-Conference.html)，ICLR 2026，附录 E 对 SLiC-HF margin 与 $\lambda$ 的实验配置。该结果只说明该论文实验搜索了哪些值。

## 未验证项

- 本项目偏好样本仍待 prompt/candidate 审核，没有获批的 `human_preference` 或 `ai_preference` train/validation split。
- 新 runner、loss 实现、依赖组合、响应型 SFT checkpoint 加载、LoRA/full 分支和完整 dev 评估均未在目标容器运行。
- chosen-as-$y_{ref}$ 是明确标记的项目适配；如数据侧未来能提供与 prompt/family 严格匹配、独立审核的 SFT target，应重新评估该 target 口径。
- 新公式在 GitHub/PDF 目标阅读平台的视觉渲染尚未验收。
