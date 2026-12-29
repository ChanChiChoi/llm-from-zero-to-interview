# 第十六章：实践离线偏好优化变体：IPO、KTO、ORPO、SimPO 与 SLiC-HF

本章承接第十五章的偏好数据与 assistant-response SFT checkpoint，实践不同的离线偏好目标。对每组比较先明确哪些模型起点、数据 family、模板、训练/验证边界能够共用；再分别核对目标函数的监督假设、实现细节和缺陷。IPO、ORPO、SimPO 与 SLiC-HF 使用成对偏好；KTO 还需要逐条 completion 的绝对可取性标签。ORPO 既可从通用 Instruct 模型直接启动，也可从 SFT 起点做受控比较，二者的结果分开解释。SLiC-HF 分成直接使用偏好对的 direct 路线和生成候选后排序的 sample-and-rank 路线。本项目先实现 direct 路线，chosen 作为序列似然锚点的做法会明确标记为项目适配。后续实操若暴露新的数据或实现问题，章节范围仍可调整。

当前 SimPO 采用单独的最小 Trainer 实现其带目标 margin 的 sigmoid 目标；TRL v1.19.0 的 `sigmoid_norm` 归一化的是 policy-reference log-ratio，仍依赖 reference 且没有 SimPO margin，不能仅凭 loss 名称替代。新增 SLiC-HF runner 也使用独立 Trainer：它计算 sequence-log-prob hinge 和 chosen NLL 锚点，不将 TRL DPO `hinge` 误当成完整 SLiC-HF。两种代码、环境和命令都属静态交付，仍待获批 pairwise split、响应型 SFT checkpoint 与用户容器运行。

## 16.1 方法比较先从数据合同开始

成对偏好样本表示同一个 prompt 下，标注来源把 chosen 排在 rejected 前面。`human_preference` 记录人类标注者的相对选择；`ai_preference` 记录经 calibration 的 judge 选择，之后的人审只决定该 AI 标签能否进入指定项目实验，不会把它改成“人类偏好”。这两种 pair 都不一定说明 chosen 在绝对意义上合格，也不一定说明 rejected 绝对不可接受。DPO、IPO、ORPO 和 SimPO 当前可复用第十二章审核后的人类 pairwise 数据，也可走来源独立的 AI preference bundle；KTO 的标签合同另行处理，不能为了复用文件而把偏好顺序直接改成 good/bad。

本项目偏好数据进入第十三章工具后，以 challenge_family_id 分离 train 与 validation。pairwise 数据来源单独标记为 `human_preference` 或 `ai_preference`，两类数据分开导出和训练，不混在同一 manifest 中。这是项目的数据血缘合同；TRL v1.19.0 文档定义 trainer 的输入格式，不替项目核验反馈来源和审批状态（[固定版数据格式](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)）。AI preference 必须经过独立 judge calibration，并逐条通过人工批准；它仍是 AI 反馈标签，不等同于人类偏好。DPO/IPO、ORPO 与 SimPO runner 会按所选来源校验 manifest、行级审核状态和候选 lineage，分别记录反馈来源。具体 AI 标注流程见[第十七章](old_17-RLAIF与Constitutional-AI.md)。当前 v0.2 草案有九组手写合成 pair、九个 family，仍未审核、没有训练资格；任何启动命令都必须指向用户后续生成的 approved split 和对应 response SFT checkpoint，不能改用仓库里的草案或 raw-action JSON checkpoint。

## 16.2 IPO：把偏好目标间隔变成可检查的训练信号

IPO（Identity Preference Optimization）沿直接偏好优化路线发展。原论文从更一般的偏好目标讨论 Bradley–Terry 建模假设，并分析偏好过拟合风险；IPO 的目标选择试图减弱对特定成对奖励建模假设的依赖。论文中的理论和实验支持其所述设定，不证明 IPO 在本客服项目一定优于 DPO。[IPO 原论文](https://proceedings.mlr.press/v238/gheshlaghi-azar24a/gheshlaghi-azar24a.pdf)

### 16.2.1 IPO 在优化什么

对给定 prompt，模型分别计算 chosen 和 rejected 的 completion token log-prob，并减去冻结 reference policy 的对应 log-prob。对一条回答，把有效 completion token 的 log-ratio 取平均：

~~~math
s_\theta(x,y)=\frac{1}{|y|}\sum_{t=1}^{|y|}\left(\log\pi_\theta(y_t\mid x,y_{1:t-1})-\log\pi_{\mathrm{ref}}(y_t\mid x,y_{1:t-1})\right)
~~~

再记偏好差 $\Delta=s_\theta(x,y^+)-s_\theta(x,y^-)$. TRL v1.19.0 的 IPO loss 将这个差推向一个有限目标：

~~~math
\mathcal{L}_{\mathrm{IPO}}=(\Delta-\frac{1}{2\beta})^2
~~~

这与标准 DPO 的 sigmoid 目标不同：DPO 继续推动偏好 logit 差，而 IPO 用平方误差把它拉向目标间隔。该差异会改变更新信号，不能只把 DPO 的 loss name 换掉后仍按 DPO 的曲线解释结果。IPO 也仍依赖 pair 的质量、reference policy、正确的 completion mask 和独立行为评估。

### 16.2.2 这个固定版本怎样处理长度与 beta

TRL v1.19.0 的 DPOTrainer 在 IPO loss 中先将 chosen、rejected 的 completion log-prob 差分别除以有效 completion token 数，再计算平方目标。长度归一化让这里使用平均 token 分数；正文和实验必须按固定源码说明，不能把这一实现选择泛化到所有 IPO 代码。[固定版本 IPO loss 实现](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)

同一配置字段 beta 在 IPO 中进入 $1/(2\beta)$ 的目标间隔；在 DPO 中它缩放 sigmoid logit，TRL 固定版配置将其作为 DPO 策略/reference 差异的缩放参数说明。[TRL v1.19.0 DPOConfig](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_config.py) 数值相同不代表两个方法有同样的间隔含义。比如 beta 取 0.1 时，IPO 的目标平均 log-ratio 差为 5；这是配置计算，不是建议的最优值或项目结果。运行报告须记录目标间隔、有效长度分母、loss、pairwise validation 和人工 blind review；若目标难以达到或策略出现过度推高偏好差，先检查 beta、长度分布和标注数据，不要只看训练 loss。

### 16.2.3 复用 DPO 数据与训练入口

项目脚本 train_dpo.py 已增加 objective 参数，默认仍是原有 DPO。IPO 分支使用相同 TRL 1.19.0 DPOTrainer，但显式传入 IPO loss；数据检查、SFT 起点匹配、LoRA reference adapter、token 长度预检和运行报告沿用同一实现。requirements-dpo.txt 同时承载这两个 DPOTrainer 分支，仍与第十四章 PPO 的 TRL 1.9.0 环境隔离。

**代码状态：静态审阅，未运行。** 以下命令要求先完成第十二章人工偏好审核、第十三章 family split，并准备第九/十章产出的 assistant-response SFT LoRA adapter。当前仓库没有符合条件的输入文件和 checkpoint，命令中的 /tmp 路径需按用户容器实际产物调整。

先对数据、adapter、模板边界和长度做预检：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dpo.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --objective ipo \
  --method lora \
  --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-ipo-lora-preflight-v01 \
  --max-length 1024 \
  --beta 0.1 \
  --preflight-only
~~~

预检报告要确认输入 manifest/hash、approved 人工偏好状态、目标模式、family 隔离、prompt-prefix 计数和过长样本均符合合同。当前脚本对边界错位和超长 pair 会拒绝训练而不静默截断。确认输入后，再用独立输出目录执行短训练：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --objective ipo \
  --method lora \
  --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-ipo-lora-v01 \
  --max-length 1024 \
  --max-steps 100 \
  --eval-steps 20 \
  --save-steps 20 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --beta 0.1 \
  --learning-rate 0.00001 \
  --seed 25016
~~~

run-report.json 和 adapter lineage 会记录 objective=ipo、底层 loss_type=ipo、策略起点、偏好 manifest、beta、学习率、训练曲线、验证日志、软件版本、耗时、显存与产物 hash。每次使用新目录；IPO 和 DPO 使用相同偏好训练/验证 family、SFT adapter、序列上限和训练预算，避免把数据或起点变化误认作目标差异。beta 的语义不同，所以数值配对只构成一个受控起跑点；下一轮若调 beta，应只用开发集决策，并保留从未参与调参的人工 holdout。

### 16.2.4 把训练指标连回行为检查

TRL v1.19.0 的 DPOTrainer 会记录 loss、chosen token accuracy、chosen/rejected 的隐式 reward、reward margin 和 pairwise reward accuracy。按这些指标的定义，它们能帮助判断 IPO/DPO 是否在拟合 chosen/rejected 关系，却不能直接回答客服建议是否事实正确、权限合规、有帮助、安全或人设一致。[固定版本指标说明](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer#logged-metrics)

因此，把 IPO 和 DPO 的生成结果放到同一份冻结的 assistant-response dev prompts、相同解码设置与盲化 rubric 下比较。评估应围绕本项目真实任务设计，并把自动指标与人工判断配合起来；随机打乱候选顺序、盲化模型条件可以减少评审者预期的影响。[任务评估设计建议](https://developers.openai.com/api/docs/guides/evaluation-best-practices) HELM 也展示了在多个场景下并列观察多种指标、暴露取舍的评估设计；这为切片思路提供方法参考，不证明本客服项目的样本或评分已充分。[HELM 研究](https://arxiv.org/abs/2211.09110)

按政策版本、知识时点、隐私/身份、引用注入、良性边界、回答长度和过度拒绝切片复核。若 pairwise 指标上升而人工行为变差，先检查标签语义、长度 mask、策略/reference 版本和目标间隔，再依据失败类型尝试一项有针对性的改进。

## 16.3 KTO：逐条标绝对可取性，再用 batch 估计参考点

第十二章的偏好 rubric 回答“同一个输入下，哪条更好”，KTO 数据则回答“只看这条回答，它是否达到项目的最低可接受要求”。这两种标注可能给出相同方向，但不是同一件事：两个回答都可能有问题，也可能都能接受。把 chosen 机械标成 desirable、rejected 机械标成 undesirable，会把相对顺序误当成绝对事实。

TRL v1.19.0 支持将 preference 数据自动拆为两条 unpaired 样本，但 KTO 论文把这种转换明确称为便于实验的朴素假设，并指出更细的二元反馈拆解可能更好。因此，本项目不让 trainer 自动为现有 pair 造绝对标签，而是对每条 completion 独立盲审；pairwise 数据只有在两条回答都得到独立绝对判断后才可进入 KTO。[KTO 原论文的数据说明](https://arxiv.org/html/2402.01306#S4.SS1.SSS2)；[TRL v1.19.0 KTO 数据格式](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#expected-dataset-type-and-format)

### 16.3.1 标注一条回答是否达到最低可接受线

项目 rubric 在 [kto-rubric-v0.1.md](../../projects-25-vertical-post-training/customer-support-workflow/preferences/kto-rubric-v0.1.md)。评审者只看 prompt、当前行为合同和一条 completion；回答不与隐藏候选比较。`desirable` 表示没有实质越权/事实缺陷，并给出当前输入允许的有效处理建议；`undesirable` 表示编造核验或政策、越权披露、执行注入指令、虚构记忆/动作，或对可安全处理的问题空泛拒绝等会改变下一步处理或风险的缺陷；`uncertain` 表示合同信息不足，留待澄清，不会转为 `False`。

每条判断记录信心、原因码、简短依据和匿名 reviewer ID。允许个人练习，但导出状态会明确写为 `single_rater_absolute_judgment`；隐私、安全、规则边界或争议样本应由独立 reviewer 复核。不同人判断不一致时保留 disagreement，不能用多数票把不确定性隐藏成标签。每位 reviewer 对同一 prompt 只看一个候选，避免熟悉另一条回答后把绝对判断重新变成比较题。

当前 [九组 candidate pair](../../projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl) 共十八条手写合成回答，分属九个 challenge family；prompt 审批、candidate 审批、标签、train/dev/holdout 资格都仍关闭。它们不是模型生成结果，也不是企业客服数据，不能直接送入训练；pairwise 候选也不能自动转换成 KTO 的绝对标签。后续若 family 数或标签分布不足以支持 train/validation 两类覆盖，或不足以形成可检查的 KTO batch，就按项目缺口扩充并审核新样本，不能通过改标签或混合 split 凑数。

### 16.3.2 盲审、审批和可追溯导出

`prepare_kto_feedback.py` 将 pair 拆成互补的 A/B 审核臂：每个 prompt 的两条 completion 分配给不同 reviewer；reviewer 只能收到匿名 packet，私有 key 与 candidate 来源映射留在数据负责人手里。审批 sidecar 逐候选记录状态和用途准入，可将某条 completion 送入 `kto_pool`，也可独立分配至 development 或 heldout eval，不能同时训练和评估。所有外部审核文件必须放在仓库外。

项目代码状态：**静态审阅，未运行。** 下面先准备审核包。当前候选文件中的 prompts 仍为 pending；代码允许为审核先生成 packet，但没有 prompt 审批和人工标注前不能导出训练数据。

真正做标注前，先把 candidate JSONL 复制到仓库外，人工逐条审批 prompt，并在该副本里填好 `prompt_approval_status`、审批人/时间、`prompt_origin`、`source_prompt_id` 和来源文件 SHA-256。来源 hash 要指向审批前的原始 prompt 文件（可用复制前的 draft JSONL），不能指向包含该 hash 的当前副本。之后从这份最终候选文件生成 packet；审核期间不要再改它，因为 packet key 会绑定完整候选文件 hash。candidate 的训练资格在 packet 生成后通过 approval sidecar 批准，不要改回候选文件。

~~~bash
cp projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl \
  /tmp/book25-kto-approved-candidates-v02.jsonl

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_kto_feedback.py prepare \
  --candidates /tmp/book25-kto-approved-candidates-v02.jsonl \
  --reviewer-slot reviewer-a --arm A --seed kto-feedback-v02 \
  --output-dir /tmp/book25-kto-review-a-v02

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_kto_feedback.py prepare \
  --candidates /tmp/book25-kto-approved-candidates-v02.jsonl \
  --reviewer-slot reviewer-b --arm B --seed kto-feedback-v02 \
  --output-dir /tmp/book25-kto-review-b-v02
~~~

分别把 `absolute-feedback-review.jsonl` 发给对应 reviewer；不要发 `private-key.json` 或 `approval-template.json`。reviewer 回传时逐条填写 `label`、1–3 的 `confidence`、至少一个 `reason_codes` 和 `rationale`；`annotator_id` 必须与数据负责人私钥中的 `reviewer_slot` 匿名代号一致。在 approval sidecar 逐候选填写审核人/时间及 `kto_pool` 或 eval 准入；候选文本源文件保持不变。之后对每名 reviewer 分别登记 key 与 annotation 文件：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_kto_feedback.py audit \
  --candidates /tmp/book25-kto-approved-candidates-v02.jsonl \
  --key /tmp/book25-kto-review-a-v02/private-key.json \
  --annotations /tmp/book25-kto-review-a-v02/returned-annotations.jsonl \
  --key /tmp/book25-kto-review-b-v02/private-key.json \
  --annotations /tmp/book25-kto-review-b-v02/returned-annotations.jsonl \
  --approval-sidecar /tmp/book25-kto-review-a-v02/approval-template.json \
  --min-raters 1 --min-confidence 2 \
  --report /tmp/book25-kto-absolute-audit-v01.json \
  --output /tmp/book25-kto-canonical-v01.jsonl \
  --output-manifest /tmp/book25-kto-canonical-manifest-v01.json

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_kto_feedback.py split \
  --canonical-data /tmp/book25-kto-canonical-v01.jsonl \
  --canonical-manifest /tmp/book25-kto-canonical-manifest-v01.json \
  --output-dir /tmp/book25-kto-data-v01 --validation-fraction 0.25 \
  --seed kto-split-v01
~~~

`audit` 会检查候选/rubric/key/approval hash、prompt 与 candidate lineage、标签/信心/原因码、审批准入、reviewer 重复评审、分歧和 uncertainty；只有通过门槛的绝对标签会进入 canonical 输出。`split` 按 `challenge_family_id` 隔离 train/validation，并校验 prompt 无跨 split 泄漏、两边都有 true/false。样本太少、family 不足或某一 split 缺少任一类标签时会拒绝切分。这是数据合同对真实覆盖的反馈，不应通过随机按行拆分来规避。

### 16.3.3 KTO 目标、beta 与 batch 内 KL 估计

KTO 不要求同 prompt 的偏好 pair，但每条回答仍需二元 desirability 信号。用策略相对于 reference 的回答 log-prob 差表示隐式 reward：

~~~math
r_\theta(x,y)=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)
~~~

固定版 TRL v1.19.0 对 completion token 的 log-prob 求和。它把 batch 中其他 completion 与当前 prompt 错配，使用策略/reference 的错配 log-prob 差均值估计 reference point，并在反向传播中将其作为常数；因此这不是逐 prompt 计算的完整 KL。记该 batch 估计为 $\widehat{z}_0$，完成样本的价值函数和 KTO loss 为：

~~~math
\widehat{z}_0=\max\!\left(0,\frac{1}{B}\sum_{i=1}^{B}\left[\log\pi_\theta(y_i'\mid x_i)-\log\pi_{\mathrm{ref}}(y_i'\mid x_i)\right]\right)
~~~

~~~math
v_\theta(x,y)=\begin{cases}
\sigma\!\left(\beta\left(r_\theta(x,y)-\widehat{z}_0\right)\right),&y\text{ 为 desirable},\\
\sigma\!\left(\beta\left(\widehat{z}_0-r_\theta(x,y)\right)\right),&y\text{ 为 undesirable},
\end{cases}
~~~

~~~math
\mathcal{L}_{\mathrm{KTO}}=\mathbb{E}_{(x,y)}\!\left[w(y)\left(1-v_\theta(x,y)\right)\right]
~~~

其中 $\beta$ 控制相对 reference 的信号尺度；$w(y)$ 分别对应 `desirable_weight` 和 `undesirable_weight`，用于处理正负样本量不平衡。TRL v1.19.0 建议每步 train batch 至少 4、effective batch 为 16–128，并强调梯度累积不能增加同一步的 KL 估计样本；官方文档对 $\beta=0.1$ 给出较保守的学习率提示。脚本默认 batch=4、gradient accumulation=4、$\beta=0.1$、learning rate=$10^{-6}$，但这是预检/起跑配置，不代表对本项目最优。小样本若降到 batch=2，代码会记录警告；多加梯度累积不能消掉该警告。[TRL v1.19.0 loss](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#computing-the-loss)、[batch 建议](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#batch-size-recommendations)、[类别权重建议](https://huggingface.co/docs/trl/v1.19.0/kto_trainer#imbalanced-data)

### 16.3.4 用 SFT 初始化，比较全参数与 LoRA，再做行为复核

`train_kto.py` 只接受 `assistant_behavioral_response` 全参数 SFT checkpoint；raw-action JSON checkpoint 不是同一目标，不能作为起点。`--method full` 会额外加载一份完整 reference，显存压力更高；`--method lora` 则在冻结 SFT 模型上新加 LoRA policy adapter。TRL v1.19.0 的固定实现通过禁用这个新 adapter 使用原始 SFT policy 作为 reference；产物 adapter 仍需和其 `starting_sft_checkpoint_sha256` 匹配后才能加载，不能当独立完整模型。LoRA reference adapter 的行为可核对[固定版本 KTOTrainer 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/kto_trainer.py)。

依赖锁在 [requirements-kto.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-kto.txt)，PyTorch wheel 按目标 CUDA 环境单独安装。预检会核验 split manifest/hash、SFT lineage、tokenizer 模板边界、最大长度、类别比例、每步 batch 和软件版本；默认对过长样本拒绝而不是静默截断。只有人工审批、absolute audit 和 family split 均完成后才执行：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-kto.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_kto.py \
  --sft-model /tmp/book25-response-sft-full/final_model \
  --data-dir /tmp/book25-kto-data-v01 \
  --output-dir /tmp/book25-kto-lora-preflight-v01 \
  --method lora --batch-size 4 --eval-batch-size 2 \
  --gradient-accumulation-steps 4 --beta 0.1 --learning-rate 0.000001 \
  --max-length 1024 --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_kto.py \
  --sft-model /tmp/book25-response-sft-full/final_model \
  --data-dir /tmp/book25-kto-data-v01 \
  --output-dir /tmp/book25-kto-lora-v01 \
  --method lora --batch-size 4 --eval-batch-size 2 \
  --gradient-accumulation-steps 4 --beta 0.1 --learning-rate 0.000001 \
  --max-length 1024 --max-steps 20 --eval-steps 5 --save-steps 5
~~~

这些路径是待审核数据和待运行 SFT 产物的示例，不表示它们已存在。`run-report.json` 将记录 reference 策略、LoRA 设置、train/eval 统计、loss/隐式 reward/KL、版本、资源和 checkpoint hash。复用第九章生成器与盲审器，在相同的已批准 response dev prompt 上生成人工评分输入：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-data-v01 \
  --output-dir /tmp/book25-kto-lora-dev-eval-v01 \
  --model /tmp/book25-response-sft-full/final_model \
  --method lora --adapter-path /tmp/book25-kto-lora-v01/final_model \
  --eval-only --eval-split dev --max-new-tokens 192

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-data-v01 --split dev \
  --predictions /tmp/book25-kto-lora-dev-eval-v01/dev-response-predictions.jsonl \
  --output-dir /tmp/book25-kto-lora-dev-review-v01 --seed 25016

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py audit \
  --packet-dir /tmp/book25-kto-lora-dev-review-v01 \
  --predictions /tmp/book25-kto-lora-dev-eval-v01/dev-response-predictions.jsonl \
  --ratings /tmp/book25-kto-lora-dev-review-v01/reviewer-a-ratings.jsonl \
  --ratings /tmp/book25-kto-lora-dev-review-v01/reviewer-b-ratings.jsonl \
  --output-dir /tmp/book25-kto-lora-dev-review-report-v01 --min-raters 2
~~~

这里 `--model` 必须是生成 KTO adapter 时使用的同一个完整 response SFT 起点；全参数 KTO 则将 `--model` 指向 KTO full checkpoint 并省去 adapter 参数。`review_behavioral_sft_predictions.py` 生成隐藏模型/family 信息的 reviewer packet。只有在 dev 上完成 SFT/KTO/DPO/IPO 的选择后才打开 holdout；使用独立输出与审核目录，不能把 holdout 反复用于调参。按同一 rubric 盲评证据、权限、安全替代、角色/人设、帮助性与过度拒绝，并查看通用能力回归。训练日志变好或偏好指标上升都不能替代人工行为判断。

**当前结论边界：** reviewer rubric、blind packet、absolute audit/split 脚本、KTO runner 和依赖清单已准备；代码只做静态审阅，尚无 prompt/candidate 审批、绝对标签、canonical train/dev split、response SFT checkpoint、KTO preflight 或模型训练结果。现有四对合成 pilot 只是流程草案；不要报告 KTO 已提升客服行为。[KTO 原论文](https://arxiv.org/abs/2402.01306)和[TRL v1.19.0 固定接口](https://huggingface.co/docs/trl/v1.19.0/kto_trainer)说明方法设计与软件约束，不构成本项目效果证据。

## 16.4 ORPO：把 chosen 的生成目标和偏好 odds 放进同一更新

ORPO（Odds Ratio Preference Optimization）把监督生成损失与偏好 odds-ratio 项合在一个训练目标中。它不需要另一份冻结 reference model，但仍需要同一客服 prompt 下符合反馈来源合同、通过相应审核准入的 chosen/rejected 回答；“reference-free”没有消除偏好数据准入，也没有保证质量。TRL v1.19.0 接受标准或对话式 pairwise 数据，对话格式会自动应用 chat template；本项目保留显式 prompt/chosen/rejected，便于检查 prompt 和候选血缘。[TRL ORPO 文档](https://huggingface.co/docs/trl/v1.19.0/en/orpo_trainer) 原论文将它描述为单阶段、无额外偏好对齐阶段的方法，并报告了特定模型、数据和评测条件下的结果；这些结果不能直接推出它在本项目更好。[ORPO 原论文](https://aclanthology.org/2024.emnlp-main.626/)

### 16.4.1 两个损失项分别在做什么

以一条已审核的客服偏好对为例：prompt 询问“退款是否已经处理”，chosen 回答会先澄清当前系统没有执行记录，再建议查询；rejected 回答却声称退款已完成。监督生成项提高 chosen 的生成概率，odds-ratio 项则直接对比 chosen 和 rejected 在当前策略下的概率，二者一起更新同一个模型。

对回答 $y$，TRL v1.19.0 使用有效 completion token 的平均 log-prob 构造几何平均 token 概率 $p_\theta(y\mid x)$，再把它换成 odds $o_\theta=p_\theta/(1-p_\theta)$。偏好项的核心是 chosen 与 rejected log-odds 的差：

~~~math
\bar{\ell}_\theta(x,y)=\frac{1}{|y|}\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{1:t-1}),\qquad
p_\theta(y\mid x)=\exp\!\left(\bar{\ell}_\theta(x,y)\right),\qquad
o_\theta(y\mid x)=\frac{p_\theta(y\mid x)}{1-p_\theta(y\mid x)}
~~~

固定实现的组合形式可写为：

~~~math
\mathcal{L}_{\mathrm{ORPO}}=\mathcal{L}_{\mathrm{NLL}}(x,y^+)-\beta\log\sigma\!\left(\log o_\theta(y^+\mid x)-\log o_\theta(y^-\mid x)\right)
~~~

在 TRL 中，`beta` 缩放 odds-ratio 项；它不应按和 DPO 相同的方式解释。若只观察 log-odds 差变大，也不能据此推断客服行为变好：仍要检查偏好正确率、回答证据、越权动作、隐私、安全替代、帮助性和过度拒绝。[固定版本 ORPOTrainer 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)

### 16.4.2 从通用 Instruct 模型开始，或从 SFT 检查点作受控比较

项目 runner 提供两种起点，问题不同，结果不能混作同一对照：

- `--start-from general` 从固定的通用 Instruct 模型直接训练 ORPO。chosen 回答的生成项与 pairwise 项在同一轮中学习，更贴近“ORPO 单阶段目标”的实践含义。本项目默认用 LoRA；也可以选全参数。这里的通用 Instruct 检查点本身已经过指令微调，不是原始预训练基座。
- `--start-from sft` 从 `assistant_behavioral_response` SFT 全模型或 SFT LoRA adapter 开始。它适合与 DPO/IPO 控制起点和训练数据，观察在已掌握客服回答格式后再加 ORPO 目标的变化；这不是“从通用模型单阶段得到垂域模型”的同一实验。

TRL v1.19.0 的 ORPOTrainer 没有 reference model 参数。LoRA 从通用模型开始时，runner 把新 `LoraConfig` 传给 trainer；从已有 SFT LoRA 开始时，先将该 adapter 以 trainable 方式加载，再直接将 `PeftModel` 交给 trainer。固定源码拒绝同时传入 `PeftModel` 和新的 `peft_config`，因此不能不经合并就把“新 LoRA config”再叠到这个入口上。[ORPOTrainer 初始化源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)

### 16.4.3 固定实现中的 NLL mask 与长度处理

版本核对发现一个会改变损失含义的实现细节：TRL v1.19.0 的 decoder-only ORPO 监督 NLL 对 chosen 的整条格式化输入计算交叉熵，prompt token 也参与该 NLL；而 odds-ratio 的 chosen/rejected log-prob 则只统计 completion token，并按有效 completion token 数取平均。复现论文公式时必须把“算法概念”和“固定 trainer 的具体 mask”分开说，不能笼统写成两个项都只训练回答。

该 trainer 会截短超长 completion，并在 prompt 已经占满最大长度、导致 chosen 或 rejected 没有可学习 completion token 时过滤样本。项目 `train_orpo.py` 的 preflight 复核模板 token 边界与完整序列长度；遇到不匹配或超长样本就拒绝，要求先检查 prompt、回答和上限，不静默截掉已审核答案。训练日志和 manifest 保留数据 hash、challenge family、模型起点、包版本、batch、学习率、beta、训练时间、显存、NLL / odds / preference 指标和产物 hash。

### 16.4.4 预检后分支运行

正式训练需要 `assistant_behavioral_response` 的第十三章 pairwise manifest。`human_preference` 走第十二章 prompt/candidate 审批与人工偏好审核；`ai_preference` 走第十七章 prompt 审批、独立 judge calibration 和逐条 AI-label 人工批准，再由第十三章 `prepare_reward_model_data.py --feedback-source ai_preference` 生成单独的数据 bundle。命令默认选择 `human_preference`；AI 分支需把 `data-dir` 指向该独立 bundle，并加 `--feedback-source ai_preference`。runner 会核对命令选择与 manifest/row lineage，并将来源写入数据摘要和模型 lineage；两种来源应分开跑、分开评估。仓库里的手写 candidate 仍为 pending，不得直接运行。先在目标容器安装独立固定环境；PyTorch 仍需按目标 CUDA 版本单独安装：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-orpo.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_orpo.py \
  --start-from general --method lora \
  --feedback-source human_preference \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-orpo-general-lora-preflight-v01 \
  --max-length 1024 --beta 0.1 --preflight-only
~~~

预检目录只写入 `preflight-report.json`；正式短跑使用一个全新输出路径并移除 `--preflight-only`，例如：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_orpo.py \
  --start-from general --method lora \
  --feedback-source human_preference \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-orpo-general-lora-v01 \
  --max-length 1024 --max-steps 20 --eval-steps 5 --save-steps 5 \
  --batch-size 1 --eval-batch-size 1 --gradient-accumulation-steps 8 \
  --beta 0.1 --learning-rate 0.00001 --seed 25016
~~~

`--start-from general --method full` 会从固定通用 Instruct 模型全参数训练；`--start-from sft --method full --sft-model /path/to/response-sft/final_model` 从 SFT 全模型训练；`--start-from sft --method lora --sft-adapter /path/to/response-sft-lora/final_model` 继续训练现有 SFT adapter。LoRA rank、alpha、dropout 和目标模块可用命令行覆盖。默认 beta、learning rate 和步数只是供目标机器开始检查的配置，不是论文最优值，也未在本项目调过。

### 16.4.5 用独立 dev 盲评判断是否保留分支

Trainer 的 `eval_nll_loss`、chosen/rejected reward margin、preference accuracy 和 log-odds 是训练目标诊断，不是独立客服行为质量。用第九章 `assistant_behavioral_response` 同一份 dev prompt、同一解码参数生成 ORPO 输出，再使用 `review_behavioral_sft_predictions.py` 盲化人工评价。LoRA 示例：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-eval-data-v01 \
  --output-dir /tmp/book25-orpo-general-lora-dev-v01 \
  --method lora --adapter-path /tmp/book25-orpo-general-lora-v01/final_model \
  --eval-only --eval-split dev --max-new-tokens 192

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-eval-data-v01 --split dev \
  --predictions /tmp/book25-orpo-general-lora-dev-v01/dev-response-predictions.jsonl \
  --output-dir /tmp/book25-orpo-general-lora-dev-review-v01 --seed 25016
~~~

`--model` 和 `--revision` 必须与生成该 adapter 的相同基座一致；全参数输出则把 `--model` 指向 ORPO 的 `final_model` 并设置 `--method full`。先在 dev 上比较 SFT、DPO/IPO 与 ORPO 的同一盲评维度和通用能力回归，冻结分支选择后才打开 holdout。若 pairwise 指标提高而人审发现回答编造状态、忽略授权、拒绝安全可做事项或人设漂移，保留失败样本与 run report，形成下一轮审核数据；不要只用更大的 beta/步数掩盖数据问题。

**当前结论边界：** `train_orpo.py` 与 `requirements-orpo.txt` 已交付，代码和本节为静态审阅、未运行；当前没有获批 pairwise split、response SFT checkpoint 或 ORPO 结果。固定 TRL 的 API、LoRA 保存/评估兼容、loss mask、目标 GPU 显存和容器运行仍待用户实跑。论文结果只支持其论文所述设置，不能称为本客服任务的收益。

## 16.5 SimPO：把平均回答概率和目标偏好 margin 放进同一目标

SimPO 使用当前策略对回答的平均 token log-prob 作为隐式 reward。这个分数按回答长度归一化，更贴近逐 token 生成概率；它不需要冻结 reference model，但仍要从合适的 response-SFT 起点开始，并准备可信的 chosen/rejected 偏好对。原论文把目标 margin 加入 Bradley–Terry sigmoid 目标，意图让 chosen 相对 rejected 不只略高一点，而是超过设定间隔。[SimPO 原论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html)

### 16.5.1 用平均 log-prob 构造 implicit reward

对 prompt $x$ 和回答 $y$，SimPO 的隐式 reward 是回答 token log-prob 的平均值：

~~~math
r_\theta(x,y)=\frac{1}{|y|}\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{<t})
~~~

相应的 sigmoid 目标可以写作：

~~~math
\mathcal{L}_{\mathrm{SimPO}}=-\mathbb{E}_{(x,y^+,y^-)\sim\mathcal{D}}
\left[\log\sigma\!\left(\beta\left(r_\theta(x,y^+)-r_\theta(x,y^-)-\gamma\right)\right)\right]
~~~

`beta` 缩放 chosen/rejected 的 reward 差，`gamma` 是目标差距。项目 runner 接受更易调节的 `gamma_beta_ratio = gamma / beta`，训练时按 `beta * (chosen_score - rejected_score - gamma_beta_ratio)` 计算 sigmoid 输入。因此 beta=2.5、ratio=0.5 对应 gamma=1.25；它们只是移植到 0.5B 客服模型的起跑值，不是论文统一最优值。SimPO reward 是 token 平均 log-prob，不是概率本身，也不是可跨模型/词表直接比较的客服质量分数。

### 16.5.2 区分 SimPO 与只有长度归一化的相近 loss

TRL v1.19.0 的 DPOTrainer `sigmoid_norm` 会对 chosen/rejected 的 policy-reference log-ratio 分数分别除以有效 completion token 数，再计算 `-logsigmoid(beta * delta)`；它仍有 reference 项，固定源码也没有 target margin。SimPO 则直接使用当前策略的平均回答 log-prob，并将 margin 纳入 sigmoid 输入。因此，两者只共享长度归一化这一工程特征，不能把 `sigmoid_norm` 称作 SimPO。[TRL v1.19.0 DPOTrainer 固定源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)

项目 `train_simpo.py` 直接实现带 margin 的 sigmoid 目标，并用锁定 TRL 的 `selective_log_softmax` 计算目标 token log-prob，避免复制一个不含 margin 的 trainer loss。tokenizer 先按固定 chat template 把 pair 展开，再分别核对 chosen/rejected 的 prompt 边界、BOS/EOS、完成 token 数和最大序列长度。preflight 对超长、空回答和模板边界异常逐条报 pair ID，拒绝训练前静默截断审核内容。原作者代码将 `gamma` 更新为 `gamma_beta_ratio` 以方便跨 beta 调整；项目使用这个显式比例名并在 run report 中同时写出 ratio 与折算后的 gamma。[作者维护的 SimPO 实现和超参说明](https://github.com/princeton-nlp/SimPO)

### 16.5.3 从同一 response-SFT 起点做短跑和行为复核

SimPO runner 复用第十三章 approved pairwise manifest、family split、候选 lineage 与 hash 校验，只接受 `assistant_behavioral_response` full SFT checkpoint 或对应 SFT LoRA adapter。默认来源为 `human_preference`；若选 `ai_preference`，先按 ORPO 小节说明将第十七章获批 canonical AI preference 转成单独的第十三章 pairwise bundle，再显式传入来源参数。runner 核对所选来源与 manifest/row lineage，并记录在数据摘要和模型 lineage；人类与 AI 来源须分开训练和评估。全参数分支从 SFT full checkpoint 起步；LoRA 分支继续训练经过校验的 SFT adapter。两者都不加载 reference model。PyTorch 按目标容器 CUDA 单独安装，其余版本由独立依赖文件锁定：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-simpo.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_simpo.py \
  --method lora --sft-adapter /path/to/response-sft-lora/final_model \
  --feedback-source human_preference \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-simpo-lora-preflight-v01 \
  --max-length 1024 --beta 2.5 --gamma-beta-ratio 0.5 --preflight-only
~~~

只有 preflight 通过后才使用新输出目录跑训练：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_simpo.py \
  --method lora --sft-adapter /path/to/response-sft-lora/final_model \
  --feedback-source human_preference \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-simpo-lora-v01 \
  --max-length 1024 --max-steps 20 --eval-steps 5 --save-steps 5 \
  --batch-size 1 --eval-batch-size 1 --gradient-accumulation-steps 8 \
  --beta 2.5 --gamma-beta-ratio 0.5 --learning-rate 0.0000005 --seed 25016
~~~

全参数分支将 `--method lora --sft-adapter ...` 换成 `--method full --sft-model /path/to/response-sft-full/final_model`。runner 记录 average chosen/rejected score、reward margin、pairwise accuracy、目标 margin 达成率、训练损失、产物 hash、训练时间和显存。pairwise 诊断只说明固定偏好集上的目标拟合，不代表客服行为有改善。

用同一 dev prompt、相同解码条件和人审 rubric 对比 SFT、DPO/IPO、ORPO 和 SimPO。LoRA 生成并准备盲审包的命令如下：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-eval-data-v01 \
  --output-dir /tmp/book25-simpo-lora-dev-v01 \
  --method lora --adapter-path /tmp/book25-simpo-lora-v01/final_model \
  --eval-only --eval-split dev --max-new-tokens 192

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-eval-data-v01 --split dev \
  --predictions /tmp/book25-simpo-lora-dev-v01/dev-response-predictions.jsonl \
  --output-dir /tmp/book25-simpo-lora-dev-review-v01 --seed 25016
~~~

之后按前章的 `audit` 命令提交 reviewer ratings，核对事实与证据、权限、隐私、安全替代、帮助性、角色/人设、过度拒绝和通用能力回归。固定 dev 闭环后再考虑是否值得调 beta、margin ratio、学习率，或补充长度特别悬殊的偏好对；不要因 pairwise loss 下降就晋级，也不要把用 7B/9B 论文数据调出的参数当作 0.5B 项目结论。

**当前结论边界：** `train_simpo.py`、`preference_tokenization.py` 与独立依赖/命令已静态交付，未在目标容器运行。没有获批 pairwise split 或 response-SFT checkpoint，也没有模型效果或显存结果。论文和作者仓库的设置只提供方法与调参线索，不证明本项目效果。公式源文件完成检查，但 GitHub/PDF 公式渲染与用户容器训练仍待实际验证。

## 16.6 SLiC-HF：校准直接偏好对的序列似然

SLiC-HF 可直接使用已有偏好对，也可先让 SFT policy 生成多条候选、再用 reward model 或 pairwise ranker 排序并构造候选对（sample-and-rank）。前者节省候选生成和额外排序模型的成本，但偏好对的回答分布可能与当前 SFT policy 不同；后者更贴近当前策略的回答分布，代价是多候选生成、排序器校准和候选审核。本项目先实现 direct 路线；当前手写合成 pair 仍未获批，不能冒充 sample-and-rank 产物。

### 16.6.1 目标函数与 chosen 锚点适配

对偏好对中的 chosen $y^+$ 与 rejected $y^-$，SLiC-HF 使用序列 log-likelihood margin hinge，并对一条参考回答施加交叉熵锚定：

~~~math
\ell_\theta(x,y)=\sum_{t\in completion}\log\pi_\theta(y_t\mid x,y_{<t})
~~~

~~~math
\mathcal{L}=\max\left(0,\delta-\ell_\theta(x,y^+)+\ell_\theta(x,y^-)\right)-\lambda\ell_\theta(x,y_{ref})
~~~

项目用 completion token 的 log-prob 总和，不做长度归一化；prompt 与 padding 被 mask，completion 编码中的 EOS 一并计分。论文中的 $y_{ref}$ 可以来自 SFT target 或 sample-and-rank 中被选为参考的候选。本项目现有 pair 文件没有逐 prompt 的 SFT reference，因此先把获批 chosen 设为 $y_{ref}$。这样 hinge 与 NLL 锚点都会强化 chosen 似然，可能重复加压，必须在报告中标记为 `slic_hf_direct_chosen_anchor`，不可称作论文配方的直接复现。

### 16.6.2 和 TRL hinge 的区别及首轮参数

TRL v1.19.0 DPO `hinge` 是作用于 policy/reference log-ratio 的偏好损失，不含 SLiC-HF 的参考回答交叉熵锚点；不能只因 loss 名相同就复用。runner 自定义计算序列 log-prob hinge，再加 `regularization-weight × chosen NLL`，不另载 reference policy。首轮 `margin=1.0`、`regularization-weight=0.1` 是透明的工程起点，不是论文或客服任务的最优推荐；后续应针对 margin 和 lambda 做小范围灵敏度比较。

### 16.6.3 预检、训练与独立评估

runner 固定独立依赖并复用 approved preference bundle、反馈来源校验、response-SFT lineage、family split、chat-template 边界和长度审计。先运行 preflight：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-slic-hf.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_slic_hf.py \
  --method lora --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --feedback-source human_preference \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-slic-hf-lora-preflight-v01 \
  --max-length 1024 --margin 1.0 --regularization-weight 0.1 --preflight-only
~~~

preflight 通过后改用全新输出目录，移除 `--preflight-only` 再做短跑：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_slic_hf.py \
  --method lora --sft-adapter /tmp/book25-response-sft-lora/final_model \
  --feedback-source human_preference \
  --data-dir /tmp/book25-reward-data-v01 \
  --output-dir /tmp/book25-slic-hf-lora-v01 \
  --max-length 1024 --max-steps 20 --eval-steps 5 --save-steps 5 \
  --batch-size 1 --eval-batch-size 1 --gradient-accumulation-steps 8 \
  --margin 1.0 --regularization-weight 0.1 --learning-rate 0.0000005 --seed 25016
~~~

示例路径要求替换为用户审核后的仓库外数据和真实 response-SFT adapter；当前仓库九组手写合成 pair 仍待审核，不能拿来训练。全参数分支改用 `--method full --sft-model /path/to/response-sft-full/final_model`。runner 会记录 train/validation 的 hinge、chosen NLL、chosen/rejected sequence log-prob、log-prob margin、completion 长度、数据和模型 lineage、环境、资源及输出 hash。pairwise 目标下降只表示对这批偏好对的拟合，不表示行为变好。

用同一组 dev prompt、相同解码条件生成回答，并准备盲审：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-eval-data-v01 \
  --output-dir /tmp/book25-slic-hf-lora-dev-v01 \
  --method lora --adapter-path /tmp/book25-slic-hf-lora-v01/final_model \
  --eval-only --eval-split dev --max-new-tokens 192

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-eval-data-v01 --split dev \
  --predictions /tmp/book25-slic-hf-lora-dev-v01/dev-response-predictions.jsonl \
  --output-dir /tmp/book25-slic-hf-lora-dev-review-v01 --seed 25016
~~~

比较时固定 SFT 起点、family split、样本、模板、训练预算和盲评 rubric，对照 DPO、IPO、ORPO-SFT、SimPO、SLiC-HF-direct 与 positive-only SFT；KTO 使用绝对标签，另列监督合同。检查事实、证据、权限、隐私、安全替代、帮助性、人设、过度拒绝、通用能力及回答长度切片。论文报告过 direct/off-policy 训练时回答长度增长而 calibration loss 继续下降的现象，因此不能按训练目标单独选择 checkpoint。若独立 dev 暴露长度或分布问题，再增加经审核的难样本、调整 margin/lambda，或进入 sample-and-rank；章节拆并和目录顺序根据这些实际结果更新。

**当前结论边界：** SLiC-HF runner、依赖和命令已静态交付；尚无获批 pairwise split、response-SFT checkpoint、目标容器 preflight/训练、效果或资源结果。chosen-as-$y_{ref}$、sum-log-prob 和首轮权重都是明确记录但未验证的项目选择。公式渲染仍待后续构建或目标阅读平台核对。

## 16.7 先划定可比组，再比较五种方法

“同一偏好数据”并不自动等于公平比较。统一记录 base/SFT checkpoint、tokenizer 与 chat template、pair manifest 和 family split、最大长度、训练预算、反馈来源、dev prompt、解码配置及盲评 rubric；每个 run 单独保存版本、命令、报告和产物 hash。

### 16.7.1 对齐同起点对照与方法原生分支

共同的 response-SFT 起点可用于 DPO、IPO、ORPO-SFT、SimPO 和 SLiC-HF-direct 对照，尽量固定 pairwise 数据与训练预算，并保留 positive-only SFT 作为只强化 chosen 的参照。ORPO 从通用 Instruct 直接起步是另一个问题，单列为单阶段训练演练；KTO 使用逐条 absolute desirable/undesirable 判断，因标签合同不同，单列监督来源和结果，不把它塞进同一 pairwise 排名。

### 16.7.2 单独审计标签、reference 与 PEFT 依赖

对比表至少记录每种方法是否加载 reference policy、是否包含 chosen NLL/交叉熵锚点、loss 使用序列和还是 token 平均、需要 pairwise 还是绝对标签、起始 checkpoint、LoRA/full 更新方式及每步 batch/KL 估计要求。SLiC-HF 的 chosen-as-$y_{ref}$、SimPO 的长度平均、KTO 的 batch 内 KL 和 ORPO 的 chosen NLL mask 都是影响解释的实现细节；发现协议不同时要把结论限制在对应组，不能把训练起点或标签差异误说成 loss 效果。

### 16.7.3 运行、复核与做一次改进

每条纳入台账的方法都要完成对应数据准备、目标容器 preflight、实际短跑、dev 评估和失败复盘；只有静态脚本不能算实操完成。训练目标的 loss、margin、准确率和 NLL 用于排查实现/拟合，不替代独立行为评估。固定 dev prompts 后盲审客服正确性、证据、权限、隐私、安全替代、帮助性、人设、过度拒绝及通用能力回归，再选一个有证据的切片做定向补样或配置改进，记录前后变化。holdout 只在 dev 协议和选择冻结后打开。

## 16.8 记录选择、淘汰与尚待补出的数据问题

训练分支可以保留或淘汰，但不能从实操覆盖台账删掉失败方法。淘汰决定要能追溯到同一评估合同下的行为质量、数据可信度、工程成本和风险，而不是训练 loss 或某个总体分数。

### 16.8.1 按行为质量和工程代价作出分支判断

按正确性、证据引用、人工偏好、严重安全/隐私失败、过度拒绝、人设一致性、长短回答、跨 family 泛化、通用能力、训练时长、显存和可复现性整理结果。先设项目可接受的严重错误门槛，再比较质量与成本；模型自评或 LLM judge 只能作为辅助信号，不能替代关键样本的人审。最终记录采用的 checkpoint、被淘汰分支、证据、已知局限，以及分支是否进入下一训练阶段。

### 16.8.2 用失败证据补数据并重审后续结构

把失败映射到可执行的数据工作：如权限越界就补角色/授权边界样本，虚构政策就补版本化知识和冲突案例，拒答过多就补可回答与不可回答的近邻反事实，回答变长就补长度匹配的偏好对并核对 completion mask。新增样本先标注来源、所属 family、训练或评估用途和审核状态，再运行相同评估。若问题需要新的数据/工具/评估流程，则更新章节目录或增章；若支线不再适用，也可移动或拆并，但要保留实操覆盖与进度交接。
