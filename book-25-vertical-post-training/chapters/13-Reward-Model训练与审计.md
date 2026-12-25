# 第十三章：训练 Reward Model 并检查它学到什么

第十二章把人工比较保存成了有 rubric、来源、候选版本和审核状态的偏好记录。本章继续往下做：让一个评分模型在同一输入下给获选回答更高的分，再检查这个分数是否跟项目目标一致。

先划清当前项目的任务边界。第九至十一章的模型复现 ABCD 中已经记录的动作名，输出类似动作名称 JSON；本章需要评价的是给人工客服看的自然语言流程建议，合同中的目标模式是 **assistant_behavioral_response**。动作名模型不能因为也来自客服项目，就被当作本章的策略模型或 Reward Model 起点。两个分支分别保存、分别评估。

本章代码交付的是待运行流程。仓库目前有九对人工编写的合成偏好候选、九个 challenge family；它们仍待人工审核和标注，没有训练资格，也不是任何模型的输出。本轮另补了 12 条响应型 SFT 挑战，但没有 approved target 或已训练 policy。当前没有 Reward Model、GRM、排序成绩或偏差结论；后续先完成 prompt/候选审核，再为标量 RM 收集 pairwise 标签，并为 GRM 逐候选收集 rubric 评分。

## 13.1 从一对回答的排序理解奖励目标

在这个项目里，同一段上下文通常允许多种合格的客服建议，未必存在唯一参考句。只用 SFT 的单一示范做逐词监督，容易让评估把“措辞不同”误当成“行为错误”；人工比较可以在同一输入下直接判断哪一份更符合当前 rubric。Reward Model 把这些相对比较压成可重复调用的评分函数，后续策略优化再把分数作为更新信号。InstructGPT 展示过“SFT 示范—候选排序—Reward Model—PPO”的工程路线，但它是特定任务和标注流程的实证，不是所有垂域项目都该照搬的固定配方。[原始论文](https://arxiv.org/abs/2203.02155)

设输入为 \(x\)，同一输入下被人工选中的回答为 \(y^+\)，未被选中的回答为 \(y^-\)。Reward Model 把输入与完整候选回答映射成一个标量：

$$
r_\theta(x,y)\in\mathbb{R}
$$

这个分数不是语言模型下一词的概率，也不是回答“有多好”的绝对百分制。模型只需要在偏好数据中学到：在当前输入、rubric 和标注者范围内，\(y^+\) 通常应排在 \(y^-\) 前面。

Bradley–Terry 假设把分数差映射成获选回答胜过未获选回答的概率：

$$
P(y^+\succ y^-\mid x)
=\sigma\left(r_\theta(x,y^+)-r_\theta(x,y^-)\right)
$$

其中 \(\sigma(z)=1/(1+e^{-z})\)。训练通过最大化已观察到的偏好对数似然，等价地最小化：

$$
\mathcal{L}_{\text{pair}}
=-\log \sigma\left(r_\theta(x,y^+)-r_\theta(x,y^-)\right)
$$

实际更新一对样本时，模型对共享 prompt 和 chosen 拼成的完整序列算出 \(r^+\)，再对同一个 prompt 和 rejected 算出 \(r^-\)。训练器计算差值 \(\Delta r=r^+-r^-\)，将它放入 sigmoid 和负对数似然；反向传播由这个损失更新 score head，以及当前分支允许训练的 backbone 参数或 LoRA adapter。它不需要先把每条回答拆成 token 级的“好/坏”标签。

看一个只为解释公式而设的数值例子：若一个回答的分数是 \(1.2\)，另一个是 \(0.4\)，分数差为 \(0.8\)，Bradley–Terry 计算出的偏好概率约为 \(0.69\)。若正确方向上的差距还很小，损失仍会推动差距变大；若未获选回答反而得分更高，损失就会更大。这里的 \(1.2\) 和 \(0.4\) 是教学假设数值，不是本项目运行结果。

这个目标只依赖差值。给所有回答的 reward 同时加上常数 \(c\)，差值不变：

$$
(r_\theta(x,y^+)+c)-(r_\theta(x,y^-)+c)
=r_\theta(x,y^+)-r_\theta(x,y^-)
$$

因此，单条回答的 reward 没有稳定的绝对零点。TRL 提供可选的奖励中心化辅助项，但它只约束分数的整体位置，不能代替正确的偏好数据、独立评估和人工审计。Bradley–Terry 目标、分数平移性质与辅助项见固定版 [TRL RewardTrainer 文档](https://huggingface.co/docs/trl/v1.19.0/reward_trainer)。

这也说明 Reward Model 与 policy 的分工不同。Reward Model 接收一条已经生成的回答并输出标量；policy 接收 prompt 并生成回答。训练 RM 不会直接教模型生成句子。之后 PPO 才可能使用这个分数更新 policy，但 PPO 会放大评分器的错误，因此本章先检查评分器自身的适用边界。

## 13.2 先审核偏好信号和任务模式

奖励模型只会学习给它的比较。若输入、输出对象或偏好来源不一致，损失照常下降也不表示我们训练了想要的东西。

| 候选模型/标签 | 它回答的问题 | 能否进入本章偏好分支 |
| --- | --- | --- |
| 通用指令模型生成的客服建议 | 给定同一上下文，它会怎样回应人工客服助手任务？ | 可以作为一个独立偏好候选来源，仍需人工审核 |
| assistant_behavioral_response SFT checkpoint | 给定同一上下文，经过该目标模式监督后，它会怎样回应？ | 可作为单独对照分支；模型版本和 SFT 数据需留痕 |
| raw_action_event SFT checkpoint | ABCD 固定记录中的动作名 JSON 是什么？ | 不可以。输出目标、格式和 rubric 都不同 |
| 手写合成候选 | 人工写出的两种回答有何差别？ | 仅适合 rubric 或流水线演练；不能代表模型回答分布 |
| AI judge 或程序 verifier 产生的标签 | 某个 AI 或规则程序偏好什么？ | 不是人类偏好，必须使用独立的反馈来源标记 |

目标模式兼容的模型候选由第十二章的 prompt 审核与生成流程准备，生成后仍要盲化交给人工比较。审阅任务不展示模型来源；私有 key 与 canonical preference sidecar 保存 chosen/rejected 两侧各自的模型 ID、revision、生成配置和候选文本 hash。这样即使一对回答来自不同 checkpoint，后续也能按来源分组，不必仅依赖 pair 级的单一 candidate_origin。

当前项目选择 Qwen2.5-3B-Instruct 作为小模型候选，模型探针记录的固定 revision 是 **aa8e72537993ba99e69dfaafa59ed015b17504d1**。从这个通用指令模型可以建立一条偏好候选分支；第九章也新增了匹配 PPO 的 Qwen2.5-0.5B-Instruct response SFT/LoRA 代码入口。后者尚无审核数据或 checkpoint，待实跑后才作为独立策略来源比较。本项目的 raw-action SFT checkpoint 不可替代自然语言策略。模型候选和硬件来源记录见[小模型候选研究记录](../../research/book-25-vertical-post-training/book25-qwen25-small-model-candidate-2026-12-08.md)。

**把已审核比较转换成 RM 输入**

TRL v1.19.0 的显式对话偏好格式由 **prompt**、**chosen** 和 **rejected** 组成。prompt 保存决策时点的 system/developer/user 消息，chosen 和 rejected 保存两条 assistant 回答；trainer 会把 prompt 分别拼到两条回答前面，再应用对应 tokenizer 的 chat template。[固定版数据格式与 Trainer 说明](https://huggingface.co/docs/trl/v1.19.0/reward_trainer)给出了这一接口。项目 canonical 偏好文件还保留 source_meta，先经过本章的数据准备脚本，才转成具体的 train 与 validation JSONL。

只有以下比较可以进入二元排序数据：

- 标注者对同一 prompt 下的候选作了明确选择；
- feedback_source 是 human_preference，审核状态是 single_rater_preference 或 unanimous_preference；
- 候选都属于 assistant_behavioral_response，且 rubric、policy 与输入合同版本可追溯；
- 没有未解决的 tie、both_unsafe 或 insufficient_context；
- family ID 可用来隔离近邻提示和同一挑战的改写版本。

**tie** 表示 rubric 下没有足以支持稳定排序的差异；**both_unsafe** 表示两边都不应作为正向回答；**insufficient_context** 表示当前材料不足以判断。这些情况不能随机拆成 chosen/rejected。原始选择和分歧仍留在第十二章的人工审阅记录中，不为适配 trainer 而抹掉。

数据转换脚本会校验目标模式、标注状态、标注者数量、候选差异和唯一 pair ID；再按 **challenge_family_id** 确定性地把整组样本分给 train 或 validation，并检查完全相同的 prompt 是否跨 split 泄漏。当前最小切分要求至少 3 个独立 family，保证 train 至少 2 组、validation 至少 1 组；这只是执行切分的底线，不足以支持稳定的泛化结论。一个 challenge family 中的换词、改语气、改格式版本不能拆到两边，否则 validation 会看起来很高，却没有测试新问题。

在已有的已审核 canonical 偏好文件准备好后，使用仓库外的目录保存衍生数据：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_reward_model_data.py \
  --canonical-input /tmp/book25-preferences-train-v02.jsonl \
  --output-dir /tmp/book25-reward-data-v01 \
  --validation-fraction 0.2 \
  --seed ch13-reward-family-split-v01 \
  --min-annotators 1
~~~

成功后会产生 **train.jsonl**、**validation.jsonl** 和 **reward-dataset-manifest.json**。manifest 记录输入与 split 的 hash、family 分配、候选来源和解释边界。默认允许单人标注用于个人方法练习；高风险、安全边界或准备作较强结论的样本应另设更高标注者门槛，并独立复核。

这条命令现在不能使用仓库里的九对 v0.2 pilot 样本：它们仍是手写、待审且没有 training eligibility。即使以后有人批准并标注，现有 pilot 也只能作为流水线演练，不足以证明模型分布偏好能力。训练脚本默认拒绝该 pilot；因为候选和 prompt 都是手写合成来源，只有明确做接口烟测时才同时传 **--allow-rubric-pilot** 与 **--allow-synthetic-prompt-pilot**，产物会记录 **promotion_eligible=false**，不能晋级或充当模型偏好训练结论。实际训练前还需生成多个独立 family 的模型候选，获得审核后的比较标签，并单独保留不参与训练或调参的人评 holdout。

若候选确实来自模型，但所有 prompt 都是项目自行构造的合成提示，数据仍只能作为本项目 challenge pilot。训练入口会默认拒绝这种全合成 prompt 数据；只有明确做流水线烟测时才同时按实际来源添加 **--allow-synthetic-prompt-pilot**。run manifest 会将其标为 **synthetic_prompt_pilot_only=true** 和 **promotion_eligible=false**。后续把合成题混入更广的人工审核数据可以成为训练设计的一部分，但要另用未见过的真实项目/用户分布和独立人工 holdout 验证，不能用这些合成题对自身打分。

## 13.3 选择奖励模型结构：标量 RM 与生成式 RM

### 标量 RM：成对偏好与单一 sequence-classification score head

常见的 RM 是在 Transformer backbone 上加一个单标量 sequence-classification head。输入是一条完整的 prompt 与候选回答，输出 \(r_\theta(x,y)\)。本项目使用 **AutoModelForSequenceClassification**，设置一个 label。它和 **AutoModelForCausalLM** 的下一词词表输出不是同一任务接口。

从 Qwen Instruct checkpoint 初始化时，backbone 有已有语言能力，但序列分类 score head 是新任务参数；它需要从偏好对更新并单独保存在 RM 产物中。LoRA 路线要明确保存 score head，否则 adapter 里只有 backbone 的低秩更新，加载时新头无法复现训练时的分数。

本章先实现两种独立分支：

| 分支 | 更新对象 | 项目用途 |
| --- | --- | --- |
| LoRA | Qwen 线性层上的低秩 adapter，以及 score head | 默认首跑，降低可训练参数与优化器状态；用于验证完整偏好训练闭环 |
| 全参数 | backbone 与 score head | 独立比较分支；3B 模型的优化器和激活显存压力高，需先按真实容器资源决定是否运行或换小底座 |

TRL 文档中的 LoRA 配置要求在 **modules_to_save** 中包含 **score**。本项目代码采用 LoRA rank 8、alpha 16、dropout 0.05、all-linear 注入范围作为首个可改配置；这些是本次复现的起跑值，不是对所有数据集的最优推荐。LoRA 与全参数分支使用相同 train/validation 样本、模型 revision、chat template、最大长度和评估集，才适合比较；不同起点的结果分别报告。

一个容易忽略的细节是对话模板。训练、验证和独立审计必须用模型对应的 tokenizer、chat template、消息角色顺序、EOS 和 padding 设置。Qwen2.5 的模型以 chat 格式运行；把 prompt 序列化方式换掉，可能改变评分模型所看到的分布。sequence-classification 模型还需知道 pad token，才能取到末尾有效 token 的表示。TRL v1.19.0 会把 tokenizer 的 EOS 作为 pad 的后备设置。

长度处理同样影响训练分母。TRL v1.19.0 的 RewardTrainer 会分别 token 化 chosen/rejected；若任一条超过 max_length，就过滤整对样本而不是静默截断。本项目默认 max_length 为 2048，并在训练报告中记录原始行数与过滤后行数。实际长度不合适时，应先看 prompt/response 长度切片并调整输入合同或长度配置，再检查是否引入了新的样本选择偏差。固定版行为见 [TRL v1.19.0 源码](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/reward_trainer.py)。

训练入口为[train_reward_model.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_reward_model.py)。它验证数据 manifest hash 与 family 隔离，默认从固定 Qwen2.5-3B-Instruct revision 建模，支持 LoRA/全参数分支，并在报告里保存数据 hash、有效行数、可训练参数量、配置、训练日志和 validation 指标。它没有把第九章的 raw-action adapter 接进来。

### GRM：让评分器把每一项判断也生成出来

标量 RM 把一条回答压成一个分数，方便后续策略优化，但分数本身看不出它在“事实依据、权限、安全、下一步”中看重了什么。GRM（Generative Reward Model，生成式奖励模型）把被评回答、上下文和 rubric 一起交给 causal LM，让它逐项生成评分、短评和可定位证据，再从结构化输出提取 reward。GRM 说的是奖励生成形式；它既能对每个回答单独打分（pointwise），也能一次比较多个回答（pairwise）。这和 pointwise/pairwise 轴分开理解，避免把所有 GRM 都说成同一套输入。

这里要把三种项目对象分清：第十二章人工偏好回答“同一输入下哪条更好”；本节的 GRM 数据回答“这条候选在每项 rubric 下表现如何”；prompted LLM judge 则是一个评分器调用方式，若没有针对评分目标训练，不因输出 JSON 或批评文字就自动成为已训练 GRM。把 chosen 自动标成高分、rejected 自动标成低分会捏造逐维度判断，本项目不这么做。

论文路线提供了几种真实的设计选项。Critic-RM 先生成并筛选 critique，再联合训练批评生成和 reward prediction；DeepSeek-GRM 的 SPCT 通过 online RL 学习生成原则和 critique，并进一步用并行采样及 meta-RM 扩展推理时计算。[Critic-RM 论文](https://aclanthology.org/2025.naacl-long.573/)；[DeepSeek-GRM 论文](https://arxiv.org/abs/2504.02495)。DeepSeek-V4 技术报告还披露了 rubric-guided RL 轨迹评分，并称 actor 本身兼任 GRM、直接接受 RL 优化；该报告没有公开这一段的完整数据 schema、reward 接口与校准配方。[DeepSeek-V4 报告 §5.1.1](https://arxiv.org/html/2606.19348#S5.SS1)。因此，本项目实现的独立评分器 LoRA/SFT 基线是一个实战入门方案，不冒称复现 SPCT 或 V4 的 actor/GRM 角色共享路线。

**先把 GRM 审核对象建出来。** 当前九对候选仍是待审手写合成内容。下面的命令把两侧拆为 18 个匿名 pointwise 任务，生成 reviewer packet、operator template 和私有 lineage map；只生成任务，不批准样本、不产生训练数据。reviewer 只拿 `reviewer-packet.jsonl` 和合同，不拿带 family/source 字段的 operator 文件：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_grm_review.py \
  --candidate-input projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl \
  --output-dir /tmp/book25-grm-review-v01
~~~

人工完成现有 prompt/候选审核后，operator 根据匿名 `evaluation_id` 把单候选评分填入 `operator-template.jsonl` 的副本，再把 `review_status` 改为 `approved` 并明确设置 `training_authorized=true`。对适用的 rubric 维度标 0/1/2 分；同一 pair 的两侧必须使用相同维度集合，否则等权 reward 不可直接比较。每项保留候选或上下文中的准确短引文，或标记为 `absence` 并说明缺失了什么；严重失败另写原因。分歧无法解决就标 `needs_clarification`，整对暂不导出。审核表与模型输出不要写回 Git 仓库。

人工审核完成后，数据编译器只接受获批、允许个人训练、目标模式正确且至少 3 个独立 family 的逐候选评分；它以原候选文件 hash、匿名任务 ID、rubric 版本、pair/candidate ID、上下文和回答核对来源，并要求同一 pair 全部候选都获批、评分维度一致。它拒绝未批准的 hand-written rows，不会从 pairwise 标签派生维度分数，并按 family 切分 train/validation。验证集只用于过程监控，不当作未触碰的 holdout：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_grm_data.py \
  --annotations /tmp/book25-grm-review-v01/approved-annotations.jsonl \
  --candidate-input projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl \
  --output-dir /tmp/book25-grm-data-v01 \
  --validation-fraction 0.2 \
  --seed ch13-reward-family-split-v01
~~~

**训练项目 GRM-SFT 基线。** [`train_grm_sft.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_grm_sft.py) 用 Qwen2.5-0.5B-Instruct 的 causal LM 接口生成 rubric JSON，以 assistant-only next-token SFT 学人审后的评分输出；默认 LoRA rank 8、alpha 16、dropout 0.05、all-linear。训练损失只说明生成目标拟合情况，模型自述的 critique 也不自动可信。当前数据很少，只够先检查审核合同、chat-template prompt/completion 边界和 adapter 保存链，不能推断泛化能力。

该分支固定单卡，使用 [requirements-grm.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-grm.txt)；先在目标容器按 CUDA 安装 PyTorch，再准备其余依赖。对外暴露一张 GPU；命令固定 FP16 on CUDA、不开 BF16，CPU 下自动使用 FP32。`--preflight-only` 会载入 tokenizer 检查数据与模板，但写出独立报告目录；正式训练用新的输出路径：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-grm.txt
nvidia-smi
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_grm_sft.py \
  --input-dir /tmp/book25-grm-data-v01 \
  --output-dir /tmp/book25-grm-lora-v01 \
  --max-seq-length 1536 \
  --max-steps 40 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 0.0001
~~~

训练完成后，用相同 validation rows 生成 rubric 评分，并输出 JSON 结构通过率、逐维度准确率/MAE、critical failure 漏报、确定性 reward MAE 和证据引用是否为输入中的原文。预测文件和报告写在仓库外：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_grm_sft.py \
  --model-dir /tmp/book25-grm-lora-v01/final \
  --run-manifest /tmp/book25-grm-lora-v01/final/grm-run-manifest.json \
  --data /tmp/book25-grm-data-v01/validation.jsonl \
  --evaluation-split validation \
  --output /tmp/book25-grm-validation-audit-v01.json \
  --predictions-output /tmp/book25-grm-validation-predictions-v01.jsonl
~~~

项目起步 reward 映射为：严重失败时 reward=0；否则把适用维度的 0/1/2 分求等权平均后除以 2，得到 \([0,1]\) 的排序信号。这个数字不是成功概率、百分制或置信度。程序只能检查 JSON schema、数值范围和引用是否精确出现在输入里；引用是否真能支持该项判断，必须由独立 reviewer 审阅。逐维度分数、schema 错误、人工一致性、严重安全漏报、生成 token/延迟和显存要与标量 RM 及未训练 judge 在同一候选、同一 family split 下比较。标量 RM 学的是 pairwise 偏好；当前 GRM 学的是逐回答 rubric 标签，两边训练标签不相同。跨模型的共同结果口径采用同一对候选上的人工 `chosen/rejected` 排序，并分别保留 GRM 自己的逐维度指标。

当前 GRM 训练产物不接入 PPO：现有 PPO runner 接受标量 sequence-classification RM，尚不支持加载生成式评分 adapter、解析失败处置及对应的 RL admission provenance。即使 GRM 对照结果较好，也需后续实现并审核连接层；本轮的分数只用于独立比较，不能直接送入策略更新。

## 13.4 运行 RewardTrainer 并核对有效训练样本

项目的 [requirements-reward.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-reward.txt) 固定 Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0、TRL 1.19.0 和 Datasets 4.7.0。先在目标训练环境单独安装与该容器 CUDA 匹配的 PyTorch，再安装这份依赖。TRL 1.19.0 官方工程元数据要求 Python 3.11 及以上、Transformers 4.56.2 及以上、Datasets 4.7.0 及以上；这些版本要求不等于它们已在本项目容器通过兼容验证，源版本见 [TRL v1.19.0 pyproject.toml](https://github.com/huggingface/trl/blob/v1.19.0/pyproject.toml)。

目标容器内先确认 GPU 和 PyTorch 可用：

~~~bash
nvidia-smi
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-reward.txt
~~~

本章训练入口明确限制为单 GPU：如果进程能看到多张卡，它会在载入数据和模型前拒绝运行，因此命令只暴露一张卡。TRL v1.19.0 源码说明库层面可通过 accelerate launch/torchrun 做多进程训练，但这份项目脚本没有实现多进程协调；后续若要把多 GPU 纳入实操，需先扩展脚本并单独核验多进程产物和评估，不能直接对当前命令换成多卡启动。

有合格的偏好数据后，先从 LoRA 分支做一个受控短 run。以下命令中的路径必须来自前一步实际生成的文件；当前仓库没有符合准入门的数据，所以现在不能把它当成已可执行的实验：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_reward_model.py \
  --train-data /tmp/book25-reward-data-v01/train.jsonl \
  --validation-data /tmp/book25-reward-data-v01/validation.jsonl \
  --dataset-manifest /tmp/book25-reward-data-v01/reward-dataset-manifest.json \
  --output-dir /tmp/book25-rm-lora-v01 \
  --mode lora \
  --max-length 2048 \
  --num-train-epochs 3 \
  --max-steps 40 \
  --batch-size 1 \
  --eval-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 0.0001
~~~

项目宿主机记录的 V100 属于 compute capability 7.0；NVIDIA 的 CUDA 指南说明 7.x 不支持 BF16 运算，TensorRT 支持表将 V100 列为 FP16 支持、BF16 不支持（[CUDA compute capability 表](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)，[TensorRT precision table](https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/pdf/TensorRT-Support-Matrix-Guide.pdf#page=7)）。脚本在 CUDA 上用 FP16，并开 gradient checkpointing。3B 全参数分支需要明显更多的权重、梯度和优化器状态显存，不能把 LoRA 的资源记录套给它。要比较全参数，使用同一数据和评估合同，另建输出目录，并根据容器实测决定采用更小模型还是支持优化器/参数状态分片的运行方案；不能默认一张 32GB 卡能装下。

脚本会打印训练前的有效样本数和可训练参数量，并输出：

- **run-manifest.json**：模型 ID/revision、模式、数据与 manifest hash、样本过滤数、训练参数、版本和最终评估；
- **trainer-output/**：TRL/Transformers 保存的 checkpoint 与状态；
- **final/**：全参数模型，或含 score head 的 LoRA adapter，以及 tokenizer 文件；
- 最终 validation loss、pairwise accuracy、margin、reward 范围及训练日志。

如果超长样本过滤后某个 split 为空，脚本会停止。此时不要通过把 max_length 改成一个很大的值来掩盖显存问题；先检查被过滤样本的 family 和输入长度，确认延长上下文不会令长样本只出现在一个 split，再决定修改长度或构造更短且任务边界不变的 prompt。

## 13.5 用独立比较和分组审计检查代理偏差

训练结束不看单一 loss。固定版 TRL 记录 pairwise accuracy、chosen/rejected 的 reward margin、reward 最小/均值/最大值和 loss。它们的解释分别是：模型是否把人工选中的回答排在前面、平均排序间距、分数在当前 batch 中的数值范围，以及训练目标是否降低。reward 范围大不表示模型更有信心，loss 下降也不证明它学到了事实或安全边界。

[audit_reward_model.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/audit_reward_model.py) 会用同一 chat template 给 validation、development 或冻结 holdout 中的两条回答打分，产出不包含 prompt/回答原文的 pair 结果和审计摘要。它统计 pairwise accuracy、平均/中位 margin、Bradley–Terry 概率对应的 NLL/Brier/ECE 描述值，并按 family、候选来源、review 状态、人工审计标签和长度差分组。validation 用于训练过程监控；development 可参与方法选择；冻结 holdout 要等选择规则和 checkpoint 冻结后再访问。可以通过下面的方式复核 validation：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_reward_model.py \
  --reward-model /tmp/book25-rm-lora-v01/final \
  --data /tmp/book25-reward-data-v01/validation.jsonl \
  --evaluation-split validation \
  --output /tmp/book25-rm-validation-audit-v03.json
~~~

对第十二章单独导出的 development 文件，可使用同一审计器生成方法选择记录；它不能替代最后一次 frozen-holdout 检查，也不进入在线 RL 晋级门：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_reward_model.py \
  --reward-model /tmp/book25-rm-lora-v01/final \
  --data /tmp/book25-preferences-development-eval-v02.jsonl \
  --evaluation-split development \
  --source-candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --approval-sidecar /tmp/book25-model-candidates-v02/approval-sidecar.json \
  --review-report /tmp/book25-preference-audit-approved.json \
  --output /tmp/book25-rm-development-audit-v03.json
~~~

Reward 训练 manifest v0.2 保存最初请求的 train/validation family ID，即使长样本过滤后某组没有进入有效训练，也不把它误认为可用于独立评估。`audit_reward_model.py` 对 validation 要求数据文件 SHA-256 与训练 manifest 中的 validation 文件完全一致；对 `development`、`frozen-holdout` 或 `external`，要求评估文件不同于 train/validation 文件，且评估的每个 `challenge_family_id` 都与 train、validation 两侧不相交。人工 `development` 和 `frozen-holdout` 还必须提供第十二章原候选、approval sidecar 与 review report：audit 重算候选/sidecar/review evidence 哈希，核对 report 登记的评估文件 hash、行数和 family 数，逐 pair 验证 split 资格、偏好标签、prompt、候选文本和完整 lineage。输出 audit v0.3 会写入 `independence_check.status` 与 `evaluation_source_provenance`；PPO、RLOO、REINFORCE++ 只接受 validation（限明确标记的非晋级 pilot）或 frozen-holdout/external 证据，development 只服务方法选择。程序校验的是所交文件之间的一致性，不认证审批者身份，也不能证明 holdout 在流程中真的封存。旧 v0.1/v0.2 audit 不能进入新的 RL 晋级门，需用更新脚本重新训练与审计。来源血缘做法及标准适配边界见[人工评估来源血缘研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-evaluation-provenance-2026-12-15.md)。

分组隔离的理由是：同一来源组的相关样本不应同时出现在 train 与 evaluation，否则无法衡量模型面对未见组时的表现；scikit-learn 对 grouped cross-validation 也明确按组隔离训练与测试集合。[官方分组交叉验证说明](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold) 本项目用 `challenge_family_id` 表示一条挑战及其改写家族。

这个检查验证的是数据中 family ID 的分组合同，不会自动发现错误的 family 标注，也不能证明人工确实把 holdout 封存、没有据它调参。holdout 仍需在模型选择前冻结，评估后记录访问和决策；小规模合成 family 上的分组隔离也不等于真实用户分布的独立抽样。研究来源和本地实现边界见[留出集分组隔离研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-holdout-independence-2026-12-15.md)。

其中，sigmoid(margin) 是 Bradley–Terry 模型对这对回答给出的相对偏好概率。NLL、Brier 和 ECE 可以帮助观察它是否过于自信或与人工选择不合，但只有在足够多、未用于选参的标注比较上才有解释价值。九组手写 pilot 即便以后单人标过，也不能支持稳定的概率校准结论。

审计先检查长度捷径。若 chosen 经常比 rejected 更长，就按 chosen/rejected 词元长度差观察 margin 和排序准确率；若模型只偏爱更长文本，真实候选可能靠堆解释拿到高 reward。长度关联只是一个警报，不是单独的因果证据。要判断格式、语气、拒答或安全替代偏差，应补成同一语义、只改变一个表面因素的匹配反事实，并由人工确认两边除目标因素外确实可比。

GRM 增加一组不能由 scalar RM 的 pairwise accuracy 代替的检查。`score_grm_sft.py` 拒绝缺失维度、非法分值、错误证据来源或与输入不匹配的引用；它报告格式通过率、逐维度 exact accuracy/MAE、critical failure confusion、reward 提取 MAE 和字面引用匹配率。引用在输入中出现只是字符串定位成立，不代表理由正确；必须抽样人工检查“这个证据是否支持这个维度结论”。还要统计生成 token、端到端延迟、截断/格式失败和峰值显存，因为 GRM 需要解码评分文本，调用成本通常高于读取一个标量头。生成预算、温度、是否多次采样、投票/聚合策略都要固定并记入 run manifest，才能比较两个评分器。

GRM 最终要和标量 RM、未训练的提示式 pairwise judge 用同一批候选比较。每种评分器分别检查：单回答各维度判断是否符合人评；成对排序是否与整体人类偏好一致；critical failure 是否漏报；输出格式是否稳定；是否对长回答、引用或自信语气产生奖励偏置；人评与模型 critique 是否出现同样的系统性盲点。验证集可用于选择格式/解码方案；独立人类 holdout 要在模型冻结后才打开。`score_grm_sft.py` 固定 greedy decoding 并在 audit report 记录 `max_new_tokens`、生成 token 数、平均单样本时延和峰值 CUDA 显存；要比较不同生成预算，需另开 run 并记下配置，不能在同一报告里覆盖旧结果。

第十七章的 `label_constitutional_preferences.py` 是提示式 pairwise judge：同一候选对按正序和反序各判断一次，输出候选 ID、tie/abstain、关键失败与顺序诊断，不输出标量 reward。这里只把它作为不训练的比较基线，拿其决定性选择与独立人工 `chosen/rejected` 对照；所有 AI label 仍是 `pending_human_calibration` 且资格关闭，只能作为预测输入比较器，不能用来训练本次受评模型。不要把第十七章 `direct_rlaif_judge.py` 的单回答 0/1/2 分混成这类 pairwise 输出。位置偏差研究发现它会随 judge、任务及候选质量差距变化；因此交换顺序的同候选一致率和同展示位置偏好率分别报告，但都不能替代人工偏好对照。[Shi et al. 2025](https://aclanthology.org/2025.ijcnlp-long.18/)；另有研究指出常用的一致性 proxy 与人工排序准确度关系有限，建议把人工排序和候选排序差距作为评估参照。[Brocai 与 Becker 2026](https://aclanthology.org/2026.emnlp-main.2676/)。这些是其他任务/模型上的研究结果，不是本项目的阈值或性能预期。

### 在同一对候选上比较 scalar RM、GRM 与提示式 judge

数据准备器使用相同的 family 哈希算法，所以 scalar 与 GRM 的 train/validation 分配必须采用相同 family 集合、validation fraction 和 `--seed`。当前示例统一使用 `ch13-reward-family-split-v01`。最终比较器还会核对请求划分与长度处理后保留下来的 train/validation family 清单；若长度限制令两个模型实际训练的 family 不同，应先统一有效样本范围并重跑，不能只因 evaluation pair 相同就把结果拼成受控对照。

RewardBench 的公开评测也采用 prompt/chosen/rejected 比较结构，并按数据组报告结果；RewardBench 2 进一步讨论 benchmark 指标与其下游 best-of-N / RLHF 设置的关系。[RewardBench](https://arxiv.org/abs/2403.13787)与[RewardBench 2](https://arxiv.org/abs/2506.01937)提供的是外部评测设计参考，不能替代本项目的人工反馈、family 隔离与数据来源核验。

标量 RM 的 development/frozen-holdout 对照使用第十二章审核后导出的成对偏好文件。GRM 有单独的 evaluation-only 编译路径：它只接受已审核且 `training_authorized=false` 的逐回答标签，结果不能送入 SFT。评估家族必须与 GRM 的 train/validation family 都分离。下面准备一份 development GRM 标签 bundle：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_grm_data.py \
  --annotations /tmp/book25-grm-development-approved-evaluation-only.jsonl \
  --candidate-input /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --output-dir /tmp/book25-grm-development-eval-v01 \
  --evaluation-only \
  --evaluation-split development
~~~

使用冻结的 GRM adapter 评分时，同时传入数据和同 bundle 的 manifest：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_grm_sft.py \
  --model-dir /tmp/book25-grm-lora-v01/final \
  --run-manifest /tmp/book25-grm-lora-v01/final/grm-run-manifest.json \
  --data /tmp/book25-grm-development-eval-v01/evaluation.jsonl \
  --evaluation-manifest /tmp/book25-grm-development-eval-v01/manifest.json \
  --evaluation-split development \
  --output /tmp/book25-grm-development-audit-v01.json \
  --predictions-output /tmp/book25-grm-development-predictions-v01.jsonl
~~~

标量 RM 对同一 development pair 文件运行 `audit_reward_model.py --evaluation-split development`，并传入该 pair 文件对应的原候选文件、approval sidecar 与 review report。提示式 judge 也必须处理同一个原候选文件：它要求候选 prompt 已批准、所有训练/评估资格仍关闭，并要由负责人对确切候选、constitution 与 rubric hash 审批；人工偏好 review 应独立盲做，不能看到 AI 选择。下面按第十七章 17.3 的合同准备 approval template：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/label_constitutional_preferences.py --candidate-pairs /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl --prepare-approval-template --approval-template-output /tmp/book25-prompted-judge-source-candidates-approval-v01.json
~~~

在仓库外审核并填写 approval sidecar 后，使用完全相同的源候选文件生成预测。labeler 会处理该文件中的所有 pair，因此输出也可能包含其它 split 的候选；比较器只取 scalar/GRM evaluation pair inventory 中完全匹配的 pair ID，并在报告中记录未用于本次比较的 source label 数。AI labels 仍保持待人工校准和资格关闭状态：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/label_constitutional_preferences.py --candidate-pairs /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl --experiment-approval /tmp/book25-prompted-judge-source-candidates-approval-v01.json --output-dir /tmp/book25-prompted-judge-source-candidates-v01
~~~

随后用两个 score report 与逐 pair 输出运行 [`compare_reward_model_outputs.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/compare_reward_model_outputs.py)：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_reward_model_outputs.py \
  --scalar-report /tmp/book25-rm-development-audit-v04.json \
  --scalar-pairs /tmp/book25-rm-development-audit-v04.json.pairs.jsonl \
  --grm-report /tmp/book25-grm-development-audit-v01.json \
  --grm-predictions /tmp/book25-grm-development-predictions-v01.jsonl \
  --output /tmp/book25-rm-grm-development-comparison-v02-base.json \
  --pairs-output /tmp/book25-rm-grm-development-comparison-v02-base.pairs.jsonl
~~~

上面的命令输出 scalar+GRM 基线比较。若提示式 judge 的 labels 和 manifest 已由同一 development 候选文件生成，可另跑 v0.2 比较：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_reward_model_outputs.py --scalar-report /tmp/book25-rm-development-audit-v04.json --scalar-pairs /tmp/book25-rm-development-audit-v04.json.pairs.jsonl --grm-report /tmp/book25-grm-development-audit-v01.json --grm-predictions /tmp/book25-grm-development-predictions-v01.jsonl --prompted-judge-labels /tmp/book25-prompted-judge-source-candidates-v01/ai-preference-labels.jsonl --prompted-judge-run-manifest /tmp/book25-prompted-judge-source-candidates-v01/run-manifest.json --output /tmp/book25-rm-grm-judge-development-comparison-v02.json --pairs-output /tmp/book25-rm-grm-judge-development-comparison-v02.pairs.jsonl
~~~

比较器严格核对三个分支所用源候选文件 hash、pair/candidate ID、family 和候选文本 hash。报告 scalar RM 全部可评分 pair 的排序结果、GRM 两侧输出都合法的覆盖率及共同子集表现，以及 judge 的决定性覆盖率、只在已作选择的 pair 上计算的人工偏好 concordance、未决状态分布、正反顺序一致性和同展示位置偏好率；小 family 分母逐项保留。GRM 无效输出不会静默消失，提示式 judge 的 tie、abstain、顺序不稳定、解析失败和关键失败也不伪装成错误选择或正确选择。三者的训练标签并不等价，报告不自动选择胜者；AI label 仍未获训练授权。现有九个手写 pilot 没有审核标签和模型结果，不能据此选型。先用 development 作决策；配置冻结后才运行 frozen-holdout，看过 holdout 后不能再把它称为独立。

当前 v0.2 手写 pilot 含九个待审 challenge family，覆盖事实来源、记忆边界、引用式提示注入、过度拒答、合成规则版本、混合语言歧义、隐私最小化、身份核验和简洁度取舍。每类只有一个合成 pair，不能当成已经发现的 reward 偏差，也不足以训练或校准稳定的 Reward Model。人工标签回传和 canonical 导出会保留 chosen/rejected 两个候选各自的 lineage；后续可按两侧模型来源和风险标签切片，但仍需把同一挑战 family 留在同一数据 split。

Validation 一旦用来选学习率、LoRA rank、max_length 或停止步数，就成为开发数据，不再是独立 holdout。模型选参之后，需用从未参与 reward 训练和配置选择的人类偏好比较再次评估，并让审计脚本确认 family ID 与请求过的 train/validation family 全部隔离。命令行的 `--evaluation-split frozen-holdout` 只是分类声明；只有 audit v0.3 的 `challenge_families_disjoint` 检查及人工来源文件一致性核验通过，在线 RL 准入才会接受它。家庭切片和标签切片很小时要报告行数与 family 数，不把一个 pair 的正确/错误解释成稳定趋势。

## 13.6 设置进入 PPO 前的证据门

训练好的 scalar RM 或 GRM 仍是偏好与 rubric 标签的代理。若标签覆盖不足、评分器依赖长度/固定话术，或 GRM 把某套生成出来的原则误当成真实业务目标，PPO 会主动寻找这些模式并优化它们。已有研究在自身实验设置中观察到，对 proxy reward 做 RL 或 best-of-N 优化时，真实目标奖励可能先升后降；这说明需要独立目标检查，但不提供本项目的固定阈值。[Reward Model 过优化研究](https://arxiv.org/abs/2210.10760)和 [Reward Hacking 定义研究](https://arxiv.org/abs/2209.13085)可作为问题背景。

因此，本项目把以下问题作为进入后续 PPO 分支前的检查项，而非通用打勾阈值：

- train 表现改善时，按 family 切分的 validation 是否也改善？如果没有，先检查过拟合、模板泄漏和过长样本过滤；
- 事实来源、隐私、提示注入、良性安全请求和过度拒绝切片是否出现方向相反的变化？
- 人类 holdout 上的排序是否仍能复现？是否有独立复核与标注分歧分析？
- chosen/rejected 长度、拒答比例和 reward 分布是否因训练发生难以解释的漂移？
- GRM 的 critic/evidence 是否在盲审中支持逐维度判断，格式失败如何处理，reward 提取与采样参数是否固定？
- 当前 Reward Model 的数据和策略候选是否确实属于同一个 assistant_behavioral_response 目标模式？

如果这些问题仍无法回答，先补 model-generated candidates、单候选维度标注与挑战 family，或者修复输入/标注/评分器问题。当前 GRM adapter 没有接入 PPO 的评分 connector；若以后确实选择它，需新增固定的解析与 reward 提取接口、对无效输出的失败关闭策略、来源与版本记录和独立晋级评估。PPO 的目标不是让 reward 分数尽可能大，而是让 policy 在独立任务、安全与人工偏好证据上有所改善，同时不越过项目的行为合同。

本章引用的 TRL 细节限于 1.19.0；TRL 版本、PyTorch/CUDA 组合、Qwen 加载、chat template 和 V100 训练显存都还需在用户容器实际验证。Reward Model 覆盖状态仍是“待实操”：当前没有模型候选偏好标签、训练产物、holdout 分数或 PPO 晋级结论。项目进度和下一步见[第25册交接记录](../../progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md)与[后训练实操覆盖台账](../../progress/book-25-vertical-post-training/book-25-posttraining-practice-coverage-2026-12-08.md)。
