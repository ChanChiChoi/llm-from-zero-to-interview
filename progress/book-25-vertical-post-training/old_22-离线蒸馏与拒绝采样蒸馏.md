# 第二十二章：用教师输出和软目标压缩垂域行为

前面几章已经把同一个客服流程建议项目推到偏好优化、可验证奖励和过程监督。现在增加一条更强模型教小模型的路线：固定一个 3B instruct 模型作为教师，固定当前 0.5B instruct 模型作为学生，分别比较教师回答示范、教师全词表分布和教师候选筛选三种训练信号。最终哪条路线进入后续阶段，要由同一套项目评估决定。

目前 response-SFT 的 12 个挑战样本仍是待审草案，没有人工批准的数据 manifest；因此本章先交付数据合同、审阅/导出脚本、训练器、命令和评估设计，不声称已经生成教师输出或训练出蒸馏 checkpoint。所有模型生成、下载、训练和 GPU 运行都在读者的目标容器中进行。任何输出都要把训练数据、教师版本、学生版本、评审和 split 的血缘留在仓库外的私有产物目录中。

## 22.1 先把师生关系和实验问题钉牢

这一轮先固定：

| 角色 | 模型 | 当前项目 pin | 在本章的职责 |
| --- | --- | --- | --- |
| Teacher | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | 生成回答候选；对固定响应 token 前缀提供全词表 logits |
| Student | `Qwen/Qwen2.5-0.5B-Instruct` | `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2` | 接受序列监督或 logit 监督的目标模型 |

这两个 ID 和 revision 已固定在项目代码中；revision 是 Hub commit，不是会漂移的 `main`。模型卡和仓库配置确认两个模型属于 Qwen2.5 Instruct 系列，官方仓库分别保留 tokenizer 文件；但不能只凭同系列或 vocab size 推断 token ID 和 chat template 必然完全一致。本章的 logit 分支必须实际比较整个词表映射、tokenizer backend 序列化、chat template、特殊 token 与每条样本的 token IDs；有一项不一致就让 preflight 失败。

当前 GPU 容量、目标容器的 PyTorch wheel 和可用显存还没有回传。3B 教师推理和全词表 logits 训练有明显不同的资源曲线；先跑不加载权重的 preflight，再选择 LoRA/全参、序列长度和 batch。不能把纸面显存估算写成已经验证可运行。

蒸馏这个词在项目讨论里常被混用，先按训练信号区分：

| 分支 | 教师提供什么 | 学生训练看到什么 | 本章与其他章节的边界 |
| --- | --- | --- | --- |
| Response/sequence KD | 教师生成的一条完整回答或轨迹 | 通过人审的完整 assistant target，按 SFT 训练 | 教师序列是数据来源，不是 gold；与普通人审 SFT 的区别在 target provenance |
| Offline logit KD | 教师在固定 token 前缀上的全词表概率分布 | 同一前缀上学生的 logits，加可选人工 hard target CE | 本章实现 teacher-forced 的离线分布匹配 |
| Teacher rejection-SFT | 教师对一个 prompt 生成 K 条回答，judge/规则/人工筛选 | 经过筛选并再次人工绝对审核的回答 | 复用第18章筛选门，但候选源是独立教师 |
| On-policy KD/GKD | 在学生自己的采样前缀上计算教师反馈 | 学生采样到的状态和教师 token 分布 | 第23章负责；不是本章固定前缀的离线训练 |

Hinton 等人的经典蒸馏工作把教师的 soft target 作为训练信号，早期案例包括分类和声学模型；它说明“教师分布携带比单一硬标签更多的类别信息”这一思路，不是当前客服 LLM 训练配方。对自回归语言模型，固定教师序列的 supervised distillation 成本较高，并可能与学生实际生成时的状态分布不一致；GKD 论文因此研究 student on-policy 路线，作为下一章的动机，而不是预先假定离线 KD 一定占优。[Hinton 等，2015](https://arxiv.org/abs/1503.02531)；[Agarwal 等，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html)

本章至少保留四个学生对照：原始 instruct 学生、人工目标 SFT 学生、教师回答 sequence KD 学生、全词表 logit KD 学生。教师 rejection-SFT 作为第五个独立分支。不同分支的结果可以全部不晋级；但要用同一组固定 dev prompts、盲化行为 rubric 和一致的资源口径比较。

## 22.2 从训练 prompts 生成教师示范，不让教师看答案

response-SFT 数据集已经把 prompt 和最后一条人工目标放在 `messages` 中。候选生成器只读取 `messages[:-1]` 并使用 chat template 加 generation prompt。这里有一个必须用数据血缘证明的点：生成教师候选时不得把原人工 assistant target 拼给教师，否则它不再是独立的教师示范，比较也发生答案泄漏。`prepare_teacher_distillation.py` 会把候选池绑定到 approved train split 的 manifest、JSONL hash、prompt、样本与 family。

先按第9章完成人工审核和 response-SFT 数据导出。当前这一步尚无获批产物，下面命令在数据准备完成前应失败，不能用待审 JSON 草稿绕过 gate。命令均把对话和模型产物放在仓库外：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_best_of_n_candidates.py \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --split train \
  --output-dir /tmp/book25-teacher-seq-pool-v1 \
  --candidate-count 1 \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --model-revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --candidate-role teacher \
  --seed 25022 \
  --temperature 0.7 \
  --top-p 0.9 \
  --max-new-tokens 192 \
  --max-input-tokens 2048

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_teacher_distillation.py review \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --candidate-dir /tmp/book25-teacher-seq-pool-v1 \
  --output-dir /tmp/book25-teacher-seq-review-v1
```

打开 `teacher-review-packet.jsonl` 和 `teacher-review-template.jsonl` 逐条审阅。候选池中的教师回答只是未经准入的建议；审核人依据同一份角色卡、任务行为合同和安全策略检查证据边界、流程条件、事实、语气、拒答和 prompt injection 处理。若目标需要修订，把最终文本写入 `approved_target`，不能只改候选 JSONL。每条要填写 reviewer、时间、合同审阅、个人学习训练批准和 approved/rejected 状态。导出器核对候选 hash、样本、family、prompt、教师 revision 和审核文件；没有批准的 target 不会成为 train 行。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_teacher_distillation.py export \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --candidate-dir /tmp/book25-teacher-seq-pool-v1 \
  --review-file /tmp/book25-teacher-seq-review-v1/teacher-review-template.jsonl \
  --output-dir /tmp/book25-teacher-seq-sft-v1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-teacher-seq-sft-v1 \
  --output-dir /tmp/book25-teacher-seq-lora-v1 \
  --method lora \
  --max-steps 200 \
  --eval-steps 50 \
  --save-steps 50 \
  --learning-rate 2e-5
```

导出器只替换 train split 的 target；dev 和 holdout 从原人审 response 数据集逐行保留。它还要求 train 的每个 challenge family 至少有一个批准的教师目标，避免结果只覆盖审核容易的少数 family。`train_sft_behavioral_response.py` 接受新增 `synthetic_teacher_distillation_reviewed` 来源类型，训练报告会绑定新 manifest。教师 target 的 token loss 只表示学生拟合了这些文本，不表示它更安全或更符合客服规则。

评估时让学生在相同 dev prompts 上自回归生成，再用盲化 rubric 检查。把教师、人工目标 SFT 和教师序列 KD 的预测混合后去掉模型名、候选排序和损失，只保留样本 ID 和评估维度。先冻结选择方案，再用 holdout 做一次最终报告。比较还要看 teacher-to-student match、长文本/多轮错误、过度拒绝、无依据流程建议、风格漂移和通用能力回归；match rate 不是唯一目标。

## 22.3 在固定前缀上运行全词表 logits 蒸馏

序列 KD 只教学生“完整回答是什么样”。全词表 logit KD 还给学生一个局部选择面：在每个目标位置，教师认为哪些词元可替代、概率相差多大。对 assistant-only mask 后的目标位置 (t)，设教师和学生在温度 (T) 下的分布为：

```math
p_T^T(v) = \operatorname{softmax}(z_T^t / T)_v, \qquad
p_S^T(v) = \operatorname{softmax}(z_S^t / T)_v.
```

本项目的第一版混合目标是：

```math
L = \alpha T^2 D_{KL}(p_T^T \Vert p_S^T)
  + (1-\alpha)\, CE(y_{human}, p_S),
```

其中 (y_{human}) 是已审核 response 数据里的人工 target，默认实验点 (T=2)、(α=0.9)。(T^2) 补偿温度缩放对梯度量级的影响；它不是“temperature 越大越好”的经验保证。CE 项仍可能让学生在教师分布之外保留人工 target 的硬监督。后续要在 dev 上比较不同 (T)、(α) 和是否混入 CE，而不能把默认值描述成项目最优点。

这是 teacher-forced offline KD：教师与学生都读取同一条人工审核对话和响应前缀，预测下一 token。causal shift 用 `logits[:, :-1]` 对齐 `labels[:, 1:]`；system/user prompt 和 padding label 设为 `-100`，只在 assistant target token 上算 KL/CE。此实现没有把 teacher/student 采样状态混在一起，也没有反向传播穿过采样；学生自己跑偏后的状态如何处理留给第23章。

### Tokenizer 和显存 preflight

脚本会在加载模型权重前执行 tokenizer preflight，比较：

- `get_vocab()` 的 token-to-ID 映射和词表大小；
- 两个模型 config 的输出 `vocab_size` 必须一致并覆盖 tokenizer 最大 token ID；config 输出维度不要求机械等于 tokenizer 映射的条目数，因为模型词表可能含对齐用的额外输出索引；
- fast tokenizer backend 的序列化 hash、chat template、special token map 与 `im_end` ID；
- 每条 train/dev 样本的 prompt 和完整序列 token IDs。

任一项不相同就报错。不能仅对齐词表大小后强行把教师第 17,000 列当成学生第 17,000 个 token，因为该列在两套 tokenizer 中可能含义不同。温度 softmax 前，训练器还会把 `get_vocab()` 未映射到任何 token ID 的输出列屏蔽，避免把保留/补齐输出位置当成普通词元概率来蒸馏。必要时从结构/tokenizer 兼容的模型版本重新选择教师，再固定 revision 并重新 preflight。两个 pinned 官方 config 都声明输出 `vocab_size=151936`；具体 tokenizer 映射与未映射列数量仍由本地脚本读取该 revision 后核对，不依据文件名推测。[3B 官方固定 config](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/config.json)；[0.5B 官方固定 config](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2/config.json)

全词表输出有直接成本。一次 batch 的单个 FP32 logits 张量约为 `batch × sequence × vocab × 4 bytes`；实际峰值还要加教师输出、学生输出、反向图、softmax/KL 临时张量、激活和优化器。脚本 preflight 会输出这个下界，不会伪称峰值。当前 trainer 仅支持单 GPU、默认 batch=1/max sequence=512，默认用 student LoRA 减少 optimizer 状态；若仍 OOM，先缩短序列或换小教师，不要静默截断已审核对话。

安装训练依赖时，PyTorch wheel 根据目标机器 CUDA 单独安装：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-distillation.txt

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_offline_logit_distillation.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-logit-kd-preflight-v1 \
  --method lora \
  --preflight-only

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_offline_logit_distillation.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-logit-kd-lora-v1 \
  --method lora \
  --temperature 2.0 \
  --distill-weight 0.9 \
  --learning-rate 2e-5 \
  --batch-size 1 \
  --gradient-accumulation-steps 1 \
  --max-seq-length 512 \
  --max-steps 200
```

Preflight and training must use separate empty output directories because each writes its own immutable report. The run report records student adapter/checkpoint, teacher and student revisions, input manifest, KL and hard-target CE, token count, dev token losses, elapsed time and CUDA peak allocation/reservation. It intentionally sets `behavior_score` to null. For comparable behavior evaluation, use the saved adapter with the SFT runner's `--eval-only --eval-split dev`, save its prediction JSONL, and review predictions with the same blind rubric as sequence KD. The checkpoint is an experiment candidate until that evaluation and error analysis are complete.

## 22.4 把第18章候选筛选改接到独立教师

拒绝采样蒸馏把序列示范前多加一层候选质量门：同一 prompt 生成 K 个答案，先用已校准 judge/规则形成候选选择，再由人工对选中回答作绝对审核；若全未过门，可以 abstain。Llama 2 技术报告描述过较大模型生成多份答案、Reward Model 排序、选择高分答案，再用于较小模型训练的 rejection-sampling distillation；该报告是一个公开配方案例，不代表本项目的客服选择器或数据已经验证。[Touvron 等，Llama 2 技术报告 §3.2.3](https://arxiv.org/abs/2307.09288)

候选池继续走第18章的分数校准、selection 方案、候选评分、筛选和人工 absolute target 审核。差异只在生成源显式设为教师模型；新增的 `--candidate-role teacher` 要求 train split、拒绝加载学生 response-SFT adapter，并将 `candidate_role`、教师 model/revision 写进候选和最终 rejection manifest：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_best_of_n_candidates.py \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --split train \
  --output-dir /tmp/book25-teacher-rejection-pool-v1 \
  --candidate-count 8 \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --model-revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --candidate-role teacher \
  --seed 25023 \
  --temperature 0.8 \
  --top-p 0.9 \
  --max-new-tokens 192 \
  --max-input-tokens 2048
```

其余评分授权、selection approval、候选筛选、blind human review 和 train-only export，按[第18章的 train pool 操作链](old_18-拒绝采样与候选筛选.md)执行，所有目录换成 `book25-teacher-rejection-pool-v1` 这条教师 pool。教师得分只是筛选信号，最后训练目标必须通过项目合同的人审；reject 与 abstain 都保留计数。导出的 `rejection_sampling` manifest 把候选角色和教师版本写清楚，避免和第18章当前策略自采样池混淆。

两个“拒绝采样”场景不要合并成一个不分来源的结果：第18章从当前 response-SFT policy 取样，主要考察当前模型候选质量和 best-of-N 的筛选收益；这里从 3B 独立教师取样，考察能否把外部较强模型的可接受输出迁移到 0.5B 学生。应单独比较 K、候选重复率、评分拒绝/abstain 比例、审核改写率、family 覆盖、训练成本和 student dev 结果。自动 judge 和 reward model 可能继承生成模型偏好，不能单独充当标准答案。

## 22.5 用同一评估看能力迁移，也看错误继承

| 对照 | Train target / loss | 必须观察的改进问题 |
| --- | --- | --- |
| Base 0.5B | 无新增训练 | 原模型在项目 rubric 上的错误底线 |
| Human response SFT | 人工审核的完整 assistant target，hard CE | 学生能否学会任务/行为合同；作为教师示范的参照 |
| Teacher sequence KD | 人审后的教师完整答案，hard CE | 教师是否补足能力；学生是否模仿教师错答、长度和拒答习惯 |
| Offline logit KD | 温度化全词表 KL + hard target CE | token-level 软信息是否优于文本模仿；温度、mask、tokenizer 和显存成本 |
| Teacher rejection-SFT | K 个教师候选经筛选和人审后的 target | 筛选是否提高可用率；是否丢失难例/小语种/安全覆盖 |

每个预测文件至少保留 `sample_id`、`challenge_family_id` 的私有映射、prompt、prediction、模型 revision 和 generation config。给 reviewer 的盲化视图不显示模型名、分支和评分。用同一 rubrics 统计维度通过率、严重错误率、过度拒绝、拒绝正确性、未知处理、人设一致性和多语种切片；报告每 family 计数与分母，不把 12 个模板样本写成统计稳定的上线证明。训练前后还要跑通用能力回归集，确认窄任务提升是否以其他能力遗忘为代价。Llama 2 报告也明确讨论过蒸馏后特定写作能力的遗忘，因此应把回归检查放在本项目里实测，而非推测。[Llama 2 技术报告 §3.2.3](https://llama-2.ai/wp-content/uploads/2023/08/Llama-2-Open-Foundation-and-Fine-Tuned-Chat-Models.pdf)

教师序列、logit 和 rejection 三条路径都可能因为教师本身的幻觉、偏置、覆盖盲点或学生容量不够而失败。观察到全词表 KL 下降、teacher match 上升或训练 loss 下降，都不能推出垂域行为更好。若同一家庭里人工 SFT 已接近满分，应扩充经审核的同项目挑战题，让新样本引出明确差异，例如教师引用错误版本规则、多轮状态遗漏、混合中英文的实体/时间、引用文本里的提示注入、拒答太宽或不肯报告未知。新造样本是项目学习素材，必须单独标记 synthetic、注明为何有挑战点、经合同审核后才能进入相应 split。

## 22.6 当前交付状态与下次按证据调整

| 交付项 | 当前状态 |
| --- | --- |
| 3B teacher / 0.5B student 固定 revision | 已固定；权重尚未在本轮下载/加载 |
| 教师单候选/多候选生成与角色血缘 | 候选生成器支持 `candidate_role=teacher`；训练 prompts 尚未批准、未运行 |
| Response KD 审核/导出 | `prepare_teacher_distillation.py` 已写；未运行，尚无 teacher review |
| 全词表 KL 训练 | `train_offline_logit_distillation.py` 已写；tokenizer/runtime、显存、loss 和 checkpoint 均待用户容器实跑 |
| 教师 rejection-SFT | 可复用第18章候选打分和人工批准链，manifest 保留 teacher 来源；未生成候选、未审批、未训练 |
| 比较与晋级 | 没有指标和晋级决定；所有分支留在 pending |

后续交接从第9章已审核 response 数据集开始：先对教师单候选池做 generation/review/export，训练 sequence KD；另跑 logit preflight，确认 tokenizer 完全对齐再小步训练；最后走独立 teacher K-candidate rejection pool。回传 `generation-manifest.json`、review/export manifest、preflight/run report、dev 预测、blind rubric 结果、错误样本、显存和耗时后，再决定三个分支谁继续、是否调整温度/alpha/K、是否要补数据或将目录拆成新章。当前章纲只记录眼前的工作假设，后续项目证据可以直接改写它。

## 参考资料

- Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015。
- Agarwal et al., [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5be69a584901a26c521c2b51e40a4c20-Abstract-Conference.html), ICLR 2024。
- Touvron et al., [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288), §3.2.3。
- Qwen, [Qwen2.5-3B-Instruct pinned repository](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1) and [Qwen2.5-0.5B-Instruct pinned repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2)。
