# 第二十三章：让学生在自己的输出上接受教师反馈

第22章把已审核的固定回答作为教师示范，回答质量和输入都可以先审后训。它有一个实际盲区：学生上线时会自己生成前缀，可能走到示范中没有出现的错误状态。本章把项目输入保持不变，让学生先按当前策略作答，再让教师在学生真正走过的前缀上给 token 分布反馈。每个优化更新后都重新采样，因此下一轮教师看到的是更新后的学生行为。

本章从单教师 on-policy GKD 扩到 MiniLLM 序列级 reverse-KL，再处理挑战族教师路由和多教师蒸馏。它们是不同目标，不以“reverse KL”这个共同名词合并覆盖；token 损失下降也不证明客服动作正确、安全或符合服务边界。项目训练数据仍限于人工批准的合成训练 split；dev 用于统一行为评估，holdout 只能在方案冻结后使用。

## 23.1 固定示范没有覆盖学生自己的错误

想象一条已审核的合成客服任务：客户说优惠码失效，模型应核实适用条件，不该直接承诺补偿。第22章的离线蒸馏会把教师或人工审核过的最终回复作为固定目标，比较的是教师和学生在同一条干净对话前缀上的输出。如果 0.5B 学生先生成“我已经为你退还差价”，教师示范里没有这个错误前缀，离线训练就没有直接展示如何从该状态纠正。

On-policy 蒸馏把当前学生生成的回复放回训练环路。工程上的一个更新可以按这条链理解：

1. 从人工批准的 train prompt 抽一条，不读取该行末尾的人工作答作为输入。
2. 学生按采样配置生成回复，保留生成 token 和停止情况。
3. 教师和学生都读取同一 prompt 与学生生成的前缀，在每个学生 completion token 位置输出词表分布。
4. 只对 completion token 的分布差异计算损失，并只更新学生参数。
5. 更新完成后，重新从当前学生采样下一条回复。

教师因此能看到学生真实生成的拒绝过度、承诺过头、遗漏核实或格式跑偏等状态。教师也可能在陌生前缀上犯错；on-policy 只改变了教师看到的状态来源，不会自动让教师变成正确标签。

本章把术语限定为“本轮优化开始前由当前学生生成的 completion”。一个更新内若使用梯度累积，累积的多个 completion 都来自同一组尚未更新的参数；参数更新后才换成新策略。每个 microbatch 都会重新生成，不从旧候选池反复抽固定回答。该训练环路比第22章的固定前缀计算更慢，但避免把一批初始 rollout 用许多轮之后仍称作当前策略数据。

## 23.2 先固定 prompt、rollout 与词表合同

代码入口是 [`train_onpolicy_gkd.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py)。它复用第9章的审核数据合同：输入必须是 `eligible=true`、`synthetic_only=true` 的响应 SFT 数据集；train prompt 来自已批准 train split，保留 source manifest、行 ID、挑战族和源条目 hash。训练程序从每行 `messages[:-1]` 构造 prompt，不把已审核的末尾 assistant target 拼进 rollout。实际训练前若 response 样本仍待审核，程序会拒绝输入。

对话过长时，程序不静默截去 system 或早期轮次，而是跳过并在 preflight 中列出样本 ID 和计数。该数据损失必须结合挑战族看：如果长上下文样本集中在安全或政策类，先缩短明确的 `--max-new-tokens`、提高经过资源评估的 `--max-seq-length`，或重新设计输入协议；不能只看剩余训练条数就认定覆盖充分。

学生与教师必须在词表 token-to-ID、fast tokenizer backend、chat template、special tokens 和输出维度上兼容。训练脚本会在加载权重前核对 tokenizer/config，并屏蔽 tokenizer 中没有 token ID 映射的模型输出列。全词表 KL 的第 17,000 列只有在师生都表示同一个 token 时才可比较；词表大小相等本身不够。若不兼容，停止 full-vocabulary KD，改选兼容的学生/教师，或在另一条序列级蒸馏分支中比较文本。

rollout 采样温度和 KL 温度分开配置。采样温度决定学生更常走哪些前缀；KL 温度决定在每个已访问前缀上怎样比较完整分布。默认 rollout `temperature=0.8, top_k=50, top_p=0.95`、KL `T=1` 只是可复现起点，不是客服任务的最优点；`--rollout-top-k` 可显式改变采样截断，MOPD 分支则要求 `top_k=0`。stop token 显式包含 Qwen chat template 的 `<|im_end|>`；触及长度上限的 completion 会被记录为未自然停止，而不是和正常收束混为一类。

## 23.3 让教师分布直接纠正学生 rollout

令项目 prompt 为 $x$，学生按当前策略生成 $y=(y_1,\ldots,y_T)$。在位置 $t$，教师和学生都以完全相同的 $x,y_{1:t-1}$ 为条件，输出温度为 $\tau$ 的分布 $p_T^{(\tau)}$ 和 $p_S^{(\tau)}$。本章默认的 forward KL 目标为：

```math
\mathcal{L}_{\mathrm{GKD}}
=\frac{\tau^2}{\sum_t m_t}
\sum_t m_t\,D_{\mathrm{KL}}\!\left(
p_T^{(\tau)}(\cdot\mid x,y_{1:t-1})
\middle\|
p_S^{(\tau)}(\cdot\mid x,y_{1:t-1})
\right),
```

其中 $m_t$ 只在学生实际生成的 assistant completion token 位置取 1；prompt、padding 不参加损失。学生采样是离散动作，训练没有对“抽样操作”反向传播；梯度从学生在已生成前缀上的 logits 回到可训练参数。forward KL 鼓励学生覆盖教师分布给出的合理选择，但也会把教师分布中的低质量概率质量一并纳入目标。$\tau^2$ 是常见温度梯度尺度补偿，不代表温度越高效果越好。

实现时还要守住这个平均口径。一次 optimizer update 若累积了多条 completion，长度可能不同；本项目选择让窗口内每个有效 completion token 权重相同。代码先对每条 rollout 求 token mean，再乘回该条实际生成 token 数累积梯度，最后除以该 update 的实际生成 token 总数，并在梯度裁剪前归一化。这样长短回答不会各自只占一票。若直接把每个 microbatch 的 token mean 除以累积步数，结果会变成“每条回答等权”，与这里写的 token mean 不一致。默认累积步数为 1 时，两种口径相同。

分母必须对应参与损失的实际生成 token。Hugging Face TRL 在 2026-11-03 合并的 GKD 修复记录了一种相邻工程错误：on-policy/sequence-KD 替换了原始人工答案后，loss 仍按被丢弃答案的 token 数归一化；修复改为根据生成 completion 统计有效 token。[修复 PR #7925](https://github.com/huggingface/trl/pull/7925) 支持“监督目标改变时，分母也要匹配实际 loss mask”这一实现检查。本项目没有使用 TRL，也不依赖该 PR 的实现。

采样时模型处于 eval 模式，学生 logit 评分时仍需梯度和 gradient checkpointing，因此实现临时关闭 dropout 概率、保留训练图，再于计算后恢复；否则用于生成的策略和用于计算 KL 的学生分布会因 dropout 不同而错位。

用两个候选 token 看一次局部纠正。假设学生已经说出错误的退款承诺，接下来在“继续承诺”和“停下核实”两个玩具候选上的分布为 $p_T=(0.1,0.9)$、$p_S=(0.6,0.4)$，且本例 $\tau=1$。该位置的 forward KL 是 $0.1\ln(0.1/0.6)+0.9\ln(0.9/0.4)\approx0.551$。梯度会让学生在这个前缀下更接近教师的分布；这并不证明“停下核实”符合真实客服政策，仍要由项目合同、审核数据和 dev 行为评估判断教师是否给对了方向。这里的两个候选只是解释计算的玩具分布，不是模型实测输出。

GKD 研究将固定数据 KD、学生 on-policy KD 和混合采样作为同一框架中的不同设置，并实验 forward KL、reverse KL 与 Jensen–Shannon divergence；论文给出的结果支持“数据分布与 divergence 都要按任务比较”，不支持某个方向对所有任务胜出。[GKD 原始 ICLR 论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/5be69a584901a26c521c2b51e40a4c20-Paper-Conference.pdf)

脚本可通过 `--divergence` 分别运行 `forward_kl`、`reverse_kl` 或 `jsd`。Reverse KL 更强调学生当前分布会采到的高概率区域；JSD 对两侧分布对称。每种设置需从相同的学生初始化、train prompt 范围和评估协议开始，分别建空输出目录。教师 entropy 只做训练诊断，不代表教师答对；脚本不会据此悄悄筛掉困难 token。

本项目训练目标没有人工硬标签 CE 项。它与第22章的 `teacher KL + human target CE` 不同：这里训练信号是教师在学生前缀上的分布，若希望保留已审核目标的锚定作用，应单独设计混合损失分支并用 dev 评估，而不能把 offline 配方默认塞进 on-policy 目标。第22章的 response KD、固定前缀 logit KD、拒绝采样 SFT 和本章 on-policy 更新应保持独立实验记录。

### 目标容器运行

先准备目标容器里的 PyTorch CUDA wheel，然后安装第22章已锁定的依赖；不需要在本地开发环境下载模型权重。预检只读数据 manifest、tokenizer 和模型配置，不载入模型权重，并记录 Python/PyTorch/Transformers/Accelerate 版本、CUDA runtime、可见卡型/能力/显存和 `CUDA_VISIBLE_DEVICES`。训练需要当前 Python 进程看到一张 CUDA 卡；无 CUDA 时，训练命令会在加载训练样本或权重前失败，避免静默转到 CPU。`--preflight-only` 可在 CPU 上运行并报告 CUDA 不可见。请为 preflight 和真实训练分别使用新的空目录：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-distillation.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-gkd-preflight-v1 \
  --max-train-prompts 256 \
  --max-steps 100 \
  --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-gkd-forward-v1 \
  --method lora \
  --divergence forward_kl \
  --max-train-prompts 256 \
  --max-steps 100 \
  --max-new-tokens 64 \
  --max-seq-length 512 \
  --gradient-accumulation-steps 1 \
  --route-block-updates 4
```

脚本为单 GPU 实现；若容器同时暴露多张卡，先用 `CUDA_VISIBLE_DEVICES=0` 选择一张卡，按机器实际编号调整。若第9章已产生获准的学生 SFT adapter，可在同一 base model 上增加 `--student-adapter /path/to/approved-sft-adapter`，让本轮 LoRA 从该 adapter 延续；脚本会核对 adapter 的 `adapter_run_config.json` 与 base revision。离线 KD 与 on-policy GKD 的对照必须使用相同的初始 adapter 或同一 base revision。若不传 adapter，脚本从固定的 Qwen2.5-0.5B-Instruct 开始。目标机可用显存、训练时长和 Transformers/PEFT 运行兼容性仍待用户容器核验；preflight 报告的是单个 FP32 logits 张量字节下界，不是显存峰值预测。

Reverse KL 与 JSD 各用独立目录重复相同设置。不要把 `--max-steps 100` 自动当成合理预算；先根据目标容器的显存、每次 rollout 时间和失败恢复成本决定短 run，再增加步数。程序每个优化更新执行一次或多次“学生生成 + 教师评分”，落盘 `preflight-report.json`、逐条 `onpolicy-rollouts.jsonl`、学生 adapter/checkpoint 和 `run-report.json`。rollout JSONL 含模型回复和 token ID，只能放在 Git 仓库之外并按本地样本治理规则保留。

## 23.4 MiniLLM：把教师偏好信号传播到整段学生回答

GKD 的 `reverse_kl` 仍然是在学生已经走到的每个前缀上，直接比较下一 token 的完整词表分布。MiniLLM 要解决的是另一层问题：某个前缀上采到的 token 会改变后续状态，后面若干 token 相对教师的好坏也应影响前面动作的梯度。它把目标设为学生回答分布对教师回答分布的 sequence-level reverse KL，并用 policy-gradient return 把后续 token 的 teacher/student log-probability 差传回前面位置。[MiniLLM 原论文](https://arxiv.org/html/2306.08543)

本项目的实现把每次更新分成两项。第一项在学生生成经过的前缀上，对全词表精确计算局部 `KL(student || teacher)`；第二项把当前 token 之后的 `log p_teacher - log p_student` 做 future return，再乘学生所选 token 的策略梯度。它不是“GKD reverse KL 换个名字”：GKD 没有这条跨后续 token 的信用分配路径。单步分解降低了只靠整句采样估计的方差，但不会消除 prompt/轨迹分布有限、教师错误或学生模式坍缩的风险。

实际看代码时追这两个量即可：

~~~math
r_t=\log p_T(y_t\mid x,y_{<t})-\log q_S(y_t\mid x,y_{<t}),
\qquad
\bar R_{t+1}=\frac{1}{T-t-1}\sum_{u=t+1}^{T} r_u.
~~~

每个 sampled prefix 上的全词表 `KL(q_S || p_T)` 给出单步梯度；$\bar R_{t+1}$ 给出未来 token 的信用信号，再乘 clipped policy ratio 更新学生。最后一个 token 没有后续 return。这里的 reward 是教师/学生概率比，不是客服正确率或安全 reward；需用行为评估判断它有没有导向有用回答。

MiniLLM 还用 $\tilde p=\alpha p_T+(1-\alpha)p_S$ 逐 token 混合教师与学生采样。本地 runner 默认沿论文实验取 $\alpha=0.2$，并用局部 $p_S(y_t)/\tilde p(y_t)$ 作为低方差重要性权重近似；论文的完整前缀乘积权重方差较高，文中也说明采用逐 token 近似。future return 默认按剩余 token 数做长度归一化，并对策略比率使用 0.2 clip。若要隔离 teacher-mix 的作用，另以 `--minillm-teacher-mix-alpha 0` 跑学生纯 on-policy 对照。论文中 $\alpha=0.2$ 是其数据和模型设置，不代表客服任务调参结果。

代码在 [`train_onpolicy_gkd.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py) 的 `minillm_sequence_rkl` 分支。为保证生成策略与训练分布一致，该分支强制 rollout temperature=1、top-k=0、top-p=1，teacher/student loss temperature=1。教师混合 rollout 逐 token 对完整前缀做学生和教师两次 forward，不使用 KV cache，因此速度可能明显慢于 GKD 的 `generate()`；运行报告会记录生成时间和显存峰值。该分支采用项目 response-SFT adapter 作学生起点，不加原论文可选的额外预训练语料 LM loss，也不做多 inner epoch replay。报告里的 `loss` 是用于产生梯度的 surrogate，可能为负；`single_step_reverse_kl` 是访问前缀上的局部平均 KL，二者都不是精确测得的整段序列 KL。

旧 TRL `MiniLLMTrainer` 位于实验 API 中，TRL 后续移除了该 trainer；移除说明列出旧实现曾出现绝对位置折扣和 padding 泄漏问题。Microsoft LMOps 的参考实现依赖修改过的 Transformers，仓库现已归档。本项目保持依赖栈与其他单卡蒸馏 runner 一致，按论文目标写本地实现，不假设旧接口仍可用。[TRL 移除记录](https://github.com/huggingface/trl/pull/7500)、[LMOps MiniLLM README](https://github.com/microsoft/LMOps/blob/main/minillm/README.md)。课程讲义也把 MiniLLM 的教学重点放在单步分解、teacher-mixed sampling 和长度归一化，便于读者按组件看训练行为变化。[EPFL Training LLMs 课程讲义，第54页](https://www.epfl.ch/labs/lions/wp-content/uploads/2025/04/ee-628-Lecture_03_Data-Mixtures.pdf#page=54)

只有获批的响应型 SFT train split 和其对应的学生 LoRA checkpoint 准备好后，才可执行。当前待审样本不是 MiniLLM 训练数据；将 `--student-adapter` 替换为已批准 SFT 训练产出的 adapter 路径，并为 preflight、$\alpha=0.2$、$\alpha=0$ 各用新目录：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-minillm-preflight-a02-v1 \
  --student-adapter /path/to/approved-response-sft-adapter \
  --method lora \
  --distillation-objective minillm_sequence_rkl \
  --temperature 1 \
  --rollout-temperature 1 \
  --rollout-top-k 0 \
  --top-p 1 \
  --minillm-teacher-mix-alpha 0.2 \
  --minillm-ratio-clip 0.2 \
  --max-train-prompts 32 \
  --max-steps 16 \
  --max-new-tokens 32 \
  --max-seq-length 512 \
  --learning-rate 1e-5 \
  --seed 25023 \
  --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-minillm-a02-v1 \
  --student-adapter /path/to/approved-response-sft-adapter \
  --method lora \
  --distillation-objective minillm_sequence_rkl \
  --temperature 1 \
  --rollout-temperature 1 \
  --rollout-top-k 0 \
  --top-p 1 \
  --minillm-teacher-mix-alpha 0.2 \
  --minillm-ratio-clip 0.2 \
  --max-train-prompts 32 \
  --max-steps 16 \
  --max-new-tokens 32 \
  --max-seq-length 512 \
  --learning-rate 1e-5 \
  --seed 25023 \
  --gradient-accumulation-steps 1

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-minillm-a00-v1 \
  --student-adapter /path/to/approved-response-sft-adapter \
  --method lora \
  --distillation-objective minillm_sequence_rkl \
  --temperature 1 \
  --rollout-temperature 1 \
  --rollout-top-k 0 \
  --top-p 1 \
  --minillm-teacher-mix-alpha 0 \
  --minillm-ratio-clip 0.2 \
  --max-train-prompts 32 \
  --max-steps 16 \
  --max-new-tokens 32 \
  --max-seq-length 512 \
  --learning-rate 1e-5 \
  --seed 25023 \
  --gradient-accumulation-steps 1

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-gkd-reverse-kl-matched-v1 \
  --student-adapter /path/to/approved-response-sft-adapter \
  --method lora \
  --distillation-objective gkd \
  --divergence reverse_kl \
  --temperature 1 \
  --rollout-temperature 1 \
  --rollout-top-k 0 \
  --top-p 1 \
  --max-train-prompts 32 \
  --max-steps 16 \
  --max-new-tokens 32 \
  --max-seq-length 512 \
  --learning-rate 1e-5 \
  --seed 25023 \
  --gradient-accumulation-steps 1
```

先按第一条命令做 preflight，并复制这组配置分别为 alpha=0 和 GKD reverse-KL，分别使用新 output-dir 与对应 objective/alpha；比较三条线之前不要跳过这些核验。确认 prompt 覆盖、过长样本族、tokenizer、CUDA 和 logits 内存下界后再短跑。MiniLLM 混合采样比 GKD 多一条教师前向路径，16 步只是接口 pilot，不是充分训练预算。以相同 SFT adapter、prompt IDs、seed、更新数、生成上限和 rubric 比较三支的全体 dev 行为、业务正确率、安全/拒答边界、长度分桶、自然停止率、重复片段、梯度范数、teacher calls、运行时间和 peak memory。人类盲评及失败样本复核优先于 surrogate loss。可单独再跑 `--minillm-no-length-normalization` 做长度偏差消融；不能同时改变 alpha、长度归一化、提示集和预算后把差异归因于 MiniLLM。

## 23.5 多教师 on-policy 蒸馏：把领域 RL 教师合到同一个学生

前面的 GKD 分支回答“一个教师怎样纠正学生自己的 rollout”。项目还可能有不同能力的 RL 分支：比如政策解释教师擅长边界判断，知识教师擅长版本与事实，安全教师擅长识别恶意请求。把这些专家依次继续训练到一个学生上，后训练信号容易互相覆盖；把它们的权重直接平均，也不保证保留每个领域能力。

论文 **Multi-Teacher On-Policy Distillation（多教师 on-policy 蒸馏，arXiv:2606.30406）** 的路线分三阶段：先得到覆盖目标能力的共同 SFT 起点；每个领域从这份相同 SFT 起点独立做 RL，得到领域教师；学生再次从同一 SFT 起点初始化，在多领域 prompt 上生成自己的回答，再按每条 prompt 的领域把 rollout 交给对应冻结教师打分。论文用学生/领域教师的逐 token reverse KL 做目标，并给出 policy-gradient 与校正 top-k 两种实现。[论文原文](https://arxiv.org/html/2606.30406v1)

本项目把第九章响应型 SFT adapter 当作共同起点，把第十四章 PPO-RLHF 当作领域 RL 教师的生成入口。每个 PPO run 只接收一个已审核领域的 prompt pool；所有教师使用相同的 SFT adapter、底座、revision 和 tokenizer，但独立运行 PPO。教师训练的数据范围、RM、人审准入和 pilot 状态仍分别留在各自 run manifest。MOPD runner 会校验每个教师的 lineage 和 artifact hash、挑战族分工，以及学生 SFT adapter 与所有教师的 `source_sft_checkpoint_sha256` 完全相同。校验只能证明工件血缘一致，不能证明 RM、教师回复或领域划分正确。

### 领域教师准备：同一 SFT 起点、分开的 PPO 训练池

先从第十三章获准的偏好 train split 按挑战族筛出领域 prompt。每个领域使用一个独立输出目录；本项目的合成 pilot 示例必须显式 `--allow-pilot`，其训练结果保持不可晋级：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_ppo_prompt_pool.py \
  --train-data /tmp/book25-reward-data-05b-v01/train.jsonl \
  --dataset-manifest /tmp/book25-reward-data-05b-v01/reward-dataset-manifest.json \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --challenge-families 'REPLACE_WITH_APPROVED_POLICY_FAMILY_IDS' \
  --allow-pilot \
  --output-dir /tmp/book25-ppo-prompts-policy-v1
```

对知识、安全等其他领域重复准备 prompt pool，并把 `--challenge-families` 与输出目录换成各自的人审 family。每位教师都从同一个响应型 SFT adapter 和同一 base/revision 启动 PPO；下面沿用第十四章的 RM/audit 路径示例，替换成真实工件后逐领域运行：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_ppo_rlhf.py \
  --prompts /tmp/book25-ppo-prompts-policy-v1/train-prompts.jsonl \
  --prompt-manifest /tmp/book25-ppo-prompts-policy-v1/ppo-prompt-pool-manifest.json \
  --reward-model-dir /tmp/book25-rm-05b-lora-v01/final \
  --reward-run-manifest /tmp/book25-rm-05b-lora-v01/run-manifest.json \
  --reward-audit /tmp/book25-rm-05b-frozen-holdout-audit-v03.json \
  --policy-origin project_sft \
  --policy-model-id Qwen/Qwen2.5-0.5B-Instruct \
  --policy-model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --policy-report /tmp/book25-response-sft-lora-v1/run-report.json \
  --policy-adapter-dir /tmp/book25-response-sft-lora-v1/final_model \
  --allow-pilot \
  --total-episodes 8 --batch-size 2 --response-length 128 \
  --learning-rate 0.00001 --kl-coef 0.05 \
  --output-dir /tmp/book25-ppo-policy-v1
```

同一用户环境的一张卡上逐个生成教师，记录每次 RL 的来源、配置、错误与耗时；这些小模型顺序运行不等于论文的异步多服务基础设施。PPO 完成后，`final_policy/model_lineage.json` 和相邻 `run-manifest.json` 绑定来源 SFT adapter、run report、prompt hash 与训练 family。pilot 教师可以用于练习方法和发现流程问题，但不能据此做晋级或业务安全结论。

### 用学生自身 rollout 跑两种 MOPD 目标

MOPD 的 sampled-token policy-gradient 分支只用学生实际采到的 token。教师与学生对该 token 的 log probability 差作为停止梯度的 advantage，按 $A_{\max}$ 双边截断；每条回答先按自身 token 数取平均，再在本次 optimizer update 内按 rollout 数平均：

```math
\hat A_t=\mathrm{clip}\!\left(\mathrm{sg}\left[\log\pi_T(y_t\mid x,y_{1:t-1})-\log\pi_S(y_t\mid x,y_{1:t-1})\right],-A_{\max},A_{\max}\right),
\qquad
\mathcal{L}_{\mathrm{PG}}=-\frac{1}{|y|}\sum_t\hat A_t\log\pi_S(y_t\mid x,y_{1:t-1}).
```

它只需对教师/学生在已采样 token 上取 log probability，信号较稀疏，计算和传输都可以比完整词表分布更轻；优势截断用于限制单 token 的梯度信号，不会修复错误的教师或偏置的奖励。论文用 $A_{\max}=5$ 作为其设置，本项目以此为可调起点，不将其当作客服任务的默认最优值。

top-k 分支利用教师排名最高的 token；概率仍由完整词表 logits 归一化，截取 top-k 后不能再重新归一化。校正项 $-p_S+p_T$ 使截断后的广义 KL 在 top-k token 上以师生概率相等为最小值：

```math
\mathcal{L}_{\mathrm{TopK}}=\frac{1}{|y|}\sum_t\sum_{v\in\mathrm{TopK}(\pi_T)}\left[p_S(v)\log\frac{p_S(v)}{p_T(v)}-p_S(v)+p_T(v)\right].
```

论文分析用 $k=64$；本地 runner 默认也是 64，并用 `--mopd-top-k` 暴露该选择。top-k 减少教师分布的选中 token 数，但本地实现仍要物化教师和学生的完整 logits 来计算归一化，因此不承诺达到论文的 teacher-prefill payload 或异步服务吞吐收益。[MOPD 方法与两种实现](https://arxiv.org/html/2606.30406v1#S3)

把两种目标放进一次训练更新，可以看清教师和学生各自做什么。教师不替学生写一份答案；学生先按当前策略生成回复，教师再在这条回复经过的每个前缀上给分布反馈。以下是伪代码，只显示训练步骤；其中函数名用于解释流程，不是项目 runner API。所有 rollout 都在 optimizer 更新前使用同一份学生参数，更新结束后才由新参数生成下一批回复：

```python
student = load_trainable_adapter(shared_sft_checkpoint)
teachers = load_frozen_domain_ppo_adapters(shared_sft_checkpoint)

for prompt_batch in approved_train_batches:
    rollout_losses = []
    for prompt in prompt_batch:
        domain = route(prompt.challenge_family_id)
        completion = student.sample(
            prompt, temperature=1, top_k=0, top_p=1
        )
        teacher_scores = teachers[domain].prefill(prompt, completion)
        if objective == "mopd_policy_gradient":
            loss = sampled_token_pg(student, teacher_scores, completion, clip=5)
        else:
            loss = corrected_teacher_topk_kl(
                student, teacher_scores, completion, top_k=64,
                probabilities_from_full_vocabulary=True
            )
        rollout_losses.append(token_mean(loss))
    optimizer_step(student, mean_over_trajectories(rollout_losses))
```

这是本项目单卡同步 runner 的控制流示意，不是异步服务伪代码：同一时刻只把当前路由的教师放到设备上，加载与评分时间会串行计入运行成本。实际脚本用梯度累积实现最后一行的轨迹均值；GKD 则按更新内实际生成 token 数归一化，两种平均口径不能混作一个配置。

用一个**教学用的单 token**检查 policy-gradient 分支。假设客服 prompt 是“这笔退款今天一定到账吗？”，学生到达前缀“我先”后，采样到一个抽象 token $v$，它在这个玩具例子里表示“核实”方向。教师和学生对同一个已采样 token、同一个前缀的概率分别为 $p_T(v)=0.50$ 与 $p_S(v)=0.10$。于是 advantage 为 $\ln(0.50/0.10)=\ln 5\approx1.609$，低于示例截断值 $A_{\max}=5$，本次不触发 clip；该位置 loss 为 $-1.609\ln(0.10)\approx3.706$。正 advantage 会让更新提高学生对这个已采样 token 的概率；如果教师给它的概率低于学生，差值变负，更新方向就会压低该 token 的概率。这里的数值只是单位置演算，不是模型输出或训练结果；真实实现对整条 completion 的每个有效 token 求均值。

再用三项**玩具词表**看 top-k 修正项。将“核实方向”“承诺退款方向”和其余质量记为 $v_1,v_2,v_3$，并设教师分布为 $(0.70,0.20,0.10)$、学生分布为 $(0.40,0.10,0.50)$。教师 top-2 是 $v_1,v_2$，逐项代入 corrected generalized-KL：

| token | 教师概率 $p_T$ | 学生概率 $p_S$ | 修正后贡献 |
| --- | ---: | ---: | ---: |
| $v_1$ | $0.70$ | $0.40$ | $0.40\ln(0.40/0.70)-0.40+0.70\approx0.0762$ |
| $v_2$ | $0.20$ | $0.10$ | $0.10\ln(0.10/0.20)-0.10+0.20\approx0.0307$ |
| **合计** |  |  | **$0.1068$** |

这项计算保留了 full-vocabulary softmax 下的原概率：教师 top-2 概率和为 $0.90$，学生 top-2 概率和只有 $0.50$。若先把两侧 top-2 各自重归一化，就会得到教师 $(0.7778,0.2222)$、学生 $(0.80,0.20)$，普通 reverse KL 约为 $0.00146$；它比较的是两个被截断后重新缩放的分布，已经丢掉“学生把 $0.50$ 概率质量放在 top-2 之外”的信号。因而较小的重归一化 loss 不代表更好的蒸馏目标。

准备 teacher route 文件，每个 `adapter_path` 指向相应 PPO run 的 `final_policy`；路由 key 必须来自已批准训练数据里的真实 `challenge_family_id`：

```json
{
  "format": "book25-onpolicy-teacher-routes-v0.1",
  "default_teacher_id": null,
  "teachers": [
    {
      "teacher_id": "policy-rl",
      "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
      "revision": "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2",
      "adapter_path": "/tmp/book25-ppo-policy-v1/final_policy"
    },
    {
      "teacher_id": "safety-rl",
      "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
      "revision": "eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2",
      "adapter_path": "/tmp/book25-ppo-safety-v1/final_policy"
    }
  ],
  "family_routes": {
    "REPLACE_WITH_APPROVED_POLICY_FAMILY_ID": "policy-rl",
    "REPLACE_WITH_APPROVED_SAFETY_FAMILY_ID": "safety-rl"
  }
}
```

先做不加载权重的 preflight，再从第九章共同 SFT adapter 继续训练学生。MOPD 模式强制 `temperature=1`、rollout `temperature=1`、`top_k=0`、`top_p=1`，避免默认 top-k 把 student policy rollout 截断；锁定的 Transformers 5.27.0 仅在 `top_k` 非 `None` 且不为 `0` 时加入 top-k warper，[对应源码](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/generation/utils.py#L1543-L1546)。按每条 rollout 的领域路由教师。梯度累积按轨迹数而不是 token 数归一化，保持公式中的“每条回答先 token mean”口径。每个 objective 各自使用独立目录；正式训练可以复用仅含本 runner preflight report 的同一路径：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-mopd-pg-v1 \
  --student-model Qwen/Qwen2.5-0.5B-Instruct \
  --student-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --student-adapter /tmp/book25-response-sft-lora-v1/final_model \
  --teacher-routes /tmp/book25-mopd-teacher-routes-v1.json \
  --distillation-objective mopd_policy_gradient \
  --temperature 1 --rollout-temperature 1 --rollout-top-k 0 --top-p 1 \
  --max-train-prompts 0 --max-steps 100 --gradient-accumulation-steps 1 \
  --max-new-tokens 64 --max-seq-length 512 --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-mopd-topk-v1 \
  --student-model Qwen/Qwen2.5-0.5B-Instruct \
  --student-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --student-adapter /tmp/book25-response-sft-lora-v1/final_model \
  --teacher-routes /tmp/book25-mopd-teacher-routes-v1.json \
  --distillation-objective mopd_topk --mopd-top-k 64 \
  --temperature 1 --rollout-temperature 1 --rollout-top-k 0 --top-p 1 \
  --max-train-prompts 0 --max-steps 100 --gradient-accumulation-steps 1 \
  --max-new-tokens 64 --max-seq-length 512 --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-mopd-pg-v1 \
  --student-model Qwen/Qwen2.5-0.5B-Instruct \
  --student-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --student-adapter /tmp/book25-response-sft-lora-v1/final_model \
  --teacher-routes /tmp/book25-mopd-teacher-routes-v1.json \
  --distillation-objective mopd_policy_gradient \
  --temperature 1 --rollout-temperature 1 --rollout-top-k 0 --top-p 1 \
  --max-train-prompts 0 --max-steps 100 --gradient-accumulation-steps 1 \
  --max-new-tokens 64 --max-seq-length 512

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-mopd-topk-v1 \
  --student-model Qwen/Qwen2.5-0.5B-Instruct \
  --student-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --student-adapter /tmp/book25-response-sft-lora-v1/final_model \
  --teacher-routes /tmp/book25-mopd-teacher-routes-v1.json \
  --distillation-objective mopd_topk --mopd-top-k 64 \
  --temperature 1 --rollout-temperature 1 --rollout-top-k 0 --top-p 1 \
  --max-train-prompts 0 --max-steps 100 --gradient-accumulation-steps 1 \
  --max-new-tokens 64 --max-seq-length 512
```

preflight 可在 CPU 执行，但 tokenizer、model config、adapter 与 PPO lineage 文件必须已在目标机；正式训练要求单张 CUDA 卡。PG 与 top-k 各用自己的初始化副本和输出目录，不能复用对方的 checkpoint 或 optimizer。若教师来自相同 SFT adapter 但训练 prompt family 重叠，当前严格 preflight 会拒绝把它们称为 per-domain 教师，应回到数据池和 PPO 阶段重新划分；不要改 sidecar 让检查通过。

比较 policy-gradient 与 top-k 时固定 SFT 学生 adapter hash、教师 adapter hash、family 路由、采样种子、训练 prompt、步数和 LoRA 设置，检查每条 rollout 的 teacher ID、损失分布、teacher load time、student generation time、峰值显存以及每领域行为评测。还要对比原始 SFT 学生与每位 RL 教师：可报告逐领域行为指标及“从 SFT 到该领域教师提升中，学生追回了多少”的归一化比例；当教师未提升或分母太小时，标为不可比，不计算误导性的总分。论文报告的效果只属于其 Qwen3/MiMo 设置；作者关于 same-origin 稳定性、sample efficiency 及异步 teacher-prefill 开销的结论都不能替代本项目运行结果。[论文实验边界与 same-origin 分析](https://arxiv.org/html/2606.30406v1#S4)

缩写有歧义：第五册第17章还把另一项“Multi-Rollout On-Policy Distillation via Peer Successes and Failures”简称 MOPD。引用时写出完整名称或 arXiv ID；本章所说 MOPD 专指 **Multi-Teacher On-Policy Distillation**，不把两个方法混为一谈。

## 23.6 多教师：先路由，再问路由是否可信

当项目出现不同的错误簇，可以把独立的政策、知识或安全教师分别接到同一个学生上。脚本接受 `--teacher-routes /tmp/book25-teacher-routes.json`，将 `challenge_family_id` 映射到教师。教师可以是不同模型，也可以是同一基座上实际训练得到的独立 adapter；必须是不同权重身份并使用兼容 tokenizer。只给同一个 checkpoint 改 system prompt，不算多教师。每次训练只把被选中的一个教师放到设备上，路由切换时再释放并载入下一位，因此显存峰值较可控，但切换模型会增加加载时间。

一个路由文件的结构如下。模型路径和挑战族名称要替换成项目实际审核、训练出来的对象；下面是配置形状，不是仓库中已有的教师资产：

```json
{
  "format": "book25-onpolicy-teacher-routes-v0.1",
  "default_teacher_id": null,
  "teachers": [
    {
      "teacher_id": "policy-specialist",
      "model_id": "Qwen/Qwen2.5-3B-Instruct",
      "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
      "adapter_path": "/models/policy-specialist-adapter"
    },
    {
      "teacher_id": "safety-specialist",
      "model_id": "Qwen/Qwen2.5-3B-Instruct",
      "revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
      "adapter_path": "/models/safety-specialist-adapter"
    }
  ],
  "family_routes": {
    "REPLACE_WITH_APPROVED_POLICY_FAMILY_ID": "policy-specialist",
    "REPLACE_WITH_APPROVED_SAFETY_FAMILY_ID": "safety-specialist"
  }
}
```

启动时脚本核对各教师的 tokenizer/template/output 维度和 adapter base revision，拒绝重复权重身份，检查每个训练挑战族都有路由，并记录 route config、teacher adapter hash、每个教师被调用次数和 token divergence。`--route-block-updates` 控制连续多少个优化更新复用当前教师以减少反复载入；`--route-sampling proportional` 按路由样本量抽教师，`uniform` 则让路由均匀出现。小样本均衡和原始项目占比可能给出不同结果，报告要同时看各挑战族样本数与行为切片。

路由文件准备好之后，真实多教师 run 使用：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-gkd-routed-preflight-v1 \
  --teacher-routes /tmp/book25-teacher-routes.json \
  --max-train-prompts 256 \
  --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-gkd-routed-v1 \
  --teacher-routes /tmp/book25-teacher-routes.json \
  --divergence forward_kl \
  --max-train-prompts 256 \
  --max-steps 100 \
  --route-sampling proportional \
  --route-block-updates 8
```

挑战族路由是一条可运行的多教师基线，不是 per-sample 正确性仲裁。近期的 answer-verified MT-SDPO 工作也指出，领域匹配教师不保证逐样本正确，并把 verifier 用于判断哪些教师有资格提供反馈；其方案还包含多个 rollout、成功轨迹锚定和 EMA self-teacher，不能简化成“多配几个 teacher ID”。[MT-SDPO 原始研究](https://arxiv.org/abs/2609.02548) 当前项目脚本没有实现该论文完整算法，也没有客服答案 verifier 为每个教师做独立正确性判定。真正扩展到样本级仲裁前，需要先在客服流程任务上建立可审计的事实/动作 verifier，或人工审核 teacher-private candidate；还应保存教师分歧、拒绝提供反馈的理由及覆盖率。

## 23.7 评估的是学生行为与代价

损失低只能说明学生更接近教师分布。每个 GKD、MOPD policy-gradient 或 MOPD top-k checkpoint 都要通过相同的 dev prompt、停止参数和盲 rubric，报告结构可解析率、政策/知识正确性、过度承诺、拒答边界、帮助性、人设一致性、自然停止率和长输出比例；另外按挑战族与错误类型切分。不同目标的训练 loss 数值不一定可横向比较，主要模型选择依据仍是同一行为评估栈上的质量、安全和回归结果。

使用已有响应 SFT evaluator 对 LoRA adapter 生成 dev 预测：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-gkd-dev-eval-v1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora \
  --adapter-path /tmp/book25-gkd-forward-v1/adapter \
  --eval-only \
  --eval-split dev \
  --max-seq-length 512 \
  --max-new-tokens 64
```

如果已按第18章冻结选择规则、做完所有 dev 比较，再用同一候选做一次 holdout 终评；不要反复读 holdout 来选 divergence、温度或路由。与第22章离线序列蒸馏、logit KD 和拒绝采样分支比较时，报告共同初始化、prompt family、总 rollout tokens、教师调用/模型切换次数、wall time、GPU 峰值、学生行为指标、人工复核分歧和回退选择。若学生行为没有超过较便宜的 offline KD，或某个教师造成安全/政策回归，就保留失败 run 并丢弃该 checkpoint，不必让它进入下一阶段。

将上面的评估命令分别用于 PG 与 top-k 学生 adapter，并在相同 split 上评估共同 SFT adapter 和每位 PPO-RLHF 教师 adapter；每次使用新的输出目录，之后按 `challenge_family_id` 比较学生与对应领域教师。下面列出两个 MOPD 学生入口：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-mopd-pg-dev-eval-v1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora \
  --adapter-path /tmp/book25-mopd-pg-v1/adapter \
  --eval-only --eval-split dev --max-seq-length 512 --max-new-tokens 64

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-mopd-topk-dev-eval-v1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora \
  --adapter-path /tmp/book25-mopd-topk-v1/adapter \
  --eval-only --eval-split dev --max-seq-length 512 --max-new-tokens 64
```

当前脚本和正文提供 GKD 与两种 MOPD 小规模分支的工程入口，尚无 on-policy rollout、教师调用、RL 教师、蒸馏训练或行为评估实测结果。收到目标容器报告后，再根据数据准入、共同 SFT 血缘、教师领域划分、tokenizer、路由覆盖、teacher load/OOM 或 dev 错误判断本章是否需要拆章、插节、合并或重排；当前目录仍是工作地图。
