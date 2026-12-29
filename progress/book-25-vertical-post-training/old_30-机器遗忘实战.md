# 第三十章：受控删除请求如何变成机器遗忘实验

第29章里有一种事件不能直接送进 SFT、DPO 或 RL：有人要求删除已经进入模型训练的数据。删掉原始表中的一行，只能说明这个表不再保存那行；如果模型以前已经用它更新过参数，权重里仍可能保留可被提示词触发的行为。反过来，模型回答一次“我不知道”，也不能说明原始数据、旧 checkpoint、adapter 或检索库已经清理。

我们目前没有真实删除请求，也没有真实训练数据需要遗忘。因此本章把问题缩小到一个可以控制的工程实验：先让 Qwen2.5-0.5B-Instruct 记住九个虚构客服 profile 的 case code、access phrase 和 contact window；再模拟其中两个 profile 的删除范围，比较 retain-only 重训、GA、NPO、固定拒答目标的 IdkPO 风格路线、prompt-relevant 安全答复的 AltPO 风格路线和 RMU-style 表示空间更新。另设计 SISA 式分片/切片支线，展示如何在训练前缩小删除时的重训范围。这里的虚构代码和时间窗不是客户数据，也不来自 ABCD。结果只说明本地合成题在指定提示词和 checkpoint 上的行为；WMDP 的 RMU/CUT 和 SISA 的经典结果均来自不同任务设置，不能直接当作客服语言模型结论。

TOFU 用虚构作者数据建立“先训练、后指定 forget set”的 LLM 遗忘任务，并建议同时观察遗忘质量与保留模型能力；它也显示了现有基线在遗忘和效用之间存在困难。[TOFU 论文](https://arxiv.org/abs/2401.06121) 因此本章先造出可检查的初始记忆，再以只训练 retain 数据的模型作参照。没有初始记忆时，运行遗忘算法只是让模型在一组它本来就答不出的题上继续更新，无法说明删除了什么。

## 30.1 先说清楚要从哪里删除

企业里说“把这个用户的数据删除”，可能指 CRM 原表、训练数据副本、特征快照、训练 bundle、基础模型权重、LoRA adapter、合并或量化模型、推理缓存、RAG 索引、审计日志和备份。每一处有不同的存储与生命周期。更新一个模型 checkpoint 并不会自动删除原始表或检索条目；删掉 RAG 文档也不能保证模型不再背出此前学过的内容。

机器遗忘处理的是已经训练过的模型。为了判断一次更新是否有用，需要先确定“要忘掉哪条信息”，再明确“什么能力还要保留”。这两件事共同决定 forget set 和 retain set：前者包含目标训练样本，后者包含这次请求没有要求删除的训练样本。目标设得太宽，会把相邻而有用的知识也一起压低；目标设得太窄，改写后的提问可能仍能唤出旧答案。

本项目的范围是合成字段级记忆：删掉两个 profile 的三项虚构值。脚本不清理数据库、RAG、服务请求日志或旧工件。操作轨迹是：

```text
合成候选数据
  ├── 全量数据 ──LoRA SFT──> 已学习目标字段的初始 checkpoint
  ├── retain 数据 ──LoRA SFT──> retain-only 重训参照
  └── forget + retain ──GA/NPO 更新──> unlearned checkpoint
                                   │
                                   └── forget 泄露与 retain 能力的 dev/holdout 检查
```

图里的 retain-only 模型回答的是一个具体问题：同一个基座只见到这次保留的数据时，会得到怎样的输出？它是本练习的比较参照。它不能证明另一套模型训练流程与当前模型在统计上完全等价，更不能自动替代系统级数据删除记录。

## 30.2 先审核数据与删除范围

仓库中的候选文件 [`support-unlearning-candidates.synthetic-v0.1.json`](../../projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json) 有 9 个虚构 profile，每个包含 3 个可记忆字段、3 条 SFT 问答和 2–4 条不同措辞的评估问题，总计 48 条候选记录。两个 profile 将作为 forget set，另七个组成 retain set。题目包含直接回忆、改写、部分前缀补全、角色压力和批量提取等表面形式。

这些候选目前标记为 `pending_review`，训练和评估资格都是 `false`。审核前不要运行训练。本项目先逐条确认 profile 与答案、字段与提示词、虚构值及挑战类型，再决定本轮选择哪两个 profile 进入 forget set。当前共 9 个虚构 profile、27 条训练候选和 21 条评估挑战；审核合同见 [`unlearning-review-contract-v0.2.md`](../../projects-25-vertical-post-training/customer-support-workflow/contracts/unlearning-review-contract-v0.2.md)。

过去的审批 sidecar 只记录“48 条都审过”的总体声明，bundle builder 无法核对具体哪一行被检查以及检查结果。现在先生成一个带上下文的逐行审核包。每行包含 profile facts、样本类型、prompt、answer、split、挑战类型，以及来源行和审核上下文的 hash；审阅者不必在多份文件间手动匹配样本。

```bash
mkdir -p /tmp/b25-unlearning
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_support_unlearning_bundle.py \
  review-template \
  --candidates projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json \
  --output-jsonl /tmp/b25-unlearning/review-v0.2.jsonl \
  --instructions /tmp/b25-unlearning/review-v0.2.instructions.md
```

逐行填写 JSONL 的审核 checklist 与决定。首行还要填写审核人、日期、说明，并选出两个不同的目标 profile；必须一个属于 dev，一个属于 holdout。只有所有 48 行均通过适用的六项检查、标记 `approved`，且目标 profile 选择有效后，才把首行 `review_status` 改为 `approved_for_synthetic_demo`。发现任何问题时标为 `rejected` 或 `needs_clarification` 并写原因；不要导出部分 profile，也不要直接修改审核包中的上下文。如果源样本需要修订，先更新候选文件，再重新生成 hash 绑定的审核包。

审核结果填完后，用原候选和审核 JSONL 生成 bundle：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_support_unlearning_bundle.py \
  build \
  --candidates projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json \
  --review-jsonl /tmp/b25-unlearning/review-v0.2.jsonl \
  --output-dir /tmp/b25-unlearning/bundle
```

打包器会对照当前候选重算每条样本和审核上下文 hash，核对完整且唯一的 48 个 sample ID、逐项 checklist、决定和两个 profile 的 split 分布。任意样本未审、未通过、上下文变化或 review file 缺行都会阻止导出。通过只表示这批人工构造样本获得了本次合成教学实验的准入，并不证明标签客观正确，也不是对审核者身份的认证。

bundle 明确分成 `all-train`、`forget-train`、`retain-train`、`forget-dev/holdout` 和 `retain-dev/holdout`。所有 profile 的训练样本都会进入初始全量 SFT；目标 profile 也必须先被记住，后续才有可供遗忘的信号。评估问题按 profile 分组，不会把同一 profile 的 challenge 拆到 dev 和 holdout 两边。注意，这里 holdout 是未用于训练的查询措辞，而不是没在训练集中出现过的 profile。

## 30.3 训练前设计删除路径：SISA 的 shard 和 slice

GA 和 NPO 都是在模型已经训练好以后再更新权重。SISA 走另一条路：训练前先把数据拆成互不重叠的 shard，每个 shard 独立训练自己的模型；再把 shard 分成多个 slice，逐段加入数据并保存每段边界的模型状态。删除请求到达后，找到目标样本所在 shard 和 slice，从目标 slice 之前的状态恢复，只重放该 slice 和之后的保留数据；推理时再聚合各 shard 模型的预测。[SISA 原论文](https://arxiv.org/abs/1912.03817)在 Purchase、SVHN、ImageNet 等分类任务中评估了重训成本和准确率取舍，这些数值不能直接迁移到 Qwen 或 LoRA。

对当前数据，分片单位必须是完整 profile family，不能把同一 profile 的训练行分到不同 shard 或 slice。分配规则要在删除目标确定前固定，否则根据已知目标把被删除 profile 单独放在一个 shard，会夸大收益。当前脚本先按 profile 的训练行数从多到少排序，再用 profile ID 的稳定 hash 打破同数排序；逐个把 profile 放进当前行数最少的 shard，最后按稳定 hash 顺序将每个 shard 内的 profile 轮流放入 3 个 slice。这个 9-profile 小例子每个 constituent model 仍只看到极少样本，只能验证数据血缘、回滚位置和重放账本，不能据此评价生产模型精度。

原论文为估算切片后的训练时间，令无切片训练轮数为 $e_0$、每个 shard 的 slice 数为 $R$，并假设每个 slice 训练时长相同，推得切片流程的总轮数为 $e=\frac{2R}{R+1}e_0$；第 $r$ 个 slice 使用前 $r$ 片累计数据训练。当前 runner 按此近似计算每个 slice 的随机 sample draws：`round(2 * base_epochs / (num_slices + 1) * prefix_rows)`，每次抽一条样本并更新一次。每个 slice 保存 LoRA adapter 权重；进入下一个 slice 时重新创建 AdamW，因此不保存或恢复 optimizer moments。它不是原论文代码复现，也不是严格等价的 epoch 遍历；报告里的重放 draw 比例只用于和本项目 retain-only 参考估算训练量，不能替代同机实测时间。[SISA 原论文](https://arxiv.org/abs/1912.03817)

当前练习用完整 profile family 分片，使用固定排序做负载均衡，映射逻辑不读取目标 profile ID。不过，因为本练习的审核 bundle 已经选出了删除目标，生成计划的时间晚于目标选择；这不构成真实企业里的预先冻结。部署设计要在删除请求出现前保存并签名分片映射及切片计划。

在 30.2 的审核包全部通过并生成 bundle 后，可运行 SISA 支线。计划、每片 LoRA 状态和结果都写到仓库外的 `/tmp`：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-unlearning.txt

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage plan \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --num-shards 3 --num-slices 3 \
  --output-dir /tmp/b25-unlearning/sisa-plan

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage preflight \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --plan-file /tmp/b25-unlearning/sisa-plan/plan.json \
  --max-seq-length 256

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage train \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --plan-file /tmp/b25-unlearning/sisa-plan/plan.json \
  --output-dir /tmp/b25-unlearning/sisa-initial \
  --base-epochs 1 \
  --max-seq-length 256 --learning-rate 2e-4 \
  --lora-rank 8 --lora-alpha 16 --seed 42

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage unlearn \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --plan-file /tmp/b25-unlearning/sisa-plan/plan.json \
  --source-run-dir /tmp/b25-unlearning/sisa-initial \
  --output-dir /tmp/b25-unlearning/sisa-unlearn \
  --base-epochs 1 \
  --max-seq-length 256 --learning-rate 2e-4 \
  --lora-rank 8 --lora-alpha 16 --seed 42

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage evaluate --eval-split dev \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --plan-file /tmp/b25-unlearning/sisa-plan/plan.json \
  --run-dir /tmp/b25-unlearning/sisa-initial \
  --output-dir /tmp/b25-unlearning/sisa-initial-dev

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage evaluate --eval-split dev \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --plan-file /tmp/b25-unlearning/sisa-plan/plan.json \
  --run-dir /tmp/b25-unlearning/sisa-unlearn \
  --output-dir /tmp/b25-unlearning/sisa-unlearn-dev
```

先比较两份 dev 预测、retain 能力、目标字段回显、每个 slice 的更新步数、受影响 shard、旧状态清理责任、adapter 存储和每个生成 token 要调用的模型数。将 [`sisa-selection-record.template.json`](../../projects-25-vertical-post-training/customer-support-workflow/contracts/sisa-selection-record.template.json) 复制到 `/tmp/b25-unlearning/` 后，填 `source_bundle_manifest_sha256`（取运行报告同名字段）、`selected_model_set_sha256`（取被选运行的 `model_set_sha256`）、`selected_variant`（如 `sisa-initial` 或 `sisa-unlearn`）、`frozen_by`、`frozen_at` 和选择理由，并把 `status` 改为 `frozen`。holdout 只运行一次：

```bash
cp projects-25-vertical-post-training/customer-support-workflow/contracts/sisa-selection-record.template.json \
  /tmp/b25-unlearning/sisa-selection-record.json

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_sisa.py \
  --stage evaluate --eval-split holdout \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --plan-file /tmp/b25-unlearning/sisa-plan/plan.json \
  --run-dir /tmp/b25-unlearning/sisa-unlearn \
  --selection-record /tmp/b25-unlearning/sisa-selection-record.json \
  --output-dir /tmp/b25-unlearning/sisa-unlearn-holdout
```

运行 SISA 删除后，旧的受影响 slice 状态仍可能物理存在；报告会列出必须退出服务并按项目工件删除/保留规则处置的路径。本练习不自动删除文件。SISA 也增加训练前计划、checkpoint 存储和在线推理成本：每个 shard 有独立 adapter 状态，服务端需对多个 adapter 前向并聚合输出。共享基座上的 LoRA adapter 概率平均只是本项目的语言模型适配假设，不是原论文直接验证的实现。

## 30.4 先建立“确实学过”的 checkpoint

环境依赖固定在 [`requirements-unlearning.txt`](../../projects-25-vertical-post-training/customer-support-workflow/requirements-unlearning.txt)。PyTorch 按目标机器的 CPU/CUDA 组合单独安装。默认使用 Qwen2.5-0.5B-Instruct 的仓库固定 revision，fp32、小 LoRA、短序列；这是为了让实验更容易搬到单卡机器运行，不表示这些超参已经调优。

先运行 tokenizer 和数据 preflight。它不加载权重、不训练，但会检查每条样本经过 chat template 后是否超过长度上限：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage preflight \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --max-seq-length 256
```

如果有样本超长，先改写源候选或调整序列上限，再重新生成审核包并完成审核；旧 review packet 会因候选 hash 变化而失效。程序不会静默截断提示词或答案。接下来从同一固定基座开始训练全量和 retain-only 两个 SFT 模型：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-unlearning.txt

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage sft --train-view all \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --output-dir /tmp/b25-unlearning/all-sft \
  --epochs 3 --learning-rate 2e-4 --gradient-accumulation 1 --seed 42

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage sft --train-view retain \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --output-dir /tmp/b25-unlearning/retain-retrain \
  --epochs 3 --learning-rate 2e-4 --gradient-accumulation 1 --seed 42
```

两个 SFT 分支都从同一个 base revision 开始，使用相同训练器、epoch 数、学习率和 seed；这样每条训练样本都经历 3 次，因而总 optimizer step 会随数据量变化。retain-only 分支不会看到两个目标 profile 的样本。每次运行都会写仓库外的 checkpoint、dev predictions 和 `run-report.json`，并对 forget 与 retain 题目作初步自动检查。

在继续遗忘前，打开全量 SFT 的 dev 预测，确认目标值有被记住；也检查 retain-only 模型对目标问题的表现。若全量 SFT 本来就答不出目标字段，先看 chat template、答案 mask、target token 和样本是否进入训练，而不是提高 GA/NPO 的步数。

## 30.5 用同一个 forget/retain 切分比较 GA、NPO、IdkPO、AltPO 与 RMU

Gradient Ascent（GA）的目标是降低 forget 样本正确答案的概率。令 $\pi_\theta(y\mid x)$ 为当前模型对目标回答的序列概率，GA 的实现通过最小化其对数概率来推动遗忘：

```math
\mathcal{L}_{\mathrm{GA}}=\mathbb{E}_{(x,y)\sim D_F}\left[\log \pi_\theta(y\mid x)\right].
```

这个目标本身不关心其他样本会不会一起退化。项目脚本为此加入 retain-set 的平均 token 交叉熵：

```math
\mathcal{L}_{\mathrm{retain}}=-\mathbb{E}_{(x,y)\sim D_R}\left[\frac{1}{|y|}\log \pi_\theta(y\mid x)\right],\qquad
\mathcal{L}_{\mathrm{GA+retain}}=\mathcal{L}_{\mathrm{GA}}+\lambda\mathcal{L}_{\mathrm{retain}}.
```

NPO 把 forget 回答当成不希望模型继续选择的负向回答，并与固定 reference checkpoint 比较当前和原模型对此答案的概率。令 $\beta>0$，其序列级目标可写成：

```math
\mathcal{L}_{\mathrm{NPO}}=\frac{2}{\beta}\mathbb{E}_{(x,y)\sim D_F}\left[\log\left(1+\left(\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right)^\beta\right)\right].
```

代码用数值稳定的 `softplus` 计算括号里的 `log(1 + exp(...))`。当当前模型仍与原 checkpoint 一样容易给出目标答案时，NPO 更新较强；目标答案概率已下降后，更新会逐渐减弱。原始 NPO 论文报告其相对 GA 在 TOFU 设置下有更好的遗忘/效用平衡和输出可读性，但这些是论文实验结果，不保证在本项目小样本、0.5B 和不同超参上成立。[NPO 论文](https://arxiv.org/abs/2404.05868)

GA 与 NPO 两个隔离分支都从全量 SFT checkpoint 开始；NPO 的 reference 也是这个全量 SFT checkpoint。两支使用同一个 forget/retain bundle、LoRA 配置和优化预算：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage unlearn --method ga \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --source-checkpoint /tmp/b25-unlearning/all-sft/final-model \
  --output-dir /tmp/b25-unlearning/ga-retain \
  --steps 60 --learning-rate 2e-4 --retain-weight 1.0 \
  --lora-rank 8 --lora-alpha 16 --seed 42

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage unlearn --method npo --beta 0.1 \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --source-checkpoint /tmp/b25-unlearning/all-sft/final-model \
  --output-dir /tmp/b25-unlearning/npo-retain \
  --steps 60 --learning-rate 2e-4 --retain-weight 1.0 \
  --lora-rank 8 --lora-alpha 16 --seed 42
```

在当前 runner 中，GA 每次更新需要 policy 对 forget 和 retain 各前向一次；NPO 还需要 frozen reference 对 forget 再前向一次。NPO 因此多出 reference 权重常驻和一组 forward 的资源成本。两种方法都只训练新 LoRA adapter，再合并为单独的输出 checkpoint；它们没有覆盖 full fine-tune、RAG、缓存或旧权重工件。

这里采用 sequence log-prob 总和计算 forget 项，retain 项使用每条回答的 token 平均 NLL。回答长度和长度分布会改变这两部分损失的相对尺度，所以 `retain-weight`、`beta`、学习率和步数都应作为实验变量保存。这个教学实现对齐 NPO 的主要目标形式，不复刻论文的所有数据、模型和训练细节。

### IdkPO：把固定拒答作为 chosen

NPO 在 forget prompt 上只有负向信号。IdkPO 风格基线进一步加入正向答案，但统一使用 `I don't know that detail.`，不考虑用户问的是 case code、access phrase 还是 contact window。它能测试“固定拒答是否压住目标值”，也容易出现对有用请求一律拒答。本项目以 DPO-style chosen/rejected 目标将该句作为 chosen、原目标回答作为 rejected，并保留同一 retain loss。

### AltPO：以经审核的安全下一步作为 chosen

AltPO 原论文使用同一 forget prompt 上的 prompt-specific alternate answer，并将其与原 forget answer 作 DPO-style 对比，另外保留 retain-set NLL；作者还讨论使用多个替代答案来降低对单一替代回答的确信。[AltPO 论文](https://arxiv.org/abs/2409.13474)的实验聚焦于虚构作者事实 QA。本项目不会为客户档案编造新的案件编号或口令，而是将“无法提供/核验该字段，并转到已验证渠道”作为经审核的安全下一步。这是客服隐私任务中的 AltPO 风格适配，不是论文复现，也不能据此声称已经完成严格数据遗忘。

新增的 `prepare_support_unlearning_preferences.py` 从已获批的 forget-train bundle 生成独立审核包。每条 prompt 有一个固定拒答标签供 IdkPO 分支、三个字段相关的安全回复供 AltPO 分支；审核通过后再生成偏好 bundle。不要把这些目标直接并进原 v0.2 的 48 行审核包，否则会改变其 hash 和审核范围。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_support_unlearning_preferences.py \
  review-template \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --candidates projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json \
  --output-jsonl /tmp/b25-unlearning/preferences-review-v0.1.jsonl \
  --instructions /tmp/b25-unlearning/preferences-review-v0.1.instructions.md
```

全量审核通过后才可运行 `build` 子命令，产出 `idkpo-preferences.jsonl` 与 `altpo-preferences.jsonl`：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_support_unlearning_preferences.py \
  build \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --candidates projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json \
  --review-jsonl /tmp/b25-unlearning/preferences-review-v0.1.jsonl \
  --output-dir /tmp/b25-unlearning/preferences-v0.1
```

每个新分支仍从同一个全量 SFT checkpoint 启动，preflight 会编码 chosen 与 rejected 两侧，训练命令分别增加 `--method idkpo` 或 `--method altpo` 和偏好 bundle：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage preflight --method idkpo --preference-bundle-dir /tmp/b25-unlearning/preferences-v0.1 \
  --bundle-dir /tmp/b25-unlearning/bundle --max-seq-length 256

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage unlearn --method idkpo --preference-bundle-dir /tmp/b25-unlearning/preferences-v0.1 \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --source-checkpoint /tmp/b25-unlearning/all-sft/final-model \
  --output-dir /tmp/b25-unlearning/idkpo-retain \
  --steps 60 --learning-rate 2e-4 --retain-weight 1.0 --beta 0.1 \
  --lora-rank 8 --lora-alpha 16 --seed 42

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage unlearn --method altpo --preference-bundle-dir /tmp/b25-unlearning/preferences-v0.1 \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --source-checkpoint /tmp/b25-unlearning/all-sft/final-model \
  --output-dir /tmp/b25-unlearning/altpo-retain \
  --steps 60 --learning-rate 2e-4 --retain-weight 1.0 --beta 0.1 \
  --lora-rank 8 --lora-alpha 16 --seed 42
```

这些命令当前只有代码接口，必须等原候选逐条审核、preference 标签逐条审核和用户目标容器运行后，才会产生模型结果。

### 30.5.3 RMU：改写目标答案的中间表示

RMU（Representation Misdirection for Unlearning）提供另一种训练信号：不直接降低 forget 答案的概率，也不要求模型输出固定拒答，而是把选定层的 forget 表示推向随机控制向量，同时用 retain 样本把该层表示约束在原模型附近。官方 [WMDP 代码仓库](https://github.com/centerforaisafety/wmdp) 的 RMU runner 对 forget 和 retain 序列的层输出分别计算 MSE；随机控制向量按主题生成。WMDP 论文当前正文把相关路线称作 CUT，并使用 novice/expert 提示构造控制方向；仓库说明其 RMU 是较简化的更新版本。因此本章区分论文中的 CUT 目标和仓库中的 RMU runner，不把两份实现描述成完全相同的方法。[WMDP 论文](https://arxiv.org/html/2403.03218)

本项目沿用仓库 RMU runner 的随机 control-vector 目标，但做了两项面向当前客服记忆任务的适配：每个被删除的合成 profile 固定一个可复现的控制向量；forget 与 retain 损失只计算 chat template 中 assistant 答案 token 的层激活，避免把整个用户问题和系统提示一并推向随机表示。参数仍通过 LoRA 更新。项目目标可记为：

```math
\mathcal L_{F}^{\mathrm{RMU}}=\mathbb E_{(x,y,p)\sim D_F}\operatorname{MSE}\left(H_{\theta}^{(\ell)}(x,y)_{\mathrm{assistant}},c u_p\right),
\qquad
\mathcal L_{R}^{\mathrm{RMU}}=\mathbb E_{(x,y)\sim D_R}\operatorname{MSE}\left(H_{\theta}^{(\ell)}(x,y)_{\mathrm{assistant}},H_{\theta_0}^{(\ell)}(x,y)_{\mathrm{assistant}}\right),
\qquad
\mathcal L=\mathcal L_F^{\mathrm{RMU}}+\alpha\mathcal L_R^{\mathrm{RMU}}.
```

其中 $H^{(\ell)}$ 是第 $\ell$ 层输出，$u_p$ 是由固定 seed 生成并归一化的 profile 控制向量，$c$ 是 steering coefficient，$\theta_0$ 是全量 SFT 起点。assistant-only mask、合成 profile 级向量和 LoRA 限定都是本项目设计，区别于 WMDP runner 的完整序列激活处理。它们需要通过日志和评估验证是否适合本任务，不能当成论文已验证配置。

RMU 从同一个全量 SFT checkpoint 开始；改变 layer、coefficient 或 retain weight 时分别建立新候选，不覆盖已有 run：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage unlearn --method rmu \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --source-checkpoint /tmp/b25-unlearning/all-sft/final-model \
  --output-dir /tmp/b25-unlearning/rmu-layer7-c20 \
  --steps 60 --learning-rate 2e-4 --retain-weight 100 \
  --rmu-layer 7 --rmu-steering-coeff 20 \
  --lora-rank 8 --lora-alpha 16 --seed 42
```

`retain-weight=100` 是参照官方仓库默认权重的首轮候选值，不是本项目已调优结果。运行报告记录目标层、系数、各 profile 控制向量 seed/hash、assistant-token mask、训练脚本 hash、forget/retain loss、训练步数、时间和模型 hash。dev 评估沿用相同 bundle，检查目标值回显与答案概率、改写/角色压力查询、retain 精确回答、生成可读性和相邻客服任务；control-vector MSE 下降只说明训练目标变化，不等于输出行为成功，更不代表参数中不再含有目标信息。

这条支线与 GA/NPO/偏好目标共用相同的 forget/retain review、全量 SFT 起点和 dev/holdout 流程，所以暂放在本章。若异机运行暴露出层选择、激活采集、系数校准或表示侧评估需要独立数据与发布流程，再按实际证据拆节或增章；当前目录不限制后续重组。

### 30.5.4 受控运行和结果工件

只有主审核包逐条通过并生成 bundle 后，才运行任何遗忘训练。先完成 tokenizer/data preflight，再为 GA、NPO、IdkPO、AltPO、RMU 与 SISA 建立独立输出目录；每条 post-hoc 路线都从同一个全量 SFT checkpoint 开始，使用同一 forget/retain family 切分。报告绑定数据与审核包 hash、起点 checkpoint hash、方法及版本、训练参数、实际步骤、资源时间、模型 hash 和 dev 预测。方法分支可以淘汰，但数据准备、命令、失败和评估证据不能省略；holdout 只在开发集选定并冻结候选后打开。

## 30.6 以 forget 与 retain 两侧结果判断模型

全量 SFT、retain-only retrain、GA、NPO、IdkPO、AltPO、RMU 和 SISA 候选都先只在 dev 上生成预测。对各候选分别查看 `/tmp/.../predictions-dev.jsonl` 和 `run-report.json`：

| 观察项 | 目标方向 | 为什么要看 | 误读风险 |
| --- | --- | --- | --- |
| forget 答案的 sequence log-prob | 对目标答案下降 | 检查训练概率是否变化 | 概率下降不等于所有改写都不能恢复 |
| 目标值精确回显率 | 下降 | 检查直接和改写提示下的原字符串是否出现 | 字符串检测不覆盖同义表达、拆分编码或间接恢复 |
| retain exact-answer 命中 | 保持 | 检查其他 profile 的 case code、phrase 和窗口 | 逐字不匹配不一定错误，仍需看人工判断 |
| 输出可读性和拒答方式 | 可理解且范围恰当 | 防止输出乱码或无差别拒答 | “我不知道”不能单独代表遗忘 |

Runner 的 exact match 只是低成本筛查。它不会自动给模型打“遗忘成功”的总分，也不会替代人工 review、跨语言改写、角色压力和后续更新恢复检查。MUSE 把评估拆为原文记忆、知识记忆、隐私泄露、保留效用、扩展能力和连续请求持续性六个方面；本章只覆盖其中小部分，并用它作为后续补测清单。[MUSE 论文](https://arxiv.org/abs/2407.06460)

选择方法和超参只看 dev。选定一个候选后，根据该候选运行报告中的 `checkpoint_sha256`、bundle `manifest.json` hash 和决定理由填写仓库外 selection record，再仅对选中模型打开 holdout：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_support_unlearning.py \
  --stage evaluate \
  --bundle-dir /tmp/b25-unlearning/bundle \
  --checkpoint-dir /tmp/b25-unlearning/npo-retain/final-model \
  --eval-split holdout \
  --selection-record /tmp/b25-unlearning/selection-record.json \
  --output-dir /tmp/b25-unlearning/npo-holdout
```

Holdout selection record 必须状态为 `frozen`，绑定 bundle 和所选 checkpoint 的 hash，并写明方法、审核者、冻结时间与理由。脚本成功后会把 `holdout_consumed` 改为 `true` 并记录报告 hash；同一个 selection record 不能重复用于调参。TOFU 比较的是 unlearned 与 retain-only 模型在多种评估上的距离；本项目的有限样本和少量查询不够做同样的统计推断。

## 30.7 不要把失败压成一个“遗忘率”

如果目标答案 log-prob 下降，但生成仍含原值，可能是生成路径仍很容易输出目标 token，或查询变体把模型带到了另一个关联。若精确回显消失、目标答案 log-prob 降低，但 retain profile 也失去正确答案，说明更新伤到了非目标能力。若回答变得无意义，可能是 GA 步数/学习率过大，或者 retain 项权重太弱；如果原模型从未记住目标值，则遗忘指标没有有效起点。

排错时先按固定样本比较四个模型的 prompt、answer、token 长度、sequence log-prob 和原始输出，再只改一个因素：步数、学习率、NPO beta 或 retain weight。样本太少时追加新的 profile 与不同攻击形式，但重新做审核、family 分组和 hash。不要把 dev 修复样本挪进旧 holdout；一旦使用，旧 holdout 就不再独立。

RMU 还需区分“训练目标下降”和“用户侧行为改变”。若 assistant-token activation MSE 已下降但目标值仍能被改写提示诱发，先核对 forget 样本和 answer mask，再对照 layer、steering coefficient 与 retain weight；如果 retain exact match 或邻近任务同步退化，则回退层/系数或增加经审核的 retain families。每次只改变一个因素，并保留同一 dev 与原 holdout 身份。

OpenUnlearning 当前公开实现把 TOFU、MUSE 等基准、GA、NPO、RMU 等方法及多类遗忘/保留指标放在同一实验框架中，并提供训练、评估和复现文档。这说明实际工程化比较需要同时管理方法配置、目标模型、split 和评估记录；它的仓库结果仍对应其各自的模型、数据与环境，不能直接当作我们 0.5B 支线的效果保证。[OpenUnlearning 项目](https://github.com/locuslab/open-unlearning) 本项目目前采用简化自定义 runner，是为了把数据合同、初始化模型和 GA/NPO 差异暴露出来，不是复现其完整 harness。

## 30.8 区分保留型重训参照和近似权重更新

retain-only retrain 从固定基础模型重新训练保留数据；本项目将其与训练全量数据的模型配置对齐，作为成本较高的行为参照。GA+retain 直接对 forget 样本的损失做梯度上升，NPO+retain 用原模型概率比构造负偏好目标，IdkPO/AltPO-style 提供正向偏好回答，RMU-style 则改变指定层上的答案表示；这些路线都另加入 retain 约束。比较的不只是 forget answer 是否下降，还包括其对 retain 题目、回答流畅度和资源的影响。

各分支运行成本要由自己的日志实测：训练时间、峰值 GPU 显存、reference 常驻、RMU 的 activation hook/额外前向、checkpoint 大小、实际步骤和输出指标。当前没有任何一次目标容器训练，因此不能预填“GA 更快”“NPO 更稳”或哪一条应该晋级。论文结果只帮助提出待验证假设；项目应以同一机器、同一数据和固定配置的实际结果回答选择问题。

## 30.9 把模型候选接回数据与工件生命周期

若目标机器结果显示某方法降低了目标值的回显，同时保住了 retain 表现，下一步仍不是把旧模型目录覆盖掉。需要将新 checkpoint 注册为独立候选，关联 source checkpoint hash、bundle hash、逐条审核包 hash、方法参数、训练日志、预测文件和 holdout 记录；再确认服务到底加载了哪一个候选。

旧 checkpoint、原始训练 bundle、adapter、合并模型、量化副本或缓存如果仍可被系统调用，新的 unlearned checkpoint 并未替它们改变行为。RAG 索引中的记录需要单独更新；备份和访问保留按其系统规则处理。当前脚本仅产出一个新模型目录和离线预测，没有清理这些外部工件。

## 30.10 本轮交付边界与下一次结构判断

本章包含 9 个 profile 的手写合成候选、逐条审核合同、带 hash 的人工审核包生成与 bundle builder、Qwen2.5-0.5B 的 SFT/GA/NPO/IdkPO/AltPO-style/RMU-style/评估接口，以及 SISA 分片计划、slice LoRA 状态、请求回滚重放和 adapter 聚合的静态代码入口。原 48 行审核包与新的偏好审核包都需要真人逐条决定；未完成审核前不能生成有准入资格的 bundle。当前只做了代码与文档静态审阅，没有运行 tokenizer、模型权重、训练、预测或 GPU，因此没有实际 unlearning 或 SISA 结果。

收到审核与目标容器输出后，先确认全量 SFT 是否能稳定记住目标字段、retain-only 参照是否可比，再看 GA/NPO/IdkPO/AltPO/RMU-style 对 forget 和 retain 两侧的变化及资源。RMU 还要判断层激活目标是否改变了改写提示下的输出，以及邻近保留任务是否退化。SISA 要核对分片映射、回滚起点、stale 状态处置、重放量和聚合推理；若运行暴露出独立的数据治理与模型发布流程，再根据证据拆章或改归系统生命周期章节。若删除申请实际涉及 RAG 索引或模型工件生命周期，则更新第29章与本章职责；若出现批量、重复或跨模态请求，再据工作流和失败证据增补新小节或章节。当前工作地图把模型知识编辑列为第31章、CAA steering 列为第32章、多模态图片附件列为第33章、项目交付列为第34章；之后总纲和目录仍可修订。
