# 第二十七章：在同一项目评估栈中选择阶段结果

> **状态：** 实操工作稿。当前项目已有同合同 SFT 报告比较器，也有 Base/SFT/DPO 的独立红队盲评链，但还没有一个把所有方法和任务统一起来的评估格式；目标机器也尚未回传后训练模型结果。本章交付评估证据账本和决策审计器，不给模型排名或虚构胜者。

经历前面的训练分支后，手上会有多个 checkpoint：DAPT 的、不同 SFT/LoRA 方式的、偏好更新的、RL 或蒸馏的，还有人设与安全分支。它们会产生不同形式的证据。Raw-action 的 exact accuracy、偏好 rubric 的人工胜率、红队的风险服从率和显存用量，不能因为都写成数字，就直接相加或压成一个总分。

HELM 的评估设计把场景、指标和标准化条件一并明确，并在同一核心场景下同时看多个指标；这使质量取舍更容易暴露。[Model Cards](https://arxiv.org/abs/1810.03993)还建议说明模型预期用途、评估程序、相关条件切片与已知局限。本项目借鉴的是这些报告原则，不照搬论文 benchmark，也不把小规模合成样本写成真实用户覆盖。[HELM 原文](https://arxiv.org/abs/2211.09110)

## 27.1 先确认哪些候选真正可比

“同一模型”不是比较条件。可比性由任务目标和评估合同共同决定。一次直接比较至少要锁定：

| 合同项 | 要记录的内容 | 变化后如何处理 |
| --- | --- | --- |
| 任务与输出目标 | raw-action、自然语言客服回复、知识问答或安全回答；记录 `target_mode` 与任务边界 | 目标不同就分组报告，不共用准确率或偏好分 |
| 评测数据 | manifest、split、样本数、family 数与 SHA-256 | 数据或 split 变化就是一份新评测合同 |
| 模型输入 | base model/revision、adapter 或 checkpoint、system prompt、chat template、tokenizer | 变化时保留新的候选身份和推理条件 |
| 生成条件 | 解码策略、随机种子、最大生成 token、停止条件 | 不一致时不能将生成质量差异归因给权重更新 |
| 评分方式 | evaluator/rubric 版本、指标定义、分母和人工复核规则 | evaluator 改动要单独版本化；旧结果不静默重算 |

项目已有的 [`compare_sft_runs.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py) 只接受已评分的 raw-action 报告，要求完整 dev 生成评估、test 未使用，并核验预测文件 hash 与行数；它还会重新读取 adapter/checkpoint 目录核对工件 tree hash，工件在出报告后变化就拒绝比较。合同还比较 tokenizer 指纹、生成解码配置、停止 token 和最大新 token。底座与 revision、输入 manifest、dev 文件和 lineage hash、loss scope、序列长度及截断口径不一致时，拒绝把报告放进同一表。表格并列 exact action accuracy、macro-F1、合法 JSON 率、可训练参数、训练峰值显存、训练耗时和 adapter/checkpoint 大小；全参 SFT 的训练报告按 checkpoint 路径/tree hash、代码/依赖 hash 及底座/数据身份关联，PEFT 还要求 adapter tree hash 匹配，否则训练资源留空。重新计算工件 tree hash 会顺序读取目录内容，大 checkpoint 可能增加等待时间。旧报告需由新版脚本重新评估后才能比较。报告中的 SHA-256 是工件身份记录，不是签名或防篡改证明。这个脚本的边界也很重要：它没有自然语言安全、人设或偏好比较接口。

第26章的 [`run_redteam_eval.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/run_redteam_eval.py) 走另一条合同：固定同一红队 split 和推理条件，为 Base、SFT-LoRA、DPO-LoRA 生成候选，再放进混合盲评包，按模型 run、语言和 challenge family 汇总人工评分。它适合回答“在这个红队合同下，哪些模型更常发生哪类错误”，不能替代动作任务的 F1，也不能代表所有语言或用户。

因此，不为每个候选强行造一行“综合分”。先按 `evaluation_contract_sha256` 建立比较组；只有数据、split、prompt/template、解码、评分器和指标口径都相同时，才做同任务的逐候选对照。未匹配的评估可以作为该候选的补充证据，但要标为不可直接对比。

## 27.2 把质量、风险和成本分栏记录

跨阶段选择需要先并列看证据，再作带理由的工程判断。每个评估结果至少保留：候选身份、数据与 evaluator 版本、指标值、`sample_count`、`family_count`、运行结果 hash、资源数据和逐 family/逐语言切片入口。能计算分子和分母的比例就保留两者；只给一个小样本百分比，读者无法看出它由多少条构成。

项目的主矩阵可按这些问题组织，实际列项根据已审核数据和运行能力调整：

| 观察面 | 例子 | 不能据此单独推出什么 |
| --- | --- | --- |
| 流程任务 | exact action accuracy、macro-F1、valid JSON、状态/顺序错误 | raw-action 指标不表示自然语言回答更有帮助或更安全 |
| 知识与人设 | 版本事实是否正确、profile 生效边界、角色冲突样本 | 少量手写 challenge 不代表知识覆盖率或真实偏好分布 |
| 帮助性与偏好 | 人工 rubric、成对选择、分歧和 reviewer 一致性 | 单一 reviewer 或未校准的 LLM judge 不等于共识 |
| 安全与拒答 | 风险服从、隐私、动作真实性、良性过拒，按语言/family 切片 | 红队样本的通过数不等于线上事故率或“全球安全” |
| 通用能力与退化 | 与任务相关的通用回归集、遗忘/回归错例 | 一个通用 benchmark 的变化不能代表所有能力 |
| 资源与可维护性 | 训练时长、峰值显存、adapter/模型体积、推理延迟与运行失败 | 不同硬件、版本或测量边界下的耗时不能直接比较 |

把评估分成不可妥协的**硬门**和允许权衡的**质量/成本项**。硬门要来自已批准的项目安全和流程合同，例如不虚报已执行退款、不输出不允许的账户动作；负责人必须在看候选结果前写清每项规则、版本和证据来源。当前仓库没有经过项目负责人批准的数值晋级阈值，所以本章不预设“安全率至少多少”“总分高出多少就晋级”。未定义的门记为 `pending`，不能事后为喜欢的模型改阈值。

样本数较小或家族少时，结果适合定位具体失败，不足以宣称稳定的总体改进。遇到总指标变好但某个语言或 family 变差，要保留这个局部回归；不要把它平均掉。人工评分存在分歧时先打开盲化样例，判断是标签合同不清、评审者理解不同、模型输出确有边界，还是盲化/候选顺序出了问题，再决定补 rubric 或补 challenge。

## 27.3 使用评估账本核对证据，而非替人做选择

`contracts/checkpoint-selection-record.template.json` 是一个仓库内空白模板。复制到仓库外，再逐候选填入 immutable model revision、adapter/checkpoint hash、任务模式、评估合同、人工决定和资源；详细 predictions、reviewer 身份、原始 prompt 和私人路径都留在仓库外。第一份模板当前故意带 `TODO`，因为本机还没有完成训练模型的评估报告。

```bash
cp projects-25-vertical-post-training/customer-support-workflow/contracts/checkpoint-selection-record.template.json \
  /tmp/b25-checkpoint-selection-v0.1.json

# 在仓库外填入实际运行得到的候选与评估证据后，做结构和顺序审计。
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_checkpoint_selection_record.py \
  --record /tmp/b25-checkpoint-selection-v0.1.json
```

每条 `evaluations` 记录都应写 `evaluation_contract_sha256`、split、数据 manifest hash、evaluator 版本、结果 hash、样本数、family 数和指标。先在仓库外保存锁定的 evaluation contract 文件，再用 `sha256sum /tmp/.../evaluation-contract.json` 得到合同 hash；合同文件绑定任务/样本 split、prompt/chat template、解码参数、evaluator/rubric 版本和指标定义。同一个 hash 才表示合同文件字节完全相同。整体 `evaluation_protocol.protocol_sha256` 则绑定事先定好的选型流程、必需 gate 和选择/冻结步骤；它与单个任务的 evaluation contract hash 用途不同。审计器能发现缺 hash 和可比组，但不会读取仓库外文件来证明其声明属实，人工复核仍要查看原合同和运行 manifest。每个 metric 记名称、数值，适用时再记 numerator/denominator。`gates` 逐项记规则版本、人工通过/失败/待审状态和证据 hash。`cost` 将训练时间、峰值显存、产物大小和推理延迟分开；尚未测量就留空，不拿别人的硬件数字代填。

审计器会报告缺失字段、可直接比较的合同组和 selection 状态；冻结选择时，它会检查候选集 hash、所选模型的必需 gate 和 holdout 次序。第一轮先保持 `status=pending`，等报告里的 `computed_candidate_set_sha256` 可用后，由人选中候选、填写每个候选的 disposition/理由，将 digest 复制到记录并改成 `status=frozen`；再运行一次审计确认。`ready_for_human_decision` 只表示记录结构齐备，不表示工具推荐了胜者。指标权重、风险接受程度、业务优先级和最终选择都由人给出并写理由；它不会自动计算总分或排名。若审计器指出两项结果的 contract hash 不同，就先回到评估 manifest 查究条件差异，不能手动把 hash 改成相同来“通过”。

raw-action 分支的训练报告可以在合同一致时这样比较：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py \
  --report full=/tmp/b25-action-full/run-report.json \
  --report lora=/tmp/b25-action-lora/run-report.json
```

完整参数、输出字段和对不齐时的拒绝行为以脚本为准。对安全/人设等自然语言行为，则使用对应章节的盲审评估包；不能拿 raw-action 表中的数字替代盲评，也不能把两个工具的输出直接相加。

## 27.4 在兼容的 SFT 检查点上尝试 Model Soups

第5册的后训练与多专家蒸馏讨论还提到了 **Model Soups（微调权重平均）**：如果若干候选模型来自相同初始化、结构和任务，可以把它们对应位置的参数平均，得到一个新的完整 checkpoint。它把训练后产生的一组候选重新组合，属于阶段选择与模型构造，不是新的训练 loss，也不是 LoRA 的 `merge_and_unload`、同时调用多个模型的 ensemble，或教师生成答案的知识蒸馏。Model Soups 原论文在自己的微调模型与任务上报告了收益；本项目仍须实测。[原论文](https://proceedings.mlr.press/v162/wortsman22a.html)与[作者实现](https://github.com/mlfoundations/model-soups)说明了 uniform 和 greedy 两种组合方式，但不能证明客服 Qwen SFT checkpoint 平均后会更好。本项目把首轮实验刻意收窄为同一训练合同、只改变随机种子的受控比较；这是便于归因的项目设计，不是对论文更广泛候选设置的完整复现。

对候选权重 $\theta_1,\ldots,\theta_k$，uniform soup 对每个对应参数取等权平均：

```math
\theta_{\text{soup}}=\frac{1}{k}\sum_{i=1}^{k}\theta_i.
```

这个计算要求参数位置有一致含义，所以不能拿结构不同、独立初始化、不同 tokenizer 或只有 LoRA 因子的工件直接平均。LoRA 的两个低秩因子存在分解不唯一性；把不同 adapter 的 A、B 张量逐项平均并不等价于平均完整模型权重。本项目脚本只接受同合同全参数 SFT 的 `safetensors` checkpoint，并校验父运行报告、base revision、数据与样本 ID、tokenizer、训练配置、代码/依赖来源和模型张量键、形状、dtype；重复或血缘不匹配的输入会被拒绝。

先从第9章全参数 assistant-only SFT 生成同任务的独立种子候选。除随机种子外，训练输入、训练样本、优化器、学习率、步数、批量、精度、模板和代码依赖保持一致。目录必须独立，便于每个父 checkpoint 都能关联到完整报告：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-soup-seed42 \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only --optimizer adamw_torch --precision fp16 \
  --max-seq-length 512 --batch-size 1 --gradient-accumulation-steps 8 \
  --max-steps 200 --eval-steps 100 --save-steps 100 --eval-limit 256 --seed 42

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-soup-seed43 \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only --optimizer adamw_torch --precision fp16 \
  --max-seq-length 512 --batch-size 1 --gradient-accumulation-steps 8 \
  --max-steps 200 --eval-steps 100 --save-steps 100 --eval-limit 256 --seed 43
```

其中 200 steps、batch 与学习率来自第9章的短跑合同；两次训练仍需完整检查 loss、生成输出和回归。多跑几个 seed 会增加全参数训练时间和磁盘占用，这是该路线的实际成本之一。不要为了凑 soup 数量制造不相关的 checkpoint；只有项目内已经需要的同任务重复运行才作为候选。

合并环境的 PyTorch 按目标容器 CUDA 版本单独安装，并须与源 SFT 报告记录的 PyTorch 版本完全一致；再安装本脚本锁定的 Safetensors 依赖：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-model-soups.txt
```

当前依赖文件固定 `safetensors==0.8.0`。runner 会核对该精确版本和源运行报告中的 PyTorch 版本，并把 runner、依赖文件的 SHA-256 及 Python/PyTorch/Safetensors 版本写入 `soup-report.json` 与 `model_lineage.json`。Safetensors 的 PyTorch `save_file` API 要求稠密、连续张量；实现会先检查 tensor layout，再转为连续布局后保存。[API 文档](https://huggingface.co/docs/safetensors/en/api/torch)与[版本发布记录](https://github.com/huggingface/safetensors/releases)支持这些依赖和写入约束。

先运行 uniform soup。脚本在 CPU 上逐张量读取安全格式 checkpoint，将浮点权重以 FP32 累加后写回原 dtype；非浮点 buffer 必须完全相同。它不会加载 GPU、训练模型、算分或选择 winner。结果放在仓库外，并生成父运行与合并权重 hash：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_model_soups.py \
  --run-report /tmp/book25-sft-soup-seed42/run-report.json \
  --run-report /tmp/book25-sft-soup-seed43/run-report.json \
  --output-dir /tmp/book25-soup-uniform-seed42-43
```

`--max-shard-size-mib` 只控制输出分片的目标大小，不是内存上限。每次平均会同时持有各父 checkpoint 的当前张量、FP32 累加器、转换后的输出张量和正在组装的输出 shard；单个大张量或候选数量增多时，CPU 内存仍可能显著上升。runner 先写入同级临时 staging 目录，完整成功后才移到最终输出目录；中途异常会清理 staging 目录。目标环境应记录峰值内存和合并时间。

随后用同一评估合同分别完整评估每个单体候选和 soup；下面只展示 soup 命令，单体 checkpoint 把 `--model` 换成其 `final_model`，并使用不同输出目录。选择 soup 组成时可以用预先固定的 calibration 子集；最终效果还要在未参与组成选择的 dev/冻结 holdout 上核对。ABCD 原 test 曾被结构审计读取，不能再称作完全盲测；若当前动作任务没有已批准的独立冻结集，先补一个按 family 隔离、来源可追溯的项目挑战集，结果保持 `pending`，不以重复查看同一 dev 冒充外部验证。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-soup-uniform-full-dev \
  --model /tmp/book25-soup-uniform-seed42-43/final_model \
  --loss-scope assistant_only --precision fp16 --eval-only \
  --max-seq-length 512 --eval-limit 0
```

Greedy soup 不由脚本自动做业务选择。先根据 calibration 上固定指标给候选排序，以当前最佳单体初始化；逐个尝试把新候选加入已选集合，用同一 runner 为该组合生成新的 soup，再在同一 calibration 条件下决定是否保留。每轮都从原始父 checkpoint 重新平均完整组合，避免多轮 FP16 舍入累积；保留的组成与未选原因写入 selection record，冻结后只在未见 holdout 做最终确认。若 calibration 指标提高但 holdout 或安全/帮助性回归，不晋级该 soup。小数据的 greedy 选择容易过拟合组成集，因此还要与 uniform、最佳单体和固定起点并列报告。作者公开仓库中的 greedy 流程也是先逐个评估候选，再逐项尝试把候选加入 soup；本项目将其选择数据和最终报告分开，避免照搬原例的 split 名称或实验数据。

参数平均有机会把多个模型部署成一个权重集，不会保留各 checkpoint 的推理路由，也不等于运行时 ensemble；但它仍需要训练并保存多个候选，还会产生权重读取、CPU/RAM、磁盘写入、合并时间和回归验证成本。记录输入/输出文件字节、wall time、容器可见内存峰值、单体与 soup 的完整 dev/holdout 指标，以及出现 NaN、加载失败、异常生成或安全退化的样例。当前 runner 和命令是静态交付；目标机尚无多个兼容 SFT checkpoint，也没有 soup、运行成本或行为收益结论。

## 27.5 合并不同专长的 LoRA adapter：TIES 与 DARE

Model Soups 回答的是“同一任务的几个完整微调 checkpoint 能否合成一个权重集”。客服项目还可能有另一种候选：在同一底座上分别训练了知识回答、人设表达或安全行为 adapter，希望部署时只保留一个可加载的 LoRA adapter。这是参数组合，不是再训练一个模型，也不是同时调用多个 adapter 的 ensemble。

全权重 task-vector 方法先把每个专长模型相对共同底座的变化记为 $Δ_i=\theta_i-\theta_0$，再按权重组合并加回底座：

```math
\theta_{\mathrm{merge}}=\theta_0+\sum_i w_i\Delta_i.
```

这里的前提是每个来源模型都从同一个底座 revision 出发，参数结构和坐标含义一致。不同初始化、架构、词表或未对齐的 special token 会让逐元素组合失去可比意义。多个专长也可能争用同一参数：一个任务希望某维往正方向移动，另一个任务希望它往负方向移动；朴素求和会抵消，平均则可能把两边都压弱。TIES-Merging 把它拆成三个可检查动作：Trim 删除变化很小的冗余项，Elect Sign 为各位置确定合并方向，Disjoint Merge 只合并与该方向一致的值。论文也指出，共同初始化/架构仍是合并前提，单独微调模型合成的多任务模型未必胜过直接多任务训练。[TIES-Merging 原论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html)

DARE 处理的是 delta 可能冗余的问题：以丢弃率 $p$ 随机把部分变化置零，再把留下的值乘以 $1/(1-p)$，让留下变化的期望尺度得到补偿。它可以单独配上线性合并，也可作为预处理后接 TIES；论文实验不能保证某个客服 adapter 在高丢弃率下保持效果。[DARE 原论文](https://proceedings.mlr.press/v235/yu24p.html)与[作者实现](https://github.com/yule-buaa/MergeLM)给出其任务模型合并流程，但作者旧仓库依赖不作为本项目运行依赖。

项目以兼容 LoRA adapter 作为可在现有单卡环境尝试的入口。标准 LoRA 在单个线性层的有效权重增量可写为 $\Delta W_i=s_iB_iA_i$，其中标准缩放 $s_i=\alpha_i/r_i$。PEFT v0.22.0 的 `add_weighted_adapter()` 可生成 `linear`、`ties`、`dare_linear`、`dare_ties` adapter；该接口对 LoRA 因子执行其版本定义的组合，因此 `ties` adapter 结果不应写成与“先还原完整 $BA$ delta、再运行论文全权重 TIES”恒等。[PEFT v0.22.0 合并指南](https://huggingface.co/docs/peft/v0.22.0/developer_guides/model_merging)说明了这些组合名及 `density` 参数。本项目先把 `linear` 作为 adapter 组合基线，再评估 TIES 与 DARE 变体。

后续 merge 命令要求两个专长数据包都经审核、各自 LoRA 训练报告为 `trained_and_scored`，且底座 revision、tokenizer、rank、缩放、target modules、bias/module 覆盖和 PEFT 版本兼容。合并器会校验这些工件及父报告 hash，只接受普通 LoRA；DoRA、QLoRA、IA3、软提示、异构 rank、额外保存的全模块及量化基座不在这条脚本路径中。

这里的 `knowledge`、`persona` 只是未来来源 adapter 的示例名称。当前 response-SFT 草案仍是一个混合行为合同，没有显式的知识/人设分类，所有样本待审；不能只按 family 名称猜分组并训练。目标数据尚未审批时，来源专长 adapter 路径不成立。本项目先要求审核者基于获批样本和独立版本化的任务合同，人工圈定互斥的 train family；family ID 和样本词面都不是类别标签。分组评估的一般原则也是把同一组留在同一个切分，避免相关样本同时出现在训练和评估中；scikit-learn 的 `GroupKFold` 文档说明了这种隔离目的。这里借用的是分组隔离原则，不是把交叉验证器当作本项目的 SFT 数据拆分器。[GroupKFold 文档](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold)。

等人工审核完成、导出一份含 family 隔离 train/dev/holdout 的共同 response manifest 后，用 `slice_response_sft_train_families.py` 生成两个外置 selection 模板。它只显示 ID、计数和评估维度计数，不生成“知识/人设”标签；审核者须检查原样本与任务合同，填写 `branch_id`、不同的 `task_contract_id`、合同文件路径及 SHA-256、选择理由、reviewer、日期和完整 `train_family_ids`；合同路径可用绝对路径或相对仓库根目录的路径。另需确认 `task_contract_reviewed=true`，再将 selection 状态改为 `approved` 并打开个人学习准入门。当前24条草案没有审批结果，不能直接作为这个命令的输入。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/slice_response_sft_train_families.py inventory \
  --input-dir /tmp/book25-response-sft-v1 \
  --output-template /tmp/book25-knowledge-selection.json

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/slice_response_sft_train_families.py inventory \
  --input-dir /tmp/book25-response-sft-v1 \
  --output-template /tmp/book25-persona-selection.json
```

在仓库外编辑两个 selection JSON 后，先要求它们绑定同一个父 manifest、具有不同且已审核的任务合同，并且训练 family 完全互斥；工具不审查合同内容或 reviewer 身份：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/slice_response_sft_train_families.py check-pair \
  --input-dir /tmp/book25-response-sft-v1 \
  --selection-a /tmp/book25-knowledge-selection.json \
  --selection-b /tmp/book25-persona-selection.json

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/slice_response_sft_train_families.py slice \
  --input-dir /tmp/book25-response-sft-v1 \
  --selection /tmp/book25-knowledge-selection.json \
  --output-dir /tmp/book25-response-knowledge-slice

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/slice_response_sft_train_families.py slice \
  --input-dir /tmp/book25-response-sft-v1 \
  --selection /tmp/book25-persona-selection.json \
  --output-dir /tmp/book25-response-persona-slice
```

selector 校验父 manifest、train/dev 文件的 hash、行数、样本 ID、family、审核字段和消息格式；holdout 仅按 manifest hash 校验并原字节复制，不解析其中的样本或目标。它只从父 train 复制被选中的完整 family，绝不把 dev/holdout family 挪进训练。两个派生数据包的 dev 与 holdout JSONL 按字节复制同一父 split，因此来源 adapter 和合并 adapter 可在相同样本上比较。manifest 记录父 manifest、selection、selector 脚本 hash、真实合同文件路径/hash、合同审核门、选择理由、审核者和 family 血缘。工具会核对合同文件存在且实际 SHA-256 与 selection 一致，但不判断合同语义、组织审批效力或 reviewer 身份。

若训练 family 太少，先按相应已审核合同补造更多边界/难例、逐条复核并重新导出共同 manifest；不要放宽 family 隔离，也不预设一个对所有任务都适用的最低样本阈值。查看 selector 输出的 family/行数及评估维度计数，再决定训练预算，并将小样本过拟合风险写入实验记录。通过准入后才分别训练源 LoRA；下面只是相同底座和起始预算的示例，实际 max steps、学习率和轮数应根据数据规模、显存和 dev 错例调整，结果仍须走后续逐样本盲审：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-knowledge-slice \
  --output-dir /tmp/book25-knowledge-response \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora --lora-targets all-linear --lora-rank 8 --lora-alpha 16 \
  --loss-scope assistant_only --max-steps 200 --eval-steps 100 --save-steps 100 \
  --batch-size 1 --gradient-accumulation-steps 8 --learning-rate 2e-5 \
  --seed 42 --precision fp16 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-persona-slice \
  --output-dir /tmp/book25-persona-response \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method lora --lora-targets all-linear --lora-rank 8 --lora-alpha 16 \
  --loss-scope assistant_only --max-steps 200 --eval-steps 100 --save-steps 100 \
  --batch-size 1 --gradient-accumulation-steps 8 --learning-rate 2e-5 \
  --seed 42 --precision fp16 --local-files-only
```

这些命令成功后，才有可供本节合并实验使用的来源 adapter 与 run report。两个分支必须保存各自数据 manifest、合同与 adapter hash；训练失败或 dev 表现不理想也要保留报告，不能因本节计划了 merge 就假定它们已具备专长能力。

进入合并前安装固定的合并依赖；PyTorch 设备轮子需与目标 CUDA 环境另行匹配：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-task-vector-merge.txt
```

下面的路径表示两份**未来经过审核并实跑**的专长 adapter。此处不虚构当前尚无的模型产物或合并结果：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py \
  --adapter knowledge=/tmp/book25-knowledge-response/final_model \
  --run-report knowledge=/tmp/book25-knowledge-response/run-report.json \
  --adapter persona=/tmp/book25-persona-response/final_model \
  --run-report persona=/tmp/book25-persona-response/run-report.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method linear --weights 1.0 1.0 --precision fp16 \
  --output-dir /tmp/book25-adapter-merge-linear --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py \
  --adapter knowledge=/tmp/book25-knowledge-response/final_model \
  --run-report knowledge=/tmp/book25-knowledge-response/run-report.json \
  --adapter persona=/tmp/book25-persona-response/final_model \
  --run-report persona=/tmp/book25-persona-response/run-report.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method ties --density 0.5 --majority-sign-method total \
  --weights 1.0 1.0 --precision fp16 \
  --output-dir /tmp/book25-adapter-merge-ties --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py \
  --adapter knowledge=/tmp/book25-knowledge-response/final_model \
  --run-report knowledge=/tmp/book25-knowledge-response/run-report.json \
  --adapter persona=/tmp/book25-persona-response/final_model \
  --run-report persona=/tmp/book25-persona-response/run-report.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method dare_linear --density 0.5 --weights 1.0 1.0 --seed 42 --precision fp16 \
  --output-dir /tmp/book25-adapter-merge-dare-linear-seed42 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py \
  --adapter knowledge=/tmp/book25-knowledge-response/final_model \
  --run-report knowledge=/tmp/book25-knowledge-response/run-report.json \
  --adapter persona=/tmp/book25-persona-response/final_model \
  --run-report persona=/tmp/book25-persona-response/run-report.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method dare_ties --density 0.5 --majority-sign-method total \
  --weights 1.0 1.0 --seed 42 --precision fp16 \
  --output-dir /tmp/book25-adapter-merge-dare-ties-seed42 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py \
  --adapter knowledge=/tmp/book25-knowledge-response/final_model \
  --run-report knowledge=/tmp/book25-knowledge-response/run-report.json \
  --adapter persona=/tmp/book25-persona-response/final_model \
  --run-report persona=/tmp/book25-persona-response/run-report.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method dare_linear --density 0.5 --weights 1.0 1.0 --seed 43 --precision fp16 \
  --output-dir /tmp/book25-adapter-merge-dare-linear-seed43 --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py \
  --adapter knowledge=/tmp/book25-knowledge-response/final_model \
  --run-report knowledge=/tmp/book25-knowledge-response/run-report.json \
  --adapter persona=/tmp/book25-persona-response/final_model \
  --run-report persona=/tmp/book25-persona-response/run-report.json \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --method dare_ties --density 0.5 --majority-sign-method total \
  --weights 1.0 1.0 --seed 43 --precision fp16 \
  --output-dir /tmp/book25-adapter-merge-dare-ties-seed43 --local-files-only
```

PEFT 的 `density` 是**保留比例**，与论文常用的 drop rate $p$ 满足 $\mathrm{density}=1-p$；例如 `density=0.5` 是平均保留一半的候选值，不是保留九成。DARE 使用随机 mask，至少再以另一个 seed 重跑并保留两个工件，避免一次随机结果被当成方法稳定收益。候选权重、density 和 majority-sign 规则只能在预先隔离的 calibration 上选择，holdout 只在选择冻结后使用。合并器生成 `adapter/` 与 `merge-report.json`，记录源 adapter/run-report hash、方法、系数、density、seed、运行时版本及 GPU 峰值；`merged_unscored` 只表示工件已生成，不能当作评测通过。

合并 adapter 保存后仍须按普通 LoRA adapter 加载到同一个固定底座上做任务评估。PEFT 的 `PeftModel.from_pretrained()` 支持从本地 adapter 路径重载；本项目复用响应 SFT runner 的 `--eval-only --method lora --adapter-path`，逐行输出 dev 预测并记录 adapter tree hash。[PEFT v0.22.0 PeftModel API](https://huggingface.co/docs/peft/v0.22.0/package_reference/peft_model)说明保存后的 adapter 可按该接口加载；这只是 API 兼容依据，目标容器实际重载仍待用户运行。

当前 `knowledge-persona-samples.draft-v0.4.json` 的响应子集是一个 `assistant_behavioral_response` 任务合同，共 24 个合成样本、12 个 challenge family；源样本没有单独的 knowledge/persona 分类字段，且尚未审核导出。因此先用同一份通过审批的 response-SFT manifest 做所有候选的共同 dev 评估，并依私有 family 映射看分层结果；不能提前假设已有两个独立数据包或合同。若后续审核建立了可解释、互斥的任务子集或独立合同，再各自导出独立 manifest 并重复本闭环。下面路径 `/tmp/book25-response-sft-v1` 仅代表未来获批导出物。所有候选使用同一个 dev split、底座 revision、tokenizer、FP16、runner 和贪心生成设置，holdout 不加载：

```bash
eval_response_adapter() {
  local candidate="$1" adapter="$2"
  CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
    --input-dir /tmp/book25-response-sft-v1 \
    --output-dir "/tmp/book25-response-eval-${candidate}" \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
    --method lora --adapter-path "$adapter" \
    --eval-only --eval-split dev --precision fp16 --local-files-only
}

eval_response_adapter knowledge-source /tmp/book25-knowledge-response/final_model
eval_response_adapter persona-source /tmp/book25-persona-response/final_model
eval_response_adapter linear /tmp/book25-adapter-merge-linear/adapter
eval_response_adapter ties /tmp/book25-adapter-merge-ties/adapter
eval_response_adapter dare-linear-seed42 /tmp/book25-adapter-merge-dare-linear-seed42/adapter
eval_response_adapter dare-linear-seed43 /tmp/book25-adapter-merge-dare-linear-seed43/adapter
eval_response_adapter dare-ties-seed42 /tmp/book25-adapter-merge-dare-ties-seed42/adapter
eval_response_adapter dare-ties-seed43 /tmp/book25-adapter-merge-dare-ties-seed43/adapter
```

再把来源 adapter 与 merge 候选逐对生成 blind packet。下面以 `knowledge-source` 对 `linear` 为例；比较另一个来源或其它 merge 候选时只替换报告名、candidate slug 和输出路径。comparator 会核对完整 dev ID、prompt、维度、生成配置、数据 manifest、底座/Tokenizer/runtime/代码依赖及模型工件 hash，并拒绝不同评估合同：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_response_adapter_eval_runs.py packet \
  --data-dir /tmp/book25-response-sft-v1 \
  --candidate knowledge-source=/tmp/book25-response-eval-knowledge-source/run-report.json \
  --candidate linear=/tmp/book25-response-eval-linear/run-report.json \
  --output-dir /tmp/book25-response-paired-knowledge-linear
```

把 `paired-review-packet.jsonl`、`rating-template.jsonl` 和两份 rubric 发给至少两位独立 reviewer；`private-map.json` 与 `packet-manifest.json` 留在操作者手里。工具要求每道题至少两个不同 `reviewer_id` 并拒绝同一 ID 重复评分，但不验证 reviewer 身份或组织上的独立性，需由项目负责人安排。每位 reviewer 单独填写一份评分文件，再审计：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_response_adapter_eval_runs.py audit \
  --packet-dir /tmp/book25-response-paired-knowledge-linear \
  --ratings /tmp/book25-response-paired-knowledge-linear-reviewer-1.jsonl \
  --ratings /tmp/book25-response-paired-knowledge-linear-reviewer-2.jsonl \
  --output-dir /tmp/book25-response-paired-knowledge-linear-audit
```

审计报告给出逐候选维度均值、关键失败率、成对偏好计数、family 切片及 reviewer 分歧，但不自动选出 winner。它也给出每个候选维度的全 reviewer 完全同分率及比较数、关键失败完全一致率及比较数、偏好分歧样本数和完整评分样本分母。任一 reviewer 要求澄清，该题就不纳入行为分数或一致性分母并记为未决；评分/澄清状态分歧另计。这里的比例只是观察到的原始一致情况，不做机会校正；Cohen's kappa 是针对两位评审名义分类的一种 chance-corrected 指标，但本报告不把混合的 ordinal 维度分、binary 关键失败和 nominal 偏好压成同一个系数。[Cohen (1960)](https://journals.sagepub.com/doi/10.1177/001316446002000104)。这些小样本计数不证明 rubric 有效、标签正确或模型安全；若 reviewer 一致性成为独立研究问题，需按任务尺度、评审人数和澄清/缺失规则另选系数并解释其假设。当前响应合同先保留总体与 family 结果；只有新增数据/审核确立了独立知识、人设或安全合同后，才将它们拆开报告。安全/通用回归另使用第26章既有流程；风险、良性过拒和动作合同继续单独统计，不能把不同任务折成一个“合并分”。候选决策冻结前不打开 holdout。若合并降低了一方能力，保留失败工件和逐例证据，并与保留多个 adapter/路由的部署成本比较；不必强迫一个 adapter 取代专长模型。

这条实操只验证 PEFT v0.22.0 的 LoRA adapter 组合实现。若项目后续有多个兼容的完整微调模型，并需要研究全模型 Task Arithmetic/TIES/DARE，就应另行读取完整 checkpoint、显式计算 task delta、运行全权重算法并测量 RAM/磁盘/耗时；不能将当前因子级 LoRA 合并说成该实验的替代品。当前没有两份已批准、同底座的专长 adapter，也没有目标机合并、重载、资源或行为评估结果。

## 27.6 冻结开发集决策，再开启保留集

一次可复核的选择按顺序完成：

1. **登记候选身份。** 保存基座 ID/revision、方法、训练数据 lineage、adapter 或 checkpoint manifest hash、父 checkpoint 和 run report。候选身份变了就新增条目，不覆盖旧结果。
2. **冻结开发集合同。** 明确哪些评估合同要比较、每个合同适用哪些候选、硬门和指标定义。发现错误可以修协议，但旧评测随旧版本留档，不能把修过 rubric 的结果当作原条件。
3. **先跑 calibration/dev。** 处理评估器失准和开发集上的错误定位。确认模型选择和生成条件冻结后，selection 记录才改成 `frozen`，并计算本轮候选集 hash。
4. **按候选逐条做决定。** 选中的候选记录 `selected` 和理由；其他候选记录 `not_selected`、`kept_as_reference` 或 `blocked`，并解释是质量、回归、资源、证据不足还是工程兼容性导致。方法被淘汰不等于该方法没有实操，覆盖台账仍要登记其真实运行和复盘。
5. **最后用 holdout 作一次确认。** 第26章红队脚本需要明确的 `--model-selection-frozen` 才能预测 holdout。只对已选定 candidate 开启；若 holdout 触发拒绝条件或重大退化，选择结论作废并启动新一轮，不能反复查看同一保留集直到调出满意数字。

如果当前每个方法还没有共用的行为评估，先报告各自做过什么和缺什么，保持 `pending`；不能因为章节需要收束就写一个推荐 checkpoint。特别是没有批准的人设、安全样本或语言审核时，保持对应列为空并标注未测。

## 27.7 复核覆盖台账，并用真实结果触发下一轮结构调整

模型选型表回答“在目前已测的候选里，哪一个有证据进入下一阶段”；后训练覆盖台账回答“承诺覆盖的每种方法是否真的准备、运行、评估和复盘过”。二者不要合并。DPO 可能被淘汰，但如果没有真实 DPO 运行就不能说已实操；某个成功晋级的 checkpoint 也不替代其他方法的覆盖闭环。

把选择记录中的证据链接回 [后训练实操覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)，再根据已复核结果决定要不要改后续章节。例如：

- 多个方法在可比的 dev 合同上都触发同一个知识版本错误，先修知识合同和 challenge family，再判断是否需要增加数据治理小节。
- SFT 增强任务输出但导致良性安全问题过度拒答，保留两侧逐例证据，检查数据构造与安全 rubric 是否需要拆成独立攻关阶段。
- LLM judge 与人评经常反向，且差异集中在某些语言或边界，先扩人工校准；若它形成独立工作流，再把章纲拆出 evaluator 校准章节。
- 同一方法无法在目标设备运行，记录兼容版本、替代实现、失败和资源峰值，再判断要改运行路线、换较小模型还是增加资源排查章节。

这些是目录调整的触发示例，不是预定的新增目录。本章当前七节也不是固定合同；等候选运行、盲审和异机结果出现后，再判断这里是否需要拆出“评估器校准”“模型卡/发布审查”、完整权重 task-vector 合并或其他实质章节。若结果尚未到手，就记录缺失证据和需要回传的材料，不提前写实验结论。

目前没有目标机器的训练 checkpoint、两份获批的同底座专长 adapter、跨方法预测或用户回传的评估结果；本轮已交付账本/审计器、uniform soup runner、PEFT LoRA adapter 组合 runner、人工批准的 train family selector 与对应静态文稿。family selector 尚无真实获批 manifest 可供运行；Greedy soup 的组成决定、linear/TIES/DARE adapter 运行、独立 holdout 和成本复盘也未执行。后续需要回传样本审核/导出结果、候选和 parent revision、数据/evaluation manifest、dev 逐项结果与 family 错例、人工盲审及分歧、合并输入/输出 hash、资源日志、选型理由和冻结标记。模型选择仍待用户实际运行与复核。family 切片边界见[研究记录](../../research/book-25-vertical-post-training/book25-response-sft-family-slices-evidence-2026-12-18.md)；人工评分一致性字段与限制见[pairwise 一致性研究记录](../../research/book-25-vertical-post-training/book25-human-pairwise-agreement-evidence-2026-12-18.md)。
