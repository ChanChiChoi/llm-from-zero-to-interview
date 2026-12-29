# 第二十一章：用过程监督检查中间决策

前面我们把一个可验证的最终结果接进了 RLVR/GRPO：固定 source event 的动作名是否与数据记录一致。这个奖励能回答“最后输出对不对”，看不到模型中途是否读错字段、选错规则版本，或算错时间后碰巧落在同一个最终动作上。过程监督（process supervision）和过程奖励模型（process reward model，PRM）就是用来检查这类中间步骤的工具。

本章会做一条小而完整的工程支线：创建明确标注为虚构的版本化规则题，构造可审计的步骤轨迹，逐条审标签，按问题家族划分数据，分别训练过程评分器和 outcome-only 评分器，再用规则校验器作基线，比较几种候选排序/奖励组合。项目的真实业务政策仍未审批，因此这条支线只能演示工程方法，不能产出客服可执行的业务知识。

## 21.1 先确认 outcome reward 看不到什么

本项目当前获准使用的第一个自动奖励，是固定 ABCD `raw_action_event` 的 source-event 复现。它严格回答“数据源在该条已知为动作事件的记录中写了哪个动作名”。如果候选轨迹的最后一个动作名碰巧正确，这个二元 outcome reward 不区分模型是正确读取了证据、错误计算后猜中，还是套用了过时规则。

为把缺口变成可测问题，我们临时建一套**完全虚构**的物流延迟规则：版本 1.0 在 2026-12-01 前有效，阈值为 48 小时；版本 1.1 从 2026-12-01 起生效，阈值改为 24 小时；缺少有效时间戳、时间顺序冲突或没有任何生效版本时，都不能猜测阈值，必须转入对应的 unknown 候选处理。这些日期、阈值和处理动作都只是样本设计值，不是物流行业常识，也不是任何企业政策。

看一个最能说明问题的案例：决策时点是 2026-12-08 12:00Z，最后更新时间是当天 02:00Z，经过 10 小时。当前有效版本 1.1 的阈值是 24 小时，候选处理为 `continue_monitoring`。若模型错选旧版 1.0，旧阈值是 48 小时，算出的最终处理仍是 `continue_monitoring`。最终动作完全相同，但版本选择这一步不受当前证据支持。只看 outcome，这两个候选并列；按步骤核对则会标出“规则版本选错”。

这正是 PRM 可能有用的地方：它尝试给每个可检查步骤打分，供候选筛选、搜索或奖励组合使用。它不能凭模型生成一段听起来合理的解释，就证明中间推理真实、完整或符合业务策略。

## 21.2 先定义可观察步骤，再谈“过程”

本项目把一条轨迹拆成五个外部可审计记录：

| 序号 | 步骤 | 本样本检查什么 |
| --- | --- | --- |
| 1 | `facts` | 是否准确读取决策时点和更新时间，并区分承运记录字段与未核验的客户口述时间 |
| 2 | `version` | 是否按决策时点选中唯一有效的规则版本；无匹配版本时是否停止猜规则 |
| 3 | `elapsed` | 是否按有效带时区时间计算经过秒数；未来时间、缺字段和无时区输入是否保留 unknown |
| 4 | `rule` | 是否引用选中版本并使用 `<` 与 `>=` 的正确边界 |
| 5 | `decision` | 候选处理是否符合该规则；文本特别注明它不是已获批的真实动作许可 |

这里记录的是字段读取、版本选择、算术、规则引用和候选处理。它不是要求模型公开私有思维链（chain-of-thought），也不是把自由文本理由当成可靠标签。真实系统若要检查身份验证、权限、确认顺序或安全升级，应先有明确的业务状态、证据来源和审核通过的规则；不能把本章的五步模板复制过去就当作事实。

轨迹评分器只对当前步骤可见的证据和前序可审计记录作判断。这样能避免把后续答案泄漏给早期步骤。例如，版本选择那一步不应看到后来模型如何处理；本项目的输入构造会保留 prompt、此前步骤前缀和当前步骤，不追加后续步骤。

## 21.3 标签合同：正确、错误与不可裁定

PRM 的训练难点不只是模型结构，而是“什么算一步”和“谁有权判这一步”。本项目采用内部二元训练标签：

- `+1`：当前步骤与可见字段及虚构规则相符；
- `-1`：当前步骤错误、使用了非有效规则，或缺少依据却作了确定断言；
- `0`：审阅者仅凭给出的虚构合同无法裁定。`0` 不转成负例，而是从二元分类训练中排除；构建器另写 `process-eval-*`，保留完整五步并将这类行的 `label` 设为 null，避免评分时因跳过未知步骤而虚增整轨分数。

这份合同是**本项目的标注选择**。不要把它与 OpenAI PRM800K 的 `-1/0/+1` 解释混为一谈：PRM800K 将 0 用作没有构成错误、但也没有推进解题的步骤；这里用 0 表示无法裁定。复用公开标签时必须沿用对应数据的含义，不能只按数字合并。

v0.1 的 12 个案例家族保留为可复现的历史草稿。随后从项目合同缺口出发新增 v0.2 挑战：承运更新时间晚于决策时点；决策时点没有任何生效规则；客户口述时间与承运字段冲突但最终动作相同；客户口述时间跨过 24 小时阈值；承运字段缺失但客户给出时间；带不同时区偏移的等价时间。新问题不是继续改已有样本的日期，而是测试证据来源、时间顺序和规则覆盖范围。

v0.2 为 18 个 family 生成四种通用候选，再为三个客户时间案例各加一条“错误采用未核验时间”的轨迹，并为时区案例加一条“忽略时区偏移”的轨迹，共 76 条轨迹、380 个步骤标签。当前模板标签计数是 287 正、93 负；整轨 outcome 标签是 48 正、28 负。这些是确定性生成器写入的草稿统计，不是人工批准标签、模型输出或模型效果。生成报告将 `promotion_eligible` 设为 `false`，全部样本仍须逐条人工复核。

尤其要审查以下情况：

1. 中间步骤错、最终动作相同：步骤标签应有负例，但 outcome 可为正例。
2. 旧版本恰好没有改变最终动作：outcome-only 信号会把版本错误藏起来。
3. 缺少、无时区、晚于决策时点的承运时间：不得推算一个“看起来合理”的经过时间；客户口述不能填补它。
4. 阈值恰好相等：规则是 `>=`，不能误写为 `>`。
5. 没有生效规则版本：即使经过时间能算出，也不能借用相邻版本阈值。
6. 无法从样本合同裁定：改为中性/不可裁定，不能靠作者直觉补标签。

### 审核与分组切分

运行生成器后，它会在仓库外写入 `prm-trajectories.draft.jsonl`、`prm-review-packet.md`、`generation-report.json` 和 `prm-approval-template.json`。审核包按建议 split 和 challenge family 排列，汇总案例字段、prompt、轨迹候选、五个步骤的文本/标签/错误码/结构化值/证据引用，方便逐例审核，不必在大段 JSONL 中来回搜索。审核包是只读视图，报告记录其 SHA-256；审批仍绑定规范轨迹 JSONL 的 hash。审阅者要检查原始 JSONL 与审核包，逐轨迹核对标签、证据、候选动作和整个家族分配；若修改场景或轨迹，必须重新生成整批数据并重新审核，不能沿用旧 hash 的批准。

v0.2 模板建议将 12 个 family 分给 train、3 个给 dev、3 个给 holdout；这些只是待审建议。一个 family 的所有候选变体必须留在同一 split，避免近乎复制的变体跨集合。分组的目的在于测新案例家族，而不是测同一底稿的轻微改写；scikit-learn 对 group split 的接口也以 group label 作为切分单位。本批 split 仍由人工在 hash-bound 审批侧车中复核，不能把生成器的建议当成独立随机抽样或充分泛化证据。只有审阅者在**这份模板副本**中填写精确轨迹 ID、审核者别名、时间、审核说明、家庭切分审查和“仅限个人虚构试验”的批准决定，`build` 才会导出训练文件。这个批准只授权该批虚构样本做个人实验，不批准虚构规则进入真实业务。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_prm_data.py generate \
  --scenario-config projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/process-supervision/prm-scenarios.draft-v0.2.json \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.2.json \
  --output-dir /tmp/book25-prm-draft-v7
```

先查看 `/tmp/book25-prm-draft-v7/generation-report.json` 中的规范 JSONL 与审核包 hash，再对照 `prm-review-packet.md` 审阅每条轨迹。只在 `/tmp/book25-prm-draft-v7/prm-approval-template.json` 的个人副本中填写审核结果；审核并填写后，再构建数据：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_prm_data.py build \
  --trajectories /tmp/book25-prm-draft-v7/prm-trajectories.draft.jsonl \
  --approval /tmp/book25-prm-draft-v7/prm-approval-template.json \
  --output-dir /tmp/book25-prm-data-v2
```

生成器按审批文件中的精确轨迹 ID、场景配置 hash 和规则知识 hash 检查批准是否对应本批数据，并按 family 输出二元训练用 `process-*`、完整五步评分用 `process-eval-*`、整轨标签用 `outcome-*` 文件及 manifest。过程训练/验证文件不含中性行；过程 scorer 和规则 scorer 的评估文件保留中性行，对无法裁定的轨迹不计算首错准确率，步骤二元指标只统计已裁定标签。脚本不允许把 holdout 加进训练；每个二元 split 都必须同时包含正负类。当前每个 split 仅有少量 family，这批虚构模板不能据此估计真实业务泛化能力。

## 21.4 训练一个小型步骤评分器，并做 outcome-only 对照

这里的工程实现是一个小型**判别式序列分类器**：Qwen2.5-0.5B-Instruct 接二分类头，预测当前步骤“正确/不正确”的分数。LoRA 默认训练注意力和 MLP 投影，同时把新建的 `score` 分类头保存进 adapter；仅保存 LoRA 矩阵、遗漏随机初始化分类头，会得到无法复用的评分器。脚本也支持全参数方式，可在相同数据和评价条件下单独记录资源差异。

这不是复现 PRM800K 的数据、标注或原始训练规模，也不是从通用聊天模型直接复制一个成熟的生产 PRM。它是本项目的小数据工程适配。训练依赖固定在 `requirements-prm.txt`；PyTorch wheel 要按目标机 CUDA/CPU 环境单独安装。模型默认固定到 Qwen2.5-0.5B-Instruct 的 commit `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`。

先在目标容器装好与设备匹配的 PyTorch，再装项目依赖，并做不加载权重的检查：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-prm.txt

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_prm.py \
  --data-dir /tmp/book25-prm-data-v2 \
  --output-dir /tmp/book25-prm-process-lora-v2 \
  --supervision process \
  --training-mode lora \
  --preflight-only
```

若预检通过，在同一依赖环境训练过程评分器：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_prm.py \
  --data-dir /tmp/book25-prm-data-v2 \
  --output-dir /tmp/book25-prm-process-lora-v2 \
  --supervision process \
  --training-mode lora
```

再以同样的 base revision、LoRA 模式、seed 和训练配置训练 outcome-only 模型。它看整条可审计轨迹，只学最终 outcome 标签，作为 ORM（outcome reward model，结果奖励模型）对照：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_prm.py \
  --data-dir /tmp/book25-prm-data-v2 \
  --output-dir /tmp/book25-prm-outcome-lora-v2 \
  --supervision outcome \
  --training-mode lora
```

两种模型使用相同案例家族和 base，但监督粒度、训练行数和输入长度不同，所以它不是“只改一个变量”的完美因果实验。报告必须同时保留每种监督方式的行数、长度、类别权重、训练步数与资源。若要严谨比较标签效率，可再按轨迹数或 token 预算做匹配对照，而不是只看相同 epoch 数。

预检只核对依赖版本、数据 manifest、hash、family 泄漏、类别和设备信息；只有显式加 `--preflight-load-model` 才会下载/加载模型来检查分类头。训练时若有截断，脚本默认拒绝继续；确认受影响样本并做记录后，才可使用 `--allow-truncation`。报告里保存训练/验证指标、token 截断、LoRA 可训练参数、显存、耗时、模型和数据 hash。

## 21.5 用同一 dev 集比较三种判断来源

本章并行保留三种判断器，职责不同：

| 方法 | 它能检查什么 | 本样本的限制 |
| --- | --- | --- |
| 规则校验器 | 将结构化字段与明确规则逐项比对，可精确指出版本、秒数、阈值或动作不符 | 本题规则和输入都结构化且完全明确；真实对话里的隐含语义、冲突证据仍需另做解析/人工复核 |
| ORM | 根据完整轨迹预测最终 outcome 标签 | 对“过程错、结果碰巧正确”可能给高分 |
| PRM | 对可观察的每步前缀预测步骤正确性 | 依赖步骤定义与高质量步骤标签；小样本容易记住模板和措辞 |

先分别在 dev 上评分。PRM 报告每步 accuracy、balanced accuracy、正类/负类召回、Brier、描述性 ECE、首个错误步骤位置准确率，以及用步骤分数乘积和最小步骤分数排序的 top-1。ORM 另报最终标签指标和按最终 outcome 分数选候选的 top-1。这里的 10-bin ECE 只作为小样本描述，不足以证明校准可靠。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_prm.py \
  --run-dir /tmp/book25-prm-process-lora-v2 \
  --data-dir /tmp/book25-prm-data-v2 \
  --split dev \
  --predictions /tmp/book25-prm-process-dev.jsonl \
  --report /tmp/book25-prm-process-dev-report.json

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_prm.py \
  --run-dir /tmp/book25-prm-outcome-lora-v2 \
  --data-dir /tmp/book25-prm-data-v2 \
  --split dev \
  --predictions /tmp/book25-prm-outcome-dev.jsonl \
  --report /tmp/book25-prm-outcome-dev-report.json

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_prm_rules.py \
  --data-dir /tmp/book25-prm-data-v2 \
  --split dev \
  --predictions /tmp/book25-prm-rules-dev.jsonl \
  --report /tmp/book25-prm-rules-dev-report.json \
  --scenario-config projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/process-supervision/prm-scenarios.draft-v0.2.json \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.2.json
```

`score_prm.py` 里的步骤概率乘积是候选排序分数的一个聚合方案，不等同于经过校准的轨迹正确概率；随着步骤数量增加，乘积会自然变小。因此脚本还输出最小步骤概率。`score_prm_rules.py` 是对本批结构化字段写成的确定性校验基线，不判断自由文本的语义推理，也不代表已批准的业务规则。

接着在完全相同的 dev 轨迹组上比较规则 outcome、训练出的 ORM、PRM、关键步骤硬门和组合分数：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_prm_rewards.py \
  --prm-predictions /tmp/book25-prm-process-dev.jsonl \
  --prm-report /tmp/book25-prm-process-dev-report.json \
  --outcome-predictions /tmp/book25-prm-outcome-dev.jsonl \
  --outcome-report /tmp/book25-prm-outcome-dev-report.json \
  --rule-predictions /tmp/book25-prm-rules-dev.jsonl \
  --rule-report /tmp/book25-prm-rules-dev-report.json \
  --predictions /tmp/book25-prm-combined-dev.jsonl \
  --report /tmp/book25-prm-combined-dev-report.json \
  --threshold 0.5
```

对照报告包含规则 outcome-only、学习型 ORM outcome-only、PRM-only、规则 outcome × PRM、ORM × PRM，以及以关键步骤阈值作硬门的候选排序。排序时按分数降序；同分按 trajectory ID 确定性打破平局，所以也要报告 tie group 数，不能把平局中的任意胜者讲成模型偏好。

不要只看 top-1。对 dev 错误逐条查看：PRM 是否真的找到首个错误；规则校验器是否已把任务做成纯结构化程序题；旧规则和新规则落在同一结果桶时 ORM 是否失明；最低分是不是只反映格式或固定短语；小家族切分中的一个样本是否左右了整体比例。v0.2 的 dev 只有三个 family，任何百分比都非常不稳定，应作为调试线索，不作为晋级结论。

## 21.6 冻结后再看 holdout，决定信号是否值得接入后续训练

只有模型、阈值、聚合方式和奖励组合都在 dev 上冻结后，才运行一次 holdout。过程模型、结果模型和规则校验器分别用 `--split holdout --confirm-holdout-frozen` 评分；组合比较也加相同确认参数。任何看过 holdout 后的改动，都需要新的独立 family 集合，不能继续把旧 holdout 当未见数据。

后续可把合格 PRM 分数接入候选搜索或 RL reward，但要做独立的 reward hacking 检查：模型能否通过复述固定步骤文本骗过评分器？错误步骤是否能用无害措辞隐藏？过程奖励是否把冗长轨迹偏好成高分？对未知或高风险步骤是否能输出 abstain，而不是硬给分？必须将“判断步骤对错”的评分器和真正任务成功的 outcome verifier 同时保留，避免只优化 PRM 分数。

若规则校验器在结构化任务上更准确且更便宜，本项目就不应为了有神经网络而强行让 PRM 进入主线。PRM 的实用价值要在规则写不尽、需要对语义步骤作泛化判断时，通过独立人工标注的 family、盲审轨迹和下游收益体现出来。反之，如果 PRM 只记住生成模板、不能定位错误，保留失败结论同样是一次有效实验。

## 21.7 本章实际交付边界与下一轮数据

当前已交付合成场景配置、逐例审核模板、hash-bound 数据构建、LoRA/全参数分类器训练入口、过程/结果评分、结构化规则基线和候选奖励组合比较代码。初始数据草稿由脚本生成，**尚未完成逐例人工批准，不能进入训练导出**。本章的代码与命令仍待目标容器预检和训练；目前没有模型指标、显存、耗时、真实 PRM 泛化或方法晋级结论。

v0.2 将“数据值能算出来”与“数据来源可信、该时点有规则可用”拆成不同判断。确定性规则校验器很可能仍是这些结构化字段的强基线；神经 PRM 需要进一步证明它能泛化到自然语言证据冲突，而不是只学会模板。若首轮结果显示规则方案更合适，就保留“何时不要训练 PRM”的方法选择结论；若人工标注、未知状态处理或 GRPO reward 连接形成独立工作流，再基于新证据调整本章结构，或拆章/增章。当前小节与章节目录仍是工作地图。

v0.2 已覆盖未来承运时间、规则空档、未核验客户时间、缺失权威字段和时区偏移。下一批应由逐例审核和后续运行错误驱动：例如多来源版本冲突、用户更正前序事实、关键确认缺失但结果碰巧正确、权限/安全升级前置、多语言歧义。每个新 family 都需来源合同、标签依据、人工复核和 split 身份。只有经项目责任人批准的规则才能成为业务训练标签；新造的歧义或攻击样本继续显式标为合成。若触发点改变了工作流程，就实际更新章纲或章节安排，不把当前目录当封版依据。

项目当前虚构规则、数据 schema、命令和目标容器回传清单见[项目入口](../../projects-25-vertical-post-training/customer-support-workflow/README.md)与[过程监督研究记录](../../research/book-25-vertical-post-training/book25-ch21-process-supervision-prm-evidence-2026-12-10.md)。本章位置和内部分节也是工作地图：容器运行、人工审批、评分错误或下游 RL 连接若带来新事实，应按证据修改目录、拆分或新增章节。

## 参考资料

- OpenAI, [“Let’s Verify Step by Step”](https://cdn.openai.com/improving-mathematical-reasoning-with-process-supervision/Lets_Verify_Step_by_Step.pdf)。论文比较过程监督与结果监督的实验仅限其 MATH 数学任务、模型与评估设置；其结果不是本项目客服流程的收益保证。
- OpenAI, [PRM800K 官方数据仓库](https://github.com/openai/prm800k)。用于核对公开过程标签与数据字段；仓库标注约定不等同于本章的 synthetic review contract。
- Wang et al., [“ProcessBench: Identifying Process Errors in Mathematical Reasoning”](https://arxiv.org/abs/2412.06559)。过程评分器的错误定位需要独立评估，跨任务/难度泛化不能想当然。
- Python 3.12, [`datetime` 文档](https://docs.python.org/3.12/library/datetime.html)。区分 aware/naive 时间；本项目只接受带时区输入并先统一到 UTC。库接口说明不决定实际业务的时间来源权威性。
- scikit-learn, [`GroupShuffleSplit` 文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)。说明按 group label 产生训练/测试索引；本项目用 challenge family 作为分组单位是项目切分决定，不代表三组 holdout 已足以证明泛化。
- Kaufman et al., [“Leakage in Data Mining: Formulation, Detection, and Avoidance”](https://doi.org/10.1145/2020408.2020496)。支持将预测时合法可用的信息与未来信息混入区分；本章把承运更新时间晚于 `as_of` 作为显式数据合同错误的设计，仍是合成任务规则，不是论文对本项目数据的实证判断。
- Lightman et al., [“Let’s Verify Step by Step” arXiv 记录](https://arxiv.org/abs/2305.20050)。
