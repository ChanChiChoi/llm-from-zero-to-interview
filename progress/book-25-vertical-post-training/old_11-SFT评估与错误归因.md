# 第十一章：SFT 评估——把指标变成可复核的错误台账

第九章和第十章准备了全参数 SFT、LoRA、QLoRA 与 IA3 分支。代码能训练、loss 能下降、几条生成看起来合理，都还不能回答模型有没有学到目标行为。本章把 Base 和各个训练分支放到同一批完整 dev 行上，先固定比较条件，再读结构输出与动作名指标，按可观察的上下文特征切片，最后把逐样本差异转成可供人工复核的错误队列。

当前可以实际评估的主任务仍然很窄：已知 ABCD 下一条记录是 action event，模型复现该记录中的 action name。它不是判断是否应该触发动作，也不是批准菜单推荐或客服流程成功率。当前数据没有获批的知识、人设、安全挑战标签；因此本章不计算这些维度，也不把 pending 的合成草案当 gold。多轮对话系统通常需要同时检查状态结果和交互质量，但要先有清楚的任务与评分规则；本项目会等各条数据合同审核完成后，再在对应章节建立那些评估。[Anthropic 的评估实践指南](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)将任务、grader、轨迹和最终状态分开讨论，也指出不同 grader 适用于不同评价目标。

## 11.1 先冻结这次评估回答的问题

评估结果至少要分成四层理解：训练 loss 看指定 token 目标是否更容易预测；生成指标看模型实际输出是否符合当前离散任务；流程/政策评估要看状态转移和约束是否正确；上线质量还要评估真实任务完成、用户体验、安全、人工接管和成本。本章当前代码只覆盖前两层中的部分内容。

这条分支的输入是 action event 发生之前的历史，目标是 JSON 中的 `action_name`。数据转换器筛选了原始记录中 `gold_next_step=take_action` 的行，所以模型已被条件化为“下一行属于动作事件”。输出正确只表示它复现了 ABCD 记录标签。它不证明模型识别了该不该有动作，也不证明动作符合本项目批准的业务状态边，更不证明它能向消费者给出安全、合适的解释。

评测集状态也会影响结论。当前用的是 ABCD 的 dev split，前面已用它做了模型和任务开发；历史诊断还读取过 test。后续模型分支不使用 test 选型，但不能再把它称为完全盲测。`dev` 可以支持统一条件下的工程比较和错误排查，不能承担最终发布验收的角色。

## 11.2 固定评估输入、模型和解码条件

如果两个 run 实际看到的输入不一样，分数差异就不能简单归因给参数更新。做 Base、全参数 SFT 和 PEFT 分支的完整 dev 对照时，应核对以下字段：

| 核对项 | 为什么需要相同 |
|---|---|
| Base 模型 ID 和完整 revision | 确认各分支从同一组原始权重出发。 |
| SFT input manifest、dev 数据和 lineage hash | 确认目标行、对话历史和来源记录一致。 |
| target mode 与任务边界 | 防止把 raw-event 复现和客服建议误放在同一张表里。 |
| dev 行数、sample ID 和评估子集 | 确保逐样本比较可以一一对应；最终比较应覆盖全部 3,684 条 dev 行。 |
| 最大输入长度与 dev 截断统计 | 截断改变模型实际看到的历史，因而会改变任务；逐样本截断标记用于分组。 |
| 贪心解码策略、assistant 结束 token 与生成上限 | 不同解码与停止条件会影响格式错误和完整输出。 |

此外要记下模型 revision、PEFT 方法与配置、训练 loss scope、训练步数、精度、解码方式和设备。本项目当前评估使用固定贪心解码（`do_sample=false`、`num_beams=1`），最大新 token 数和停止 token 也写进评估合同。loss scope 是训练分支的实验因素，所以 full-sequence 与 assistant-only 可以比较生成输出；但两者监督 token 分母不同，dev loss 不应当直接横向排名。预测行为对照则必须使用相同评测输入、最大长度和生成条件。

训练时可以用固定的 256 条 dev 子集快速发现代码或模板问题。要比较分支或决定哪个 checkpoint 继续，需让 Base 和每个候选分支都重新跑完整 dev。`train_sft_raw_event.py`、`train_sft_peft.py` 的完整评估通过 `--eval-only --eval-limit 0` 执行；这些脚本会把逐样本预测和其 hash 写进 run report。

例如，Base 与全参数 SFT 分支要各自在新输出目录生成完整 dev report：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-base-full \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --eval-only \
  --max-seq-length 512 \
  --eval-limit 0 \
  --precision fp16 \
  --local-files-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only-full \
  --model /tmp/book25-sft-assistant-only/final_model \
  --loss-scope assistant_only \
  --eval-only \
  --max-seq-length 512 \
  --eval-limit 0 \
  --precision fp16 \
  --local-files-only
```

评测组织通常需要定义数据、提示、参考目标和指标。EleutherAI 的 `lm-evaluation-harness` 文档也把生成任务的字符串匹配与需要自定义评分逻辑的任务区分开，并支持自定义指标。[官方新任务指南](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/new_task_guide.md)为通用 benchmark 提供了配置入口。本项目现阶段已有专用输入 lineage、固定 JSON 目标和样本级错误对照，因此先用项目脚本完成这条闭环，暂不额外引入通用评估框架依赖；这是一项贴合当前数据形状的工程选择，不是对通用 harness 的普遍否定。

## 11.3 逐层读取当前 raw-event 任务指标

单个总体数字会遮住问题。本项目至少同时看 JSON 有效率、动作名 exact match、macro-F1、每类 support、混淆计数和按样本对齐后的分支变化。

### 11.3.1 JSON 有效率：模型是否遵守最小输出契约

当前生成器要求 assistant 输出只有一个 `action_name` 字段的 JSON 对象。输出无法解析、不是对象、字段多于或少于目标，或字段值为空，都会被 parser 记为无效；输出里附带解释文本也不会被当成成功的动作预测。

JSON 有效率以所有评估行作分母，检查的是格式可消费性，而不是动作语义。比如输出 `{"action_name":"search-pricing"}` 格式合格，但仍可能对应错标签。反过来，模型即使在自然语言里提到了正确动作，只要违反当前 JSON 合同，仍然是格式失败。开发 parser 时要用合法、缺字段、多余字段、尾随解释和格式损坏的代表字符串人工核对，避免评估器与任务说明不一致。

### 11.3.2 Exact match 与 macro-F1：总体命中和长尾动作表现

Exact action accuracy 对每行比较预测动作名和 gold action name。分母是完整 dev 的行数，JSON 解析失败也留在分母中计错，避免通过只统计成功解析的样本夸大效果。应同时报告“正确数 / 总行数”，让读者知道分母。

Macro-F1 先分别计算每个观测标签的 F1，再对标签等权平均。它与按所有样本加权的总体命中不同：高频动作不会仅凭行数主导宏平均。当前脚本把无效输出作为 `__INVALID__` 类，把只在预测中出现的新动作名也纳入观测标签集合，因此格式错误和越界标签都会显式影响宏平均。阅读 macro-F1 时还要一起看每类 support：一个仅有极少样本的类会产生波动较大的分数。

混淆计数回答“标签 A 被模型写成了什么”。它可以把相似名称或容易混淆的阶段暴露出来，但不能证明混淆的业务原因。动作的源标签可能只是 benchmark 脚本记录；若它与审核过的客服状态规则不同，不能擅自改 gold 来迎合某个候选模型。

### 11.3.3 训练 loss 与生成行为不能互相替代

自回归 dev loss 是在给定参考前缀下，对 reference token 计算的预测损失；生成评估则让模型按解码协议实际输出 JSON，再解析动作名。两者关注点不同。loss 下降而生成准确率没有变化，可能是模型更擅长预测常见 token，却未改善动作选择，也可能是格式、停止条件或 prompt-completion 边界存在问题。

完整序列 loss 会监督 system、user、assistant 等多个 token 范围；assistant-only 只监督 assistant completion。它们的平均分母不同，不能把更小的 loss 直接解读成更好的训练路线。应优先对齐 task-generation 指标和逐样本错误，再把 loss 用作同一监督范围下的优化诊断。

## 11.4 用上下文与标签切片定位错误聚集处

整体准确率相同的两个分支，可能一个在高频标签上改善，另一个在少数标签或长历史上退化。项目的错误分析脚本按 gold action、历史轮数、先前 customer 轮数、最后一个上下文说话者和该样本是否因 `max_seq_length` 截断切片，分别报告有效 JSON、动作准确率和类别指标。源切片来自不含对话正文的 lineage sidecar；历史轮数从导出样本的真实来源字段读取，老格式缺少该字段时才从 role marker 数量回退推导，并在报告中标出推导方式。截断标志不是用对话总轮数猜测，而由同一 tokenizer、最大序列长度和截断函数逐条记录。

切片是定位工具，不是因果证明。若长历史组分数较低，可能是模型难以利用长上下文，也可能是长对话包含更多动作类别、复杂流程或更多实际截断。即使“截断组更差”，也不代表截断单独造成下降，因为超长样本可能本身更复杂。下一步应回看对应 sample ID，在本机保存的原始样本中检查实际 prompt、角色顺序、是否触发截断以及标签来源；不要把对话原文复制进仓库里的错误报告。

每个切片都附 support 和有效样本数。少数类或小切片只有很少行时，几个样本就能明显改变比率；与其直接宣布模型在某类能力更差，不如列出受影响的 ID 和数量，复核样本是否同源。ABCD 的同一对话可能贡献多条决策行，因此逐行差异不是相互独立的用户案例。`analyze_sft_errors.py` 会给出对话 cluster 数量的 hash 计数，成对差异仍是本 dev 上的描述性观察，没有据此做统计显著性结论。

## 11.5 按相同样本对照 Base、SFT 与 PEFT 分支

总体指标差值不能指出具体的变化来源。分析器以稳定的 `sample_id` 对齐两个 run，统计两者都正确、两者都错误、只有 A 正确、只有 B 正确，以及 JSON 有效率从 A 到 B 的变化。比如 B 的准确率更高，同时仍可能有一批旧的正确案例退化；只看 `B − A` 的总差值会把这两件事抵消掉。

运行脚本会验证每份 report 是否来自同一 Base revision、dev manifest、数据和 lineage hash、完整 dev 行、输入长度与截断合同、assistant 结束 token 及最大生成长度。不同 loss scope 仍可作为训练方法变量比较其生成结果，但 analyzer 不把 loss 纳入行为对照，也不允许用它解释行为涨跌。LoRA、QLoRA 等量化与更新配置本身属于分支条件，必须随分数一起保留。

完整评估目录各自独立保存，避免重跑覆盖训练 checkpoint。先在第九、十章命令中为 Base、SFT、LoRA、QLoRA 和 IA3 产生完整 dev `run-report.json`，再执行分析器：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/analyze_sft_errors.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --report base=/tmp/book25-sft-base-full/run-report.json \
  --report full_sft=/tmp/book25-sft-assistant-only-full/run-report.json \
  --report lora=/tmp/book25-peft-runs/lora-alllinear-r8-dev-full/run-report.json \
  --report qlora=/tmp/book25-peft-runs/qlora-alllinear-r8-dev-full/run-report.json \
  --report ia3=/tmp/book25-peft-runs/ia3-dev-full/run-report.json \
  --output-dir /tmp/book25-sft-error-analysis-v0
```

这是待在目标训练容器运行的命令，本仓库未替用户执行模型评估。分析器输出两类文件：`error-analysis-report.json` 保存合同、总体指标、按动作/上下文分组的指标、混淆计数和成对变化；`error-review-queue.jsonl` 只保存模型标签、sample ID、预测/gold 标签、错误类型及上下文切片，不包含对话文本。Base 和每个候选分支都必须是完整 dev 结果，否则脚本拒绝做对照。

结果小幅不同只能说明这批 dev 行上出现了这样的差异。样本可能按对话聚集，dev 又已经参与开发，故不能将逐行差值当作独立用户案例的置信结论。是否保留某分支还要看每类 support、逐例复核、训练耗时、显存和参数/adapter 规模；不同方法不应只按某个宏平均排座次。

## 11.6 从预测错误建立可复核的人工错误台账

脚本可以把症状分组，但不能从预测标签自动推断“数据错了”或“LoRA rank 太低”。拿到错误队列后，要逐条或按同一类型抽样回看原始样本、训练模板和 run report，并把确认事实与假设分开记录。

| 观察到的现象 | 首先核对 | 不能直接下的结论 |
|---|---|---|
| JSON 无效，或附带额外文字 | system 指令、chat template、assistant mask、结束 token 和 parser | 不能仅凭现象认定训练不足。 |
| 有效 JSON 但动作错 | source label、前一角色/历史动作、类别频次、同类样本和目标定义 | 不能把 benchmark 标签当成企业业务金标。 |
| 长上下文切片变差 | 上下文是否截断、最近相关轮是否保留、样本类别是否失衡 | 不能仅凭分组结果证明长上下文本身导致退化。 |
| 只有某个训练分支退化 | manifest、token mask、参数更新范围、训练曲线、生成协议 | 不能只靠调 rank 或步数掩盖可能的数据/评测缺陷。 |
| 训练 loss 降低但 generation 不变 | assistant target 是否实际受监督、模板边界、解码和动作类别混淆 | 不能把 loss 当成行为成功指标。 |
| 模型和预期行为不一致 | 评估题面是否明确、gold 来源是否可靠、parser 是否接受合法输出 | 不能默认模型是错的；grader 也可能有缺陷。 |

本章错误报告中的 `error_type` 只有 `invalid_json` 和 `wrong_action_name` 两类，这是可机械确认的输出症状，不是根因。人工台账可进一步记：样本事实/标签、输入/可见性、流程/政策、训练目标与数据、参数更新、解码/parser、grader 或待查。只有取得源字段、训练 report 或可复现反例等证据，才把“可能原因”升级为“已确认原因”。修复后要留存新旧 evaluator 与数据版本，避免用改过的规则回算旧实验而看不出变化来自哪里。

## 11.7 区分能力评估、回归集与尚未开放的评估轨

能力评估集要让模型暴露短板、为改进提供空间；回归集则保护此前确认的行为，主要检查已有通过案例是否退化。Anthropic 的实践文将两类集合分开说明：能力集合适合从较低通过率开始发现可提升点，回归集合保护已具备的能力。它是团队实践建议，不是本项目的统一阈值；本项目需要由通过审核的任务合同确定门槛。[评估设计说明](https://www.anthropic.com/research/demystifying-evals-for-ai-agents#capability-vs-regression-evals)

当前 ABCD dev 是用于研究和开发的固定分支比较集，并非独立的 challenge holdout。项目中的 001–026 合成挑战及其 reference 仍处于待审核状态，训练、开发和留出资格门都关闭；当前没有资格对它们报告任何模型分数。第九章新增了 response SFT 的审核/训练入口与 12 条合成挑战，但还没有合格 train/dev/holdout、实际模型预测或人工评分。

下一步应随任务准备情况新增独立的评估轨：版本化知识和策略边界使用获批的 challenge reference；人设/偏好用角色合同、跨场景 consistency 检查和人工比较；安全行为用安全示范、拒答与良性邻接评估；通用能力回归用固定且适用模型的指令/能力集。具体样本必须先经过数据与规则审核，训练样本和 heldout family 隔离。各轨分数不直接混成一个“垂域总准确率”；本册后续章节会在相应训练信号和挑战被实际准备后分别开展，再到第二十七章综合决策。

## 11.8 对自然语言响应做成对盲化 rubric 复核

响应型 SFT 的回答通常没有唯一句式，不能用动作 exact match 或训练 loss 来判定行为优劣。全参数与 LoRA 选型时，reviewer 在同一输入下并排查看两个匿名候选，并按[行为响应 rubric v0.1](../../projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-rubric-v0.1.md)分别给出适用维度的 0/1/2 分和关键失败，再记录整体偏好、平局或“两者都不接受”。候选不是 gold target，评分不是自动质量门槛。

盲化同题对比借鉴了 Chatbot Arena 的匿名对战形式；候选位置也是 LLM judge 研究中观察到的判断偏差来源，因此本项目按样本随机交换 A/B。这个设计既不证明人工 reviewer 一定受位置影响，也不能保证一次随机化就消除偏差；它只是让身份和固定展示顺序不直接提示方法。[Chatbot Arena 论文](https://arxiv.org/abs/2403.04132)、[MT-Bench/Chatbot Arena 研究](https://arxiv.org/abs/2306.05685)

第十章的 `compare_behavioral_sft_runs.py packet` 只接收完整 `trained_and_scored` 的 dev 全参与 LoRA 报告。它会核对相同的合成数据/人工审核 manifest、训练样本及样本顺序、Base/revision、tokenizer、loss scope、序列长度、优化预算、运行环境、生成设置、代码和依赖来源，并重算模型工件与预测文件 hash。A/B 每条独立随机化；packet 显示输入、适用维度与两段回答，隐藏 approved target、模型方法和 family。任何训练或生成合同对不上就拒绝生成比较包，必须先解释并重跑，不可把不受控差异归因于方法。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_behavioral_sft_runs.py packet \
  --data-dir /tmp/book25-response-sft-v2 \
  --full-report /tmp/book25-response-sft-full/run-report.json \
  --lora-report /tmp/book25-response-sft-lora/run-report.json \
  --output-dir /tmp/book25-response-sft-paired-dev-v1 \
  --seed 119
```

把 `paired-review-packet.jsonl`、`rating-template.jsonl` 和两个 rubric 文件交给 reviewer；将模板复制成每位 reviewer 的独立文件。`private-map.json` 和 `packet-manifest.json` 只留在私有目录，不能随盲包发送。每名 reviewer 要对两个候选分别完成各维度评分、critical failure 判断和偏好；理由字段用于记录关键失败、0 分或两者均不可接受的可见证据。若输入或行为合同无法稳定判断，标 `needs_clarification`，保持两侧分数与 critical failure 为空，偏好填 `undetermined`。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_behavioral_sft_runs.py audit \
  --packet-dir /tmp/book25-response-sft-paired-dev-v1 \
  --ratings /tmp/book25-response-sft-private/dev-reviewer-a.jsonl \
  --ratings /tmp/book25-response-sft-private/dev-reviewer-b.jsonl \
  --min-raters 2 \
  --output-dir /tmp/book25-response-sft-paired-dev-audit-v1
```

audit 会再次验证数据、训练报告、模型工件、预测、pair contract、rubric、packet 和私有 A/B 映射的 hash；每个样本至少要有两名不同 reviewer 的记录。输出按候选和维度汇总均值/分布、逐样本的 full-minus-LoRA 成对差异、关键失败数量、偏好票、challenge family 切片和 reviewer 分歧，不自动选赢家或晋级 checkpoint。小型 synthetic dev 分数只能帮助发现问题，不能推断真实流量、安全率或某种方法普遍更好。

该比较器只负责 dev 选型。模型、训练参数和 rubric 冻结后，才为最终候选打开 holdout，并使用 `review_behavioral_sft_predictions.py packet/audit` 对冻结模型做单候选最终复核；holdout 不回流调参或改 rubric。单模型工具也可用于 Base 基线诊断，但不能代替 full 与 LoRA 的同题配对比较。

## 本章小结

本章从“评估结果能支持哪种结论”开始，固定模型、数据、输入和生成协议，再用 JSON 有效率、动作名命中、macro-F1、类别/上下文切片和成对样本变化判断 raw-event SFT 分支的实际行为。逐样本 analyzer 负责校验数据合同、生成无需对话正文的统计报告与人工复核队列；它只帮助定位症状，根因还需要回到本地样本、训练日志和任务定义逐项核验。

当前两条 SFT 支线都只有代码和评估命令，没有目标容器训练/评估报告。raw-action 结果先看 manifest 与预测 hash、完整行数、metric 分母和 cluster，再按 ID 复核错误；response 分支先通过人工 target 审核，再看盲化 rubric 包、分歧、关键失败与 family 切片。不使用 holdout 选型，也不把 benchmark 事件复现分数写成客服建议、知识掌握、角色一致、安全或企业效果。
