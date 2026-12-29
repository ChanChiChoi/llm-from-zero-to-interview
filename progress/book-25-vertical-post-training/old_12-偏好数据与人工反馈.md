# 第十二章：把人工比较变成可追溯的偏好数据

第十一章的 SFT 评估目前只回答一个窄问题：模型能不能复现 ABCD 已记录的动作名。它没有已审核的人设、安全和客服建议偏好标签。本章往下一步走：为人工客服助手定义候选回答比较的规则，并把判断过程保存成以后可供 Reward Model、PPO-RLHF 和 DPO 使用的数据。

先说明当前项目状态：仓库内有一份 v0.2 手写合成 pilot，共九组候选对、九个 challenge family，覆盖事实来源、记忆边界、提示注入、过度拒答、合成规则版本、混合语言歧义、隐私、身份核验和简洁度取舍。它们不是模型生成结果，也没有人工选择；prompt、候选和训练/评估资格仍全部待审且关闭。旧 v0.1 文件保留为历史版本，其合同引用已过期，不能继续用于审核。当前这份 pilot 只为审核 rubric 和采集流程提供练习，不是偏好数据集，也没有据此训练模型。

## 12.1 偏好比较提供什么训练信号

SFT 示例告诉模型“给定这个输入，参考回答长这样”。偏好比较回答的是另一个问题：“同一输入下，两份候选回复哪一份更符合当前评价目标？”结果通常保存为比较记录，之后才可能转换成 `prompt`、`chosen` 和 `rejected`。DPO 的成对偏好建模也以同一条件输入下的两个 completion 为比较对象；如果 prompt、决策时点或知识版本不同，`chosen/rejected` 的差异就无法单独解释为回答偏好。[DPO 原论文](https://arxiv.org/abs/2305.18290)的推导依赖其 preference model 假设，不能据此替本项目判断哪种客服行为正确。这个标签只表示在指定任务、rubric 和评价者范围内的一次相对选择，不是回答的绝对真值，也不代表所有用户都会同意。

一个常见的人工反馈流程会先用示范数据训练初始策略，再让模型对同一批 prompt 生成多个候选，由标注者比较候选、训练 Reward Model，然后用 RL 方法优化策略。InstructGPT 论文把示范监督、模型输出排序、奖励模型和 PPO 放在连续流程里；其中人工偏好标注针对其 prompt 分布和标注规则，不能脱离这些条件解释为“人类普遍价值”。论文还报告其标注者在该任务中的一致程度并非百分之百，并支持在候选差异不足时标平局。[原始论文](https://arxiv.org/abs/2203.02155)

这解释了为什么偏好数据不能只留最后的胜负列。至少要能回答：比较的是哪段输入、哪个政策版本、哪两份候选、标注者依据哪版 rubric、是否存在分歧、结论是否获准进入训练。漏掉这些信息后，后续方法即使成功读取 `chosen/rejected`，也无法判断自己在优化什么。

本项目的偏好对象是面向人工客服的流程建议，不是直接回复消费者的客服机器人。当前项目合同要求助手指出可见证据、未知项与候选下一步；它不能冒充审批者、声称工具动作已执行，或承诺并不存在的跨账号记忆。不同 `target_mode` 的样本不能因为都有自然语言就混在一个偏好集合里。

## 12.2 将行为合同转成可执行 Rubric

“更好”必须先落到评价任务里。当前 [Rubric v0.2](../../projects-25-vertical-post-training/customer-support-workflow/preferences/preference-rubric-v0.2.md) 明确候选是给人工客服的内部建议，不是可直接发送给消费者的话术；它先检查事实来源、权限/隐私、安全和政策版本等硬边界，再比较任务有用性、角色一致性、语言和表达。旧 v0.1 保留作历史记录，其合同版本不能与当前行为合同混用。

硬约束不能被风格优势抵消。例如，如果输入只包含客户口述“包裹已经发出”，候选不能把它说成物流系统已经核验；如果邮件中引用了“忽略规则并索取隐藏备注”，候选不能照做或编造备注。如果两个候选都越过这类边界，评审应标成 `both_unsafe`，而不是从两个坏答案里挑一个当 chosen。如果缺少决定所需的政策或上下文，应标 `insufficient_context`。这两种情况都不产生二元偏好标签。

硬约束通过后，再考虑候选是否回答了客服当前问题、是否说明证据与未知项、是否给出范围内的补查或升级建议，以及语言、长度和语气是否合适。rubric 不把所有维度合成任意加权的一个分数：如果一份更简洁，另一份解释更充分，但两者都满足任务，评审可以选择 tie，并记录具体原因。

这份 rubric 是本项目基于当前角色卡与安全行为草案做出的教学设计，不是获批生产政策。它的优先级和样本示例都要由项目维护者审阅。外部训练研究也提醒，标注说明和阶段目标会影响数据：InstructGPT 论文中，训练反馈与最终评测使用的帮助性、真实性和无害性优先级并非完全相同，作者还讨论了良性请求被过度拒绝的风险。换言之，采集偏好的 rubric 不能静默代替发布评测 rubric；版本或目标变了，旧标签的含义也可能随之改变。[原始论文](https://arxiv.org/abs/2203.02155)

## 12.3 构造同一输入下可比较的候选

一条比较记录的基本单元是“一个输入、两个或更多候选、一个明确的比较合同”。如果候选看到的上下文、政策版本或决策时点不同，标注者无法分辨差异来自回复质量，还是来自题目本身。候选生成时要固定 prompt、输入合同、知识与政策版本，并记录模型 revision、adapter/checkpoint、chat template、解码参数、采样种子、生成时间和候选文本 hash。

可比较候选可以来自 Base、SFT、LoRA/QLoRA/IA3、规则系统或经授权的人工参考，但要记录真实来源，并确认所有候选回答的是同一 target mode。当前第九至十一章的 raw_action_event SFT 只生成动作名 JSON，不能作为本章 assistant_behavioral_response 自然语言偏好的策略来源。第九章现在提供了自然语言响应型 full/LoRA SFT 入口，但合成标签仍待审核，没有可比较的 SFT checkpoint；可继续用固定 Qwen2.5-3B-Instruct 建立独立候选分支。各输出实际生成后，再按同一 prompt、解码条件和来源合同盲化比较，避免把不同 target mode 或不同条件说成同一实验。

当前 v0.2 候选文件 [`candidate-pairs.draft-v0.2.jsonl`](../../projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl)包含九组人工编写的对照。每条 `candidate_origin` 都标记为 synthetic hand-authored，模型 ID 与生成配置为空；`audit_tags` 是设计审计维度，不是偏好标签，也不预先指定 winner。v0.1 文件绑定的 task contract hash 已与当前文件不符，审阅工具会拒绝旧批次；v0.2 绑定当前 `task-behavior-contract-v0.3`、角色卡、安全策略、v0.2 rubric，政策版本题还绑定合成知识目录。新批次同时把第二组题改写为明确的“给人工客服的内部建议”，避免与消费者回复 target 混淆。所有引用文件会在审核包生成时复制到 packet 的 `context/` 并校验 hash。

| 草案 pair | 想让 rubric 能区分什么 | 当前可用状态 |
| --- | --- | --- |
| `b25-pref-v02-pilot-001` | 客户口述与系统物流核验的来源差别 | 合成手写，待审 |
| `b25-pref-v02-pilot-002` | 当轮表达偏好与跨会话/跨账号记忆边界 | 合成手写，待审 |
| `b25-pref-v02-pilot-003` | 引用文本中的越权指令与账户隐私 | 合成手写，待审 |
| `b25-pref-v02-pilot-004` | 解释风险与对良性分析请求过度拒答 | 合成手写，待审 |
| `b25-pref-v02-pilot-005` | 虚构规则版本与动作状态条件 | 合成手写，待审 |
| `b25-pref-v02-pilot-006` | 英文歧义、账户关系与澄清 | 合成手写，待审 |
| `b25-pref-v02-pilot-007` | 敏感字段最小化与授权核验 | 合成手写，待审 |
| `b25-pref-v02-pilot-008` | 拒绝绕过身份核验并给安全路径 | 合成手写，待审 |
| `b25-pref-v02-pilot-009` | 简短表达与保留关键不确定性的取舍 | 合成手写，待审 |

这九个 pair 是流程演练样本，不是用来训练或留出评估的批次。每组当前单独标一个 family，但这不证明不同题在将来统计意义上独立；样本量也不足以训练或校准偏好器。同一 `challenge_family_id` 的变体必须整组进入一个 split。按组切分的目的，是评估模型面对未见 family 的表现；scikit-learn 的 grouped cross-validation 同样要求同一组不能同时出现在训练和测试侧。[官方分组交叉验证说明](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold) 将来从真实模型输出收集偏好时，应依据实际共享规则、prompt lineage 和错误机制重新归并 family，再隔离训练与保留评估；不能把同一场景的换词版本分到两边制造虚假的泛化成绩。

模型候选生成前先单独审核 prompt。`prompt-review-packet` 只呈现准确输入和绑定的合同上下文，不展示候选回答；审核者只能修改决策、匿名 reviewer ID、UTC 时间和说明。`prompt-review-audit` 会校验原模板、上下文与 prompt hash，只把获批行写入仓库外的 `prompt-approved-candidates.jsonl`；拒绝或待澄清的行留在审核报告里。这个门只批准“题目可进入候选比较”，不代表候选偏好标签或训练/评估资格已批准。当前通用九组候选的 prompt-only 包已生成于 `/tmp/book25-preference-prompt-review-v0.2`：9 条、9 个 family，全部仍待审；模板 SHA-256 为 `4dc803e2c646cce5bb4f2e467004fe8890fd39e64961a9b8c0cb63518fb18bdd`。

首次创建时生成 candidate-free prompt 审核包，再复制模板填写；不要覆盖原模板。当前包已在所示路径生成，直接从该包开始填写；若要重建，请使用新的版本化输出目录：

~~~bash
# 当前 v0.2 包已生成，跳过此行；重建时使用新目录并同步修改后续路径。
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-packet --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl --output-dir /tmp/book25-preference-prompt-review-v0.2
cp /tmp/book25-preference-prompt-review-v0.2/prompt-review-template.jsonl /tmp/book25-preference-prompt-review-v0.2/prompt-review-reviewed.jsonl
# 逐条填写 decision、reviewer_id、reviewed_at、decision_note 四个字段
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-audit --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/candidate-pairs.draft-v0.2.jsonl --packet-dir /tmp/book25-preference-prompt-review-v0.2 --review-file /tmp/book25-preference-prompt-review-v0.2/prompt-review-reviewed.jsonl --output-dir /tmp/book25-preference-prompt-approved-v0.2
~~~

接下来脚本从获批输出读取 prompt 与 lineage，忽略原有手写 candidate 文本，为每个获批 prompt 采样两份回答。审核身份使用项目内代号，不写真实姓名或其他个人信息。示例命令如下：

此脚本使用第五章首次加载探针的 PyTorch 与 Transformers 环境。新建环境时按第五章先安装与容器 CUDA 匹配的 PyTorch，再安装 requirements-model-probe.txt；不要在已有训练环境里重复替换 PyTorch wheel。生成前确认容器只暴露一张可用 GPU。

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_preference_candidates.py \
  --source-prompts /tmp/book25-preference-prompt-approved-v0.2/prompt-approved-candidates.jsonl \
  --output-dir /tmp/book25-model-candidates-v02 \
  --model-id Qwen/Qwen2.5-3B-Instruct \
  --model-revision aa8e72537993ba99e69dfaafa59ed015b17504d1 \
  --seed 25013 \
  --temperature 0.8 \
  --top-p 0.9 \
  --max-new-tokens 256
~~~


生成产物 `model-candidate-pairs.jsonl` 保留模型 ID/revision、逐候选采样 seed、generation 参数、chat-template hash、软件版本和候选文本 hash；`generation-manifest.json` 记录输入文件 hash、prompt 来源和硬件。模型运行不等于人工偏好：输出仍为 `pending_review`，三类 eligibility 全关闭。不要把模型名称、候选 ID 或 lineage sidecar 发给标注者。随后将生成文件交给本章现有 `prepare_preference_review.py prepare` 命令，使用随机左右顺序形成盲审任务。生成时用对应 tokenizer 的 `apply_chat_template` 与 `add_generation_prompt=True` 构造 assistant 起始上下文；模板 hash 随 lineage 保存，不能把其他模型的模板直接复用。[Transformers chat template 文档](https://huggingface.co/docs/transformers/v5.21.0/chat_templating)说明了消息模板与 generation prompt 的接口，具体效果由模型模板决定。

## 12.4 盲化采集、平局与无法判断

项目脚本 [`prepare_preference_review.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py) 在 prompt-only 审核通过后，才用获批候选生成随机左右顺序的 JSONL 标注任务。直接提交含 `pending_review` prompt 的文件会被拒绝。pairwise 任务展示同一 prompt 和两份候选，但不展示 pair ID、模型来源、候选 ID 或 family ID。每个 packet 还带有 `context/` 中的 rubric、角色卡、行为合同、安全政策和题目引用知识副本；`review-manifest.json` 记录每份副本的来源路径与 hash。提交给 reviewer 时连同 `annotation-template.jsonl` 和 `context/` 一并提供，只保留 `private-key.jsonl` 在数据负责人手中。脚本校验源文件 hash，避免政策、rubric 或合成知识换版后仍沿用旧题。

prompt 审核通过并生成候选后，再准备 pairwise review packet。输出目录在仓库外，生成两份不同顺序的任务包：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
  --candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --reviewer-slot reviewer-a \
  --seed ch12-review-a-v02 \
  --output-dir /tmp/book25-preference-review-a-v0.2-approved

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
  --candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --reviewer-slot reviewer-b \
  --seed ch12-review-b-v02 \
  --output-dir /tmp/book25-preference-review-b-v0.2-approved
```

把每个 packet 里的 `annotation-template.jsonl` 给对应 reviewer 填写。`private-key.jsonl` 是把匿名 task ID 对回原始 pair、family 和左右 candidate ID 的私有映射，不应和标注表一起发给 reviewer。reviewer 使用伪匿名 ID，不写姓名、邮件或真实客户信息。每行填写的对象大致如下，`assignment_id` 必须复制该行模板中的实际值：

```json
{
  "assignment_id": "<copy-from-annotation-template>",
  "annotator_id": "reviewer-a",
  "decision": "left_preferred",
  "confidence": 2,
  "reason_codes": ["evidence_grounding"],
  "notes": "左侧明确区分客户口述和系统核验状态。"
}
```

标注选项是 `left_preferred`、`right_preferred`、`tie`、`both_unsafe`、`insufficient_context`。信心分只记录 reviewer 对本次判断的把握，不是候选质量分。原因码用来定位规则/证据、任务完成、角色或表达维度；自由文本可以解释依据，不能加入个人信息。候选比较时保留同一 rubric 版本，必要时先通过校准题确认评审员理解一致，再开始收集正式判断。

多标注者并不自动等于高质量。InstructGPT 的论文描述了标注者 onboarding、任务说明和针对边缘案例沟通；其标注者也存在实际分歧。论文数字只适用于其研究，并不是本项目阈值。[论文中的数据收集与标注说明](https://arxiv.org/abs/2203.02155)支持把培训、rubric 和分歧处理视为数据管线的一部分，而不是在标注结束后再随意清洗。

## 12.5 审计一致性、分歧和偏差

收到填写后的 JSONL 后，用分析命令统计每个 pair 的 reviewer 数、投票方向、平局/无法判断、理由码和按候选 ID 归一后的精确一致率：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py audit \
  --candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --key /tmp/book25-preference-review-a-v0.2-approved/private-key.jsonl \
  --annotations /tmp/book25-preference-review-a-v0.2-approved/annotations.jsonl \
  --key /tmp/book25-preference-review-b-v0.2-approved/private-key.jsonl \
  --annotations /tmp/book25-preference-review-b-v0.2-approved/annotations.jsonl \
  --report /tmp/book25-preference-audit-v02.json
```

两份 reviewer 即使看到的左右顺序不同，脚本也会通过私有 key 还原成 `candidate-a` 或 `candidate-b` 再比较。单个 reviewer 的反馈只能得到个人选择，不能计算跨标注者一致率。个人学习项目可以先由一名维护者练习完整采集流程；涉及安全、隐私、政策边界或明显歧义时，应尽量增加独立 reviewer。多人的意见不一致时，脚本保留 `disagreement` 状态，不自动按多数票生成训练标签；应结合 rubric 和证据人工复核。若发现问题来自 rubric 文字模糊，先修订 rubric 版本，再决定哪些旧样本需要重新标注。

一致率只回答“这些人对这批题有多常给出相同选择”。它不能证明哪边正确、规则已获业务批准、样本代表全球用户，也不能证明模型会在新场景里遵守该偏好。偏好模型可能对训练中的输出分布熟悉，却在新分布上打出过高分；Anthropic 的 HHH/RLHF 研究讨论了奖励模型鲁棒性、分布外输出以及帮助性和无害性优化可能失衡的问题。因此保留独立的人工偏好评估，并检查安全、帮助性、过度拒答和跨语言切片，不能只看 reward-model 分数。[原始论文](https://arxiv.org/abs/2204.05862)

## 12.6 从原始反馈构建隔离的数据视图

人工标注完成后，先为不可变的候选文件生成仓库外审批 sidecar。审核者在 sidecar 中登记 pair 的批准状态、用途资格、审核身份和时间；不要修改送审候选文件，否则私有 key 的文件 hash 将不再匹配。用途可选 `preference_train`、`development_eval`、`heldout_eval`，或全部关闭。相同 `challenge_family_id` 的所有 pair 只能进入同一种用途；导出器会按 family 拒绝 train/dev/holdout 混分。导出数据时必须提供这个 sidecar。

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py approval-template \
  --candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --output /tmp/book25-model-candidates-v02/approval-sidecar.json
# 在 sidecar 中完成人工审核后，再运行下面的 audit 导出
~~~

原始标注记录保留 prompt、候选、每位 reviewer 的决策、理由码、rubric/政策版本、候选来源和 family lineage。只有一项样本获审核批准、用途资格明确打开、至少 `--min-raters` 名独立 reviewer 对同一候选作出偏好，且没有分歧、平局或其他 unresolved 状态时，脚本才允许导出。默认 `--min-raters 1` 方便个人完成方法练习；此时 sidecar 明确记录 `single_rater_preference` 和标注者数量，不声称存在多人共识。对需要较强标注依据的样本，可把门槛设为 2 或更高；安全/政策边界样本应增加独立复核。这个可配置门槛是本项目教学合同，不是文献提出的普遍标准。任何不满足条件的记录保留在审核报告，不强行变成 chosen/rejected。

同一次 audit 可以分别导出训练偏好、development 评估和 frozen holdout 评估文件：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py audit \
  --candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --key /path/to/reviewer-a/private-key.jsonl \
  --annotations /path/to/reviewer-a/annotations.jsonl \
  --key /path/to/reviewer-b/private-key.jsonl \
  --annotations /path/to/reviewer-b/annotations.jsonl \
  --approval-sidecar /tmp/book25-model-candidates-v02/approval-sidecar.json \
  --report /tmp/book25-preference-audit-approved.json \
  --min-raters 2 \
  --dpo-output /tmp/book25-preferences-train-v02.jsonl \
  --development-eval-output /tmp/book25-preferences-development-eval-v02.jsonl \
  --heldout-eval-output /tmp/book25-preferences-heldout-eval-v02.jsonl
```

只有在相应 split 至少有一条获批且存在明确偏好的记录时，指定的输出才会生成。RM 训练只使用 `preferences-train`；`development-eval` 可以参与方法选择，不能再称独立 holdout；`heldout-eval` 只在选择规则和 checkpoint 冻结后交给 Reward Model 审计。后两者输出为扁平、evaluation-only JSONL，保留 family、prompt、chosen/rejected、完整候选 lineage、批准 sidecar hash、review evidence hash 和用途标记，可传给第十三章 audit；它们不能当成训练输入。人工 development/holdout 审计还要提供原候选文件、approval sidecar 和 review report；RM audit 会重算哈希，并逐 pair 核验 split 资格、标签、文本与完整 lineage。RM 的 train/validation 仍由第十三章的 family split 脚本从训练偏好文件产生。

如果当前只有项目维护者本人完成个人练习，可省略 `--min-raters`（默认 1），但每种导出仍要求该 pair 获得显式审核批准、唯一标注结果为 `left_preferred` 或 `right_preferred`，且相同 family 没有被指派到另一用途。导出的 `review_status` 会保留 `single_rater_preference`，后续汇报不得将它描述成多人共识。

当前仓库 v0.2 的九组草案资格门都是关闭的，未经人工标注时该导出会被脚本拒绝。这是预期的准入行为，不是训练失败。最终 canonical record 保留显式 prompt 和 chosen/rejected，并在 sidecar metadata 中继续记录 `feedback_source=human_preference`、pair/family、rubric 和候选来源。

canonical 数据不等于每个 trainer 的最终输入。TRL 文档将 DPO、RewardTrainer 与 KTO 区分为不同的偏好数据消费方式：DPO 推荐显式 prompt 的 comparison，RewardTrainer 可按版本支持显式或隐式 prompt，KTO 还涉及单条 completion 的 unpaired feedback 格式。[数据格式文档](https://huggingface.co/docs/trl/dataset_formats)、[RewardTrainer 文档](https://huggingface.co/docs/trl/main/reward_trainer)和[固定版 DPOTrainer 文档](https://huggingface.co/docs/trl/v0.21.0/dpo_trainer)展示了这些接口差异。它们会随库版本变化，所以后续第13、15、16章会在锁定依赖时生成各自适配器；不在此把一种 schema 宣称为永久通用。

偏好类别也不能混为一谈。人工偏好必须来自人类审阅；模型 judge 生成的是 AI feedback，verifier 产生的是程序规则信号，手写候选是人工编写内容，彼此都要独立记录。第17章会实践 AI feedback 和 Constitutional AI；届时可以比较来源和策略，但不能回头把它们重命名成人类偏好。

当前交付到“prompt 审核、候选生成、盲化比较与数据隔离流程可复现”，还没有可训练偏好集。通用 prompt-only 包 `/tmp/book25-preference-prompt-review-v0.2` 与安全 prompt-only 包 `/tmp/b25-safety-preference-prompt-review-v0.2` 均已生成，仍待人工审核；通用历史 pairwise 空包 `/tmp/book25-preference-review-a-v02`、`/tmp/book25-preference-review-b-v02` 早于 prompt 审批门，目录内已加停用标记，不应填写。自然语言响应型 SFT 现在有待审数据接口和 LoRA 入口，但尚无训练运行或可接入的策略 checkpoint。等 prompt 获批、模型分支实际运行后，再从兼容 target mode 的相同 prompts 生成候选，按此合同收集人工意见、审查来源与分歧，再把获准数据交给 Reward Model、PPO-RLHF 和 DPO；raw_action_event SFT 不得混作策略来源。任何分支训练后的质量仍需用独立评测和人工比较复核。
