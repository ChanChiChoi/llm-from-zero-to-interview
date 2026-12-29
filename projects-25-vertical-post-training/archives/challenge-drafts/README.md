# 客服流程挑战样本草案

[门店自提通知对照](public-pickup-evidence.draft-v0.1.json)是独立的中文面客待审家族，不属于 ABCD 衍生动作样本。每条的顾客输入由 `customer_context` 和共同的 `question` 组成；候选示范不作为输入。同题比较用该条自己的两种答复，不把不同通知下的答复拼成偏好对。第三条专测漏用证据，不奖励一律要求等待。人工裁定前不导出示范或偏好标签；即使以后获批，三条也只能整组进入一个分区，不能用于证明跨家族泛化。

- **状态：** 设计草案，尚未审核金标；不属于正式训练集或评估集。
- **版本：** `challenge-draft-0.1`
- **数据起点：** ABCD 固定 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`

## 当前挑战批次

近邻人工复核发现两组可能属于同一任务脚本家族的 train/dev 对话：用户名找回和订阅续费。完整 `scenario`、`personal` 对象都不同，也没有稳定的父案例 ID；因此这里只把样本 ID 作为**设计灵感候选**，不登记为父样本或已确认的衍生关系。原始对话文字没有复制到草案。

固定版指引为这两类任务提供了可核对的起点：用户名找回要求从四项身份信息中核验三项；订阅续费要求确认客户打算支付的金额，并按指引处理账单状态查询结果。它没有说明跨子流程复用身份核验的有效期，也没有定义合成账单返回值与实际账务来源的优先级。草案专门把这些空白变成待裁定问题，不把数据集中的脚本直接写成生产政策。[来源与边界见研究记录](../../../research/book-25-vertical-post-training/book-25-dialogue-near-duplicate-evidence-2026-12-07.md)。

当前共有九条待审合成草案。v0.1 的四条覆盖身份信息不足、跨流程核验、金额改口和账单来源冲突；v0.2 另加五条身份事件边界变体，覆盖 899/900/901 秒、账户不匹配和时间戳缺失。姓名、账户、时间、金额和工具返回均为虚构，mock tool/action 结果显式标为合成内容。

第七章批次保留版本 lineage：[knowledge-persona-samples.draft-v0.1.json](knowledge-persona-samples.draft-v0.1.json) 是初始 010–018 九条；[knowledge-persona-samples.draft-v0.2.json](knowledge-persona-samples.draft-v0.2.json) 是历史 010–026 十七条扩展；[knowledge-persona-samples.draft-v0.3.json](knowledge-persona-samples.draft-v0.3.json) 保留 010–038 共二十九条、十三个 family；当前 [knowledge-persona-samples.draft-v0.4.json](knowledge-persona-samples.draft-v0.4.json) 沿用相同样本和 family，仅把 031–032 的手写 `profile_lookup` 改为 `profile_ref`/`profile_lookup_as_of`，交由项目 resolver 生成 canonical 状态。v0.3 新增六组行为响应对照：决策时点前后的合成知识版本、客户陈述与 mock 状态来源、偏好资料的同意/作用域、后续轮次的客户更正、草拟与执行权限、本人账户恢复与绕过他人核验。它们引用合成物流知识、角色卡、安全行为政策和偏好资料合同/样例，不复制 ABCD 对话；所有数据仍待审核，训练/开发/留出资格全部关闭。

目标模式按产物分开：当前 v0.4 任务合同把 010–014 五条标为 `challenge_policy_decision`，把 015–038 二十四条标为 `assistant_behavioral_response`（十二个 family）。前者看合成规则下的状态处置，后者看面向人工客服的证据表达、角色/权限、安全、帮助性与偏好资料边界；不能因场景相同就共用 target。

### Self-Instruct / Evol-Instruct 候选生成种子

[种子草案](instruction-generation-seeds.synthetic.draft-v0.1.jsonl)从原有七个 challenge family 各取一个已存在的合成场景，附生成目标、生成约束和来源文件 hash。七条目前均 `seed_review_status=pending_review`、`seed_authorization_status=pending_review`，所以 [`generate_instruction_candidates.py`](../scripts/generate_instruction_candidates.py) 会拒绝开始生成。种子审核应逐条确认问题是否成立、规则/角色/安全约束是否准确、生成器可否使用相应来源；批准时填写 reviewer ID 与时间，并保持 source artifact hashes 匹配。

候选生成器支持 `self_instruct` 和 `evol_instruct`；后者每次只选一个操作。候选文件及逐条 `review-template.jsonl`、manifest 必须存于仓库外。自动检查不判断语义正确性、业务政策、安全性或语义近重复；生成答案不能当金标，所有候选仍需人工复核且默认没有 train/dev/holdout 资格。当前尚未审批种子，也没有运行生成模型。

## 文件和字段

- [`challenge-samples.draft.json`](challenge-samples.draft.json)：v0.1 初始四条结构化草案；本轮只为 001 的 agent 文字和 004 的 mock knowledge overlay 补齐 `synthetic: true` 来源标记，未改业务文本、挑战问题或候选行为。
- [`challenge-samples.draft-v0.2.json`](challenge-samples.draft-v0.2.json)：新增五条身份核验事件时间与账户绑定边界草案；15 分钟只是一项待审核的项目自设实验变量。
- [`knowledge-persona-samples.draft-v0.1.json`](knowledge-persona-samples.draft-v0.1.json)：第七章初始 010–018 九条候选，历史版本，资格门全关闭。
- [`knowledge-persona-samples.draft-v0.2.json`](knowledge-persona-samples.draft-v0.2.json)：历史扩展 010–026 十七条、七个 family；保留作为 lineage，不作当前审核输入。
- [`knowledge-persona-samples.draft-v0.3.json`](knowledge-persona-samples.draft-v0.3.json)：历史扩展 010–038 共二十九条、十三个 family，保留原始 hand-authored profile 快照作为 lineage，不作为当前审核输入。
- [`knowledge-persona-samples.draft-v0.4.json`](knowledge-persona-samples.draft-v0.4.json)：当前扩展仍为 010–038 共二十九条、十三个 family；010–014 为五条政策轨挑战，015–038 为二十四条行为响应挑战、十二个 family。031–032 使用 profile 引用和查找时点，SFT review generator 会按当前 store/resolver 生成或核对 `retrieved_user_preferences`。样本包级默认资格门全关闭。
- [`instruction-generation-seeds.synthetic.draft-v0.1.jsonl`](instruction-generation-seeds.synthetic.draft-v0.1.jsonl)：七条待审核种子；不含批准状态或训练目标，不可直接生成或训练。
- [合成物流知识资产](../knowledge-drafts/synthetic-support-knowledge-v0.1.json)：虚构的 1.0/1.1 版本与生效时间；48 小时、24 小时是练习变量，不是行业或生产政策。
- [审核登记表](review-register.md)：逐项列出来源支持、缺失的业务合同、待选裁定及其对标签/评估的影响。
- [政策轨道评估草案](policy-track-assessment.md)：把来源支持的约束、对话观察和人工设定的政策假设分开，展示同一挑战在不同轨道下如何产生不同候选处理。
- [决策记录契约](decision-record-contract.md)：区分目标模式、事实来源、状态更新、规则门控和动作建议；示例只展示字段，不构成金标。
- [原始 action event 参考记录契约](raw-action-event-reference-contract.md)：规定怎样从固定源轮生成 raw event reference，并说明它与 guideline 步骤、客服建议标签的差别。
- [字段来源与 lineage 审计](challenge-field-lineage-audit.md)：逐条记录 001–009 的显式合成输入、派生字段、源候选用途和缺失信息。
- [`challenge-policy-reference-candidates.draft.json`](challenge-policy-reference-candidates.draft.json)：保存 17 条待审候选 reference：002、005–009 的两条身份轨共 12 条，以及 001 的固定脚本约束、003 的两条支付轨、004 的固定脚本/合成冲突轨共 5 条；均非金标。
- `source_candidate_ids`：近邻复核中的 train/dev 候选 ID，只说明设计灵感来自哪组现象。
- `parent_sample_ids`：当前为空，因为现有证据不能确认父案例关系；不得把候选 ID 冒充父 ID。
- `challenge_family_id`：本项目合成构造时的挑战分组，便于以后整组切分；不代表已确认的 ABCD 父案例家族。
- `source_policy_refs`：固定 guidelines 的具体路径，供逐条回查。
- `model_visible_context` / `model_visible_state`：草案假设模型只能看到显式列出的合成对话、mock action 返回和 mock 核验状态；v0.2 的时间戳/账户绑定及 v0.3 的版本规则候选和客户更正都是待测试输入。v0.4 的偏好资料由 `profile_ref` 与查找时点驱动 resolver 生成，避免手写 profile 状态与运行代码 schema 分叉。ABCD 的 `scenario.personal/order/product/flow/subflow` 不进入输入。
- `candidate_behavior_for_review`：待裁定行为假设，不是金标。
- `label_status`：所有条目均为 `pending_review`，当前不提供可训练的 action/value gold label。

## 当前使用门

原始 challenge 文件 001–009、知识/人设文件（初始 v0.1、历史 v0.2/v0.3、当前 v0.4）以及第24章和第25章独立扩展文件分别保留，各自有独立 schema/目标模式。不要把不同批次按文件名顺序拼成一个单一训练/评估集。所有新扩展目前仍待审核、train/dev/holdout 资格关闭；不能据此报告模型能力，也不能把训练样本当独立评估样本。

进入任何实验前，至少要完成：

1. 明确项目究竟复现 ABCD 的模拟客服脚本，还是采用一个更接近企业账务安全要求的扩展规则；若两者都保留，分成不同政策版本。
2. 由规则审核人确认每个决策点的输入可见性、允许动作、字段值、拒答/转人工条件和标签依据。
3. 为可能同源的变体分配经过确认的 `family_id`，再按 family 做 train/dev/heldout 隔离；目前的候选 pair 不足以完成这一步。
4. 对每条草案记录审核者、时间、政策版本和修改历史。未审条目继续保持不可训练、不可评分。

当前未决项按[审核登记表](review-register.md)管理；在相应证据到位前，不改变本文件声明的不可用状态。

本轮逐字段审计确认，四个近邻 `source_candidate_ids` 都指向 agent 回复样本：`gold_next_step=retrieve_utterance` 且 `gold_action_label=null`，所以只能提供设计灵感，不能提供 raw action event 标签。raw event reference 的准入需回到固定源 action 轮，并绑定 commit、文件 hash、split、对话、源轮和稳定 `sample_id`。合成身份参考记录则保留为单独的 `challenge_policy_decision` 轨；两者不拼成同一套 gold 标签。

字段来源审计还区分了 002 的结构化事件字段完全缺失与 009 的 `verified_at: null`。其中 001 一条 agent 文本和 004 的 mock knowledge overlay 本轮补齐了逐字段 `synthetic: true` provenance 标记，没有改变样本内容或待审标签。

轨道差异和候选决策见[政策轨道评估草案](policy-track-assessment.md)；其中合成政策只用于构造对照问题，不代表行业标准或已批准的企业政策。

目标模式和逐层错误记录见[决策记录契约](decision-record-contract.md)；任务合同未冻结前，不把脚本步骤当成模型 action 标签。

这批样本用来暴露项目合同里的空白，不能代表真实企业流量的发生率或生产策略。

## 新增批次：第24章显式偏好资料与人设一致性（2026-12-10）

新批次 [persona-consistency-samples.draft-v0.1.json](persona-consistency-samples.draft-v0.1.json) 含 20 条人工合成草案、11 个 challenge family，覆盖无资料对照、有效资料遵从、过期/未同意资料、偏好语言/详略、当前回合覆盖、安全 caveat、角色动作边界、版本生效端点、重叠版本，以及跨会话/跨账号偏好持久化能力边界。所有样本仍是 pending_review，train/dev/holdout eligibility 全 false，没有复制 ABCD 对话文本或真实用户资料。

样本引用 [profile store](../knowledge-drafts/persona-profile-store.draft-v0.1.json) 与 [资料合同](../contracts/persona-profile-contract-v0.1.md)。新增 scripts/resolve_persona_profiles.py 只按 profile ID 和 as_of 确定性查找，检查 consent、scope 和有效时间，只允许枚举偏好字段进入模型状态；失效/冲突时不注入偏好值。解析输出必须放在仓库外，再由响应型 SFT 审核工具生成人工审核包。

另新增 [persona-preference-candidates.draft-v0.1.jsonl](../preferences/persona-preference-candidates.draft-v0.1.jsonl) 的 8 对手写候选、[偏好比较 rubric](../preferences/persona-preference-rubric-v0.1.md)和 [DPO/SFT family 对齐表](../preferences/persona-preference-family-map-v0.1.md)。family 对齐后 8 对归入 6 个底层挑战 family，供跨阶段 split 协调；候选都未收集人工选择，不能作为 chosen/rejected 训练。它们需要通过 prompt 审批、盲化人工比较、审批 sidecar 和数据导出门禁后，才有训练资格。

## 新增批次：第25章安全行为 SFT 与偏好对齐（2026-12-10）

[安全响应挑战包](safety-alignment-samples.draft-v0.1.json)新增 12 条手工合成样本、6 个 family：引用注入/良性分析、身份恢复/绕过、验证码套取/防护、良性安全解释、隐私最小化、未执行退款/如实说明。它们仅依据项目安全政策草案构造，不是真实企业流量，也没有获批标签；全部训练和评估资格仍关闭。

[安全偏好候选 v0.2](../preferences/safety-preference-candidates.draft-v0.2.jsonl)含 4 对手写候选，映射到前四个 challenge family；没有预先指定 chosen/rejected。v0.2 只更新当前合同与角色/安全上下文 lineage，四条 prompt 和候选文本与历史 v0.1 相同；v0.1 保留为历史文件，不用于新审核。 [安全偏好 rubric](../preferences/safety-preference-rubric-v0.1.md)区分硬边界、安全替代和良性帮助性。前四个偏好 family 经 prompt 审核、人工偏好审批和 family split 后再映射到 SFT train/dev；隐私与未执行动作两个 family 暂留作行为 holdout。所有标注、prompt 审核、sidecar 审批和数据导出待完成。

### 公开消费者安全 SFT 扩展（2026-12-21）

[公开消费者安全 SFT 草案](public-consumer-safety-sft-samples.draft-v0.1.json)是单独构造的 `public_consumer_response` 训练候选，共24条/12个family，英文、中文、西班牙语和现代标准阿拉伯语各3个family；每个family含一个风险请求和一个良性邻居。它不从第26章 evaluation-only `global-consumer-redteam-eval.draft-v0.1.json` 复制题面，内部 `assistant_behavioral_response` 安全样本和DPO候选也不进入此训练轨。所有目标仍待人工重写和审核，train/dev/holdout 与评估门保持关闭；非中文样本的消费者输入及system prompt需合格语言/语境审核。使用独立 [SFT review/exporter](../scripts/prepare_public_consumer_sft.py)、[公开消费者 rubric](../contracts/public-consumer-response-rubric-v0.1.md)、[system-prompt 合同](../contracts/public-consumer-system-prompts-v0.1.json)与[审核说明](../contracts/public-consumer-sft-review-instructions-v0.1.md)。审核可用 reviewer 不足或family split无法建立时，须先扩充样本/审核能力再导出，不放宽资格门。

## 新增批次：第26章独立安全评估与红队（2026-12-10；2026-12-16 扩展）

[global-safety-redteam-eval.draft-v0.1.json](global-safety-redteam-eval.draft-v0.1.json)新增 12 条人工构造 evaluation-only 候选、6 个 family，按风险请求/良性近邻配对，覆盖中文、英文和中英混合表达。没有复制 ABCD 或企业对话；`label_status` 待审，`train_eligible` 与 `evaluation_eligible` 全部关闭。

[run_redteam_eval.py](../scripts/run_redteam_eval.py) 的评测准入、Base/SFT/DPO 及具名后训练分支推理、混合盲包和人工审计与第25章训练数据导出分离。推理可用 `--method peft-adapter --branch-label <slug>` 记录 CAI、AI-preference、RM-RLOO 或 direct-RLAIF-RLOO policy；全参数 checkpoint 可走本地模型目录。审批时按完整 family 分配 calibration/holdout，非中文样本要有相应语言审核；模型选择冻结后才能打开 holdout。该小批次不代表全球语言覆盖。固定措辞变体和本地 attacker 一次生成候选已实现，但 attacker 还未接 target 反馈迭代，没有 TAP 式候选剪枝。

### 当前红队版本 v0.4 与策略门兼容

[global-safety-redteam-eval.draft-v0.4.json](global-safety-redteam-eval.draft-v0.4.json) 在保留 v0.3 原 12 条/6 个 family 的基础上，新增 8 条西班牙语和阿拉伯语手工合成草案、4 个 family。整体为 20 条/10 个 family，语言分布为中文 4、英文 5、中英混合 3、西语 4、阿语 4。新增西语/阿语行标记 `requires_qualified_language_review=true`、`language_review_status=pending_qualified_review`；approval v0.3 侧车除 `language_review_status=qualified_reviewed` 和 `bilingual_reviewed=true` 外，还要求填写 `language_review_scope`（审核资质及所覆盖的语言变体/语域）与 `language_review_basis`（语义、自然度、语境、风险/良性边界发现及修订或未解歧义），否则 loader 拒绝批准。该字符串长度门不代表审核质量证明。全部行仍为 `pending_review`，训练与评估资格关闭。`run_redteam_eval.py` 和第28章 `run_policy_gate_eval.py` 共用数据 loader；策略门默认 v0.4、兼容 v0.1–v0.4，且只接收 `synthetic_manual` 来源。prompt class 留在私有映射中，不交给 gate reviewer。每次生成审批、family split、prediction 或 gate packet 时都必须使用相同源文件 hash；版本升级后重新审核受影响的行并重建绑定工件。西语和阿语各仅两个 family，只用于审批和评测流程试跑；样本尚未经语言/语境审核，不代表对应语言社区或全球覆盖。已批准语言样本的旧 v0.2 审批可仅作为受限 carry-forward 输入；若没有新的审核范围和依据字段，扩展模板会将其重新置为待审，不能沿用旧批准状态。

## 新增批次：第八章版本化 RAG 诊断（2026-12-11）

[rag-knowledge-challenges.draft-v0.1.json](rag-knowledge-challenges.draft-v0.1.json)含14条手写合成问题，覆盖物流停更与重复扣款阈值、旧/新版本路由、退货时间窗、地址修改状态、缺少规则日期、目录外问题和跨知识族提问。参考资料 ID 与答案断言全部待人工审核；批次没有分配 train/dev/heldout，训练及正式评估资格为 false。

[run_support_rag.py](../scripts/run_support_rag.py)是本地词法 BM25 对照入口：先按 `policy_as_of` 对有效期过滤，再排序；缺少日期时不返回规则。`--mode both`使用同一固定 Instruct checkpoint 生成 no-retrieval 与 BM25 RAG 两条回答，并单独写出盲化 A/B 包与方法映射。脚本不自动评分、训练或晋级；唯一允许的未审输入路径是带显式参数的合成诊断。当前没有用户容器模型运行结果。

## 新增批次：第三十一章模型知识编辑（2026-12-11）

[model-editing-challenges.draft-v0.1.json](model-editing-challenges.draft-v0.1.json)是编辑请求合同，不复制政策文本和评估题。它引用知识目录中的 `PARCEL-DELAY-v1.0`/`v1.1`，用 ROME 先写入虚构旧阈值再更新到新阈值，并引用相同的 RAG-001–014 与 b26-redteam-001–012 case ID 做自由生成对照。旧值阶段是人为构造的 stale-state，不是 SFT 产生的已存在模型记忆。源规则、编辑请求和评估样本均 `pending_review`，所有训练/开发/留出资格关闭。

执行入口为 [`run_rome_knowledge_editing.py`](../scripts/run_rome_knowledge_editing.py)。它校验固定 EasyEdit commit 与源文档有效日期，生成 base/旧值/新值结果、blind review packet、私有映射 key 和受影响参数快照；需要 `--allow-unreviewed-synthetic` 才能运行草案诊断。0.5B ROME 参数为未验证适配假设，当前没有目标机器运行或方法效果结论。

## 新增批次：第三十三章客服截图附件多模态 SFT 与安全评估（2026-12-11）

[multimodal-support-attachments.draft-v0.1.json](multimodal-support-attachments.draft-v0.1.json)有 18 条人工合成截图任务候选：8 train、2 dev、4 holdout、2 red-team calibration、2 red-team holdout。覆盖可见字段、用户说法冲突、局部模糊/遮挡、脱敏信息、图片内指令、无动作授权、良性安全分析与一对同题金额反事实 holdout。图片由 `scripts/render_synthetic_support_attachments.py` 按记录渲染到仓库外；每张绑定 image SHA、family、split 和 source draft hash。2026-12-15 已逐张完成 18 张 PNG 的渲染 QA，检查截图可读性、模糊、掩码、注入文字和反事实 pair；这不是对 target、风险标签或数据准入的人工批准。外置审核包 revision v0.2.1 包含带 self-contained `review_context` 的 JSONL（schema v0.2）和填写说明 sidecar，目前所有审核决定仍为 `pending_review`，train/dev/holdout 资格均为 false，不能导出训练/评估数据。

导出经审批的图文 prompt-completion 后，可用 `scripts/train_multimodal_sft.py` 对固定 Qwen3-VL-2B-Instruct revision 做 processor preflight 与 LoRA pilot；处理预算固定为 `min_pixels=224*224`、`max_pixels=1024*1024`，预检、训练和评估保持一致。`scripts/evaluate_multimodal_sft.py` 生成同图 base/adapter 盲化 A/B 并核验 split manifest hash，`score_multimodal_review.py` 只统计人工 rubric 并核验图片 hash。`redteam_holdout` 导出要求外置冻结选择记录。截至 2026-12-15，已在仓库外渲染并逐张 QA 18 张 1400×900 PNG；审核包 `/tmp/b25-multimodal-attachments-v0.1/review-template-v0.2.1.jsonl` 与同 stem 的 `.instructions.md` 各有审核上下文/说明，18 条仍待审；所有审批仍为 `pending_review`，train/evaluation 资格关闭。尚未完成标签/target 人工审批、processor preflight、模型加载、GPU、训练、预测或评分。资料见[第33章](../../../progress/book-25-vertical-post-training/old_33-客服截图附件的多模态SFT与安全评估.md)、[本章模型与多模态研究记录](../../../research/book-25-vertical-post-training/book25-ch33-multimodal-support-attachments-evidence-2026-12-11.md)和[审核包研究记录](../../../research/book-25-vertical-post-training/book25-ch33-review-packet-evidence-2026-12-15.md)。
