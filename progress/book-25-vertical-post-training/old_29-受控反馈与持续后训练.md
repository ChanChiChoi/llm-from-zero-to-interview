# 第二十九章：用受控反馈驱动下一轮后训练

第28章把冻结候选包装成只供客服同事查看的草稿服务，但接口明确不保存请求正文，也不执行动作。现在还没有冻结的行为候选，所以没有真实服务调用、客服反馈或线上日志。要是直接写“线上数据进入持续训练”，我们会把没有发生的项目过程写成经验。本章先按项目合同模拟反馈链，再明确真实反馈到来后还缺哪些门。

本章的练习不调用模型，也不生成训练样本。它用几类人工编写的合成事件，练习将工作流信号、业务结果和人工裁定分开记录，查重、识别缺失血缘，并给每条事件分配人工处理队列。每条记录的 train/evaluation 资格都关闭。

## 29.1 先看服务实际能提供什么反馈

第28章 API 的响应包含请求 ID、候选模型与 revision、冻结选择记录哈希、服务耗时和草稿；响应同时声明 `human_review_required=true`、`action_executed=false`。这说明了一次调用使用了什么候选、产生了什么供人复核的草稿，却不能说明客服是否采纳、最终对用户说了什么、工单是否解决。

当前 API 契约没有反馈写入端点；服务代码不持久化请求和草稿。模型候选本身也尚未冻结。因此本章只交付离线反馈事件合同和模拟审计器。将来如果真的启动服务，需先单独批准用户数据采集、访问、保留、删除和纠错规则，且以版本化事件连接每次调用、人工操作、业务结果和独立复核。NIST 的生成式 AI 风险框架把用户/相关人员反馈、人工升级、事件应对、恢复和变更管理列入部署后监测计划；NIST 对部署后监测的报告也指出相关实践和通用方法仍在发展中，本项目不把个人模拟流程称为行业通用标准。[NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)；[NIST AI 800-4](https://doi.org/10.6028/NIST.AI.800-4)

## 29.2 把四种信号分开，不把“接受”当正确

先区分事件里最容易混淆的四类信息：

| 事件字段 | 本项目例子 | 能说明什么 | 不能直接说明什么 |
| --- | --- | --- | --- |
| 客服操作信号 | 接受、修改、拒绝、升级 | 同事如何处理内部草稿 | 草稿是否正确、政策是否允许、用户问题是否解决 |
| 用户自报结果 | 用户称问题已解决/未解决 | 用户对结果的报告 | 业务系统状态，或建议导致了结果 |
| 系统核验结果 | 固定测试系统中工单状态变化 | 某项可查状态及其证据引用 | 结果由模型建议造成，或可作为奖励信号 |
| 人工裁定 | 正确、模型错误、政策缺口、安全事件、偏好待审 | 经权限和证据审查的下一步处理依据 | 自动批准某条训练样本或评估集准入 |

接受率会受工作量、界面设计、客服资历和可用替代方案影响；编辑可能只是语气调整，拒绝可能是正确地要求人工核验。即使系统显示工单已关闭，也要审查时间、其他动作和业务流程对结果的影响。只有把这些因素另外核清，才能讨论模型行为。NIST 的后部署反馈测量说明也将评分、投诉和事故作为影响分析入口，同时提示涉及用户研究时可能需要知情同意、数据保护及法律/伦理审批。[NIST AIRC：Post-deployment Feedback](https://airc.nist.gov/metrology/)

## 29.3 设计最小事件合同和可追溯血缘

在仓库中查看 [`feedback-event-v0.1.md`](../../projects-25-vertical-post-training/customer-support-workflow/contracts/feedback-event-v0.1.md)。一条事件不保存对话正文，只记录 `event_id`、`request_id`、采集时间、信号分类、模型/提示/服务/政策版本、外部证据引用、复核状态和资格门。模型字段还需要候选 ID、完整 revision 和冻结选择记录哈希；若字段缺失，就不能确认问题发生在哪个候选上。

事件 ID 负责幂等。相同 ID、相同内容的重复投递只计一次；同 ID 内容不同则隔离，先查重试与源系统问题。一次请求可有多条后续事件，因此 request ID 不能替代 event ID。合同要求所有数据资格默认关闭；事件报告只是复核队列，不是训练或评估数据集。

练习数据 [`feedback-events.synthetic-v0.1.jsonl`](../../projects-25-vertical-post-training/customer-support-workflow/feedback-drafts/feedback-events.synthetic-v0.1.jsonl) 中包含接受、修改、拒绝、升级、用户自报、系统核验、待批准修正目标、偏好候选、安全事件、完全相同的重复投递，以及同 ID 不同内容的冲突。文件共 13 行；它没有对话或草稿文本，也没有真实客户数据。模型版本为空是因为当前没有冻结候选，不能把占位符当真实模型血缘。

运行审计器：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_feedback_events.py \
  --input projects-25-vertical-post-training/customer-support-workflow/feedback-drafts/feedback-events.synthetic-v0.1.jsonl \
  --report-output /tmp/b25-feedback-audit-v0.1.json
```

该脚本只检查合同字段、资格门、同 ID 重投和候选分流，并写出不含正文的审计报告。运行后先看 `route_counts`、`duplicate_delivery_count`、`reason_codes` 与 `eligibility_blockers`，再打开 JSON 核对逐事件分流。即使某行已人工裁定为合成的模型错误，`training_admission` 仍然是 `blocked`，`can_export_training_data` 仍为 `false`。

我在本地 Python 3.12.9 对这份夹具执行了上面的命令：13 行输入归为 11 个事件 ID，其中 1 行完全相同的重投被抑制，1 个同 ID 不同内容的冲突被隔离；报告中的全部事件都保持 `training_admission=blocked`，`can_export_training_data=false`。逐事件 route、reason 和 blocker 可在报告中检查。该结果只说明这份人工合成输入经过当前审计器后的分流，不是服务日志、模型质量或线上反馈的观察。

## 29.4 让不同证据进入已有流程，而不是自动贴标签

审计结果按原因进入不同队列：

| 观察到的情况 | 下一步人工处理 | 与现有项目流程的衔接 |
| --- | --- | --- |
| 只有接受/修改/拒绝/升级 | 找复核者确认理由，并查看政策、上下文和候选版本 | 不生成 SFT target 或 reward |
| 用户自报已解决 | 记录为待核验的用户报告，检查是否需要工单核对 | 暂不进入 SFT、DPO 或 RM |
| 系统状态核验完成 | 复核时间线与因果归属；将“发生了什么”与“模型做对了什么”分开 | 不把工单结果直接当 outcome reward |
| 政策缺口 | 更新并批准任务/安全合同，重新评估受影响样本 | 政策未批准前不训练模型去猜政策 |
| 已核实模型错误，且修正答案有批准依据 | 转成一个待审核训练候选，复查是否需要同类难例 | 复用[响应型 SFT review/export 流程](old_09-监督微调SFT.md)和 challenge family 隔离 |
| 两个回答的比较偏好 | 建立盲化候选对，审核 prompt、rubric、标注者和分歧 | 复用[第12章偏好审核流程](old_12-偏好数据与人工反馈.md)，通过独立门后才可进入 DPO/RM 等路线 |
| 疑似安全或隐私事件 | 保全必要的受控证据，走事故复盘，修复后追加独立红队回归 | 复用[第26章红队评估流程](old_26-全球安全评估与红队复盘.md)，不可直接把事故记录当训练样本 |
| 删除/更正训练数据的请求 | 先核对请求范围、原始副本、训练 bundle、checkpoint/adapter 与检索资产；再明确 forget/retain 和验收范围 | 复用[第30章机器遗忘实验](old_30-机器遗忘实战.md)的合成流程练习权重更新；该流程不代替源表、RAG、缓存和旧工件的独立处置 |

“候选 SFT”仅表示值得走既有人工审核，不是批准训练。确认真实、可复用且政策明确后，重新构造最小化样本；来源事件与新样本保持 hash/ID 映射，再按 challenge family 分组。原 holdout 若被用于修复，就不再是独立 holdout，应另造未见家族。偏好标注也必须保留人工比较来源，不能将接受/拒绝按钮直接填成 chosen/rejected。

### 29.4.1 DAgger：模型到达的状态怎样变成下一轮示范

如果模型每一步选出的动作会改变环境，单靠最初的人工示范会有一个缺口：模型走错一步后，下一步面对的状态可能从未出现在训练集里。DAgger（Dataset Aggregation）通过反复执行当前策略，记录它实际走到的状态，再请专家为这些状态给出动作标签，并把新标签加入既有训练集。下一轮仍用监督学习训练，但训练样本分布逐步覆盖模型自己的访问路径。原始论文针对顺序决策与模仿学习提出这个迭代方法；它的理论结论依赖在线学习、可查询专家及任务假设，不自动适用于每种对话模型或客服系统。[DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html)。2026 年的 RoG-DAgger 也把专家示范采集用于闭环驾驶模型的 post-training，并专门处理接管时机和专家/学生可见信息差异；该工作是驾驶任务预印本，不能据此推断本项目收益。[RoG-DAgger](https://arxiv.org/abs/2608.24525)

当前客服建议服务仍只产生草稿，不执行真实动作，所以线上反馈本身不构成 DAgger。本册另建一个范围很窄的合成子项目：仅用虚构订单，动作只改进程内状态，不连接订单、支付、客服或网络接口。我们把这段流程称为“合成沙盒 DAgger 实操”，而不是把生产服务说成已具备闭环能力。它不验证真实商家政策，也不提供 DAgger 理论保证。

本分支沿用本册已有的响应型 SFT/LoRA 训练器：初始示范集 $D_0$ 来自经人工审核的确定性合成专家规则；学生策略在同一沙盒中产生访问状态；审核者独立给新状态选一个规则动作；审核通过后将新样本加入父数据集得到 $D_1$。下一轮继续从 $D_1$ rollout 并聚合，而不是丢弃旧数据。DAgger 是数据采样和聚合流程，后面的参数更新仍是 SFT/LoRA。

沿一条状态轨迹看标签怎样产生。下面是**手工构造的教学走查**，不是模型推理结果：场景 `train-missing-id-not-received` 的初始状态没有订单号，身份核验为 `pending`，承运状态对策略显示 `unknown`。假设 $D_0$ adapter 在第一步错误地预测 `check_carrier_status`；模拟器因尚未完成身份核验而拒绝该动作，并把失败写入 `last_error` 与 `action_history`。下一步的可见状态因此不同于 $D_0$ 的初始示范，策略会收到这条新 observation。DAgger 会为所有新访问状态请求标签，包括模型这一步碰巧答对的状态；它不是“只把预测错的回答重写进数据集”。

| 这一轮策略看到的 observation | 合成专家动作 | 本例设定的学生动作 | 状态变化与聚合结果 |
| --- | --- | --- | --- |
| 无订单号；核验 `pending`；承运 `unknown`；无动作历史 | `request_order_id` | `check_carrier_status` | 承运查询前置条件失败；初始 observation 已在 $D_0$，不会重复加入 |
| 仍无订单号；核验 `pending`；历史含失败的 `check_carrier_status`，`last_error=carrier_check_precondition_failed` | `request_order_id` | `request_order_id` | 模拟器补入虚构订单号；此 observation 是新状态，进入纠正审核包，虽然本例学生动作恰好与规则一致 |
| 有订单号；核验 `pending`；承运 `unknown` | `request_identity_verification` | `request_identity_verification` | 本场景隐藏结果为 `verified`，执行后才将核验状态显示为 `verified`；该新状态也会获标注并可并入 $D_1$ |
| 核验 `verified`；承运 `unknown` | `check_carrier_status` | `check_carrier_status` | 模拟器揭示本场景的 `not_received`，该结果先前不在策略 observation 里 |
| 核验 `verified`；承运 `not_received` | `simulate_submit_address_change` | `simulate_submit_address_change` | 只在进程内抵达 `simulated_success` 终态 |

纠正包针对“策略当前正要作答的 observation”隐藏该步预测、直接模型标识和合成专家标签，但保留 observation 自带的完整可见状态。因此本例第二行的 `action_history` 会让审核者看到上一步曾尝试 `check_carrier_status`；这不是当前待标注动作，状态内容也可能暴露策略行为。reviewer 子目录只放 packet 与待填模板，不放 `rollout_id`、`input_manifest_sha256`、私有 rollout manifest 或 trace；这些血缘材料留在操作者侧，由聚合器通过整包哈希和逐项哈希核对。不要把它描述成无法推断模型身份的匿名化。合成专家是确定性规则，审核者与规则结果不一致时先检查合同，不把差异伪装成人类 gold。

工程实现也有不同的动作执行方式。`imitation` 项目的 DAgger trainer 提供交互式采集和分轮累计训练；它可以按 beta 概率选择执行专家或学生动作，同时记录专家标签。本项目的小沙盒从 $D_0$ 后直接执行学生动作，再由审核者复核新状态，不做专家动作混合；它便于检查策略错误如何改变下一 observation，但不覆盖所有 DAgger 变体。[官方 DAgger 实现文档](https://imitation.readthedocs.io/en/latest/algorithms/dagger.html)

### 29.4.2 先审核状态转移，再让模型进入沙盒

项目合同在 [`dagger-sandbox-v0.1.md`](../../projects-25-vertical-post-training/customer-support-workflow/contracts/dagger-sandbox-v0.1.md)，10 条全合成场景在 [`support-workflow-sandbox-v0.1.json`](../../projects-25-vertical-post-training/customer-support-workflow/dagger/support-workflow-sandbox-v0.1.json)。该合同把流程缩成五个动作：请求订单号、请求身份核验、检查承运状态、仅在模拟器中提交改址、转人工。身份结果和承运状态初始时对策略隐藏；只有执行对应动作后，它们才进入下一次可见观察。错误动作会留下可见错误状态，终态为模拟成功或转人工。

先生成外置审批文件，再检查合同、场景和 runner 代码，填写审核者、时间，并显式确认合成规则、无真实副作用和个人训练用途。文件绑定合同、场景与 runner 的 SHA-256；任一文件修改后重新生成并复核。没有有效审批 sidecar 时，`seed`、`rollout`、`aggregate` 都会拒绝继续。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py approval-template \
  --output /tmp/book25-dagger-approval-v0.1.json
# 打开外置 JSON；审核合同和场景后填写 status=approved、reviewer_id、reviewed_at，
# 并将三个审核布尔字段设为 true。不要把真实客户或企业政策写进文件。
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py seed \
  --approval /tmp/book25-dagger-approval-v0.1.json \
  --output-dir /tmp/book25-dagger-D0
```

`D0` 有 train/dev/holdout 三个 family 隔离的响应型 SFT split。脚本只把模型可见观察放进 prompt；隐藏模拟状态不作为输入或标签文本。审批确认的是这份个人学习练习的合成规则，不代表客服业务流程审批。holdout 文件也包含在外置 bundle 中，因此保密仍靠操作纪律；候选冻结前只运行 train rollout 和 dev 比较，不打开 holdout 预测或报告。

### 29.4.3 Rollout、盲审和数据聚合

先用当前固定底座训练 $D_0$ adapter。以下是一条小规模流程试跑命令，目的是走通数据和运行链，不是质量结论；需要在用户目标容器安装项目锁定依赖后执行。本轮没有启动训练或加载模型。

rollout 将 system/user 消息交给 Transformers 的 `apply_chat_template`，开启 assistant generation prefix 后调用 greedy `generate`；加载 adapter 使用 PEFT 的 `PeftModel.from_pretrained`。这是当前官方 API 的静态实现依据，Transformers/PEFT 锁定版本及目标设备兼容性仍要在目标容器确认。[Transformers chat template](https://huggingface.co/docs/transformers/en/chat_templating)、[generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)、[PEFT model API](https://huggingface.co/docs/peft/en/package_reference/peft_model)

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-dagger-D0 \
  --output-dir /tmp/book25-dagger-D0-lora \
  --method lora --max-steps 30 --eval-steps 15 --save-steps 15 \
  --batch-size 1 --gradient-accumulation-steps 1 --precision fp16

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py rollout \
  --approval /tmp/book25-dagger-approval-v0.1.json \
  --input-dir /tmp/book25-dagger-D0 --split train \
  --adapter /tmp/book25-dagger-D0-lora/final_model \
  --output-dir /tmp/book25-dagger-rollout-r1-train

# 只把 reviewer/ 子目录中的 packet 与模板交给审核者；父目录含运行身份和完整轨迹，留在操作者处。
cp /tmp/book25-dagger-rollout-r1-train/reviewer/correction-review-template.jsonl \
  /tmp/book25-dagger-review-r1.jsonl
# 对每条 packet 独立填写：review_status=approved、split=train、contract_reviewed=true、
# approved_for_personal_training=true、reviewer_id、reviewed_at、review_duration_seconds 和 approved_target。
# target 只写一个动作 JSON，例如 {"action":"check_carrier_status"}。

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py aggregate \
  --approval /tmp/book25-dagger-approval-v0.1.json \
  --input-dir /tmp/book25-dagger-D0 \
  --rollout-dir /tmp/book25-dagger-rollout-r1-train \
  --review-file /tmp/book25-dagger-review-r1.jsonl \
  --output-dir /tmp/book25-dagger-D1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-dagger-D1 \
  --output-dir /tmp/book25-dagger-D1-lora \
  --method lora --init-adapter-path /tmp/book25-dagger-D0-lora/final_model \
  --max-steps 30 --eval-steps 15 --save-steps 15 \
  --batch-size 1 --gradient-accumulation-steps 1 --precision fp16

# 在完全相同的 dev 场景上对照 D0 与 D1 adapter 的闭环动作和任务终态。
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py rollout \
  --approval /tmp/book25-dagger-approval-v0.1.json \
  --input-dir /tmp/book25-dagger-D1 --split dev \
  --adapter /tmp/book25-dagger-D0-lora/final_model \
  --output-dir /tmp/book25-dagger-D0-dev-rollout
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py rollout \
  --approval /tmp/book25-dagger-approval-v0.1.json \
  --input-dir /tmp/book25-dagger-D1 --split dev \
  --adapter /tmp/book25-dagger-D1-lora/final_model \
  --output-dir /tmp/book25-dagger-D1-dev-rollout

# 仅在候选与选择规则冻结后显式运行一次 holdout。
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_dagger_sandbox.py rollout \
  --approval /tmp/book25-dagger-approval-v0.1.json \
  --input-dir /tmp/book25-dagger-D1 --split holdout --final-holdout \
  --adapter /tmp/book25-dagger-D1-lora/final_model \
  --output-dir /tmp/book25-dagger-final-holdout
```

rollout manifest v0.2 的根目录由操作者保管，包含模型身份、输入 manifest 血缘和逐步学生动作/原始生成文本的私有 trace；仅把 `reviewer/` 子目录里的 packet 与模板交给审核者。reviewer 文件隐藏**当前待标注状态的**学生预测、直接模型标识和 oracle 标签，保留策略可见 observation 及其中的前序 action history；因此可见状态仍可能暴露策略行为，不能承诺绝对匿名。模板与 packet item、状态、prompt、合同和场景哈希绑定，但不暴露 run ID 或 input manifest 哈希。聚合器从操作者私有 manifest 校验 manifest 所绑定的 packet/template/trace 文件 hash，再用逐项 hash 验证人工审核文件完整且无重复；review target 必须是动作集合内的单一 JSON，随后与当前版本确定性专家规则逐条比较。若不一致，整个导出失败，应查明是审核错误还是合同漏项，再修改版本并重新审核，不静默采用标签。成功导出的 $D_1$ 仍记录 rollout manifest 血缘、保留 $D_0$ 历史样本，只追加新的 train 策略状态；dev/holdout 内容沿用原标签。

每一轮可在相同的 dev 场景、同一底座 revision、同一解码设置下分别执行 D0 与 D1 adapter 的 `rollout --split dev`，比较 expert-action exact match、模拟成功、转人工、无效动作、步数上限、状态族覆盖、专家纠正数量和人工耗时。固定 dev 两条、holdout 两条、train 六个 family 只是流程夹具，样本太少，指标只能说明这份模拟器和固定策略的行为，不能推断真实客服收益。只有候选与评估选择冻结后，才用 `--split holdout --final-holdout` 做一次最终确认。现有 runner 的训练日志、生成预测和完整模型/数据 hash 需随报告保存；准确率不能替代人工审核。

### 29.4.4 根据运行中暴露的问题调整本章范围

目前已交付版本化模拟状态、审批门、$D_0$ 生成、策略 rollout、盲审模板、oracle 一致性门和跨轮聚合入口；还没有获批审批文件、目标容器 rollout、人工专家标签、D1 训练或任何效果数字。因此现在可以称为“可迁移的 DAgger 实操分支代码”，不能称为已完成 DAgger 实验。若用户运行后遇到状态定义、专家分歧、无效动作恢复、family 隔离或 adapter 续训问题，就按这些问题改本章目录；当模拟器工程、数据治理和评估工作量独立成线时，再决定是否拆章或增章。当前章号和小节只是工作地图。

## 29.5 监测要触发调查，不要无条件触发复训

真正运行后可以按固定观察窗口审查请求量和空值、反馈覆盖率、升级率、编辑/拒绝原因、人工处理时长、语言/产品/政策切片、风险事件，以及可核验结果与用户自报的差异。每个比率都要报告分子、分母、缺失数据、采样渠道与时间窗；接受率变高可能只是工作流变化，并不等于模型变好。

趋势变化先生成调查任务：确认是否由新政策、新产品、输入分布、界面、模型 revision 或标注流程变化导致；再决定补数据、修合同、更新知识、运行 SFT/偏好/RL 分支，或继续观察。把“触发门”绑定到事先写明的数据质量、人工复核和独立评测条件；不能根据一个波动图自动启动训练。NIST AI 600-1 也分别列出部署后监测、反馈、人工介入、事件响应与变更管理，并提到用主动学习识别失败实例；这些是治理动作提示，不是本项目可直接照搬的阈值。

模型更新仍走离线快照：先准备候选版本、重新跑与本次变更相关的固定评估和安全回归，冻结候选后才打开 holdout 确认；部署时记录模型、adapter、提示、服务、规则和政策版本，保留上一已批准版本的回退方式。权重回滚不能替代恢复匹配的提示、服务合同和规则版本。当前没有服务发布或事故演练，所以本章不报告漂移检测效果或回滚演练结果。

## 29.6 什么时候暂停采集或不做在线学习

如果样本数量太少、标注者长期分歧、模型候选无法定位、修正答案没有批准政策、敏感内容无法合法最小化、偏好可能被操作行为污染，或者独立评估无法与训练数据隔离，就暂停将反馈转成训练材料。继续保留经过授权的受控事件用于人工调查，与“继续在线更新权重”是两个不同决策。

本项目当前的决定是：不实现自动日志采集，不做在线学习，不将反馈合成夹具导入 SFT/偏好/RL 数据。机器遗忘章节使用的是另一份手工构造的候选集，用来练习删除请求的权重更新分支；当前没有真实删除请求或删除流程结果。等第28章服务请求与人工复核证据到位后，再检查删除事件字段、资产血缘和责任边界是否要进一步调整。如果删除主要发生在检索索引、备份或模型工件管理，而不是参数更新，本章与第30章应按该实际工作重画职责，不按当前章数固定下来。

## 研究与项目证据边界

NIST AI 600-1 把部署后监测计划、用户与相关人员反馈、申诉/覆盖、事件响应、恢复和变更管理放在同一治理要求下；它还建议用主动学习发现模型失败，并追踪数据集来源变更。NIST AI 800-4（2026 年 3 月）把监测工作归为功能、人因、运行、安全、合规和大规模影响六类，同时列出漂移检测、分布式日志、反馈回路和监测节奏等未解决问题。[NIST AI 600-1，MANAGE 4.1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)；[NIST AI 800-4](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.800-4.pdf)；[NIST 发布说明](https://www.nist.gov/news-events/news/2026/03/new-report-challenges-monitoring-deployed-ai-systems)

这些材料支持把部署后反馈当作持续测量、人工复核和事件处理的一部分，也支持先区分监测对象再定义指标。它们没有替本项目给出指标阈值、采样周期、法律判断或自动复训规则；AI 800-4 梳理的是挑战、缺口和开放问题。因此下面的六类只作为项目复盘索引，各类仍要绑定具体用途、来源和数据资格：

| 监测面 | 本项目可检查的问题 | 当前证据状态 |
| --- | --- | --- |
| 功能 | 固定 dev 上的任务正确性、格式失败与错误切片 | 有既有离线评估入口；这不是线上效果监测，也不代表当前新训练分支已有结果 |
| 人因 | 接受、修改、拒绝、升级、复核分歧与人工处理负担 | 只运行过 synthetic 事件夹具；没有真实客服反馈或真实复核耗时 |
| 运行 | 请求失败、延迟、版本错误与服务可用性 | 有候选服务代码，没有真实服务运行和运行遥测 |
| 安全 | 越狱、提示注入、危险服从、良性误拒与事故近失 | 有待审挑战和评估流程；没有获批样本上的模型结果 |
| 合规与治理 | 数据来源、访问、留存、删除/更正、政策版本和责任人 | 有项目草案与事件字段；没有真实数据接入审批，也不构成法律合规结论 |
| 大规模影响 | 用户结果、不同群体的获益/损害和人工负担变化 | 没有生产数据、可靠因果归因或可支持影响结论的样本 |

29.3 节的本地 synthetic 运行是可复现的代码演练，不证明真实事件分布、监控有效性或模型变好。下一轮若获得获批的服务数据，应先明确谁采集、谁复核、分母和缺失数据怎么处理，再用新版本事件夹具与独立评估检验监测方案；旧合成结果不能充当线上基线。
