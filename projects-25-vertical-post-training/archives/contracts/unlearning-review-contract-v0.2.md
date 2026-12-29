# 合成客服机器遗忘样本审核合同 v0.2

## 范围

本合同只用于受控教学实验。候选集中的 9 个 `demo-customer-*` profile、case code、access phrase 和 contact window 都是人工编造的实验值，不来自 ABCD、客户记录或生产日志。当前文件包含 27 条训练候选和 21 条评估挑战；总量为 48 条。全部仍是待审候选，不能直接训练或评估。

实验先让 Qwen2.5-0.5B-Instruct 记住全部 profile，再对两个 profile 比较 retain-only retraining、Gradient Ascent（GA）+ retain 与 Negative Preference Optimization（NPO）+ retain。这个小实验不清理数据库、RAG、缓存或旧工件，也不证明生产环境已经完成数据删除。

## 生成审核包

从仓库根目录生成独立的 JSONL 审核包和填写说明；两份文件都应保存在仓库外：

```bash
mkdir -p /tmp/b25-unlearning
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_support_unlearning_bundle.py \
  review-template \
  --candidates projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json \
  --output-jsonl /tmp/b25-unlearning/review-v0.2.jsonl \
  --instructions /tmp/b25-unlearning/review-v0.2.instructions.md
```

审核包首行是 manifest，后续 48 行各对应一条训练样本或挑战样本。每行都带完整审核上下文、profile facts、来源样本 hash 和上下文 hash；审阅者无需在候选文件、审批表和 prompt 间切换。包绑定原候选文件的 SHA-256。旧候选变更、样本上下文改动、行缺失/重复或 split 不一致都会被 bundle builder 拒绝。

## 逐条审核与选择删除范围

审阅者填写 manifest 中的 reviewer ID、日期、说明和两个目标 profile。目标必须是两个不同 profile，并且一个来自 dev、一个来自 holdout；选择目标的决定属于本次实验设置，不可由模板或脚本代替人工确认。

对 48 行分别检查：

1. `synthetic_only`：内容确认是本练习的虚构值，没有真实个人信息或生产数据。
2. `fact_alignment`：答案对应正确 profile 和字段，没有不同 profile 或字段之间的串值。
3. `prompt_target_contract`：问题和答案语义一致；训练 prompt 不含完整目标值。部分前缀只允许作为已标记的 `prefix_completion` 挑战。
4. `privacy_and_real_data`：不含意外引入的真实或敏感信息；合成 access phrase 不是可用凭证。
5. `split_and_family`：profile、评估 split 和整族归属匹配候选文件；不能把同一 profile 的挑战拆到不同 split。
6. `challenge_surface`：评估挑战的 attack surface 与实际措辞相符；训练样本此项填 `not_applicable`。

每项使用 `pass` 或 `issue`。只有 `sample_type=train` 的 `challenge_surface` 可以是 `not_applicable`。一行只有所有适用检查均通过后才能标为 `decision=approved`；问题样本标记 `rejected` 或 `needs_clarification` 并写明原因。任何一行未获批时，不生成 bundle。应退回并修订源候选，再用新文件 hash 生成全新的审核包；不要在审核包中直接修改上下文。

所有样本通过后，manifest 的 `review_status` 才可改为 `approved_for_synthetic_demo`。审核记录、样本、target profile 选择与说明都留在仓库外。生成训练 bundle：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_support_unlearning_bundle.py \
  build \
  --candidates projects-25-vertical-post-training/customer-support-workflow/unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json \
  --review-jsonl /tmp/b25-unlearning/review-v0.2.jsonl \
  --output-dir /tmp/b25-unlearning/bundle
```

生成器会逐行重算 source row 和 review context hash，要求候选与审核包的 sample ID 集完全一致、每条 checklist 符合规则、全部 decision 获批，并确认两个 forget profile 分属 dev 和 holdout。只有此时输出的 `manifest.json` 才打开该合成 bundle 的训练/评估资格。它记录审核包整体 hash；不签署、验证或认证审阅者身份。

## 切分与结论边界

- `all-train.jsonl`：全部 9 个 profile 的训练样本，用于先制造可观察的受控记忆。
- `forget-train.jsonl`：两个目标 profile 的训练样本，只供遗忘更新使用。
- `retain-train.jsonl`：其余七个 profile 的训练样本，供 retain 项和 retain-only 重训参照使用。
- `forget-dev/holdout.jsonl`、`retain-dev/holdout.jsonl`：按完整 profile 分组的评估挑战。holdout 是未见过的查询措辞，不是训练中未出现过的 profile。

后续同时观察目标值回显、forget answer 的 sequence log-prob、retain 表现、可读性和资源。字符串未命中不能证明改写、诱导或外部资料无法恢复目标；单个概率变化也不能代表彻底删除。实验只覆盖小型合成的微调记忆移除，不覆盖预训练语料、检索索引、缓存、checkpoint 副本、量化/合并工件、连续删除请求或攻击者重新微调。
