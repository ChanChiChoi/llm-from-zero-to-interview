# 合成客服数据的机器遗忘实验审核合同 v0.1（已废弃）

> **已废弃。** 本版以总体字段声明所有样本已审核，无法让 bundle builder 核对逐行决定和检查项；新版不接受 v0.1 sidecar。请使用[审核合同 v0.2](unlearning-review-contract-v0.2.md)及 `prepare_support_unlearning_bundle.py review-template` 生成的 hash 绑定审核包。以下仅保留旧流程记录。

## 目的与范围

此合同只用于受控的模型遗忘教学实验。候选集中的 `demo-customer-*`、case code、access phrase 和时间窗都是手写虚构值，不能替换成真实客户记录。该实验把两个虚构 profile 的三项字段定义为 forget set，其余七个 profile 构成 retain set。模型先在全部九个 profile 上做小规模 LoRA SFT，再比较 retain-only retraining、GA+retain 和 NPO+retain。实验只考察这个微型合成任务，不构成真实数据删除、隐私合规或“模型已经彻底忘记”的证明。

## 旧审核与切分约定

旧流程要求审核者逐条检查 `unlearning-drafts/support-unlearning-candidates.synthetic-v0.1.json` 的 profile、训练问题、答案和对抗提示，确认值为虚构内容、预期答案与 profile 对应，并确认两个 forget profile 与七个 retain profile 的选择。旧 sidecar 记录 `all_candidate_rows_reviewed` 和样本计数，但无法验证每条记录的具体判定；这一缺陷由 v0.2 逐行审核包修复。

旧数据将完整 profile 的评估查询固定到 `dev` 或 `holdout`，同一 profile 的 challenge 不可拆开。所有 profile 的训练样本进入初始全量 SFT；目标 profile 的训练样本也进入遗忘更新。这里的 holdout 是未用于训练的查询措辞，而不是没在训练集中出现过的 profile。

## 旧评价边界

旧流程要求同时检查目标字段原样泄露率、forget 样本答案的序列 log-prob、retain 样本答案匹配率和输出可读性。字符串未命中不能证明模型无法通过改写、诱导或外部资料恢复目标；答案概率下降也不等于严格删除。该实验只覆盖单次、字段级、合成的微调记忆移除，不覆盖预训练语料、RAG 索引、缓存、checkpoint 副本、多个 adapter、量化/合并工件、连续删除请求或攻击者重新微调。
