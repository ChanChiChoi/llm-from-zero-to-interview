# 合成机器遗忘候选

`support-unlearning-candidates.synthetic-v0.1.json` 是受控小实验的人工合成夹具：9 个虚构 profile，每个含 3 个可记忆字段、3 条 SFT 问答和 2–4 条不同措辞的评估挑战，共 48 条记录。两个 profile 用于 forget set，其余用于 retain set；每个 profile 的评估挑战整组属于 dev 或 holdout。所有行继承根对象的 `pending_review` 状态，train/evaluation 资格都为 `false`。没有任何真实客户、ABCD 对话或生产日志内容。

当前所有样本均为 `pending_review`，不能训练或评估。请按 [`unlearning-review-contract-v0.2.md`](../contracts/unlearning-review-contract-v0.2.md) 生成仓库外逐行审核包；旧 v0.1 总体审批模板已废弃。只有 48 条样本逐项通过人工审核后，才能用 `prepare_support_unlearning_bundle.py build` 生成外置训练/评估 bundle。即使人工批准，结果也只说明该合成实验在固定 prompt、模型与解码条件下的行为。

获批主 bundle 之后，可用 `scripts/prepare_support_unlearning_preferences.py review-template` 为目标 profile 的 forget-train 样本生成额外、独立的 preference review packet，比较固定拒答（IdkPO 风格）与字段相关的安全下一步（AltPO 风格）。这份审核包不会修改本文件或既有 48 行候选；审核未完成前不生成 preference bundle。
