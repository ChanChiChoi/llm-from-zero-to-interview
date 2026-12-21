# 第27章：response-SFT 专长数据的 family 切片研究记录

## 研究问题与范围

- **问题：** 适配器合并需要多个来源专长 LoRA，但当前 response challenge 没有经审核的知识/人设分类。如何在不按名称或文案猜标签的前提下，派生经人工确认的训练子集，并让候选在共同评估数据上可比？
- **检索日期：** 2026-12-18。
- **候选去向：** 暂放第27章27.5节，作为生成来源 adapter 前的数据准备步骤；若审核和实际运行显示数据切片形成独立流程，再依据新增工作量调整章节组织。
- **项目实现边界：** selector 只接受人工批准的完整 `challenge_family_id` 训练组，不自动生成类别；父 dev/holdout 被逐字节复制到每个派生数据包。它解析并校验 train/dev 行，holdout 仅核验文件 hash 和 manifest 中的 split 元数据，不解析 holdout 样本或目标。selection 现在须绑定真实合同文件路径，并由工具重新计算文件 SHA-256；工具仍不判断合同语义、组织审批效力或 reviewer 身份。

## 一手来源与支持范围

- scikit-learn [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation) 的 Group K-fold 部分说明，同一 group 不应同时出现在配对的训练与测试折中，并指出组大小不均时各折可能不等大。该文档支持“将相关样本作为组隔离”的一般评估原则；它不是 SFT 数据导出器说明，也不为本项目的客服 family 定义提供语义依据。
- 项目数据合同 `prepare_sft_behavioral_response.py` 已要求 `challenge_family_id` 不跨 train/dev/holdout。新 selector 沿用该边界，并让两个待比较专长分支的人工训练 family 选择互斥；两份派生 manifest 共享完全相同的 dev/holdout 字节，从而固定候选间的评估样本。

## 适用性与边界

- 当前 `knowledge-persona-samples.draft-v0.3.json` 的 response 子集仍是单一任务合同；family 名称、评估维度或样本措辞都不能自动证明某条样本属于知识、人设或安全任务。
- 只有审核者基于可见样本和独立版本化任务合同确认 family 归属，并明确打开个人学习准入门后，派生数据才可进入训练。低样本量时应按已批准合同补造并审核样本，不由工具设置普遍适用的最低样本数。
- 共享完整 dev/holdout 适合候选整体行为比较；如果后续需要主张某个独立业务专长的效果，仍需为对应合同定义可审核的 task-specific 评估范围，并报告其样本数和 family 数，不能仅凭训练集切片推断能力。

## 未验证项

- 目前没有经批准的 response-SFT 导出数据，也没有已审核的知识/人设专长合同或 family 选择。
- selector 尚未在真实导出 manifest 上运行；派生包能否通过目标容器的训练 runner、实际训练表现及共同 dev/人工评审均待后续执行。
