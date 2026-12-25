# 第12章：偏好比较、候选配对与标签范围证据

- **检索日期：** 2026-12-15。
- **问题：** 对偏好对的实际构造、相对标签边界和无法比较的输入，哪些来源可支持第12章的工程要求？
- **范围：** 人工比较数据进入 Reward Model、PPO-RLHF 和离线 pairwise preference training 的数据语义；不据论文推导本项目的业务偏好或准入阈值。

## 一手来源与核验结果

### Ouyang et al. (2022), InstructGPT

- 来源：[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)，arXiv:2203.02155。已阅读论文 HTML 中 Introduction、Methods、Human data collection 与 Evaluation 相关段落。
- 论文说明先收集标注员示范，再收集同一输入下多个模型输出的人类比较，以拟合 reward model；作者明确把结果界定为符合其特定标注者与研究团队表达的偏好，不等同于抽象的普遍“人类价值”。
- 论文方法部分还说明：输入意图很不清楚时标注员可以跳过；训练数据收集和最终评估的优先级会在帮助性、真实性、无害性之间发生冲突；训练标注与 held-out labeler 评估分开，并报告了该任务与标注群体条件下的一致率。
- **支持范围：** 偏好标签必须绑定具体任务、prompt、rubric 与标注人群；输入不清时保留跳过/无法判断路径；训练偏好与独立评估目标需要显式区分。
- **不支持：** 论文的标注员数量、一致率、筛选方式或优先级不构成本项目的标准、人数门槛或安全政策；本地手写合成 pair 也不代表模型输出分布。

### Rafailov et al. (2023), DPO

- 来源：[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)，arXiv:2305.18290；已核对论文中 Bradley–Terry preference model 与 DPO objective 段落。
- 论文将偏好数据写作同一条件输入 `x` 下的 preferred / dispreferred completions，并在 Bradley–Terry 建模假设下把 preference probability 表示为两条 completion reward 的差；DPO objective 对同一 prompt 下的 chosen 与 rejected policy/reference 对数概率差进行优化。
- **支持范围：** 偏好对的两边必须回答同一份 prompt/条件输入，才能解释为该输入下的相对比较；将 tie、双方不安全或上下文不足强行变成 chosen/rejected 会改变监督语义。
- **不支持：** 论文不是本项目候选的质量裁决，也不证明人工比较足以覆盖客服的全部任务；其目标和结论依赖文中假设与实验设置，不能外推为所有偏好学习流程的唯一形式。

## 对项目工作的影响

此次重新核验用于说明两条工程门：候选文件固定同一 target mode、prompt、决策时点和合同版本；标注保留 `tie`、`both_unsafe` 与 `insufficient_context`，不强制导出二分类训练对。具体源文件 hash、当前审核状态和手写 synthetic pilot 的修改历史记在 `progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md`；本研究记录只保存外部来源与它们能支持的事实边界。

## 先审输入 prompt，再比较候选回答

- **TRL v1.19.0 官方 DPO 文档：** [DPO Trainer 数据格式](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer#expected-dataset-type-and-format)将标准偏好样本表示为显式 `prompt`、`chosen` 和 `rejected`；方法说明也把两条 completion 定义为对同一 prompt 的回答。它支持本项目把准确的 prompt 视为偏好标签的组成输入。
- **InstructGPT 论文：** [Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155)分别报告标注员撰写的 prompts、示范数据和模型输出比较；论文也说明对含糊意图需要标注判断。论文支持把任务输入与相对偏好分开治理，但不规定“prompt-only 审核包”或本项目的审批字段。
- **本项目工程决定：** 安全偏好流程先让 reviewer 只看 prompt 与其合同上下文，不展示候选回答；prompt 获批后才生成 pairwise blind packet。审批结果绑定源候选文件 hash 与 prompt 内容 hash；拒绝或待澄清的输入不会进入获批候选文件。这个前置门是为保持本项目审查对象、偏好比较和训练准入彼此可区分而设计，不声称能证明输入正确、审批者身份可信或偏好标签可靠。
