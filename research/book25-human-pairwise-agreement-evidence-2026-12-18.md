# 第27章：response adapter 人工盲评一致性报告边界

## 研究问题

第27.5节比较两个 response adapter 时，已有 paired review 审计器会统计评分、关键失败、偏好和分歧。需要决定如何报告 reviewer 一致性，避免在小规模合成 dev 上只给百分比却隐藏分母，或把原始一致率说成 chance-corrected inter-rater reliability。

## 一手来源

- Cohen, J. (1960), [A coefficient of agreement for nominal scales](https://journals.sagepub.com/doi/10.1177/001316446002000104), *Educational and Psychological Measurement*, 20(1), 37–46。作者提出针对名义分类、两位评审的 kappa 系数，观察一致率需相对于机会一致率解释。

## 对项目实现的影响

- comparator 报告全体已评分 reviewer 对每个候选的维度“完全同分”比例，并增加对应 comparison count；对关键失败给出完全一致比例、比较数和不一致样本数；对偏好给出分歧样本数以及在所有完整评分样本中的分母/比例。
- 任一 reviewer 将样本标为 `needs_clarification` 时，样本不进入行为评分或一致性分母；该状态自身和 reviewer 状态不一致另行计数。
- 这些字段是**观察到的原始一致情况**，不做机会校正，不等同 Cohen's kappa，也不证明 rubric 有效、标注正确或模型安全。若一致性成为独立研究问题，应按数据尺度（0–2 ordinal、关键失败 binary、偏好 nominal）、rater 数量、缺失/澄清规则重新确定适用系数和不确定性报告；不能把本轮原始比例当作该分析的替代品。

## 未验证项

- 目前没有真实 reviewer ratings；新增分母字段没有在实际 paired audit 文件上产生运行结果。
- 当前仅补充描述性统计与不确定性边界，没有实现 chance-corrected coefficient、置信区间、第三人仲裁或 reviewer 身份认证。
