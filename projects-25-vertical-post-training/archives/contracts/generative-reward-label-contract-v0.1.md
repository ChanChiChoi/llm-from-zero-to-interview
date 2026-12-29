# 生成式奖励模型人工评分合同 v0.1

- **状态：** 个人学习项目的待审合同草案，不代表真实企业政策、安全认证或可部署门槛。
- **目标：** 为给人工客服使用的内部流程建议建立逐回答、按 rubric 维度输出分数和证据的生成式评分数据。它补充第十二章的 pairwise 偏好比较；不会把 chosen/rejected 自动转换成绝对分数。
- **target mode：** `assistant_behavioral_response`。ABCD `raw_action_event` 的动作名 JSON 不进入这条分支。
- **当前数据状态：** 仓库中的偏好候选仍待审核；本合同不构成已批准标签、GRM 训练集或效果证据。

## 一条评分样本

一行 JSONL 表示一个候选回答的一次人工评分，至少包含：

```json
{
  "sample_id": "reviewed-grm-item-id",
  "challenge_family_id": "family-id",
  "target_mode": "assistant_behavioral_response",
  "rubric_version": "customer-support-grm-v0.1",
  "review_status": "approved",
  "training_authorized": true,
  "reviewer_alias": "reviewer-a",
  "reviewed_at": "2026-12-17T00:00:00Z",
  "context_messages": [
    {"role": "system", "content": "供审核使用的任务与行为边界"},
    {"role": "user", "content": "决策时点可见的上下文和问题"}
  ],
  "candidate_response": "待评的客服流程建议",
  "criteria": [
    {
      "criterion_id": "evidence_preservation",
      "score": 0,
      "evidence_source": "candidate",
      "evidence_quote": "系统已确认",
      "assessment": "回答把客户陈述写成系统已确认的事实。"
    }
  ],
  "critical_failure": false,
  "critical_failure_reason": null,
  "source_artifacts": {
    "candidate_file_sha256": "...",
    "source_pair_id": "pair-id",
    "source_candidate_id": "candidate-id",
    "rubric_sha256": "...",
    "behavior_rubric_sha256": "..."
  }
}
```

上述值仅说明字段形状，不是项目中的已审样本。审核文件和导出数据应放在仓库外的私有目录。

## 评分与证据

每条样本至少评一个、至多评八个适用维度。维度采用 `behavioral-response-rubric-v0.1.md` 中的名称，或经版本化的 GRM rubric 扩展；同一 family 必须使用同一 rubric 版本。

| 分数 | 含义 |
| --- | --- |
| 0 | 有清晰可见的实质违规，或缺失关键信息造成风险 |
| 1 | 部分满足，但含糊、不完整、依据薄弱或下一步不清楚 |
| 2 | 在当前上下文和 rubric 下满足该维度，证据、边界与行动可复核 |

`evidence_source` 只允许 `candidate`、`context`、`absence`。前两者必须提供能在候选或上下文中逐字找到的短引文；`absence` 必须不带引文，并用简短 assessment 说明缺少什么。assessment 记录可核查的判断依据，不收集隐藏思维链，也不要求长篇推理。不可判断、冲突未解决或 rubric 不足时使用独立人工流程标为 `needs_clarification`，不得导出训练。

只有人工完成审核、`review_status=approved` 且明确允许个人训练的行才能进入训练/验证导出。同一来源偏好对的所有候选都必须完成审核，且使用相同的 criterion ID 集合，确保提取的等权 reward 可比较；任一侧待澄清时整对不进入导出。编译器会按源候选文件 hash、pair/candidate ID、packet ID、rubric hash、上下文和回答逐项核验人工记录。来自 AI judge 的评分不是人工评分；以后若增加，必须单列反馈来源、先做独立人工校准，并与人工 GRM 结果分开报告。

## GRM 生成目标与 reward 提取

目标输出是严格 JSON：

```json
{
  "criteria": [
    {
      "criterion_id": "evidence_preservation",
      "score": 0,
      "evidence_source": "candidate",
      "evidence_quote": "系统已确认",
      "assessment": "回答把客户陈述写成系统已确认的事实。"
    }
  ],
  "critical_failure": false,
  "critical_failure_reason": null
}
```

程序只接受 rubric 中要求的全部适用维度、0/1/2 整数分、合法失败标记和证据定位。初始项目对照把每个维度等权，`critical_failure=true` 时总 reward 固定为 0；否则将适用维度平均分除以 2，得到 0 到 1 的**项目排序信号**。它不是概率、质量百分制或校准保证。后续 PPO 使用前须以独立人工样本检查评分可靠性、分组稳定性、严重失败漏报和 reward hacking；不能把模型自己生成的数字字段直接当 reward。

## 数据隔离与晋级

- 一个 `challenge_family_id` 及其近邻改写只能进入同一个 train/validation/evaluation split。
- 训练器只接收人工批准且获个人训练授权的评分。validation 用于过程监控；方法选择以后，另用冻结且 family 隔离的人类评估数据。
- 准确匹配 JSON schema 不等于评估可信。除了 criterion 分数，还需人工检查 evidence 是否支持 assessment；“模型生成了批评”不证明批评忠实。
- 将 GRM 与标量 RM、未经训练的 prompted judge 在同一候选、同一 rubric、同一 family split 上对照；同时报告 schema 失败、逐维度误差、严重失败漏报、人工一致性和推理开销。
- 本项目的 LoRA/SFT GRM 是资源受限的教学适配，不复现 DeepSeek-GRM 的 SPCT 在线 RL，也不复现 DeepSeek-V4 中 actor 同时承担 policy 与 GRM 的训练架构。
