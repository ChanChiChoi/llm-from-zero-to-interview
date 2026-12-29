# 第十九章：把可验证目标写成可审计 Verifier

本章先用当前已有来源标签建立窄范围的 `raw_action_event` verifier：机器只判断模型是否按固定数据版本复现了已记录的 action 名。当前菜单状态边和合成政策参考仍待审核，因此不把它们称为已知业务正确答案，也不据此打业务策略分。等审核与数据准入真正开放后，再按新合同增加独立 verifier 分支；本章结构随项目证据继续修订。

## 19.1 先锁定 verifier 判定的对象

区分“数据中实际记录了什么”“固定指引明示了什么”“某个合成政策假设要求什么”与“获批菜单下应建议什么”。第一条可执行练习使用固定 ABCD revision 的 source-event observation，输入仅是目标事件之前的历史，参考值是源记录的 `targets[2]`。明确该任务已知目标行属于 action event；它不预测用户下一步类型，不说明客服本应采取该动作，也不证明业务合规。合成规则、主观偏好与政策建议在各自来源及审核门打开前不得借用这个 verifier。

## 19.2 建立严格输出合同和三态判定

读取第六章准备的带 hash manifest、train/dev 数据和 lineage，再用固定 ontology 校验参考动作名。Completion 必须是只含一个 `action_name` 字段的 JSON object，动作值必须在 pinned ontology 中。每行返回 `pass`、`fail` 或 `unknown` 与原因码：`pass` 表示格式、动作集合和 source event 全部吻合；可判定的错格式或错动作是 `fail`；参考来源、血缘或 target 不足以支持判定则是 `unknown`。数据契约或 hash 整体不对时停止本次审计，不降级成逐行 `fail`。

## 19.3 让硬门控决定结果奖励

格式合法率作为诊断量单独报告，source-event exact match 是结果奖励。对这条轨道，只有 schema 合法且 action 名和固定参考完全相同才给 1，否则给 0；参考未知应在数据准入阶段被拒绝，不能伪装成错答案或混入组内优势。不要把格式分、正确性分用任意权重相加来掩盖目标；更复杂的多目标轨道分别定义可审计组件和硬门。

## 19.4 从判定失败定位 verifier 的盲区

按格式解析、重复键/额外键、ontology 成员关系、source target、reason code 与预测产物血缘审阅覆盖。区分 verifier 的机器判定、reference 人工审核和模型行为评估；现有 SFT/GRPO action-event exact match 可比较记录复现，但不能用小样本通过率推断策略质量。对于未来合成政策轨，先冻结带来源和审核状态的有效、失败、未知与边界样本，再单独报告误判、覆盖和人工分歧；不得把待审候选变成自动金标。

## 19.5 绑定 verifier、数据和 reward 版本

报告记录 source commit/hash、ontology hash、输入 manifest/data/lineage hash、split、target mode、输出合同版本、原因码、指标和 verifier 代码版本。训练用 reward callback 只接收隐藏在 prompt 之外的 target metadata；目标缺失或不属于 action 集时停止准入。修改 parser、ontology、source、任务口径或 reward 后建立新版本并重算固定 dev 报告；留出集保持隔离，报告始终标注它测量的是 source-event reproduction。
