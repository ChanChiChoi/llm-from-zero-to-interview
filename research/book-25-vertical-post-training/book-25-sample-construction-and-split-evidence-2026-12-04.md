# 第 25 册：监督样本构造与切分边界证据

**检索日期：** 2026-12-04  
**研究问题：** 把多轮对话转换为监督行时，怎样保持决策时点、预处理拟合边界和对话分组切分可复核？  
**范围：** 固定 ABCD CDS 源码、scikit-learn 1.9.1 的预处理/分组切分文档；用于项目样本审计，不证明任何特定模型效果。

## 外部来源与支持范围

1. **ABCD 固定 revision 的样本生成源码：** [`utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)、[`utils/load.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/load.py)、[`main.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/main.py)、[`utils/evaluate.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/evaluate.py)。
   - 这些固定版源文件支持目标样本的生成时点、目标轮之后才追加历史、CDS 多值展开与派生终止行、值标签 `-1` 的忽略行为，以及 Value Accuracy 的有效分母定义。
   - 它们说明该具体实现的转换，不证明本地完整复跑了作者的预处理/训练，也不规定本项目的推荐任务应采用同一行格式。更多字段和源码路径核验见 [`book-25-abcd-workflow-dataset-evidence-2026-12-03.md`](book-25-abcd-workflow-dataset-evidence-2026-12-03.md)。

2. **scikit-learn 1.9.1，Common pitfalls and recommended practices：** [官方数据泄漏与预处理文档](https://scikit-learn.org/1.9/common_pitfalls.html)。
   - 文档建议先划分 train/test，再在训练子集拟合预处理步骤；同一变换用于后续子集时调用 `transform`，不要让 held-out 子集参与词表、IDF、特征选择等统计量拟合。Pipeline 可帮助将转换器与估计器绑定，降低不同数据子集间预处理不一致的风险。
   - 该规范适用于 scikit-learn 转换器和估计器流程；它不自动检查对话轮次是否跨 split、原始文本/去词汇化文本是否共享语义样本，或同一用户/客户是否被跨集合复用。

3. **scikit-learn 1.9.1 分组切分 API：** [`GroupShuffleSplit`](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)、[`GroupKFold`](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.GroupKFold.html) 与[交叉验证指南](https://scikit-learn.org/1.9/modules/cross_validation.html)。
   - 分组切分器根据 `groups` 标签分配样本组；`GroupShuffleSplit` 的比例按组而不是样本行解释。该机制适合将多行隶属同一来源对象时绑定切分，例如以 conversation ID 为组，避免同一会话的多个轮次分到不同集合。
   - `GroupShuffleSplit` 的不同重复切分允许测试组集合相互重叠；若实验要求各 fold 独立覆盖，必须额外定义并核验该属性。API 只执行给定 group 标签的切分，不会发现错误 group ID、近重复对话或上下文中引用的关联记录。

## 工程判断边界

- 训练变换的拟合边界、对话级来源分组、样本转换规则和数据质量检查是不同检查项；通过其中一项不能推出其余项通过。
- 原始 train/dev/test 若已按对话固定分开，复现时应先保持既定 split；只有明确的比较目标需要重切时，才另建按 `convo_id` 分组的 split manifest，并保留原始官方 split 的独立结果。
- 近重复检查需区分完全相同字符串、去词汇化后相同以及语义相近；scikit-learn 的 split API 不提供这些检测。
- 上述官方文档支持工程约束与工具行为，不支持“这样切分就代表生产流量”“没有精确重复就没有数据泄漏”或某种切分方式必然提高模型效果等结论。
