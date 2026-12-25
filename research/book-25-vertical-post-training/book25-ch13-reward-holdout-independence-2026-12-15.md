# 第十三章 Reward Model 留出集分组隔离：研究证据（2026-12-15）

## 研究问题

核对为什么独立评估需要按项目中的挑战家族分组，以及分组隔离检查能够证明和不能证明什么。范围限定为第25册偏好对与 Reward Model 审计；不推导本项目数据具有统计代表性。

## 来源与证据

| 来源 | 支持的判断 | 边界 |
| --- | --- | --- |
| scikit-learn 1.10 用户指南，[Grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold) | 当样本按领域相关组生成、组内样本可能相关时，评估应把组作为拆分单位；同一组不能同时出现在训练和测试侧，才能检查未见组上的泛化。 | 该文档解释通用交叉验证接口，不证明 `challenge_family_id` 一定正确，也不替代本项目的人审与冻结流程。 |
| scikit-learn 1.10 `GroupShuffleSplit` API，[官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html) | 分组标识可编码领域自定义的组关系；训练/测试划分按组提供，配置的 train/test size 指组的比例或数量。 | 项目当前使用确定性哈希给完整 family 分配 split，并未调用 scikit-learn splitter；此来源只支持分组单位的含义，不支持本地实现已运行或结果有效。 |

## 项目适配边界

- 将 `challenge_family_id` 作为最小可机器核验的隔离单位，覆盖同一挑战的改写和近邻版本。
- Reward Model run manifest 保存请求进入 train/validation 的 family 集合；audit 对 validation 核对精确文件 hash，对 development/frozen-holdout/external 核对 family 集合与两侧 split 不重叠。development 供方法选择，frozen-holdout 仍要在选择冻结后才访问。
- 组 ID 不重叠是数据 lineage 检查，不证明语义近邻全部识别，不证明 ID 标注正确，也不证明 holdout 在模型选型过程中被封存。模型选择与 holdout 访问仍须由人工流程管理。
- 小规模合成 challenge family 的独立切分只能验证工程管道和该组集合上的排序；不得写成真实用户分布、生产质量或一般泛化结论。
