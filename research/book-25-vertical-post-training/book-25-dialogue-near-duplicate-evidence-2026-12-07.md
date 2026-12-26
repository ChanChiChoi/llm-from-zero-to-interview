# 第 25 册：对话切分中的重复与近邻筛查证据

2026-12-26 第二章复核：[scikit-learn 分组交叉验证说明](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)说明相关样本应按共同来源隔离；[ABCD 官方数据说明](https://github.com/asappresearch/abcd)用于核对对话编号与逐轮目标。按编号隔离只排除同一编号重叠，不证明不同编号没有共同模板；正文抽签实验独立实现，不是交叉验证成绩。

- **检索日期：** 2026-12-07
- **研究问题：** 为什么在完整精确重复检查之后，还要对 train/dev 做近邻筛查？TF-IDF 与余弦近邻能支持什么结论？
- **范围：** 公开 NLP 数据集的 train/test overlap 研究、scikit-learn 1.9.1 向量器/近邻 API，以及 ABCD 固定版数据结构。本文只记外部来源事实，不记录本地审计结果。

## 外部来源与支持范围

1. **Elangovan、He、Verspoor，EACL 2021，*Memorization vs. Generalization: Quantifying Data Leakage in NLP Performance Evaluation*.** [论文与 ACL Anthology 记录](https://aclanthology.org/2021.eacl-main.113/)
   - 论文指出，相似输入跨 train/test 重叠可能令评估更接近记忆而非泛化，并在 NER、关系抽取和文本分类数据中研究了该现象；对文本分类，作者将输入文档整体相似视作一种潜在 overlap。
   - 这支持把近重复作为数据审计项；不提供适用于 ABCD 对话的通用相似度阈值，也不证明任意重复客服话术都会让模型指标虚高。

2. **scikit-learn 1.9.1，`TfidfVectorizer` 官方文档。** [API 文档](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
   - 向量器支持 word、char 与 char-within-word-boundaries 等 analyzer，并允许通过 `ngram_range` 控制特征长度。默认 L2 归一化下，两个 TF-IDF 向量的点积等于余弦相似度。
   - 这是构造词/字符表面相似度筛查器的 API 依据。相似分数是所选表示空间中的词面近似程度，不能作为语义等价或重复标签。

3. **scikit-learn 1.9.1，Nearest Neighbors 官方文档。** [用户指南](https://scikit-learn.org/stable/modules/neighbors.html)
   - `NearestNeighbors` 可返回查询样本在已拟合集合中的最近邻及距离；最近邻只解决排序/检索，不自动判断候选是否重复。

4. **ABCD 固定 revision README。** [锁定 commit 的 README](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)
   - 固定版将 `abcd_v1.1.json` 描述为以 `train`、`dev`、`test` 为键的对话列表，并给每段对话提供唯一 `convo_id`；另含训练/评估使用的 delexed 对话视图。
   - 这支持以完整对话作为 split 审计单位，而不是把同一段对话的多个决策行看成彼此独立的数据样本。

5. **ABCD 固定 revision 的场景结构。** [锁定 commit 的 README](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)
   - README 说明每段对话含有用于生成提示的 ground-truth `scenario`，列出的组成包括 personal、order、product、flow 和 subflow；flow/subflow 表示潜在 intent，不直接展示给客户。
   - 因而 exact scenario equality 可以作为“场景对象完全相同”的窄筛查，不能代表共享模板、父案例或语义相似。README 描述的字段中没有定义稳定的父案例 ID；对衍生数据应另设 lineage/family ID。

6. **ABCD 固定版客服指引的任务细节。** [锁定 commit 的 `data/guidelines.json`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json)
   - `Account Access/Recover Username` 先用全名或账户 ID 查询账户，再要求从全名、邮编、电话、邮箱四项中核验三项；之后的指引会按名字拼出一个用户名。其跨流程例外属于该 benchmark 的脚本内容，不能据此声称真实线上身份流程允许同样做法。
   - `Subscription Inquiry/Manage Pay Bill` 要求查账户和身份、询问客户想支付的金额、询问信用卡情况，再提交续订；金额未知或查询返回零时，脚本还给出生成/替换金额的指示。这些是固定数据指引的内容，不是账务接口合同或现实支付政策。
   - 上述规则可用于设计有明确来源路径的复现样本，但来源没有规定跨子流程核验状态的作用域，也没有说明 mock/真实账单知识与脚本冲突时谁有权威。若要做更贴近生产的挑战样本，必须把新增规则和知识数据另行版本化，标成待审核，不能把两种规则静默合并。

## 工程判断边界

- 精确字符串检查、词/字符 n-gram 近邻和语义嵌入是不同层次的筛查；任何一层都不能替代候选对的人工判断。
- 近邻检索只返回“最像谁”。候选阈值应作为待核队列入口，不能直接据此删除样本、改官方 split 或宣称评估泄漏。
- 客服系统中共享的固定答复、FAQ 片段和动作日志可能是合法的知识复用。是否构成 benchmark 泄漏，还要看整段上下文、生成来源、目标标签和未来系统是否本就可访问同一知识。
- 相关论文的风险结论是跨数据集的一般证据；不能外推成本地 ABCD 分类器的分数已经被抬高。
