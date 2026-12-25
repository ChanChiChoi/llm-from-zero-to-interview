# Book 25：TF-IDF 与线性分类基线依据

**检索日期：** 2026-12-03  
**用途：** 为 `next_step` 首轮可学习基线准确描述特征拟合边界和分类器实现，不将文档定义等同于任务效果证据。

## 官方文档核验

1. [scikit-learn 1.9.1 `TfidfVectorizer` API](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
   - API 将 `TfidfVectorizer` 定义为把原始文档集合转换成 TF-IDF 特征矩阵；`fit` 从训练集学习词表和 IDF，`transform` 使用 `fit` 学到的 vocabulary 与 document frequency。`fit_transform` 返回稀疏矩阵。
   - 本地基线因此只在 train 上调用 `fit_transform`，再对 dev 调用 `transform`；这描述的是当前 pipeline 的拟合边界，不证明所有形式的验证泄漏均不存在。
2. [scikit-learn 1.9.1 `LinearSVC` API](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
   - 文档将其定义为线性支持向量分类，说明实现基于 liblinear，可接受稀疏输入。文档介绍的是 estimator 行为，不支持对 ABCD 上的准确率、业务效果或线上时延作结论。

## 本地实验配置与证据边界

- **状态：** `local-demo`。Python 3.12.9、scikit-learn 1.9.1、固定 ABCD commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`。
- `TfidfVectorizer`: word analyzer defaults, `ngram_range=(1, 2)`, `min_df=2`, `max_features=200000`, `sublinear_tf=True`, `dtype=numpy.float32`。
- `LinearSVC`: `C=1.0`, `class_weight=None`, `max_iter=5000`, `random_state=0`；其他参数取 scikit-learn 1.9.1 默认值。
- 一行一个 raw agent/action 决策事件；特征为目标轮严格之前的历史。比较 text-only 与带历史 speaker marker 的视图。只使用 train fit、dev compare；不使用 test 调参或计算模型指标。
- 可复核配置、指标和本地计时见 `projects-25-vertical-post-training/customer-support-workflow/reports/next-step-text-baseline.json`。局限：只覆盖原始 `retrieve_utterance` / `take_action` 两类，不包含 CDS 派生 `end_conversation`；没有重复切分、统计显著性、规则/检索对照、官方 tokenizer 对齐或业务验收门槛。
- 所有指标是固定公开 split 和特定 pipeline 下的观察，不外推为企业生产效果。test 在更早的结构审计中已用于固定启发式诊断，不能称为盲测。

## 2026-12-04：条件式 action-name 参照

**检索问题：** scikit-learn 官方实现文档是否支持本轮对稀疏文本分类器的准确描述。  
**证据层级：** 锁定依赖对应版本的官方 API 文档；它们定义 API 行为，不证明本项目效果。

1. [scikit-learn 1.9.1 `TfidfVectorizer` API](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
   - 文档说明该类将原始文档转换为 TF-IDF 特征矩阵；`ngram_range=(1, 2)` 同时生成 unigram 和 bigram，`min_df` 设定进入词表的最小文档频次，`sublinear_tf=True` 将 term frequency 替换为 `1 + log(tf)`。它支持在 train 上 `fit_transform`、对独立 dev 调用 `transform` 的拟合边界。
   - 本轮代码使用 `float32`、`max_features=200000`、`min_df=2`、`ngram_range=(1,2)`、`sublinear_tf=True`。这些是固定实验参数，不是推荐所有项目采用的通用最优值。
2. [scikit-learn 1.9.1 `LinearSVC` API](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
   - 文档说明 `LinearSVC` 支持稀疏输入，多分类默认使用 one-vs-rest；其 `decision_function` 返回分类置信分数，分数与样本到分隔超平面的有符号距离成比例，不应表述成校准概率。
   - 本轮使用显式 `C=1.0`、`class_weight=None`、`max_iter=5000`、`random_state=0`。具体 ABCD dev 指标和错分必须引用项目[实验报告](../../projects-25-vertical-post-training/customer-support-workflow/reports/action-event-baseline.json)，不能从 API 文档推导。

本轮检索到的官方 API 文档不提供客服动作预测场景的性能证据；scikit-learn API 特性只支持实现描述。ABCD 上的指标以本地[实验报告](../../projects-25-vertical-post-training/customer-support-workflow/reports/action-event-baseline.json)为准，客服建议目标与行为记录目标可能不一致的具体产品案例见[策略上下文证据记录](book-25-next-step-policy-context-evidence-2026-12-04.md)。
