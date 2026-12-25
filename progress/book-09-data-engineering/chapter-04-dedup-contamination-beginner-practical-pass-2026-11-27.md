# 第九册第四章：去重与污染检测

日期：2026-11-27

状态：正文讲解调整完成；源码静态检查通过；书中代码未运行；GitHub/PDF 公式视觉渲染未验证。

## 本次范围与诊断

- 以本章“训练集内部重复控制”和“训练—评估重叠审查”是两个不同工程目标为中心，保留原编号、章节职责、方法范围和案例，不改简介或目录。
- 直接修改原章节文件，没有新增精修稿副本。旧正文的算法与边界覆盖较全，主要断点是多个关键概念先出现公式、符号或论文式陈述，读者还没有看见样本如何被处理。
- 先用具体记录、手算和决策表说明问题，再保留必要公式解释规模化处理；补充“检测到语料重叠”不等于“证明 checkpoint 学到该内容或分数因此上涨”的边界。

## 主要修改

- 在 §4.1.2 加入训练内部转载、评估题直接重叠和同主题不同问题的对照表，明确两个集合比较的对象、目标和处置动作，再给集合表达。
- 在 §4.2.2 先用 A/B 两来源的 token 数手算去重前后的占比变化；在 §4.3.3 先展示短段被长文包含时 Jaccard 与 containment 回答不同问题；在 §4.4.2 先用大小为 3、2、1 的 hash 桶算出文档删除率。
- 在 §4.5—§4.7 前置 Jaccard、MinHash/LSH 和 SimHash 的小样本跟算，再给概念概率或距离定义；保留候选召回不等于确认重复的边界。
- 在 §4.9 先用新闻、代码、教育语料的 token 变化演示 mixture 占比如何改变，再给比例表达。
- 在 §4.12 增加一个带题干、答案、解释、主题近邻和模板碰撞的合成检索案例；将直接语料检索、DCQ、MIA、Self-Critique、LaRA 按访问条件、可回答问题和限制整理成操作对照，并把未检出与未污染区分开。
- 在 §4.14 把 exposure 和 canary 查询率的算例移到公式前；在 §4.17 先展示 6 对审计样本的混淆矩阵，再解释错误合并、漏合并、precision 和 recall。
- 删除 §4.21.2 中重复列出的 NAACL、LaRA、canary 文献条目，保留信息更完整的一组来源记录。

## 研究依据

- 本轮对污染检测方法使用 ACL Anthology、ICLR 官方会议页和 EMNLP 论文页核对；方法描述和适用边界已有研究记录，详见 [`评测设计与不确定性证据`](../../research/跨册专题/评测与安全/evaluation-design-uncertainty-and-contamination-2026.md)、[`第七册污染检测证据`](../../research/book-07-evaluation-experiments/book07-contamination-trust-evidence-2026-11-26.md) 与 [`语言模型记忆研究`](../../research/跨册专题/综合研究/language-model-memorization-2026.md)。去重/重复训练结果的边界见 [`scaling law 与 data mixture 来源证据`](../../research/跨册专题/数据与实验/scaling-laws-data-mixtures-2026.md) 和 [`频率与长度感知子文段去重证据`](../../research/book-09-data-engineering/frequency-and-length-aware-subdocument-deduplication-2026.md)。
- 正文中的数值样例均为教学用合成数据，不是生产效果、污染率或模型测量结果。

## 静态验收与遗留边界

- `git diff --check -- book-09-data-engineering/chapters/04-去重与污染检测.md` 通过。
- Markdown 围栏静态配对检查无错误；块公式 18 个，Python 示例 1 个。正文共 36 个 Markdown 链接，其中 4 个是本地链接，目标均存在。
- 手算复核：来源 A/B 去重后占比为 `400/580≈69%`、`180/580≈31%`；hash 桶 `3/2/1` 删除率 `3/6=50%`；shingle 示例 Jaccard `3/7≈0.429`、包含率 `1`；Jaccard 集合示例 `3/5=0.6`；MinHash `3/4=0.75`、理想标准差约 `0.245`；LSH 候选概率约 `0.832`；SimHash 示例 `1011` 与 `1001` 的汉明距离为 1；mixture 样例占比为 `10%/30%/60%`；混淆矩阵错误合并率和漏合并率均为 `1/3`，precision/recall 均为 `2/3`；exposure `20` bit；固定查询复现率 `3/20=0.15`。
- 未运行书中代码、测试、模型、benchmark 或 PDF 构建。代码未改。公式的 GitHub/MathJax 和 PDF 实际渲染仍未验证。
- 后续继续第九册第五章及后续章节；本记录不表示第九册完成，也不改变“第六册起持续向后精修”的目标。
