# 第十三册第九章：评估统计与显著性证据补充

检索与核验日期：2026-12-02。研究对象为配对评估、bootstrap、比例区间、多重比较、线上随机化和 LLM judge 校准。复用 research/跨册专题/评测与安全/statistical-inference-llm-evaluation-2026-11-03.md 及第七册统计/Judge 研究记录中仍适用的证据；本页仅记录本轮新核验或版本状态更新，不记录正文编辑过程。

## 研究问题与检索范围

- 目标问题：面向 LLM 离线比较与线上发布判断，核验统计单位、配对重采样、比例区间、多重比较依赖条件、A/B 随机化和 judge 标签误差的可支持表述。
- 检索入口：ACL Anthology、NIST/SEMATECH、SciPy、statsmodels、Microsoft Research、OpenReview/ICLR、NeurIPS 和 arXiv。
- 检索词：paired bootstrap resampling language model evaluation statistical significance；LLM judge position bias rating indeterminacy validation；Benjamini Hochberg dependence positive regression dependence；Wilson confidence interval proportion NIST；A/B testing randomization unit guardrail Microsoft Research。
- 取材范围：原始研究与官方方法/API 文档用于核实方法、条件和版本；平台团队公开实践只支持其明确报告的实验设计建议；论文实验结果不外推为普遍偏差率或目标产品收益。

## 配对重采样与 API 语义

### Koehn：语言任务上的 paired bootstrap

- 来源：[Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/)，Philipp Koehn，EMNLP 2004。
- 支持：新旧系统在同一测试样本上生成结果，并在每次重采样中比较同一批样本；论文以 BLEU 作为具体语料级指标，说明配对重采样可用于语言系统的测试集比较。
- 边界：实验对象是当时的机器翻译系统和 BLEU 评测，不是 LLM 问答任务；迁移的是保持样本配对的重采样原则，不迁移论文中的样本量或显著性结论。

### SciPy：bootstrap 的 paired 和区间类型

- 来源：[scipy.stats.bootstrap API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)，访问于 2026-12-02，页面对应 SciPy v1.18.0 手册。
- 支持：API 的 paired=True 会对多个样本数组共用同一组重采样索引；可选 percentile、basic、BCa 等区间方法，当前文档默认方法为 BCa。
- 边界：API 说明实现行为，不保证某种区间在任意小样本、聚类或非代表性数据上有效。重采样单位仍须由目标估计对象决定；本章教学代码的百分位区间与库默认值不同，使用库时要显式确认方法和配对设置。

## 比例区间与多重比较

### NIST/SEMATECH：Wilson 比例区间

- 来源：[NIST/SEMATECH e-Handbook §7.2.4.1](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)，访问于 2026-12-02。
- 支持：Wilson 区间可由二项比例检验反演获得；相比简单正态近似区间，可避免不可能的负比例下界，并适用于许多成功率和样本量组合。
- 边界：基础二项区间假设独立二项观测；同用户请求、重复生成或题目聚类仍须按设计建模，不能用 Wilson 公式消除聚类。

### Benjamini–Hochberg / Benjamini–Yekutieli：依赖条件

- 来源：[Benjamini & Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)；[Benjamini & Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998)。
- 支持：BH 线性 step-up 程序在独立检验下控制 FDR；BY 论文证明 BH 在其定义的正回归依赖条件下仍控制 FDR，并给出对更一般依赖结构的保守修正。
- 边界：模型切片、benchmark、prompt 和 judge prompt 之间常存在相关性；不能只因计算了 BH 就假设任意依赖结构都满足其理论保证。探索性结果宜用独立数据确认。

## 线上实验设计经验

### Microsoft Research：随机化单位、指标与网络影响

- 来源：[Patterns of Trustworthy Experimentation: Pre-Experiment Stage](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-pre-experiment-stage/)，访问于 2026-12-02。
- 支持：文章建议在实验前明确可证伪假设、主要及护栏指标、实验功效和随机化单位；随机化标识的稳定性、用户间网络效应和企业级统一体验约束会影响单位选择。
- 边界：这是 Microsoft ExP 团队的公开平台实践，不证明某一种单位适合所有企业。具体随机化单位仍须匹配功能影响范围，统计分析应按实际随机化单位处理相关性。

## LLM judge 的人工复核和误差边界

### NeurIPS 2025：评分歧义

- 来源：[Validating LLM-as-a-Judge Systems under Rating Indeterminacy](https://papers.nips.cc/paper_files/paper/2025/file/a309239c11a28c597d050bd4a1752d32-Paper-Conference.pdf)，NeurIPS 2025。
- 支持：论文在 11 个真实评分任务与 9 个商业 LLM 上研究评分规则允许多个合理标签时的验证偏差；强制人工只给单一标签，可能错误筛选 judge。论文提出的多标签 response-set 评价在其设置中改善 judge 选择，报告最差约 31% 的相对性能差距。
- 边界：数据和数字来自论文指定任务、模型与评价协议，不是所有 judge 的通用改善幅度。工程含义是先判断人工准则是否真的有唯一答案，并报告人工分歧和标签聚合规则。

### Shi et al.：成对比较的位置偏差

- 来源：[Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge](https://arxiv.org/abs/2406.07791)，arXiv 预印本，访问于 2026-12-02。
- 支持：研究在多种任务和 judge 设置下审查成对候选顺序的影响，报告位置偏差并非纯随机波动，且影响随 judge、任务和候选质量差异而变化。
- 边界：预印本中的模型、任务和评估设置有限；位置交换是诊断设计，不代表能消除 judge 的其他系统偏差。

### Noisy but Valid：二元失败率认证

- 来源：[Noisy but Valid: Robust Statistical Evaluation of LLMs with Imperfect Judges](https://openreview.net/forum?id=hEhxreaLdU)，ICLR 2026 会议论文；复核[会议摘要](https://proceedings.iclr.cc/paper_files/paper/2026/hash/08a67eb74bfb9ded9e949dd52973e997-Abstract-Conference.html)和论文正文中 Theorem 5.1、公式 6 及讨论局限部分。
- 支持：方法将“小型人工校准集估计 judge 的 TPR/FPR”与“大型 judge 标签集估计失败率”组合，临界值显式包含人工校准参数的不确定性；目标是检验二元真实失败率是否超过预设容忍阈值。
- 误差边界：正式论文 Theorem 5.1 给出的条件误差表达含有 ζ + O(n_J^-1/2 + n_M1^-1/2 + n_M0^-1/2) 项，依赖独立抽样、judge 误差模型和 Berry–Esseen 近似；极小校准样本、稀有失败、主观且存在人工分歧的标签可能削弱近似。摘要中的“有限样本 Type-I 控制”不能改写为脱离条件、所有有限样本均精确等于 ζ 的通用保证。
- 边界：这是单个二元失败率阈值检验，不替代多指标校正、抽样代表性检查或对人工构念定义的审查。

## 沿用而未重新检索的证据

- [Towards Reproducible LLM Evaluation（arXiv v2）](https://arxiv.org/html/2410.03492v2)和 [PyTorch 2.15 Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)的任务范围、模型版本及固定 seed 边界，已记录于 research/跨册专题/评测与安全/statistical-inference-llm-evaluation-2026-11-03.md；本轮未重新核对其实验或 API 页面。继续使用时应保留原记录中的条件，不外推为当前模型通用方差量级。
- 第七册 2026-11-30 统计实践记录和 Judge 研究记录包含 Microsoft 租户级随机化、CUPED 与 2026 年 judge 研究的补充线索。本轮仅使用与当前数学入口相符的随机化单位和 judge 评分歧义证据，不将其视为第十三册目录契约或全书范围依据。
