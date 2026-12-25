# 研究方法入门：实验证据与复现边界

检索日期：2026-12-01。用于第十册第一章正文精修。记录支撑正文“如何读 claim、设计可复查实验、报告边界”的原始来源与阅读范围；没有复现论文实验。

## 机器学习里的“可复现”有多种用法

- **来源：** Raff et al., “What Do Machine Learning Researchers Mean by ‘Reproducible’?”, AAAI 2025，[arXiv 正式页面](https://arxiv.org/abs/2412.03854)。
- **阅读范围：** 正式摘要，并核对 AAAI 2025 论文 PDF 中综述范围和类别定义。
- **来源支持：** 作者指出机器学习研究中 reproducibility 一词含义不一；他们基于 2017 年以来自称讨论复现/重复/再现的 101 篇论文，总结出八个 scientific rigor 主题类别。
- **边界：** 八类是该综述的分类框架，不是行业统一术语标准；本章使用的“代码路径检查、结果再现、主张边界检验”只是便于项目安排的工作层次。

## AI 论文复现案例的时间限制

- **来源：** Gundersen et al., “The Unreasonable Effectiveness of Open Science in AI: A Replication Study,” AAAI 2025，[AAAI 正式论文页](https://doi.org/10.1609/aaai.v39i25.34818)；[论文 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/34818/36973)。
- **阅读范围：** 摘要与方法/限制段落。
- **来源支持：** 论文考察 30 项高引用 AI 研究，其中 8 项因现实不可获得的数据或硬件条件被排除，最终尝试 22 项；单项研究时间上限为 40 小时，只有 3 项完成论文报告的全部实验。
- **边界：** 结果属于特定论文样本、复现策略和时间预算。不能把样本中的成功比例当成整个领域当前的普遍复现率；“代码运行”“部分结果接近”和“完成全部实验”也应分别报告。

## 会议 checklist 和代码/数据政策

- **来源：** NeurIPS [Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist)、[Code and Data Submission Guidelines](https://neurips.cc/public/guides/CodeSubmissionPolicy)，页面在检索日显示 2026 版本入口。
- **阅读范围：** 对 claim 范围、局限、实验复现路径、实验细节、统计波动和代码/数据提交建议的说明。
- **来源支持：** NeurIPS checklist 要作者说明主张范围、局限和复现/验证路径；一般指南鼓励与实验结果相关的代码提交，并提示完整训练/评估代码和依赖信息。部分专门轨道可能有更严格的 artifact 规则。
- **边界：** 会议政策会按年份和 track 变化；代码开放不是所有论文在所有场景下的唯一复现方式。投稿时应查对应年份、track 的正式规则。Checklist 是透明度提示，不是实验正确性的自动证明。

## 工程使用方式

本章 reranker 数字和示例实验均为教学构造，不是来源论文的实验结果。对照、分母、逐样本变化、资源和结论范围是建议读者在自己的项目中记录的工程要素，不构成任何单一会议的标准模板。
