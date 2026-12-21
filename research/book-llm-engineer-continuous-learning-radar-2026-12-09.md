# 补充篇第 65 章正文研究记录

## 范围与日期

- 检索日期：2026-12-09。
- 主题：技术雷达作为个人学习组织方式、ML 项目中的基线和工程化、论文首轮阅读、实验复现和信息核验。
- 读者：需要在大模型技术变化中安排学习的初学者；目标是形成可验证的工程判断，而不是追求覆盖所有新名词。

## 核验发现

1. Thoughtworks 公开说明其技术雷达使用 Adopt、Trial、Assess、Hold 等状态，经过提名、讨论和投票形成；这是其组织实践，正文仅借鉴为个人记录状态，不把它当成客观行业评级。
2. Google Rules of Machine Learning 建议先建稳端到端管线、定义可观察指标和简单基线，再逐步增加模型复杂度。该指南用于 Google 特定工程背景，正文仅借鉴基线、指标和逐步验证的顺序。
3. Stanford CS231N 2025 项目指导建议首次读论文先看摘要、图和图注，再看相关方法与结果；需要时再通读，并可通过讲座、博客和代码辅助理解。正文把它作为一种首轮阅读建议，不宣称所有论文都适用同一阅读顺序。
4. NeurIPS Paper Checklist 要求研究者说明实验设置、复现信息、统计变异和计算资源等。正文将这些项目转化为小实验记录建议，未声称个人本地实验等同于论文级验证。
5. 本章提出的学习节奏是可调整的实践建议，没有来源证明某个每周阅读数量、学习时长或固定产物配额适用于所有读者，因此正文明确不设置通用配额。

## 来源与边界

| 来源 | 核验内容 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [Thoughtworks: How we create the Technology Radar](https://www.thoughtworks.com/insights/blog/how-we-create-technology-radar) | 组织内部雷达的状态标签、讨论与决策流程 | 个人雷达可记录学习状态的启发 | Thoughtworks 的方法和组织视角，不代表行业评分 |
| [Google Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) | 简单基线、指标、端到端管线和逐步增加复杂度 | 工程学习与实验的实际指导 | Google 工程经验，需按业务和系统条件调整 |
| [Stanford CS231N 2025 Project Guidelines](https://cs231n.stanford.edu/slides/2025/section_3.pdf) | 首轮论文阅读、验证项目可行性、辅助阅读渠道 | 课程项目教学建议 | 计算机视觉课程材料，阅读顺序并非通用实证结论 |
| [NeurIPS Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist) | 实验设置、复现、统计变异和计算资源报告 | 实验记录应保留哪些信息的依据 | 面向学术投稿；工程实验记录可按风险缩减 |

## 未验证边界

- 未比较不同学习节奏、论文阅读法或源码学习法的因果效果。
- 未运行章节里的示例实验、复现特定论文或测量任何大模型系统。
- 章节中的方向划分和个人雷达状态是学习组织工具，不是行业标准或模型质量排行榜。
