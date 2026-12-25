# 第七册第1章：评估总览证据

记录日期：2026-11-26

## 研究问题与范围

核对评估总览中有关多维评估、任务覆盖、开放式评分、Agent 运行框架、benchmark 限制和 LLM judge 位置偏差的主张。目标读者为需要评估模型应用和系统的初学者；研究用于检查术语、机制解释与实践例子，不改变本章“建立从任务到发布决策的评估地图”这一中心。

检索平台为 Web，实际检索日期为 2026-11-26。检索词包括 `HELM holistic evaluation language models multiple scenarios metrics Stanford primary paper`、`SWE-bench official benchmark 12 Python repositories issues`、`Judging the Judges position bias pairwise list comparisons`、`practical LLM evaluation workflow rubric evals guide`。并行查看研究论文/官方项目页面和高质量工程指南；不从单本书的目录推断普遍教学效果。

## 外部证据

- **多场景、多指标**：[HELM 论文](https://arxiv.org/abs/2211.09110)以覆盖和可行性筛选场景，并在适用时用 accuracy、calibration、robustness、fairness、bias、toxicity、efficiency 等多个指标测核心场景。它支持“不能只看一个准确率”的评估设计思路；结论受论文的场景、模型和时间范围约束。
- **软件任务 benchmark 的环境边界**：[SWE-bench 原始 benchmark 页面](https://www.swebench.com/original)描述 2,294 个来自 12 个 Python 仓库的任务实例；每题提供固定版本 Docker 环境，以 fail-to-pass 测试作为主要评估信号。它比选择题更接近代码修复任务，但不代表任意企业仓库、测试套件或 Agent 配置。
- **LLM judge 位置偏差**：[Judging the Judges: A Systematic Study of Position Bias](https://aclanthology.org/2025.ijcnlp-long.18/)研究成对与列表比较中的位置偏差，提出稳定性、一致性和偏好公平性等观察指标。它支持通过交换答案顺序检查偏差；该研究是探索性工作，不能据此断言交换顺序能消除所有 judge 偏差。
- **Agent 评测的实操结构**：[Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)（2026-01-09）区分 task、trial、grader、transcript、outcome、evaluation harness 与 agent harness，并按代码判分、模型判分和人工判分讨论适用范围。它提供工程实践和教学组织入口，属于提供者的经验材料，不是跨行业的普遍效果证明。
- **产品评估工作流**：[OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)提出准备任务数据与判分器、运行比较并持续扩充 eval 的工作流，也建议将方法与模型适合的比较、分类或指定标准评分任务对齐。该页面说明 OpenAI 产品工作流与建议，不等同于独立的跨模型效果研究。

## 证据边界

开篇 0.82 → 0.86、12 题答对 9/10、客服 RAG 版本对照表、发布门禁阈值均为本章教学设定，不是论文、产品文档或真实线上数据。以 benchmark 为旁证而非产品保证，是结合任务差异和评测范围作出的工程判断。切片、分母、单位成功成本及不确定性说明用于提醒设计问题，不宣称各行业应采用相同阈值。
