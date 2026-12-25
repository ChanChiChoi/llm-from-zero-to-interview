# 贝叶斯、不确定性与可靠回答证据（2026-12-02）

本文件记录本次章节精修时核对的研究版本、可支持的主张和外推边界。

## 语义答案校准

- **来源：** Nakkiran 等，*Trained on Tokens, Calibrated on Concepts: The Emergence of Semantic Calibration in LLMs*，ICLR 2026。[ICLR 论文页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/39b228b1a83232b14a1c81b0ed5a7a05-Abstract-Conference.html)
- **证据：** 论文定义按答案等价类参数化的 B-calibration；摘要报告 base LLM 在其采样式语义校准定义下可在开放问答任务表现出语义校准，指令微调和 CoT 会破坏该校准。
- **证据等级：** 同行评审会议论文。
- **边界：** 结果依赖答案等价类、采样过程和任务分布，不是单次回答自带的事实正确概率；不能把“生成若干次答案一致”直接解释成生产可靠性。

## 黑盒不确定性信号的比较

- **来源：** Tao 等，*Revisiting Uncertainty Estimation and Calibration of Large Language Models*，arXiv:2505.23854 v1。[arXiv 摘要与版本](https://arxiv.org/abs/2505.23854)
- **证据：** 在 MMLU-Pro 上对 80 个、约 0.6B–671B 的开源和闭源模型比较 token probability uncertainty、数值口头信心和语言表达不确定性；作者报告语言表达信号在该设置下的校准与区分性表现较强，同时指出准确率高不意味着不确定性信号可靠，良好校准也不必然带来良好错误排序。
- **证据等级：** arXiv 预印本。
- **边界：** 固定 benchmark、问答格式及解析条件下的比较；不能据此断言语言表达信心在任意模型、开放式主张或业务任务上最好。

## 长上下文 RAG 幻觉检测与标签噪声

- **来源：** Chen 等，*Rethinking Evaluation for LLM Hallucination Detection: A Desiderata, A New RAG-based Benchmark, New Insights*，ACL 2026。[ACL Anthology 论文页](https://aclanthology.org/2026.acl-long.680/)
- **证据：** TRIVIA+ 是含长上下文 RAG 输出、人工复核标签和多种样本相关噪声标签的 hallucination-detection benchmark；作者在所测数据和 detector 上报告基础 LLM-as-a-Judge baseline 有竞争力，样本相关标签噪声会妨碍检测。
- **证据等级：** 同行评审 ACL 论文。
- **边界：** 聚焦 RAG 幻觉检测数据集；不意味着 judge 普遍可靠，也不说明人工标签不存在误差。

## 评测计分与猜测/弃答激励

- **来源：** Kalai 等，*Evaluating large language models for accuracy incentivizes hallucinations*，Nature 653，2026-05-28。[Nature 正式论文](https://www.nature.com/articles/s41586-026-10549-w)
- **证据：** 论文分析当弃答在准确率式评分中被计为错误时，猜测可能比弃答有更高期望分；它提出公开说明错误惩罚或弃答得分的 open rubric，让回答门槛与错误代价一致。
- **证据等级：** 同行评审期刊论文。
- **边界：** 结论关于特定任务计分与激励设定，不意味着所有幻觉都由评分导致，也不能替代产品中的风险、证据和权限约束。

## 面向生成式回答的 conformal abstention

- **来源：** Xu 等，*Geometry-Calibrated Conformal Abstention for Language Models*，arXiv:2604.27914 v1（截至本次核对仅见 v1）。[arXiv v1](https://arxiv.org/abs/2604.27914v1)
- **证据：** 论文提出 post-hoc conformal abstention，声明有限样本下参与率和回答正确率的保证，并使用表征几何辅助校准；摘要报告特定实验平均 conditional correctness 为 75%。
- **证据等级：** arXiv 预印本。
- **边界：** 保证依赖论文中的分布条件、参与事件定义和自动评价设置；不等同于人工真值或任意生产系统的准确率保证。
