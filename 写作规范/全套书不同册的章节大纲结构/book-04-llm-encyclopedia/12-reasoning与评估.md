# 第 12 章：Reasoning 与评估

**正文对应：** [12-reasoning与评估.md](../../../book-04-llm-encyclopedia/chapters/12-reasoning与评估.md)

整理 CoT、自一致性、验证器、搜索、测试时计算、数学/代码 RL、过程与结果评估，区分能力主张与测量结论。

## 章内结构

- 12.1 推理对象：答案、步骤与状态
  - 直接生成和多步推理
  - 候选集合
  - 推理状态
- 12.2 Chain-of-Thought、Scratchpad 与可见解释
  - CoT 的作用
  - Scratchpad 与 Hidden CoT
  - CoT 回归和伪推理
- 12.3 采样与 Self-Consistency
  - 温度、Top-p 与候选多样性
  - 答案标准化
  - 多数投票
  - 加权投票和失败边界
- 12.4 Verifier：把生成和判断拆开
  - 三类验证器
  - 候选重排
  - Pairwise Accuracy 与选择准确率
  - 校准
  - Reward Model Bias 与 Hard Negative
- 12.5 过程监督：PRM、ORM 与第一处错误
  - Outcome supervision 与 process supervision
  - 步骤标签与第一处错误
  - 自动标注与人工成本
  - PRM 剪枝
- 12.6 Search Reasoning：Beam、Best-First、ToT 与 MCTS
  - 状态空间搜索
  - Beam Search
  - Best-First Search
  - Tree of Thoughts 与 MCTS
  - 搜索预算
- 12.7 Test-Time Compute：把额外计算投到正确位置
  - 预算向量
  - 自适应路由
  - 单位正确成本与边际收益
  - 延迟和停止
- 12.8 数学推理训练：答案监督、合成数据与污染
  - 数据对象
  - Answer、Process 与验证训练
  - 合成数据
  - 课程与模板多样性
  - 污染审计
- 12.9 Code Reasoning：执行反馈和隐藏测试
  - 代码推理闭环
  - pass@k 与 pass@1
  - 公开测试、隐藏测试与修复
  - 沙箱和代码完成条件
- 12.10 评估样本与统计比较
  - 评估样本的完整对象
  - 变体与鲁棒性下降
  - Paired Lift
  - Bootstrap 置信区间
- 12.11 Benchmark、污染与多维评估
  - Benchmark 能说明什么
  - Aggregate Score Trap
  - Clean Eval Lift
- 12.12 Human Evaluation 与 LLM-as-a-Judge
  - 人工评估的设计
  - LLM-as-a-Judge
  - Judge-Human Agreement
  - Length Bias
- 12.13 Factuality、Grounding、Robustness 与 Calibration
  - Factuality 和 Grounding
  - 幻觉
  - Robustness
  - Calibration
- 12.14 Reasoning Safety：伪推理、工具误用与人审
  - 伪推理和过度自信
  - 工具误用
  - 人工审核覆盖
  - 严重度加权
- 12.15 Evaluation Pipeline 与发布决策
  - 可复现评估流水线
  - 发布证据向量
  - Harness-Aware Evaluation
- 12.16 资料、证据与适用边界
- 12.17 Reasoning 与评估的统一理解

## 面试题要求

本章末尾附 8 道面试题，覆盖机制/定义、公式或 shape、易混点、场景取舍、失败诊断与证据边界，并给回答要点。
