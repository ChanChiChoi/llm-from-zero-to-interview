# 第23章 MiniLLM 序列级反向 KL 研究证据（2026-12-17）

## 研究范围

核对 MiniLLM 与现有 on-policy GKD / reverse-KL 项目的目标函数、训练信号和近期实现维护状态，决定是否单列实操分支。检索日期：2026-12-17。来源包括 ICLR 2024 论文、TRL 固定版本文档/发布记录及移除 PR、Microsoft LMOps 项目说明、EPFL Training LLMs 课程讲义，以及一篇研究者编写的白盒蒸馏课程讲解。方法定义优先按论文核验；课程与工程讲解用于检查教学重点和实现风险，不作为项目效果证据。

## 方法区分

Gu 等人的 MiniLLM 将学生完整回答分布 $q_\theta(y|x)$ 与教师回答分布 $p(y|x)$ 的 sequence-level reverse KL 作为目标，并在学生生成的回复上通过 policy gradient 优化。其基本 token 信号为 $r_t=\log p(y_t|y_{<t},x)-\log q_\theta(y_t|y_{<t},x)$；序列级信用分配会用后续信号影响当前学生 token。论文进一步提出三项稳定策略：把单步期望 reward 从长程 policy-gradient 项拆出并可通过全词表求和计算、按 token 混合教师与学生分布采样并作重要性修正、对未来 reward 作长度归一化。论文算法还列出可选的预训练语料 LM loss。来源：[ICLR 2024 论文 HTML](https://arxiv.org/html/2306.08543)，[ICLR 2024 会议论文 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/8ac015d409635f196f9e3e9dcfb9a94e-Paper-Conference.pdf)。

第25册既有 GKD runner 在学生采样出的前缀上对每个 completion token 直接计算完整词表 divergence；它具备 on-policy 状态，但不等于完整序列分布 reverse KL 的策略梯度信用分配。MiniLLM 需要独立覆盖单步精确 KL 和后续 token 回报的 policy-gradient 组合，不能只以 `divergence=reverse_kl` 标记为已覆盖。

TRL 的 MiniLLMTrainer 位于 `trl.experimental`，该 API 没有稳定性承诺。官方移除 PR 说明其因使用量低、无维护者而移除，并记录旧实现的绝对位置折扣与 padding 泄漏问题；作者代码在移除后保留于 Git 历史。TRL v1.19.0 发布页表明其 `DistillationTrainer` 可做多教师与在线蒸馏，但不包含 MiniLLM 的序列级长程目标；不能把 token-level on-policy reverse KL 简写成对 MiniLLM 的等价替代。来源：[TRL MiniLLM 移除 PR #7500](https://github.com/huggingface/trl/pull/7500)，[TRL release notes](https://github.com/huggingface/trl/releases)，[TRL v0.28.0 实验版 MiniLLM 文档](https://huggingface.co/docs/trl/v0.28.0/minillm_trainer)。

Microsoft 的原始 LMOps 实现说明训练代码修改了 Transformers 以支持模型并行与 teacher-mixed sampling，README 的实验启动示例使用多卡环境；仓库已于 2026-10-26 归档。对于本书的单卡迁移目标，直接复制历史 Transformers fork 会额外引入版本和复现负担。来源：[Microsoft LMOps MiniLLM README](https://github.com/microsoft/LMOps/blob/main/minillm/README.md)，[归档状态](https://github.com/microsoft/LMOps)。

## 工程教学与风险线索

EPFL 的 Training LLMs 课程将 MiniLLM 安排在标准 forward/reverse KL 之后，以一组单步分解、teacher-mixed sampling、长度归一化的策略稳定组件解释方法，支持将本节组织为“目标差异 → 训练循环 → 稳定器 → 消融”的实操路径。[EPFL 课程讲义第54页](https://www.epfl.ch/labs/lions/wp-content/uploads/2025/04/ee-628-Lecture_03_Data-Mixtures.pdf#page=54)。

一篇研究者编写的蒸馏课程用有限容量的多峰分布示例解释 reverse KL 可能丢失有效模式并发生 mode collapse，提示项目评估不能只看 divergence 或 loss；客服项目要同步检查安全/流程有效回答覆盖、回答长度、重复输出、拒答率和家族切片。[LLM/VLM course：white-box distillation](https://mseyfi.github.io/llm-vlm/inference/distillation-for-llms-1-white-box-logits.html)。这类讲解和其 toy experiment 不能证明本项目会发生同样退化。

## 项目实现边界

本地 runner 的新分支计划实现序列级 reverse-KL 的单步全词表分解、学生/教师逐 token 混合采样、论文采用的局部 $q(y_t)/\tilde p(y_t)$ 重要性权重近似、future-return 长度归一化及 clipped policy ratio。按 token 顺序完整前缀调用两模型但不使用 KV cache，预计生成慢；runner 输出是项目适配，不是论文仓库逐行复现。它暂不使用论文中的额外预训练语料 LM regularizer，也不做多 inner epoch replay。报告中的单步 KL、局部比率、未来回报和 surrogate loss 分别解释，不能称为精确测得的 sequence-level KL。

论文在其 instruction-following 实验中采用 teacher-mix $\alpha=0.2$、采样温度 1；这些值是起点，不是客服任务的最优值。项目要与 $\alpha=0$ 学生单独采样支线，在相同 SFT adapter、approved prompt、生成/优化预算和盲评 rubric 下对照，并审计短答、重复、格式、安全和任务正确率。论文报告和其他课程中的结果都不能外推为本项目收益。
