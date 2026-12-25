# 第20章：DCPO / GAPO 同缩写方法的研究证据（2026-12-17）

## 研究问题与检索范围

核对前24册后训练方法清单中重复使用 DCPO、GAPO 缩写的独立算法，确认全称、核心机制和来源适用边界。检索日期：2026-12-17。检索平台：ACL Anthology、arXiv；检索词包括 “Distribution-Centric Policy Optimization DCPO”、 “Group Adaptive Policy Optimization robust advantage high SNR median”、 “Group Adaptive Clipping Policy Optimization” 和 “Group-Aware Policy Optimization group-level diversity coverage”。本记录只归纳原论文页面与摘要直接支持的事实，不把作者报告的 benchmark 结果外推到客服任务。

## Distribution-Centric Policy Optimization（DCPO）

Li 等人的 arXiv 论文《Distribution-Centric Policy Optimization Dominates Exploration-Exploitation Trade-off》提出 Distribution-Centric Policy Optimization。论文从策略熵下降、采样趋同和探索减弱的问题出发，把熵调节写成分布级正则；方法按熵阈值调整温度，构造虚拟的高温目标分布，并以 REINFORCE 项把该分布下的期望梯度作为正则信号。训练样本仍来自当前策略；token 级双重要性采样分别校正当前采样策略与目标温度分布，策略更新项自身使用 clipped ratio。论文摘要称该方法在 on-policy 训练中控制熵，不需要从外部分布采样。这与本册已实现的 Dynamic Clipping Policy Optimization 不同：后者的主题是跨轮次 prompt reward 统计、token 动态裁剪、ratio cap/dual clip 和 OTM loss，不能因缩写相同而复用定义或代码。

论文摘要报告其在多个模型和七个 benchmark 上相对 GRPO 平均约 20% 的提升；这只是论文设置下的作者报告，不表示该收益适用于客服、多语言、短 JSON 或本项目模型。来源：[arXiv 页面](https://arxiv.org/abs/2601.12730)，[论文 HTML](https://arxiv.org/html/2601.12730)，[作者代码](https://github.com/597358816/DCPO)。

论文将策略熵定义为先在单条输出内对 token-level entropy 取长度平均，再对 prompt 与输出分布取期望。项目的有限 rollout 估计应先计算每条 completion 的 token 平均熵，再在同一 prompt 的 sampled completions 间等权平均；把所有 completion token 汇总后再平均会额外提高长回答的权重。该组估计仍只是当前 prompt 下的有限样本近似，不等于对完整 prompt 分布的期望。依据：论文第2.2节策略熵定义（[arXiv HTML](https://arxiv.org/html/2601.12730)）。

## Group Adaptive Policy Optimization（GAPO）：稳健优势估计

Zhang 等人的 Findings of ACL 2026 论文《GAPO: Robust Advantage Estimation for Real-World Code LLMs》将 Group Adaptive Policy Optimization 定义为一种组内优势估计方法：逐 prompt 自适应寻找信噪比最高的奖励区间，以该区间中位数作为 adaptive Q，替换计算 advantage 时的组均值，目标是降低带噪和偏斜 reward 对优势的扰动。该机制作用于优势基线，不是改变 clipping schedule，也不会自动修复错误的 reward contract。

作者报告的实验使用 9 个 3B–14B 指令模型和 51,844 个跨 10 种编程语言的代码编辑任务；文中所报的 exact-match、裁剪率和吞吐变化限定于其数据、模型和训练设置。论文页链接到作者代码仓库。来源：[ACL Anthology 论文页](https://aclanthology.org/2026.findings-acl.875/)，[作者实现](https://github.com/TsingZ0/verl-GAPO)。

按论文公式，对每个 prompt 的标量 reward 排序，取包含 $k=\lceil G\tau\rceil$ 个 reward 的最窄连续区间；令该区间中位数为自适应基线 $Q$，再用 $(r_i-Q)$ 形成 advantage。这个区间只在一维排序上连续，不是按原始 completion 顺序取窗口。作者公开 [`core_algos.py`](https://raw.githubusercontent.com/TsingZ0/verl-GAPO/main/verl/trainer/ppo/core_algos.py) 的 median-div 分支将围绕 $Q$ 的平方差和除以 $G-1$ 后开方；论文展示的 Eq. 4 排版则写成除以 $G$。两者是可观察到的公式/代码口径差异，不能悄悄混用。论文对 $\tau$ 的实验比较只说明其 code-editing 设置中的结果，不能给客服任务指定最优值。

论文还说明其单个连续高信噪区间对多峰 reward 分布可能不充分，且真实噪声的来源与分布可能未知。该方法稳健化的是组内基线估计，不会识别或纠正哪条 verifier 标签错误；若压力实验直接翻转二元 reward，应将其视为项目自造的训练压力视图，并在日志同时保存 clean reward 与扰动后的 training reward。此类 corruption 不是论文实验，也不等价于真实标注噪声。来源：ACL 论文 Limitations、方法公式与作者实现；[论文 PDF](https://aclanthology.org/2026.findings-acl.875.pdf)。

## Group-Aware Policy Optimization（GAPO）：组级奖励与输出覆盖

Anschel 等人的 EMNLP 2025 论文《Group-Aware Reinforcement Learning for Output Diversity in Large Language Models》将 Group-Aware Policy Optimization 描述为对 GRPO 的扩展，其 reward 在整组 completion 上计算，使训练可以使用整组多样性、覆盖等属性。论文展示的 frequency-aware reward 鼓励在有效 completion 上更均匀采样；论文摘要称其在开放式任务及若干标准 benchmark 上提高输出多样性。方法依赖于哪些输出算“有效”的定义，表面差异本身不等于有效覆盖。

论文页的摘要注明代码将公开；该页面与论文报告不足以证明当前可直接复用的实现、客服标签适配或本项目安全收益。来源：[ACL Anthology 论文页](https://aclanthology.org/2025.emnlp-main.1649/)。

## 证据边界

三项来源分别支持方法命名、论文提出的机制和各自论文实验设置。它们不支持将数学/代码基准结论外推至客服任务，不支持宣称 synthetic corruption 等价于真实人工噪声，也不支持未经审批就把多样性作为客服回答的正向训练目标。项目中是否值得实现，需要单独建立数据合同、审阅有效答案边界，并用匹配实验验证。
