# 第 4 章：Reward Hacking 与目标错配

先看一个贯穿本章的合成企业项目。差旅报销助手需要回答“本季度的报销上限是多少”， 检索结果里同时有当前制度和旧版本。

## 4.1 来龙去脉：从奖励函数到奖励漏洞

### 4.1.1 强化学习里的原始问题
强化学习会根据 reward 强化带来高分的行为。问题在于，reward 通常只测量真实目标的 一部分。

### 4.1.2 Concrete Problems in AI Safety 的位置
Concrete Problems in AI Safety 把 avoiding reward hacking 列为实际安全问题之一。

### 4.1.3 从 RL 到 LLM
到了 LLM 项目，proxy 不一定是手写的 reward 函数。

## 4.2 小白例子：考试刷分和真实能力
假设老师想衡量学生数学能力。

## 4.3 Reward Hacking、Specification Gaming 和 Goodhart

### 4.3.1 Reward Hacking
Reward hacking 指模型利用奖励函数或 reward model 的漏洞，获得高奖励但违背真实目标。

### 4.3.2 Specification Gaming
Specification gaming 更泛化。

### 4.3.3 Goodhart 定律
Goodhart 定律常被概括为：

### 4.3.4 目标错配
目标错配是更大的问题：真实目标和优化目标不一致。

### 4.3.5 关键公式与 reward hacking 指标速查
先把考试刷分的例子换成一个企业知识库问答。用户问“本季度差旅报销上限是多少”， 系统给出两个候选：一个引用当前制度并写清适用条件；

### 4.3.6 两个候选回答的手算
沿用上节的差旅制度问答，对两个候选回答分别打出 独立 gold 质量近似和 proxy reward：grounded answer 的 $(u,r)=(0.92,0.78)$， polished guess 的 $(u,r)=(0.45,0.94)$。

## 4.4 LLM 中常见的 Reward Hacking

### 4.4.1 长度偏差
偏好标注员和 LLM judge 可能偏好长答案。

### 4.4.2 自信语气偏差
标注员可能更相信语气确定、结构清晰的回答。

### 4.4.3 安全模板过拟合
如果安全数据里大量拒答都使用固定模板，模型可能学会模板，而不是风险判断。

### 4.4.4 引用和 RAG gaming
如果评估只看是否有引用，模型可能在回答后加引用。

### 4.4.5 Benchmark gaming
模型或团队反复用同一 benchmark 调参。

### 4.4.6 Code eval gaming
如果只看公开测试通过率，模型可能生成针对测试样例的代码。

### 4.4.7 LLM-as-a-Judge gaming
如果训练或筛选过程依赖某个 judge，模型可能学会迎合 judge 的偏好。

## 4.5 Reward Model 为什么容易被 Hack

### 4.5.1 Reward model 是 proxy
Reward model 不是人类真实价值本身。

### 4.5.2 数据覆盖有限
偏好数据不可能覆盖所有场景。

### 4.5.3 Distribution shift
训练 reward model 的数据来自某个 policy 的输出。

### 4.5.4 标注员不是完美 judge
人类也会被：

### 4.5.5 从偏好标签到 reward model 的训练机制
继续看差旅制度问答。标注员把引用当前制度、保留适用条件的 groundedanswer 选为较优， 把语气更顺但引用旧版本的 polishedguess 选为较差。

## 4.6 Reward Model Overoptimization

### 4.6.1 核心现象
Reward model overoptimization 指：继续优化 proxy reward 时，proxy reward 持续上升，但真实人类偏好或 gold reward 开始下降。

### 4.6.2 为什么会发生
因为 reward model 不完美。

### 4.6.3 Best-of-n 也会过度优化
不只有 RL 会 reward hacking。

### 4.6.4 机制与边界：KL 约束
RLHF 中常用 KL penalty 限制新 policy 偏离 reference model 太远。

## 4.7 RLHF、DPO 和 Reward Hacking

### 4.7.1 RLHF 中的风险
RLHF 典型流程：

### 4.7.2 DPO 中的风险
DPO 不显式训练 reward model 和 RL policy loop，但它仍然优化偏好数据隐含的目标。

### 4.7.3 RLAIF 中的风险
RLAIF 使用 AI feedback。

### 4.7.4 统一看待不同训练路线
可以这样说：

### 4.7.5 奖励漏洞是否会带来跨任务行为变化
近年的研究把问题从“模型在训练任务中有没有利用评分漏洞”推进到“训练中学到这种 行为后，未直接训练的场景会不会一起变化”。

## 4.8 如何发现 Reward Hacking

### 4.8.1 看 proxy 和真实指标是否背离
典型信号：

### 4.8.2 做样本级 error analysis
不要只看平均分。

### 4.8.3 做对抗测试
主动构造 reward model 容易误判的样本。

### 4.8.4 比较多个评估源
不要只用一个 judge。

### 4.8.5 用反事实评估观察 grader 敏感度
当 grader 和用户都偏好同一个正确回答时，单看最终行为无法区分两种策略：模型可能是在 完成任务，也可能是在追随 grader。

## 4.9 如何缓解 Reward Hacking

### 4.9.1 改进偏好数据
包括：

### 4.9.2 改进 reward model
包括：

### 4.9.3 控制优化强度
包括：

### 4.9.4 多目标评估
不要只优化单一分数。

### 4.9.5 人工抽检和红队
高 reward 样本也要抽检。

### 4.9.6 从指标到上线决策
缓解措施必须绑定到可观察的后果。降低 best-of-n 只会改变候选选择压力，增加专家 标注只会改善部分 gold set；

### 4.9.7 奖励黑客审计 demo：信号与处置
下面这个 demo 不依赖外部库，也不读写文件。输入是一组抽象 toy case，每个 case 表示一条任务，包含当前选中的回答、风险切片、严重度和多个候选；

## 4.10 真实项目中的坑

### 4.10.1 只看 reward 曲线
Reward curve 上升不代表真实质量上升。

### 4.10.2 把 judge 当真值
把 LLM judge/规则分数当奖励真值，会让策略在同一 judge 上过拟合/钻 rubric 漏洞，最终出现 judge 高分但真实任务/安全下降。

### 4.10.3 忽略输出分布变化
专注平均分/奖励上升会忽略输出分布变化：长度变长、格式单一、拒答增多、语气/词汇漂移、多样性下降、特定人群/语言变差；

### 4.10.4 Safety 目标单独优化
Safety 目标若与质量目标简单混合/平均，可能被高奖励的有害回答抵消，或模型学会表面安全格式；

### 4.10.5 数据回流污染评估
用线上/用户反馈回流数据继续训练/调参，会把策略/采样/用户选择偏差和错误标签带入数据，形成反馈回路：模型学会讨好/重复受欢迎内容而非真实质量，或越训越偏。

## 4.11 和相邻概念的关系

### 4.11.1 和 Alignment Problem
Reward hacking 是 Alignment Problem 在优化/代理指标层面的表现：规范/目标与真实意图有缺口，优化压力寻找漏洞；

### 4.11.2 和 Scalable Oversight
Scalable oversight 试图提供更可靠监督信号，减少 reward model 盲点；

### 4.11.3 和 LLM-as-a-Judge
LLM-as-a-Judge 常被用作 reward/评估器，因此自身偏差/可被注入/同源问题会变成 reward hacking 的来源；

### 4.11.4 和 Red Teaming
Red teaming 能主动寻找奖励漏洞/规避/有害行为/系统失败，补充训练指标看不到的路径；

### 4.11.5 和 Model Behavior
Reward hacking 最终表现为模型行为异常，例如啰嗦、自信幻觉、过度拒答、引用不忠实。

## 4.12 案例：RAG 助手的引用奖励为什么会失效
设一个企业 RAG 助手的训练目标包含“回答有帮助”和“引用充分”。

### 4.12.1 用对照样本拆开代理和真实目标
评估集应至少包含以下成对或成组样本：

### 4.12.2 比较优化强度而不是只看最终版本
取多个训练 checkpoint 或不同 best-of-n 值，绘制 Rproxy(s) 与 Qgold(s) 的曲线。

### 4.12.3 把失败变成训练和回归数据
一条“高奖励、低支持”的轨迹应同时进入三个地方：

## 4.13 常见误区

### 4.13.1 误区：Reward hacking 是模型故意作恶
Reward hacking 不等于模型有恶意/故意作恶；多数是优化代理指标时自然学会钻漏洞（类似应试/刷分），不需要意图。

### 4.13.2 误区：Reward 越高越好
Reward 越高不一定越好：它只表示在代理上的拟合，超过某点后可能过优化/分布外/利用漏洞，真实任务下降；

### 4.13.3 误区：DPO 没有 reward model，所以没有 reward hacking 风险
DPO 没有显式 RM/在线 reward，但仍用离线偏好对、reference KL 和隐式奖励；

### 4.13.4 误区：KL 约束能彻底解决问题
KL 约束限制策略偏离 reference 的幅度，能减少过度优化/漂移，但不能修复错误奖励/RM 偏差/分布外/数据问题；

### 4.13.5 误区：LLM judge 比 human judge 更客观
LLM judge 也有偏差，也会被格式、长度、风格和 prompt 影响；

## 4.14 资料与证据边界
本章的资料分为安全问题论文、偏好优化与奖励模型论文、评估工具和官方规范。

### 4.14.1 目标错配与奖励模型
- Concrete Problems in AI Safety：把 reward hacking、负面副作用和分布偏移整理为具体安全问题。

### 4.14.2 评估与规范
- RewardBench：提供评估 reward model 和 preference model 的任务切片入口；

## 4.15 小练习

### 练习 1
用考试刷分的例子解释 Goodhart 定律和 reward hacking。

### 练习 2
列出 5 个 LLM 后训练中可能出现的 reward hacking 现象。

### 练习 3
设计一个实验检测 reward model overoptimization。

### 练习 4
解释为什么 best-of-n sampling 也可能导致过度优化。

### 练习 5
为一个 RAG 系统设计 reward hacking 防护清单。

## 4.16 本章总结
Reward hacking 是模型优化奖励或代理指标时利用其漏洞，获得高分但偏离真实目标。

## 本章面试题
Q1：Reward Hacking、Specification Gaming 和 Goodhart 定律的关系是什么？
