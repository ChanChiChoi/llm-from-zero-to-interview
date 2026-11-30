# 第七册第十三章长上下文基准证据记录

**查阅日期：** 2026-11-26  
**用途：** 核对第十三章 §13.9.2 与 §13.20.2 的长上下文评测事实和证据边界。  
**证据等级：** 下列论文和官方仓库可支持其公开任务设计及论文/仓库所报告的结果；不能据此推断当前任意模型的线上能力。

## RULER

- 来源：[COLM 2024 论文，arXiv v3](https://arxiv.org/abs/2404.06654v3)，[NVIDIA 官方实现说明](https://github.com/NVIDIA/RULER/blob/main/README.md)。
- arXiv 页面标明 v3 于 2024-08-06 修订；论文将 RULER 描述为合成、可配置长度与任务复杂度的评测，包含 13 个代表任务。
- 论文摘要称其评测了 17 个长上下文模型，并报告只有约一半模型能在 32K 维持论文定义的 satisfactory performance。
- 边界：论文修订号 v3 是预印本版本号，不代表 benchmark 的第三代；合成任务和论文的满意度阈值不能直接作为产品门禁，也不能替代业务语料。

## NoLiMa

- 来源：[ICML 2025 正式论文](https://proceedings.mlr.press/v267/modarressi25a.html)，[Adobe Research 官方代码与数据](https://github.com/adobe-research/NoLiMa)。
- 论文通过降低问题与证据之间的词面重叠，减少普通 needle 任务可利用的直接匹配线索。摘要称评估 13 个声称支持至少 128K 上下文的模型；32K 时 11 个模型低于各自短上下文基线的一半，GPT-4o 从 99.3% 降至 69.7%。
- 边界：结果绑定论文中的模型、提示、任务构造与长度设置；人工关联检索任务不是任意长文推理，也不是生产 RAG 能力结论。

## LongBench Pro

- 来源：[arXiv 论文页面与提交历史](https://arxiv.org/abs/2601.02872)。
- 截至查阅日，页面仅列 2026-01-06 提交的 v1。摘要给出 1,500 条中英文样本、11 个主任务、25 个次任务和 8K—256K token 输入范围。题目由模型草拟并由专家核验；作者报告评估 46 个长上下文模型。
- 边界：公开长度上限为 256K tokens，不能作为 1M 实测证据。结论来自单版预印本，须连同数据和评测配置复核。

## LongHarness Bench

- 来源：[arXiv v1 页面](https://arxiv.org/abs/2609.38137v1)，[v1 完整文本](https://arxiv.org/html/2609.38137v1)。
- 页面标明 2026-09-29 提交。论文评估直接推理和四种 harness（RLM、OpenCode、mini-swe-agent、ReAct），覆盖五个模型和四项任务；任务涉及多条件搜索、等价程序对搜索、程序执行轨迹及跨备忘录矛盾识别。协议为每个样本累计最多 3M 输入/输出 token。作者报告最佳模型—harness 组合在四项任务上的宏平均准确率为 68%。
- 成本是按论文列出的 API 价格估算。具体任务、模型、harness 和预算限定了结果范围；不能把 68% 写成一般长上下文能力排名。论文包含约 120K token 的约束搜索任务，不是 1M 专项测试。

## Google DeepMind MRCR v2

- 来源：[官方 MRCR v2 README](https://github.com/google-deepmind/eval_hub/blob/master/eval_hub/mrcr_v2/README.md)。
- 截至查阅日，README 描述的是固定复杂度的多轮共指任务：从多次相似请求中数出指定实例并复现对应回答。官方数据可按不同 needle 数和长度生成，仓库称其覆盖尺度可至 8M；README 当时提到的公开报告包括 8-needle 的 upto_128K 累积与 at_1M 点位。
- 官方噪声估算在“随机复制某个相关回答”的假设下约为 2/4/8 needle 的 51%/27%/15%；这是指定随机策略下的估算，不是测量到的模型错误率。README 明确指出，提供代码工具会显著改变任务难度，报告需注明工具权限。
- 边界：链接指向滚动更新的 master 分支。正式复现实验应固定仓库 commit、数据文件、评分代码和工具设置；DeepMind MRCR v2 与 OpenAI MRCR 是相关而不完全相同的实现，不能合并分数。

## 章节中的工程化解释

第十三章用位置、长度、任务复杂度和 harness 策略分别组织证据：NIAH/Lost in the Middle 用于发现输入与位置问题；RULER/NoLiMa 用受控合成任务检查词面捷径、长度和复杂度影响；LongBench 系列增加任务与自然文本覆盖；MRCR v2 用较固定任务观察更长长度的变化；LongHarness Bench 对比模型外部处理策略的质量—成本。它们互为补充，不构成统一排名，也不替代目标业务任务的对照和生产 trace。

## EverMemBench-S：把证据访问和答案使用分开测量

- **来源：** Lin et al., [Beyond the Needle’s Illusion: Decoupled Evaluation of Evidence Access and Use under Semantic Interference at 326M-Token Scale](https://arxiv.org/html/2601.20276v1)，arXiv v1，2026-01-28，2026-11-27 复核。
- **阅读范围：** 摘要、benchmark 构造、reference corpus ladder、证据访问与 full-context QA 实验说明。
- **来源支持：** EverMemBench-S 在查询中使用经过碰撞测试的近似负例和跨一个或多个文档的金证据；分别报告文档 ID 级证据访问和 full-context 端到端 QA。论文把检索式测试的参考语料扩到 326M tokens；原生长上下文模型仍按各自窗口评测，实验最高长度为 1M。
- **边界：** 这是单版预印本，其语料、任务和评测设置不等同于企业文档或生产系统。326M 是检索测试语料范围，不是原生 326M-token 模型输入。论文中的访问分数也不能代替答案忠实度、引用支持或运行成本检查。

## Post-Training Agents for Long-Document Reasoning

- **来源：** Mehta, Ritchie, Chen, [Post-Training Agents for Long-Document Reasoning](https://arxiv.org/html/2611.30090)，arXiv v1，2026-11-23；2026-11-30 复核。
- **阅读范围：** 摘要、专业文档任务概况、GDP.pdf 留出集结果，以及第 7 节长文档评测与数据发布建议。
- **来源支持：** 作者描述十个领域的专业文档任务，来源材料中位长度为 27 页；约三分之一任务主要依赖图表、图纸或地图，70.9% 需要至少两个推理步骤。GDP.pdf 100 题留出集在 262,144-token 服务窗口中测试，样本输入长约 6K—240K；同一训练 checkpoint 的四次运行严格通过率为 23%—27%。论文建议单轮任务报告每题生成 token，Agent 任务报告轮次/消息数；模型比较应固定 PDF 渲染路径，并同时交付文本和图像表示。
- **边界：** 这是 Surge AI 的单版预印本，长文档结果绑定其 Kimi-K2.7 检查点、GDP.pdf 数据、任务 rubric、输入表示和运行协议。四次运行的通过率波动只能说明该设置中的观察值变化，不等于其他模型或评测集的方差估计；论文的训练收益不能外推为通用长上下文能力。章节借鉴的是评测设计建议，不将论文结果写成模型排名。
