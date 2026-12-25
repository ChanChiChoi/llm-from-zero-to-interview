# 前沿模型评测主张的证据边界（2026-11-26）

本记录保存本轮核验到的评测口径和来源边界。动态榜单内容以查阅日快照为准；发布方数字不等同于独立复现或生产验证。

## Evaluation Cards

- [Evaluation Cards: A Framework for Transparent and Comparable AI Evaluation](https://arxiv.org/abs/2606.09809)，预印本 v2（2026-06-09）。摘要称其 schema 依据 52 篇论文和 10 次利益相关者访谈形成，整理 4 类评测信号；作者报告应用于 5,816 个模型、635 个基准和 101,843 条结果。此为作者自报的研究范围，引用时保留预印本属性。

## Grok 4.7

- [xAI 发布页](https://x.ai/news/grok-4-7)（2026-09-21）报告 CursorBench 4.0 46.3%、DeepSWE v1.1 71.0%（high effort）和 Terminal-Bench 4.0 37.6%，并说明模型面向 Grok Bot harness 训练/适配。页面未逐项披露复现这些分数所需的全部 prompt、工具、环境和 verifier 条件；这些结果应标成发布方评测。
- [xAI API 模型页](https://docs.x.ai/developers/models/grok-4.7)用于核对 model ID、上下文长度、输入模态和 effort 等接口字段；接口合同不能证明模型内部架构。
- [Artificial Analysis Grok 4.7 条目](https://artificialanalysis.ai/models/grok-4-7)，2026-11-26 查阅，显示 xhigh 配置的指数、速度和成本。页面会更新，后续引用应重新存档时间和配置。
- [DataCurve DeepSWE v1.1](https://deepswe.datacurve.ai/)，2026-11-26 查阅。页面称该版本有 113 个任务、2026-09-22 更新，并标注 mini-swe-agent。查阅时未见 Grok 4.7 的精确配置行；缺席只代表该快照没有列出该行，不能推断为零分或失败。

## Claude Opus 5.5

- [Anthropic 发布页](https://www.anthropic.com/claude-opus-5-5)（2026-09-22）把 OSWorld 81.8% 标为 OSWorld 2.1 partial；[官方 System Card](https://www.anthropic.com/claude-opus-5-5-system-card)还按不同成功定义列出 OSWorld 2.0 partial/strict。相同分数不能消除基准修订版和判定条件的差别。
- [Artificial Analysis Opus 5.5 条目](https://artificialanalysis.ai/models/claude-opus-5-5)，2026-11-26 查阅，显示 `Max, Default Fallback` 配置。该动态第三方条目不能代替发布方模型卡或固定日期的原始记录。
- 发布页和 System Card 是不同来源、不同评测上下文；报告应分别标记。System Card PDF 约 17.8 MB，本轮网页读取器无法展开全文。正文中 Terminal-Bench、ProgramBench、CoBench、AECI、Cyber 等细分数字尚未完成按 PDF 页码逐项独立复核；发布前应回到原 PDF 核对表格、脚注和配置。

## Fable 5.1 与 Fable 5.2

- [Anthropic Fable/Mythos 5.1 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-1)将 Fable 5.1 与 Mythos 5.1 描述为同一模型在不同 safeguards 下的版本；OSWorld 2.0 数字使用 2026 年 8 月任务修订，并提醒不要直接与此前结果比较。
- Anthropic [Fable 当前产品页](https://www.anthropic.com/claude/fable)标明 Fable 5.2 于 2026-11-09 发布；[System Cards 目录](https://www.anthropic.com/system-cards)列有 2026 年 11 月 Fable 5.2/Mythos 5.2 卡片。Fable 5.1 因而适合作为有日期的历史审计案例，不能写成查阅日的最新版本。分析 5.2 时须使用其自身发布页、system card 和配置。
- [Fable 5.2 System Card PDF](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf)需要单独核对具体实验表格；不可把 5.1 的分数或 safeguards 迁移到 5.2。

## 使用边界

这里记录的榜单和模型发布页是特定日期、特定 harness 或发布方设置下的证据。不同 benchmark 版本、effort、工具、fallback、安全设置、任务采样和 verifier 必须分别保存；缺失条件应记为未知，不能用相邻版本的成绩填补。

## 2026-11-27 官方页面与基准页面复核

- **Grok 4.7 发布方结果：** [xAI 发布页](https://x.ai/news/grok-4-7)标注 DeepSWE v1.1 `71.0%`，星号说明使用 high effort；同表 GPT-5.6 Sol 的分数标为 max effort。页面没有逐项列出两边所有工具、重试和 verifier 条件，因此只能写成各自的发布方报告，不能把差异归因到模型本身。
- **Grok 4.7 接口合同：** [xAI 官方 API 文档](https://docs.x.ai/developers/models/grok-4.7)列出 model ID `grok-4.7`、500,000-token context 和 low/medium/high/xhigh effort。它支持接口字段事实，不支持长文任务质量结论。
- **DeepSWE v1.1：** [基准说明与页面](https://deepswe.datacurve.ai/blog/deepswe-v1-1)称 v1.1 有 113 个任务，并把提交的代码放到隔离容器执行测试；2026-11-27 页面快照列出 Grok 4.6，未见 Grok 4.7 的精确配置行。缺行只表示本次快照没有相应记录，不表示 0 分或失败。
- **OSWorld 分数口径：** [OSWorld 2.0 官方页面](https://osworld-v2.xlang.ai/)说明其 108 个长流程任务平均有 27.25 个评分检查点，并提供 partial reward 与 binary reward。Anthropic Opus 5.5 发布页报告 OSWorld 2.1 partial `81.8%`；官方 System Card 报告 OSWorld 2.0 partial/strict `81.8%/48.7%`。版本和分数类型不同，即使 partial 数字相同，也不应将其当作同一次实验。
- **Fable 版本状态：** [Anthropic 5.2 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-2)日期为 2026-11-09；[官方 System Card 目录](https://www.anthropic.com/system-cards)同时列出 5.2 与 5.1。5.1 数字应作为历史案例保存，5.2 的结果必须从自己的发布材料与系统卡重新读取，不能按家族名迁移。
- **证据边界：** 上述 xAI、Anthropic 和 OSWorld 来源支持各自发布或协议明示的范围；DeepSWE 页面支持其公开运行配置与页面快照。动态页面应记录查阅日期，厂商报告仍不是独立复现或目标产品的生产验证。

## 2026-11-30 官方发布页复核：Fable 5.2

- **来源：** Anthropic [Fable 5.2 / Mythos 5.2 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-2)，页面日期 2026-11-09；以及页面链接的 [Fable 5.2 / Mythos 5.2 System Card](https://assets.claude.com/27d60918d218125e7504bc7354c4b4626ec56b11.pdf)。本次复核发布页模型比较表和方法脚注；没有从 PDF 读取器提取新的表格细节。
- **来源支持：** 发布页在 OSWorld 2.1 offline set（partial）一行报告 Fable 5.2 `89.3%`、Fable 5.1 `83.5%`；表下注明除非特别标注，各模型按各自可用的最高 effort 运行，且 safeguards 开启。发布页还注明评测方法详见 5.2 System Card。
- **证据边界：** 这两个数字是 Anthropic 在发布页报告的 OSWorld 2.1 partial 结果，不是独立复现。Fable 5.1 System Card 的 `77.9%/41.7%` 属于 OSWorld 2.0 partial/strict，不能与 5.2 的 2.1 partial 直接作差。即使在同一发布表中，最高 effort 也不等于跨模型算力、token 或时间预算相等；若要归因版本提升，仍需从各自 System Card 核对相同任务、harness、评分、运行次数及资源条件。
- **同日来源复核：** xAI [Grok 4.7 发布页](https://x.ai/news/grok-4-7)仍报告 DeepSWE v1.1 `71.0%`，脚注标 high effort；[官方 API 文档](https://docs.x.ai/developers/models/grok-4.7)仍列出 `grok-4.7`、500,000-token context 和 low/medium/high/xhigh。Anthropic [Opus 5.5 发布页](https://www.anthropic.com/claude-opus-5-5)仍标日期 2026-09-22。此项只复核官方页面，不刷新 DataCurve 或 Artificial Analysis 动态第三方快照。
