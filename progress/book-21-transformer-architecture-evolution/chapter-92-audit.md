# 第九十二章精修审计：Qwen3-VL 视觉架构（2026-11-26）

## 修改决定与旧稿诊断

本章按主题思想不变重写。已完整阅读旧稿后发现，模型身份和榜单字段、Interleaved-MRoPE 与视觉特征路径、S0—S3 训练课程、Agent 奖励、serving manifest、GUI 宿主执行，以及一个假设性的时间戳取整 demo 被放在同一主线中。这样会把模型架构、训练方案和外部系统混为一谈；时间戳取整规则也没有报告依据。

本轮新建完整大纲并重写正文，将章内主线固定为视觉 encoder—merger—decoder、MRoPE 三轴、Interleaved-MRoPE 频率分配、DeepStack 早期层注入、显式视频时间文本，以及四类结构线索在合成视频中的共同走查。训练课程交第五册，Agent/宿主交第十七和二十册，部署/serving 交第六和二十四册；不以缩短篇幅为由删掉视觉数据流和证据边界。

## 研究依据与证据边界

本轮来源和检索记录见[Qwen3-VL 视觉架构来源记录](../../research/model-update-2026-09/qwen3-vl-source-notes.md)。核心事实依据为 Qwen Team 技术报告 v2（2025-11-27）：SigLIP2 视觉编码、2×2 两层 MLP merger、三轴位置表示、交错频率分配、DeepStack 三个中间 ViT 层至最初三层 LLM 的对应注入，以及 temporal patch 前的秒数/HMS 时间文本。原始 DeepStack 论文用于区分其多尺度 token 组织和 Qwen3-VL 的中间 ViT 特征实现；课程笔记和教材仅用于教学组织。

DeepStack 数值结果仅限报告中的内部 15B-A2B LLM、预训练 200B tokens、直接验证集评测且没有 post-training 的设置；正文保留 AVG、InfoVQA、OCRB、DocVQA 四项值。报告没有单独隔离 Interleaved-MRoPE 或 timestamp 的消融，视频系统结果不归因于任何单项。报告描述三个中间 ViT 层但没有列出确切索引，正文不补写 config/代码索引。timestamp 是输入锚点而非时间检索器；正文没有虚构毫秒取整、丢帧恢复或生产成本数据。

## 正文与配套同步

[正文](../../book-21-transformer-architecture-evolution/chapters/92-qwen3-vl-interleaved-mrope-deepstack与视频时间戳.md)、[新建的完整章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/92-Qwen3-VL-Interleaved-MRoPE-DeepStack与视频时间戳.md)、读者目录和设计目录的 6 个 H2、20 个 H3 标题名称、层级和顺序一致。正文含一张三模块表、一张 DeepStack 消融表和一张合成视频信息流表，无代码围栏、公式或 Mermaid 图。

已同步 `BOOK_SERIES.md`、`ROADMAP.md`、`PAPERS.md`、第二十一册架构时间线、`KNOWLEDGE_GRAPH.md`、`GLOSSARY_EN_ZH.md`、`INTERVIEW_BANK.md`、`EXERCISES.md` 和 `PROJECTS.md`。题目与练习转向视觉位置、跨层融合、视频时间锚点和报告消融条件；移除第 92 章配套块中越界的 Agent/GUI/serving 验收任务。

## 静态复核与未完成项

正文、大纲和两份目录的标题逐项一致。正文 8 个本地链接、`PAPERS.md` Qwen3-VL 专题块 2 个本地链接，以及两份目录到正文的入口均已解析，目标存在；来源记录和大纲没有本地链接。正文代码围栏数与数学美元定界符数均为 0，因此本章不触发代码或公式渲染专项门禁。`git diff --check` 通过。

未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。本轮没有做全仓历史链接重扫或目标读者试读，第二十一册连续复读及全书外链终审仍属后续全册门禁。

第二十一册第 1—92 章已完成首轮正文审阅与修订，第 93—95 章共 3 章待精修；下一入口为第九十三章《Qwen3.5-Omni：ARIA、AuT 时间粒度与流式语音》。全套书精修 goal 继续 active。
