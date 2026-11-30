# 第九十三章精修审计：Qwen3.5-Omni ARIA、AuT 时间粒度与流式语音（2026-11-26）

## 修改决定与旧稿诊断

本章按主题思想不变重写。旧稿把多模态架构与榜单、API、tokenizer、训练、评测和 serving 信息混在一起，读者难以沿模型内的数据路径理解语音生成机制。本轮聚焦 Hybrid MoE Thinker/Talker、AuT 音频表示、TM-RoPE 与 timestamp、ARIA 文本/语音 token 编排，以及 RVQ、MTP 和 Code2Wav 的职责；用一段明确标为合成教学材料的音视频轨迹连接这些部分，不把宿主 Agent、接口操作或部署细节当作本章主线。

## 研究依据与证据边界

本轮研究记录见[Qwen3.5-Omni 架构来源记录](../../research/model-update-2026-09/qwen3.5-omni-source-notes.md)。核心事实依据为 Qwen Team《Qwen3.5-Omni Technical Report》v2（arXiv:2604.15804v2，2026-04-21）：AuT 由四个 Conv2D 块实现总计 16 倍下采样，输出约 6.25 Hz、即约 160 ms 间隔的音频表示；TM-RoPE 结合秒数文本、音频 temporal ID 和按实际 timestamp 动态调整的视频 temporal ID。报告未披露可通用复写的 timestamp 到 temporal ID 取整公式，正文保留这一未知边界。

Qwen3-Omni v1 报告的 12.5 Hz/约 80 ms 只用于对比表示时间粒度，不被解释为首包或端到端延迟。ARIA 按每个生成前缀累计的 speech:text token 比率设置上限，并关联对应项目的全局比率；正文不把它说成固定交错频率、MFA 逐词对齐或正确性保证。技术报告没有单独 ARIA 消融，完整学习细节也未披露。所查二手教学文章对比例方向的文字和公式存在冲突，以主报告为准，不据冲突细化公式含义。RVQ 是 Talker 的语音码本表示，MTP 预测当前帧 residual codebooks，因果 ConvNet Code2Wav 负责增量波形生成；这些职责没有被混为同一种并行生成机制。

## 正文与配套同步

[正文](../../book-21-transformer-architecture-evolution/chapters/93-qwen3.5-omni-aria-aut-timestamp与流式语音.md)、[完整章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/93-Qwen3.5-Omni-ARIA-AuT时间粒度与流式语音.md)、读者目录和设计目录的 6 个 H2、20 个 H3 标题名称、层级与顺序一致。已同步书系入口、路线、论文、练习、面试题、术语、知识图谱、项目索引和第二十一册架构时间线，并将本章职责限定在模型架构与可追踪的教学轨迹。

## 静态复核与未完成项

已定向检查 12 份章节相关文件中的 15 个本地 Markdown 链接目标，均存在；正文不含 MathJax 公式、代码围栏或 Mermaid 图，因此没有公式渲染或代码运行门禁。合成时间线的 2.4 秒时长、三个画面和 ARIA 比率上限均为教学设定，不代表报告样本或模型实际输出。

本轮未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 plan.md。目标读者试读、外链终审、历史链接全册重扫及第二十一册连续复读仍属后续全册门禁。

第二十一册第 1—95 章已完成首轮正文审阅与修订；读者试读、全册连续复读和历史链接末轮复核仍待整册门禁。第 94 章 GitHub 公式实际渲染仍待验收。第 95 章正文与配套修改已完成，详见[第九十五章精修审计](chapter-95-audit.md)。全套书精修 goal 继续 active。
