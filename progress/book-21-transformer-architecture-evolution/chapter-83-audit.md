# 第八十三章精修审计

日期：2026-11-25

## 旧稿诊断与本轮决定

旧稿的开篇把榜单锚点与架构资料揉在一起，随后讲 GDN/QSA、GR、N-gram 和 Muon；后半又接入 Qwen3.8-Max hosted API/cache 契约、vLLM/SGLang serving 手册、Qwen3.5-397B-A17B、Qwen3.6-35B-A3B 与 Qwen3.6-27B 的独立主题，还包含一段长篇可执行 demo。章节责任因此从模型内部架构滑向服务协议、Agent/harness、推理部署及多型号资料集；数条旧正文引用的研究记录/脚本在当前仓库中不存在，不能靠保留失效路径来支撑结论。

按主题思想不变重写，保留 Qwen3.8-Flash-Next 的架构主线，先重新核验模型身份与当前固定 revision，再按 token mixing、残差读写、条件 N-gram memory、优化器分组和模型级证据展开。Qwen3.5 只作为 GDN+Gated Attention 到 QSA 的短背景；其他 Qwen3.5/3.6 产品、Agent、服务接口和 runtime 内容不留在本章。MTP 仅保留 QSA index reuse 这一架构接口，不复写推测解码协议。

## 研究与设计

本轮研究以 Qwen Team 的 arXiv v1 报告、Qwen 官方仓库，以及 Hugging Face 模型卡/config 固定 revision `812d96e10a0dd82b69d749e68693698cf6c36daa` 为主；Muon 作者文章、Stanford CS336 Spring 2026 attention-alternatives/MoE 材料与相关 N-gram 论文用于理解讲法和方法背景。来源支持范围与未验证边界见[Qwen3.8-Flash-Next 架构证据记录](../../research/book-21-transformer-architecture-evolution/qwen38-flash-next-architecture-evidence-2026-11-25.md)。

已新增[第 83 章完整结构大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/83-Qwen3.8-Flash-Next-QSA-Gated-Residual与N-gram.md)，并同步读者目录与设计目录的标题层级。正文已围绕该大纲重写，覆盖模型身份、GDN/QSA、QSA 训练与评估、GR、N-gram、Muon、资源账本、窄范围的 MTP index reuse、面试验证问题和来源边界；Qwen3.5 只作 GDN+Gated Attention 背景。

## 正文与配套同步

正文 10 个 H2、32 个 H3 与章节大纲、读者目录、设计目录的标题名称、层级及顺序保持一致。BOOK_SERIES.md、ROADMAP.md、EXERCISES.md、INTERVIEW_BANK.md、PAPERS.md、KNOWLEDGE_GRAPH.md 已按本章实际职责同步；Qwen3.6 thinking-state 的旧交接已另行更正，不再指向本章。

## 验收状态

正文已完成主题思想不变重写与整章复读。正文、大纲和两份目录的 10 个 H2、32 个 H3 标题名称、层级和顺序一致；本章正文、大纲、目录与第二十一册相关进度记录中的 423 个本地 Markdown 链接均有目标。正文 4 个 math 块的源码围栏成对，数学含义按作者报告、固定模型卡/config 和相关方法来源静态复核；全工作树 git diff --check 通过。GitHub MathJax 实际页面渲染仍待验收，故公式视觉门禁尚未全部通过。未运行测试、代码、模型、API、kernel 或 benchmark；未更新 PDF 或 plan.md。下一入口为第八十四章《GLM-5.3-Flash 混合注意力与视觉闭环》，全套书精修 goal 继续 active。
