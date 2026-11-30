# 第八十六章精修审计

日期：2026-11-25

## 旧稿诊断与范围决定

旧稿把 GLM-5.2 的 DSA/IndexShare、MTP 与长轨迹训练、critic-PPO、compaction、反奖励投机和 serving 叙述混在同一章，读者难以区分架构机制、训练 recipe、运行时与 harness。按第二十一册以模型结构、信息路径及计算/资源取舍为主的职责，本章收束为 GLM-5.2 的长上下文架构案例：候选索引如何约束信息访问、四层 IndexShare 如何复用候选、MTP 如何提出 draft，以及 IndexShare/KVShare 所处理的状态来源差异。DSA 一般机制与 GLM-5 架构证据由第 89 章展开；GLM-5.3 Full/Shared indexer 的版本字段需按其自身配置与实现来源独立核验，完整推测解码和 serving 实现不在本章重讲。

本轮采用主题思想不变重写：先完整阅读旧正文、有效章节大纲和相关上下游章节，保留 GLM-5.2 架构案例的主题，重新组织正文。旧稿中的 SAO、长轨迹 harness、critic-PPO、compaction 和 anti-hack 内容没有在本章声称已迁移；它们是否已由第 5、17、20 册的现有章节覆盖，仍需跨册复审后再决定是否补写。长上下文 serving/runtime 的覆盖也留给第 6、24 册相关章节复核。

## 研究与关键判断

本轮研究与证据边界见[GLM-5.2 IndexShare 与 MTP 来源记录](../../research/model-update-2026-09/glm-5.2-source-notes.md)。模型专属事实主要依据 Z.AI 团队发布博客和 Hugging Face 固定配置 revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`；IndexCache 预印本提供 DSA indexer 成本及跨层复用关联背景，GLM-5 技术报告只作前代背景，MTP rejection-sampling 论文和 Stanford MS&E 319 讲义分别承担通用方法依据与教学来源。

正文明确区分配置位置上限与任务有效上下文、indexer 候选选择与主 attention、共享 top-k 与共享表示、GLM-5.2 IndexShare 与 IndexCache 方法、MTP 训练目标与推理 draft，以及配置字段与七步消融设置。2.9× FLOPs 和 acceptance length 变化均保留为发布方或特定消融结果，不写成 GLM-5.2 线上延迟/吞吐提升。KVShare 只按官方披露解释 target 与 MTP hidden-state/KV 来源差异，不推断未公开的 kernel、cache 生命周期或 serving runtime 行为。

## 大纲、正文与配套同步

新建[第八十六章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/86-GLM-5.2-IndexShare与MTP的长上下文架构.md)，正文与大纲各含 9 个 H2、22 个 H3，名称、编号、层级和顺序一致。同步第二十一册读者目录、设计目录、GLM-5.2 架构时间线、第四册前沿架构索引、`BOOK_SERIES.md`、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md` 和 `KNOWLEDGE_GRAPH.md`；在术语表补充/澄清 IndexShare、KVShare 等词条。

一般 MTP 训练目标链接到第 5 册第 5 章 §5.15；推测解码教学、接收校正和 MTP 运行时链接到第 6 册第 4 章及第 24 册第 31、61 章。第 89 章承接 DSA 一般机制与 GLM-5 架构证据；GLM-5.3 Full/Shared 实现仍按该版本来源核验。上述导航不表示长轨迹 RL/harness 内容已经在第 5、17、20 册完成迁移，该覆盖关系仍待全套书复审。

## 静态验收与遗留项

正文不含 MathJax 公式、代码围栏或可执行代码，因此本章没有公式渲染或代码运行门禁。正文与完整大纲均有 9 个 H2、22 个 H3，标题与两份目录完全匹配；正文、大纲、审计记录和架构审计新增段落的本地链接均无失效项，`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建，也未更新 PDF 和 `plan.md`。

遗留项：独立 GLM-5.2 index recall、候选漏失后的任务质量、完整 MTP cache/kernel、目标硬件端到端 profile 和独立复现均无本轮证据；GitHub 页面和外链终审、读者试读及第二十一册连续复读仍属全册门禁。后续跨册审阅需确认旧稿中 RL/harness 与 serving 主题是否已有合适主讲位置。第 86 章完成首轮精修后，第二十一册下一入口为第 87 章《GPT-OSS：开放权重 MoE、Harmony 与可变推理》。
