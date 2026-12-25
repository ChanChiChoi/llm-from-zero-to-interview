# 第二十一册本地链接首轮扫描（2026-11-19）

## 范围与结果

- 扫描范围：第二十一册目录内全部 Markdown 文件，包括 95 章、简介、目录和独立时间线，共 98 份文件。
- 发现 139 个本地 Markdown 链接实例，其中 28 个实例目标缺失，涉及 20 个不同目标文件；失效引用分布在 12 份文件中。
- 95 章共 2,092 个 Markdown 围栏标记，均成对；将 10—12 章的 `x.0` 作为范围/资料前言后，发现第 88 章部分新增 H2 次序倒置。围栏配对和标题发现只是结构静态扫描，不代表内容已验收。
- 所有失效链接集中在 source-note 路径和旧 `code/` 示例路径；不以创建空白占位文件方式修复。是否删除旧脚本链接、合并到其他研究记录或重建来源卡，要结合对应章节正文和现有证据逐项判断。

## 按文件分组的缺失目标

| 正文/资料 | 扫描发现的目标 |
| --- | --- |
| `主流大模型架构创新时间线.md` | `qwen3-omni-source-notes.md`、`qwen3-vl-source-notes.md`、`k2-horizon-3.7b-source-notes.md` |
| `chapters/81-deepseek-v4.1-flash-causal-encoder-decoder.md` | `deepseek-v4.1-flash-source-notes.md`、`code/deepseek_v41_api_contract_audit.py`、`code/deepseek_harness_protocol_audit.py`、`code/deepseek_v41_cache_demo.py` |
| `chapters/83-qwen3.8-qsa-gated-residual-n-gram-muon.md` | `code/qwen_max0902_cache_contract_audit.py`、`qwen3.5-397b-a17b-source-notes.md`、`qwen3.6-35b-a3b-source-notes.md`、`qwen3.6-27b-source-notes.md` |
| `chapters/84-glm-5.3-flash混合注意力与视觉闭环.md` | `glm-5.3-flash-source-notes.md` |
| `chapters/85-deepseek-v4-flash-vision多模态api与路由账本.md` | `deepseek-v4-flash-vision-source-notes.md`、`deepseek-v4-source-notes.md` |
| `chapters/86-glm-5.2-indexshare-mtp与长轨迹rl.md` | `glm-5.2-source-notes.md` |
| `chapters/87-gpt-oss开放权重moe-harmony与可变推理.md` | `gpt-oss-source-notes.md` |
| `chapters/88-kimi-k3-kda-stable-latentmoe与百万token-agent.md` | `code/kimi_k3_manifest_audit.py`、`kimi-k3-source-notes.md` |
| `chapters/91-qwen3-omni-thinker-talker-aut与流式多模态.md` | `qwen3-omni-source-notes.md` |
| `chapters/92-qwen3-vl-interleaved-mrope-deepstack与视频时间戳.md` | `qwen3-vl-source-notes.md` |
| `chapters/93-qwen3.5-omni-aria-aut-timestamp与流式语音.md` | `qwen3.5-omni-source-notes.md` |
| `chapters/94-kimi-k2.7-code-long-horizon-coding-agent.md` | `code/kimi_k27_contract_budget_toy.py` |

目标路径均位于 `research/model-update-2026-09/` 下。相同 source note 在正文与时间线可能有多条引用，表格按目标文件去重，不表示已合并或替代了它们。

## 逐章修复方法

1. 审阅对应章节全文、已有研究记录、共享索引与配套题目后，确认每项目标记录的来源和边界。
2. 若证据存在于其他研究记录，校准该记录覆盖范围后改链接；若缺少研究来源，按模块 03 建立有来源、有版本、有边界的 source note；若链接指向已删除脚本，删除旧脚本声明并保留必要的数值推导或人工核验依据。
3. 每完成一章，更新该章审计和本清单的状态；全部章节结束后重扫 98 份文件并核对研究事实与索引落点。

本扫描不访问外链、不运行示例脚本或 API，也不更新 PDF。

## 第八十三章处理记录（2026-11-25）

旧正文中指向 Qwen3.8-Max 审计脚本、Qwen3.5-397B-A17B source note 和两份 Qwen3.6 source note 的失效链接，随第八十三章范围收敛一并移出；没有创建空白 source note 或脚本来维持旧引用。当前正文改用 Qwen Team arXiv v1、固定 revision 模型卡/config，以及 Muon 作者材料等可回查来源；新增研究证据见[Qwen3.8-Flash-Next 架构记录](../../research/book-21-transformer-architecture-evolution/qwen38-flash-next-architecture-evidence-2026-11-25.md)。此项只更新该章，98 份文件的历史全册扫描结果仍待末轮重扫。

## 第八十四章处理记录（2026-11-25）

11 月 19 日历史扫描中，第八十四章正文引用的 `glm-5.3-flash-source-notes.md` 尚不存在；本轮已创建[GLM-5.3-Flash 架构证据记录](../../research/model-update-2026-09/glm-5.3-flash-source-notes.md)，并据其重写章节。对正文、大纲、读者目录和设计目录的本地 Markdown 链接做了静态解析，未发现缺失目标。上方表格仍是 11 月 19 日扫描快照，不代表第八十四章链接仍失效；98 份文件的全册末轮重扫仍待完成。

## 第八十五章处理记录（2026-11-25）

第八十五章旧正文已更名并重写；旧表中的旧文件名及 `deepseek-v4-flash-vision-source-notes.md`、`deepseek-v4-source-notes.md` 记录保留为 11 月 19 日扫描快照。当前正文依赖[新建的 Vision-Exp 身份与架构证据记录](../../research/book-21-transformer-architecture-evolution/deepseek-v4-flash-vision-exp-model-identity-evidence-2026-11-25.md)和第 81 章 V4.1-Flash 架构记录，没有引用缺失的旧 note。当前章节、大纲、两份目录、第四册条目和 PAPERS 条目共 17 个本地链接已静态解析，目标均存在；全册其他缺失目标的基线和范围仍待末轮复扫，不在本条中修复无关目标。

## 第八十七章处理记录（2026-11-25）

11 月 19 日扫描记录的 `gpt-oss-source-notes.md` 缺失问题已解决，来源记录现位于 `research/model-update-2026-09/gpt-oss-source-notes.md`。本轮发现设计大纲中跨册链接的相对路径比正文多一层目录，且 total/active 大纲文件名大小写不一致；已按实际目标修正。第 87 章正文、大纲、读者目录、设计目录、研究记录与精修审计共 382 个本地 Markdown 链接目标静态检查无缺失，正文/大纲/两份目录的 8 个 H2、23 个 H3 也已核对一致。共享索引全文件扫描仍能发现其他章节的历史缺失引用；这些不属于 GPT-OSS 条目，本次不把它们计入第 87 章检查结果。全册末轮重扫仍待完成。

## 第八十八章处理记录（2026-11-26）

11 月 19 日表格中的第 88 章旧文件名及 `code/kimi_k3_manifest_audit.py` 保留为历史扫描快照。当前正文已移至 `chapters/88-kimi-k3-hybrid-attention-block-attnres-stable-latentmoe.md`，新增的[Kimi K3 架构来源记录](../../research/model-update-2026-09/kimi-k3-source-notes.md)覆盖本章所需报告、固定 config、论文和教学来源。当前正文、大纲、两份目录、研究记录及精修审计的本地链接静态检查无缺失。

另在 Book24 第 32 章和 `PROJECTS.md` 发现同一不存在脚本的活动引用：前者已改为直接链接固定 revision 的 safetensors index，并将检查表述为验收项；后者改为待实现的项目要求。没有创建占位脚本。全册历史扫描表仍未重扫，其他章节链接问题不属于本条范围。

## 第八十九章处理记录（2026-11-26）

11 月 19 日历史表中的第 89 章旧文件名和旧主题保留为当时扫描快照。当前正文位于 `chapters/89-glm-5-dsa-mla-moe-long-context.md`，来源依据为[GLM-5 架构研究记录](../../research/model-update-2026-09/glm-5-architecture-source-notes.md)，章节决定见[第八十九章精修审计](chapter-89-audit.md)。本轮静态解析正文 16 个 Markdown 链接和研究记录 8 个链接，未发现缺失目标；正文、完整大纲、读者目录及设计目录均指向当前路径。第 19、26、86 章交叉引用及配套索引已同步至 GLM-5 架构范围。全册历史扫描快照不在本条中重扫，其他章节和全书索引链接仍需末轮检查。

## 第九十章处理记录（2026-11-26）

本章正文、大纲、研究记录和两份目录中的本地 Markdown 链接与章节入口已定向静态检查：正文、大纲、研究记录共 17 个本地链接目标均存在；读者目录与设计目录分别指向当前正文文件。正文与大纲的 6 个 H2、16 个 H3，及两份目录的 22 个标题逐项匹配。当前动态 Agent Swarm 帮助页已按访问日期复核；模型卡中的 coordinated steps 和帮助页中的 tool calls/steps 保留各自措辞，不推定其计数定义一致。完整决定见[第九十章精修审计](chapter-90-audit.md)；11 月 19 日历史扫描表未在本条中全册重扫。

## 第九十一章处理记录（2026-11-26）

11 月 19 日历史扫描表中，第 91 章引用的 `qwen3-omni-source-notes.md` 当时尚不存在；本轮已建立[Qwen3-Omni 架构来源记录](../../research/model-update-2026-09/qwen3-omni-source-notes.md)。定向核对现行正文、大纲、两份目录及研究记录后，章节本地链接目标均存在；同时将正文中失效的 Book20 `README.md` 链接改到实际存在的[第二十册目录](../../book-20-agent-harness-runtime/目录.md)。正文、大纲和两份目录的标题结构相同，为 6 个 H2、19 个 H3。此条只记录第 91 章的定向结果；历史全册链接快照及共享索引中的其他缺失目标仍待后续处理。

## 第九十二章处理记录（2026-11-26）

本轮新建[Qwen3-VL 架构来源记录](../../research/model-update-2026-09/qwen3-vl-source-notes.md)与[完整章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/92-Qwen3-VL-Interleaved-MRoPE-DeepStack与视频时间戳.md)。定向检查正文 8 个本地 Markdown 链接、`PAPERS.md` 专题块 2 个本地链接和读者/设计目录各自的正文入口，目标均存在；正文、大纲、两份目录的 6 个 H2、20 个 H3 标题名称、层级与顺序一致。本条仅记录第 92 章定向检查；11 月 19 日全册历史快照及其他章节的缺失目标未在本条重扫。

## 第九十三章处理记录（2026-11-26）

本轮新建[Qwen3.5-Omni 架构来源记录](../../research/model-update-2026-09/qwen3.5-omni-source-notes.md)与[完整章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/93-Qwen3.5-Omni-ARIA-AuT时间粒度与流式语音.md)。正文、大纲、读者目录和设计目录的 6 个 H2、20 个 H3 标题名称、层级与顺序一致；章节相关 12 份文件中的 15 个本地 Markdown 链接目标均存在。该定向检查不代表历史链接扫描表或全书共享索引已完成末轮重扫。


## 第九十四章处理记录（2026-11-26）

11 月 19 日历史扫描表中的 `code/kimi_k27_contract_budget_toy.py` 是旧稿失效引用。本轮重写已将其从活动正文、练习和项目要求中移除，没有创建占位脚本；新增[固定 revision 架构与量化来源记录](../../research/model-update-2026-09/kimi-k2.7-code-architecture-evidence-2026-11-26.md)。正文、大纲、研究记录、读者/设计目录及相关索引块共 15 个本地 Markdown 链接静态检查无缺失，正文与大纲及两份目录的 6 个 H2、21 个 H3 标题完全匹配。历史扫描表仍作为 11 月 19 日快照保留，第二十一册全书链接末轮重扫仍待完成。

## 第九十五章处理记录（2026-11-26）

正文、大纲、研究记录、审计、读者目录和设计目录共 341 个本地 Markdown 链接目标静态检查无缺失。正文与大纲的 6 个 H2、16 个 H3 标题，以及两份目录中的第 95 章标题名称、层级和顺序一致。此为第 95 章定向检查；全册历史链接快照、共享索引中其他章节的缺失目标和第二十一册末轮重扫仍待处理。
