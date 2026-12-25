# 第九十章精修审计：Kimi K2.6 Native Multimodal、Agent Swarm 与推理验收（2026-11-26）

## 修改决定与旧稿诊断

本章按主题思想不变重写。旧稿把 K2.6 模型结构、视觉输入、量化和部署、Agent Swarm、推理 API、KVV、榜单快照与 Kimi Code harness 混在一起，读者难以判断某条能力或数字属于模型架构、产品编排、评测配置还是后端实现。现稿以可核验的 MoE/MLA 文本主干和 MoonViT 图像/视频路径为主线；Agent Swarm 与 KVV 只承担模型外协作和实现验收的证据边界说明。

通用视觉 encoder、VLM 和媒体预算分别回链第十五册；Agent Swarm 任务图、权限、workspace 与 artifact 由第十七册承接；serving 状态和 KVV 验收由第二十四册承接。旧稿中的榜单、API 协议和 Kimi Code harness 细节未在本轮声称已迁移，后续全册复读时仍需核对其主讲位置。

## 研究依据与证据边界

新证据见[Kimi K2.6 架构与推理证据记录](../../research/book-21-transformer-architecture-evolution/kimi-k2.6-architecture-and-inference-evidence-2026-11-26.md)。正文使用固定 K2.6 模型卡 revision `81bcaaa7947338ce2641983d98947bca0cc1a4d4` 支持 MoE/MLA、参数口径、MoonViT、native INT4 和 K2.6/K2.5 架构相同声明；MoonViT-3D、最多四帧时空体、projector 前四倍时间池化等具体视觉路径来自 K2.5 技术报告 v2，迁移到 K2.6 时明确标为架构继承下的重建。

官方 Agent Swarm 帮助页称 Swarm 随 K2.5 首发、K2.6 时升级，K2.6 段落和后文分别使用 tool calls 与 steps 两种计数措辞，并将现行 Swarm 标为 K3 驱动。正文保留各来源原词，不推定计数定义相同；速度与步骤收益只作为发布方主张，不写成独立复现实验。K2.6 模型卡只公开 1 个 shared expert 计数，本章不补写其激活和组合细节。

## 正文与配套同步

正文和[第九十章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/90-Kimi-K2.6-Native-Multimodal-Agent-Swarm与推理验收.md)现为 6 个 H2、16 个 H3；标题文本、层级与顺序一致。读者目录和设计目录同步同一套 22 个标题，并均指向当前正文路径。`BOOK_SERIES.md`、`ROADMAP.md`、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md`、`GLOSSARY_EN_ZH.md`、`KNOWLEDGE_GRAPH.md` 和 `PROJECTS.md` 已按架构/系统分工更新；索引中的 Swarm 说法也保留 steps/tool calls 的来源口径。

## 静态复核与未完成项

正文、大纲和研究记录共 17 个本地 Markdown 链接目标静态解析无缺失；扩展到两份目录、第九十章审计/链接记录和相关 `PAPERS.md`、`INTERVIEW_BANK.md`、`EXERCISES.md`、`PROJECTS.md` 条目后，共核对 27 个本地目标，均存在。两份目录的第 90 章正文目标存在，标题和层级逐项匹配。章节没有公式、可执行代码或 Mermaid 图，因此不涉及公式渲染、代码运行或图表语法门禁。相关官方模型卡、K2.5/K2 技术报告、Agent Swarm 帮助页、KVV 页面及 MLA 教学来源已在本轮打开核对；这不替代全册外链最终复核。

`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。目标读者试读、旧稿边缘内容的跨册覆盖确认、外链终审和第二十一册连续复读仍待全册门禁。

第二十一册第 1—90 章已完成首轮正文审阅与修订，第 91—95 章待精修；下一入口为第九十一章《Qwen3-Omni：Thinker-Talker、AuT 与流式多模态》。全套书精修 goal 继续 active。
