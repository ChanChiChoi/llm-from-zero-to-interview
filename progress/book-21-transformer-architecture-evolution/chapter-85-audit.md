# 第八十五章精修审计

日期：2026-11-25

## 旧稿诊断与结构决定

旧稿将 Artificial Analysis 配置、视觉 API/图片预算、Files API、Responses 工具回灌、Agent 流式状态、价格和一个大型零依赖 demo 放在同一章。该内容主要是产品接口和 harness 操作，不符合第二十一册“以模型结构、信息路径和计算/资源取舍为主”的职责；其中榜单快照还绑定旧日期，正文引用的 `deepseek-v4-flash-vision-source-notes.md` 与 `deepseek-v4-source-notes.md` 在研究目录中不存在。第 60 章已经建立架构主张证据框架，第 81 章已有 V4.1-Flash 模型身份、配置和原生视觉结构，因此不能继续把产品接口展开当作一章架构说明。

本轮修订 02a，将第 85 章重定为 DeepSeek-V4-Flash-Vision-Exp 的**发布身份与架构证据边界案例**：区分发布名、API 请求 alias、当前 served version 和固定 checkpoint/config；按 2026-08、09、10 到 2026-11 的官方材料重建路由变化；把历史每图 384 token 与当前最多 1024 tokens 规则限定为 API 图像处理/计费证据；明确不把 V4.1-Flash 的结构回填到 Vision-Exp。章节号不变，实际 V4.1-Flash 架构仍由第 81 章负责。

从旧稿移除 AA/Datacurve 目录快照、API 操作细节、Files/Responses 工具流程、动态价格、面试 demo 和未复验的本地 API 断言；不在本章复制迁移这些操作手册。图像部署、VLM 架构、Agent 评估和兼容 API 责任已有第六册第 10 章、第十五册第 3—4 章、第十七册第 10 章及第二十册第 22 章等落点，本章用明确链接交接。`EXERCISES.md` 中既有 V4.1-Flash API contract/harness 验收也继续留在其跨册范围。

## 研究与大纲

本轮查阅 DeepSeek 2026-08-21 Vision-Exp 发布页、官方更新日志、Vision 指南和 Models & Pricing 页面；当前服务路由与图片处理规则绑定 2026-11-25 查阅日期。使用 V4.1-Flash 技术报告、1017 模型卡/配置时仅说明 V4.1-Flash 自身结构；Vision-Exp 的固定结构在本轮官方来源中仍为 unknown。另读取 ICLR 2026 *Log Probability Tracking of LLM APIs* 作为托管模型版本变化的一般研究背景，并查阅 MLflow 工程评测文章作为模型版本、提示和日期记账的组织参考；两者都不作为 DeepSeek 特定路由或架构事实。完整来源和支持边界见[研究记录](../../research/book-21-transformer-architecture-evolution/deepseek-v4-flash-vision-exp-model-identity-evidence-2026-11-25.md)。

新建[第八十五章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/85-DeepSeek-V4-Flash-Vision-Exp模型身份与架构证据边界.md)，依次组织实验发布披露、alias 路由时间线、图像 token 预算与架构的区别、V4.1 结构证据对象、benchmark 边界、面试追问、资料判读练习和跨册分工。

## 正文精修与同步

正文按新大纲重写为模型身份案例。官方发布页中的“接近 Opus-4.8”保留为发布方主张；更新日志给出的部分 harness/effort 条件逐项限定。当前文档所说旧 alias 请求由 V4.1-Flash-1017 服务，不能证明 2026 年实验模型使用相同 checkpoint 或视觉 encoder。正文没有继续收录操作 API、工具执行流程、动态价格表或大段示例代码。

已同步第二十一册读者目录与设计目录、主流模型时间线、第四册前沿架构索引、`BOOK_SERIES.md`、`ROADMAP.md`、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md` 和 `KNOWLEDGE_GRAPH.md`。旧章节文件改名为 `85-deepseek-v4-flash-vision-exp-model-identity-and-architecture-evidence.md`；读者导航和交叉索引中的旧文件名引用已更新，历史链接扫描记录保留旧名作为日期快照。全局术语表未改，因为本章术语在正文中就地定义，且没有新增需要独立索引的词条。

正文和大纲各有 8 个 H2、15 个 H3，编号、名称、层级和顺序一致；读者目录链接到正文，设计目录链接到完整大纲和正文。正文无 MathJax 公式、无代码围栏和可执行代码。定向静态链接解析检查正文、大纲、两份目录、第四册条目和论文索引共 17 个本地链接，均有目标；`git diff --check` 通过。一次覆盖大型共享索引的宽泛扫描还报告了其他与本章无关的缺失目标，均非本章新增链接，未在本章范围内修改；全册末轮链接复扫仍待完成。

未调用真实 API，未运行 benchmark、模型、代码或测试，未构建/更新 PDF，也未修改 `plan.md`。本地文件链接做了静态解析，不代表 GitHub 页面渲染或外链终审通过。目标读者试读、全册连续复读、外链最终核验和 GitHub 页面查看仍属于全书门禁。
