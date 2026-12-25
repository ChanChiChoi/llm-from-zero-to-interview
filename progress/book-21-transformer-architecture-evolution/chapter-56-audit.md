# 第五十六章精修审计

## 章节职责与旧稿诊断

本章固定为 2023—2024 年公开资料中的 Gemini 1.0/1.5、GPT-4V 与 Claude 3 案例，教读者区分模型结构披露、模态接口/产品声明、发布方评测和未知内部路径。Gemini 报告公开了更高层的 Transformer/MoE 与多模态训练描述；GPT-4V 和 Claude 3 的公开资料主要支持图像输入、文本输出和对应的发布方测试。第十五册主讲多模态编码/融合，第七册主讲多模态与长上下文评估，本册第十三章处理长距离证据使用，第 21 章处理 MoE 路由，第 49 章处理 Agent 执行边界，第 59 章承担模型间横向比较。

旧稿有 31 个 H2，反复展开通用系统组合、评测 schema、harness、数据隐私、安全策略、工具 allowlist、p99/成本和上线验收；大量结论没有固定具体模型版本，也把产品系统与模型架构混在一起。现有大纲目录中没有第 56 章结构文件。按 02a 新建五节大纲，并按主题思想不变重写，删去与多册重复的通用检查清单和无证据的内部架构推测。

## 研究依据与编辑决定

- [Gemini 1.0 技术报告](../../research/book-21-transformer-architecture-evolution/gemini-gpt4v-claude3-disclosure-evidence-2026-11-24.md)支持联合多模态训练、decoder-only Transformer、multi-query attention、32k 上下文及公开的视觉/视频高层描述。正文不把其公开描述冒充完整产品实现图。
- Gemini 1.5 使用固定的 [arXiv v1](https://arxiv.org/abs/2403.05530v1)；报告将其描述为 MoE 模型并报告不同长度的合成检索与更复杂任务。Google 2024-02-15 发布页另行说明当时标准 128k 与 1M private preview。研究测试长度与产品开放范围分开陈述。
- GPT-4V system card 支持图像输入、文本/图像预训练数据和高层训练流程；GPT-4 技术报告则明确未公开精确架构、模型规模和其他训练细节。正文不推测视觉 encoder 或融合位置。
- Claude 3 模型卡和发布页支持 2024-03 发布期图像输入、文本输出、200k 初始窗口及选择性长输入/NIAH 说明。正文保留其测试协议，并指出与 Gemini 测试不能直接排名。
- Stanford CS231N 多模态课程讲义用于观察 VLM 的一般教学呈现；TACL 的 Lost in the Middle 论文和实践者文章用于构思“窗口声明与任务级上下文使用不同”的解释。两者不作为 Gemini 1.5 或 Claude 3 的直接实验结果。来源、阅读位置与支持边界见[研究记录](../../research/book-21-transformer-architecture-evolution/gemini-gpt4v-claude3-disclosure-evidence-2026-11-24.md)。

## 正文和同步

- 正文与大纲采用五节：锁定版本和证据对象；Gemini 1.0/1.5 披露；GPT-4V/Claude 3 视觉披露；长上下文发布状态与 NIAH 结果；有限的架构判断。没有改动第二十一册总纲或章节顺序。
- 同步第二十一册目录、架构时间线、练习 31BN、面试题 31BO、PAPERS.md 第 53 项与 KNOWLEDGE_GRAPH.md。章节文件名沿用旧路径，避免破坏已有入链。

## 验收与遗留事项

- 静态检查确认正文、大纲和目录的五节标题及顺序匹配；正文、全册目录、章节审计和研究记录共检查 149 个本地链接，目标均存在。练习 31BN、面试题 31BO、`PAPERS.md` 第 53 项在各自文件中均唯一；`git diff --check` 通过。整份架构时间线另有 3 个未改动的失效本地链接，位于 Qwen3-Omni、Qwen3-VL 与 K2 Horizon 主题，留待对应章节精修时处理。
- 本章没有数学公式、代码或 Mermaid 图，不触发公式渲染门禁；来源为固定版本的公开页面和 PDF，外链仍纳入全书最终逐条复核。
- 未运行测试、代码、模型、API、benchmark 或 PDF 构建，未更新 PDF 或 `plan.md`。
- 第二十一册第 1—56 章已完成首轮正文审阅与修订，第 57—95 章共 39 章待精修；下一章为第五十七章《Qwen、LLaMA 3、Gemma：开源训练工程成熟化》。全套书精修 goal 继续 active。
