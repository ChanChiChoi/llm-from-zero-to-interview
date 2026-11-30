# 第九十五章精修审计（2026-11-26）

## 范围与诊断

按主题思想不变重写第二十一册第 95 章。旧稿以榜单发现、coding/enterprise/cyber 产品定位、发布方 benchmark 和安全措施为主，结论停留在“发布方证据账本”，没有利用 Google DeepMind 已公开的模型卡架构字段。模型卡确认 Argon 为大规模稀疏 MoE Transformer，并披露输入输出模态、训练类别和实现环境；因此章节改以模型卡能支持的架构认识为中心，同时明确它仍不足以重建专家配置或多模态内部路径。

旧标题将模型专章定位为长程推理、企业工作流与网络安全防御，不符合第二十一册架构书的职责。正文文件和设计目录已改名为“Gemini 4 Argon：稀疏 MoE Transformer 与多模态证据边界”。通用 MoE 路由回到第 21 章；第 90—93 章承担结构披露更具体的多模态案例。本章不重复产品安全评测或服务部署教程。

## 研究与设计

新增[Gemini 4 Argon 架构与多模态披露证据记录](../../research/model-update-2026-09/gemini-4-argon-architecture-evidence-2026-11-26.md)，依据 Google DeepMind 2026-10-13 模型卡、Google Cloud 当前 Argon 文档和官方评测方法 PDF，分别记录架构类别、媒体输入、输入输出合计上下文、GraphWalks 分桶、训练数据与实现信息，并列出模型卡未披露的参数、路由、层布局、模态编码/融合和训练配方。Switch Transformer 原论文用于核对通用稀疏 MoE 术语；Stanford CS336 课程页与 MoE 讲解笔记用于参考主题组织，不作为 Argon 配置或普遍效果证据。

新建[第 95 章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/95-Gemini-4-Argon稀疏MoE多模态与证据边界.md)。正文与大纲各有 6 个 H2、16 个 H3；两个目录逐项同步标题名称、层级与顺序。

## 正文决定与配套同步

- 将稀疏 MoE 作为已披露的架构类别；一般 token 路由只作复习，并明确不是 Argon 的实际执行轨迹。
- 区分模型卡列出的文本、图像、音频、视频输入，与架构字段所述文本/视觉/音频原生支持；没有据此补写编码器、融合层或视频帧路径。
- 修正“1M 输出上限”的旧说法：模型卡描述输入与输出合计窗口；Google Cloud 文档中的分段长解码与单段上限是 API 合同。
- 保留 GraphWalks 两个长度分桶及 BFS F1 作为长上下文观察，绑定发布方自算方法与 650/200 个问题，未将其外推为通用召回能力。
- 训练数据类别、强化学习方向、TPU/JAX/ML Pathways 均作为发布方元数据；没有推导具体训练配方、设备拓扑或推理性能。
- 同步第二十一册读者目录与设计目录，以及 BOOK_SERIES.md、ROADMAP.md、PAPERS.md、EXERCISES.md、INTERVIEW_BANK.md、PROJECTS.md、GLOSSARY_EN_ZH.md、KNOWLEDGE_GRAPH.md、主流大模型架构创新时间线和第四册第 19 章入口。

## 校验与遗留项

正文不含公式、可执行代码或 Mermaid 图，因此公式渲染与代码运行门禁不适用。未运行测试、模型、API、benchmark 或 PDF 构建；未更新 PDF 或 plan.md。

正文与完整大纲的标题序列完全一致，共 6 个二级标题、16 个三级标题；读者目录和设计目录的第 95 章条目也逐项同步。正文、大纲、研究记录、审计和两份目录共 341 个本地 Markdown 链接目标静态检查无缺失；`git diff --check` 通过。正文不含公式、可执行代码或 Mermaid 图，相应呈现门禁不适用。读者试读、外链终审、第二十一册连续复读和历史链接全册重扫仍待整册验收。第 94 章 GitHub 公式实际渲染仍待完成。全套书精修 goal 继续 active。
