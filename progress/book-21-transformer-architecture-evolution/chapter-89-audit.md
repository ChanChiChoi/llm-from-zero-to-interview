# 第八十九章精修审计：GLM-5 MoE、MLA 与 DSA（2026-11-26）

## 修改决定与旧稿诊断

本章按主题思想不变重写。旧稿把 GLM-5 主干架构、DSA/MLA、slime 异步 RL、Agentic Engineering、榜单与 API 资料、GLM-5.3 runtime 内容拼在一起，导致读者无法区分模型结构、训练系统、Agent harness 和部署验收。现稿收束为 GLM-5 的 MoE、MLA、DSA 与长上下文访问路径，严格按报告、固定配置、一般 DSA 论文和框架实现各自的证据范围表述。

GLM-5.2 的 IndexShare/MTP 与 GLM-5.3-Flash 的混合架构分别由第 86、84 章承接。slime、异步 RL、Agentic Engineering、API/榜单、GLM-5.3 标准版 Full/Shared runtime 等旧稿材料没有在本轮声称已迁移；相关主题的跨册主讲位置仍待复核。第十九章和第二十六章对本章的链接及职责描述已改为 GLM-5 架构证据，不再把 GLM-5.3 runtime 归给第 89 章。

## 研究依据

新发现的模型结构、来源版本、层数冲突、DSA 训练披露、128K 评估结果及其支持边界写入[GLM-5 架构来源记录](../../research/model-update-2026-09/glm-5-architecture-source-notes.md)。该记录区分 GLM-5 v2 技术报告、固定 Hugging Face config revision、DeepSeek-V3.2 DSA 原报告、Transformers v5.12.0 文档/源码、NVIDIA 工程说明及 GLM-5 教学笔记。报告正文的 80 层、附录 3 dense +75 MoE 主干层和固定配置 78 层并列保留，未猜测调和方式。

## 正文与配套同步

现行正文为[第八十九章](../../book-21-transformer-architecture-evolution/chapters/89-glm-5-dsa-mla-moe-long-context.md)，完整结构见[第八十九章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/89-GLM-5-DSA-MLA-MoE长上下文架构.md)。正文、章节大纲及读者目录和设计目录均为 7 个 H2、20 个 H3；H2/H3 标题名称、层级与顺序逐项一致。

配套索引已同步：`PAPERS.md` 改为 GLM-5 架构来源；`INTERVIEW_BANK.md`、`EXERCISES.md` 和 `PROJECTS.md` 改为 MoE/MLA/DSA 架构题目与静态证据审计；`GLOSSARY_EN_ZH.md` 和 `KNOWLEDGE_GRAPH.md` 更新层数冲突、缓存/候选访问边界，并明确 slime/Agentic Engineering 不属于本章；第 19、26 章正文及第 26 章大纲、第 86 章审计和大纲修正了旧交叉职责。两份目录和第 88 章交接已改用新标题和路径。

## 技术静态复核

- 本章正文共 16 个 Markdown 链接，研究记录共 8 个链接；定向解析未发现缺失目标。正文、大纲和两份目录的 89.x 标题结构已对齐。
- 4 组块级公式围栏闭合，行内数学共 44 对定界符；公式源码未使用 `\operatorname`，数学量未用反引号包裹。GitHub MathJax 页面尚未实际打开，故本章公式渲染门禁仍未完成。
- DSA 位置分数公式按 DeepSeek-V3.2 原报告表述，并明确不是 GLM-5 专属公开 loss/kernel；主 attention 加权求和式标为一般机制简写。合成轨迹使用非负教学分数，Top-2 选出 $p_2$ 与 $p_4$；以 $0.75(2,0)+0.25(0,4)$ 手算得 $(1.5,1)$，结果正确。
- 复杂度区分稀疏主 attention 的 $O(Lk)$ 核心项与 indexer 的 $O(L^2)$ 序列级扫描量级，未将复杂度改写成 GLM-5 实测加速。训练步数、token 数、学习率与 128K 分数均按作者报告限定，不写成独立复现。
- 当前工作树已有大量其他书册修订；本章仅记录定向检查范围，不以全仓库无失效链接作为结论。全书目录/链接终审仍属后续门禁。

## 遗留项与交接

`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。GitHub MathJax 实际渲染、外链终审、目标读者试读、旧稿移出内容的跨册覆盖复核及第二十一册连续复读仍待完成。第二十一册第 1—89 章已完成首轮正文审阅与修订，第 90—95 章待精修；下一入口为第九十章《Kimi K2.6：Native Multimodal、Agent Swarm 与推理验收》。全套书精修 goal 继续 active。
