# 第九十四章精修审计（2026-11-26）

## 范围与诊断

按主题思想不变重写第二十一册第 94 章。旧稿把模型结构与 API 参数合同、`reasoning_content` 工具循环、视频输入预算、Highspeed 路由、部署配方、KTransformers 和 LoRA SFT 混在一起，并引用了不存在的 `kimi_k27_contract_budget_toy.py`。这让架构结论与模型外协议、服务实现及无法复现的脚本纠缠。现行正文聚焦固定 revision 的 MoE/MLA 配置、INT4 schema 与 coding benchmark 证据边界；通用 Agent、评测和 serving 任务转交相应书册。

第 90 章已承担 K2.6 的 MoE/MLA 主干，本章不重复完整架构教程，而以 K2.7 固定 config 字段、家族继承声明和编码结果为中心。新增的 routed MoE 标量演算明确标成教学设定；K2.7 的真实 router 分数、专家输出、shared 路径合并和 runtime cache 均未公开，正文没有补造。

## 研究与设计

新增 [Kimi K2.7 Code 架构与量化证据记录](../../research/model-update-2026-09/kimi-k2.7-code-architecture-evidence-2026-11-26.md)，固定模型卡/config revision `74797c9c62378b951a1f6fcf5c4631024e9b8bef`，并记录 K2.6 模型卡、部署指南、DeepSeek-V2 论文、MoE 讲义和 MLA 教学材料的支持范围。K2.7 专属技术报告和完整训练配方在本轮检索中未找到；“built upon K2.6”与“same architecture”按发布方声明记录，不推断权重、训练或 runtime 相同。

新建 [第 94 章完整大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/94-Kimi-K2.7-Code稀疏MoE-MLA-INT4与长程编码证据.md)，并同步读者目录和设计目录。正文、大纲、两份目录的 6 个 H2、21 个 H3 标题名称、层级和顺序一致。

## 配套资料

更新 `BOOK_SERIES.md`、`ROADMAP.md`、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md`、`PROJECTS.md`、`GLOSSARY_EN_ZH.md`、`KNOWLEDGE_GRAPH.md` 和主流架构时间线。项目改为固定 revision 架构证据账本，不要求创建或运行旧脚本；练习与面试题围绕 MoE/MLA、INT4、模型继承和评测因果边界。

## 静态核对与遗留项

- 正文、大纲、来源记录、读者/设计目录及本轮相关索引块共检查 15 个本地 Markdown 链接目标，未发现缺失目标。
- `git diff --check` 通过。
- 正文 MathJax 源码检查：行内 `$...$` 定界成对；块公式顶格放在 `math` 围栏，前后留空行。教学标量权重之和为 1.00，加权输出为 0.73，与正文一致。该计算不代表 K2.7 的真实路由轨迹。
- 公式源码与数学含义已静态检查；GitHub 页面实际渲染未验证。按用户要求未更新或构建 PDF，因此公式渲染门禁仍未全部完成。
- 未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未改 `plan.md`。
- 目标读者试读、外链终审、第二十一册全书链接历史快照重扫及全册连续复读仍待整册门禁。

正文精修内容和配套同步已完成；GitHub 公式渲染验收待目标页面可查看时完成。第 95 章现已完成正文重写与配套同步，审计见[第九十五章精修审计](chapter-95-audit.md)。第二十一册读者试读、连续复读和历史链接末轮复核仍待整册门禁；全套书精修 goal 继续 active。
