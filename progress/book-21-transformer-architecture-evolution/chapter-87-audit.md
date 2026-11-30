# 第八十七章精修审计

日期：2026-11-25

## 旧稿诊断与范围决定

旧稿把 GPT-OSS 架构、Harmony、provider API 与兼容性、raw CoT 回放、安全治理、宿主工具执行和动态 benchmark 混在同一章。读者不易区分 checkpoint/模型结构、序列协议、服务端接口及宿主责任；部分评测和安全主张也超出架构章节可以支持的证据范围。按第二十一册以模型结构、信息路径和计算/资源取舍为主的职责，本轮保留 GPT-OSS 的具体模型案例，收束正文到公开架构字段、模型级 Harmony 协议与 variable-effort 条件。

本轮采用主题思想不变重写：参考旧稿中可复用的模型资料，按有效章节大纲重新组织正文，没有沿旧段落逐项打补丁。GPT-OSS 专属 provider 兼容、raw CoT 回放、安全治理和宿主执行未声称已迁移；它们仍属于跨册 runtime、安全与评测覆盖复审范围。

## 研究与关键判断

公开结构、参数和评测设置主要依据 OpenAI 模型卡，rounded 参数、128K 概览和 effort 用法依据官方发布页，Harmony 消息与停止标记依据固定 commit 的格式说明。版本、阅读位置、教学来源及证据边界记录在[GPT-OSS 来源记录](../../research/model-update-2026-09/gpt-oss-source-notes.md)。

正文区分 total/active/checkpoint 口径，描述 top-4 MoE 路径、交替 banded/dense attention、GQA、RoPE/YaRN 和只应用于 MoE 权重的 MXFP4；Harmony 的 message 结束、assistant 采样结束和工具交接分别讲解，并把模型发出的工具请求与宿主授权/执行分开。effort 被定位为固定模型身份下的请求条件；模型卡成绩、官方目标硬件与发布方 latency 说明均未扩写成模型组件因果或普遍性能承诺。

`PROJECTS.md` 中原有 GPT-OSS 审计项目已改为明确的跨册模型/runtime 边界审计：架构字段作为静态输入，API 字段归 provider adapter，host 权限与副作用归 runtime；合成账本、模型测量和生产性能声明彼此分开。

## 大纲、正文与配套同步

第 87 章大纲完整列出 8 个 H2、23 个 H3；正文、读者目录和设计目录采用同一标题名称、层级与顺序。章节范围和 Harmony/runtime 边界同步至两份目录、模型架构时间线、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md`、`KNOWLEDGE_GRAPH.md`、`GLOSSARY_EN_ZH.md` 和 `PROJECTS.md`。其他书册中 GPT-OSS 旧主题是否已具备合适主讲位置，仍待跨册复审。

## 静态验收与遗留项

正文与大纲标题层级核对完成；Harmony 教学轨迹使用一个成对的 `text` 围栏，没有可执行代码或 MathJax 公式。正文、大纲、两份目录、研究记录和本审计中的 382 个本地 Markdown 链接目标均存在；GPT-OSS 相关配套条目已核对。共享索引其他章节的历史链接问题不计入本章结果，见[本地链接审计](local-links-audit.md)。`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建，也未更新 PDF 或 `plan.md`。

遗留项：GPT-OSS 特定 provider/replay/safety 主题的跨册覆盖位置尚未逐章复审；外链终审、目标读者试读及第二十一册连续复读仍属于全册门禁。本章不含公式，故无公式渲染验收项。
