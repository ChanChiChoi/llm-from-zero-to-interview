# 第九册第十一章精修记录

日期：2026-12-01

## 范围与目标

- 正文：book-09-data-engineering/chapters/11-dataset-versioning与governance.md
- 依据第九册目录交付物：manifest、lineage、权限、删除与审计记录，并交接训练运行和模型文档。
- 以一次训练版本发布和后续数据请求为主线，帮助初学者分清版本、处理流程、清单、血缘和训练运行；让面试回答覆盖对象定位、控制验证、未决状态和成本。

## 修改内容

- 在原章节文件内整体重写，保留章节职责和治理范围，没有创建单独精修稿。
- 将原先重复的版本、血缘、删除、复现和指标解释合并为可执行的发布与回放流程。
- 用 manifest 字段表、lineage 图、发布门禁、删除状态表、指标分母和回归排查步骤组合教学锚点。
- 解释 Croissant、PROV、OpenLineage、Datasheet、Model Card、NIST AI RMF 和 GDPR Article 17 的用途与边界；明确元数据和工具不等于实际授权、访问执行或法律判断。
- 删除长篇 Python demo 和版本元组公式，保留对象身份、处理器、配置和训练/评估引用的工程机制。

## 研究证据

- 新增：research/book-09-data-engineering/dataset-versioning-governance-operational-evidence-2026-12-01.md
- 本轮核对 MLCommons Croissant 1.1、W3C PROV、OpenLineage、NIST 和 EUR-Lex 官方页，以及 Datasheets for Datasets、Model Cards 正式论文页面。

## 静态验收

- 正文 265 行；Mermaid 围栏成对；无公式和代码围栏。
- 相对 Markdown 链接目标检查通过；`git diff --check` 通过。
- 本章引用法律原文仅作为资料入口，不给项目作法律适用判断。
- 第九册 PDF dry-run 因环境缺少 Pandoc 未能完成；本章没有公式，无公式渲染验收项。
- 没有运行自动化测试或示例代码。
