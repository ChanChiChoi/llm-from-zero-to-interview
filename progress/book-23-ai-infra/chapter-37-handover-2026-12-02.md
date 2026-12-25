# 第23册第37章交接：数据版本、血缘与质量监控

本轮只核对了第37章当前正文、相邻章节分工和写作规范；未读取既有 `progress/` 条目。已按第23册总纲和新版章节规范重写正文，并补齐本章大纲和研究证据。

## 交付

- 正文：`book-23-ai-infra/chapters/37-数据版本管理-数据血缘和数据质量监控.md`
- 大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/37-数据版本管理-数据血缘和数据质量监控.md`
- 研究：`research/book-23-ai-infra/book23-dataset-version-lineage-quality-2026-12-02.md`

## 编辑判断

- 将数据身份拆成底层表/对象状态、dataset release、处理 run、训练实际消费范围；强调 snapshot 与逻辑 release 不等价，manifest digest 也不能替代对底层对象内容的校验。
- 用 PROV 与 OpenLineage 说明实体、活动、责任和 run 关系；区分配置声明、静态推断、运行时观测，说明输入/输出列表不能默认生成全连接依赖。
- 把质量契约、统计 profile、时间序列异常和发布处置分开；不保留旧稿中跨语料固定阈值及大型合成审计 demo。
- 重新明确第36章负责数据来源到训练供给的构建链路；第37章负责发布身份、血缘与发布后质量；第38—41章承接模型仓库、artifact、实验追踪与评估平台。

## 核验与边界

- 正文共 325 行；大纲和正文的标题层级逐项匹配；Markdown 围栏、末尾换行、尾随空格和链接格式通过静态检查；`git diff --check` 通过。
- 本章没有数学公式或可执行代码；Mermaid 图完成源码检查，未在 GitHub 页面实际渲染。按用户要求未构建或检查 PDF；未运行测试或代码。
- 研究依据包括 Apache Iceberg、W3C PROV、OpenLineage 1.55.0、Great Expectations、TensorFlow Data Validation，以及 Meta 的公开 lineage 工程文章；具体来源、结论和限制见 `research/book-23-ai-infra/book23-dataset-version-lineage-quality-2026-12-02.md`。

## 顺序状态

第37章完成。下一步严格从第38章继续；第23册全部63章、六份 guide、简介、目录和必要导航同步完成之前，不开始第24册。
