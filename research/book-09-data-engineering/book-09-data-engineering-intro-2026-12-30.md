# 第九册简介重写：2026-12-30 检索记录

核查日期：2026-12-30。用途：为第九册简介按书名扩展“大模型数据工程与数据智能”版图收集领域/岗位/流程信号；不作为本册正文事实或效果数字的直接依据。

## 检索入口

1. “LLM training data engineering pipeline data quality deduplication decontamination data mixture”：结果包括百度云社区《大模型预训练数据治理原理解析》等工程文章，提供“接入—解析—清洗/质量—去重—配比—污染—快照—训练/回流”和数据对象/分母/血缘等流程信号。
2. “data engineering lakehouse streaming batch orchestration data quality observability vector database RAG”：结果包括 Datalayers 链路追踪、Deep Lake 使用最佳实践等，提供湖仓/向量数据/观测/版本化信号。
3. “training data attribution data valuation synthetic data governance datasheet 2025 2026”：结果包括 TalkingData 数据服务页面，提供预训练/中训练/后训练/RL 环境、验收报告/授权链路/版本号、按阶段/单位/验证方式采购等角色与交付信号。
4. “agent trajectory data RL environments verifiable rewards training data pipeline”：结果包括百度云社区 Agent 训练教程类文章，提供任务池/难度/轨迹过滤/SFT 冷启动/RL/沙盒/可验证奖励/评测先行等信号。

## 使用边界

- 以上网页多为社区/厂商/教程材料，未经本仓库实验复核；本轮只把它们当作领域覆盖和角色/流程线索，不引用其中的规模、价格、性能、成功率或客户数量。
- 本册已有的 2026-12-24 研究汇总、12 章正文与 research/book-09-data-engineering/ 既有证据记录仍是具体方法/论文/标准事实的主要依据；简介中的分类与术语用于覆盖地图，不把公开结果外推到目标数据/模型/业务。
- 许可、隐私、删除与合规仅作工程证据和流程讨论，不构成法律意见。

## 2026-12-30 补充联网检索（第2轮）

按用户补充要求“能联网搜索就联网搜索”，在已重写简介基础上补做第二轮检索，重点核对 AI 数据栈/特征平台/内容凭证/数据协作/科研数据/数据投毒/Agent 环境数据等主题。

- 检索日期：2026-12-30。
- 检索词：
  - data engineering 2026 lakehouse data contracts data mesh observability AI data platform
  - feature store online offline consistency point-in-time correctness LLM data
  - data provenance C2PA content credentials synthetic content labeling AI data
  - data clean rooms data spaces privacy enhancing data collaboration AI training
  - AI for science data standards lab automation scientific data FAIR
  - data poisoning backdoor supply chain security LLM training data
  - agentic RL data environment trajectories verifier scaling 2026
- 来源类型与信号：
  - Databricks《Data Engineering for AI》博客：AI 数据工程从 BI 转向大规模/非结构化/实时管线，自动化/可观测/统一架构/向量库/合规等信号；厂商博客，未引用其产品/客户/数字。
  - Feast 官方文档：离线 store/在线 store、特征定义/实体/来源/特征服务等信号；官方文档，未采用版本细节。
  - C2PA Content Credentials 实施指南/白皮书：AI 生成/修改/非合成内容标注、防篡改签名 manifest/来源记录等信号；标准组织材料，未引用具体实现条款。
  - 隐私计算/数据流通行业材料（券商研究等）：数据脱敏/差分隐私/同态加密/安全多方/联邦/数据可用不可见/合规共享等信号；未引用其市场/金融案例/政策细节。
  - 科研智能发展报告：科研数据 FAIR、科研计算/模型/智能体/自动化实验室、实验记录/闭环等信号；未引用报告数字/政策判断。
  - 医疗数据投毒安全框架论文（ScienceDirect）：少量 manipulated training samples 可影响模型、跨机构审计/隐私法规/检测困难等信号；未引用其 100—500 样本等数字。
  - Terminal-Universe 预印本（arXiv:2609.04148）：Agent terminal 轨迹很多但可执行/可重查询 environments 稀缺，环境可 re-query 生成可验证任务/执行反馈，轨迹是单条 frozen demonstration；预印本，未引用其实验/性能。
- 补充结论/改动：新增 H07 科学数据/AI for Science/实验室自动化数据；N07 轨迹到可扩展环境/任务/验证器；P07 内容凭证/C2PA/合成内容标识；P08 数据安全/投毒/后门/供应链；Q07 特征平台/离线在线一致/point-in-time；T07 数据空间/数据协作/隐私增强共享。新增 3 个判断示例（特征一致、内容凭证、轨迹 vs 环境）及术语/阅读路径；原 A–T 20 组不变，编号 126 项。其余外部材料仅作主题信号，不作为事实/性能/合规依据。
