# 第七册第十二章精修记录（2026-11-26）

## 正文诊断与范围

目标文件：book-07-evaluation-experiments/chapters/12-评估体系综合设计与工程落地.md。

本轮采用主题思想不变重写。章节中心仍是把评估数据、执行、评分、报告、版本管理和发布门禁连成可运行、可复核的系统。整章原稿已读；第十二章没有找到独立的 02a 章节契约文件，因此范围按第七册简介与目录以及原章全部标题确定，并保持原章节标题、层级和顺序。不在本轮改写目录或重新划分章节职责。

主要理解断点：原稿已经覆盖数据、judge、离线/线上、统计、平台和门禁，但五层对象、记录元组和总体分数公式较早进入；读者尚未沿一个真实可追踪的运行对象走过评估系统。部分段落是平台模块或字段清单，初学者需要自己补上样本为何产生、如何经 attempt 和 grader 变成报告、哪个证据触发什么发布动作。

重写方向：以模型 A 替换为模型 B 的企业知识助手为同一条合成主线；先展示一次具体错误和其记录，再归纳通用字段；按项目执行顺序解释数据与评估资产、测量器、校准、离线/线上证据、分析和失败闭环；在平台设计中明确 sample、run、attempt、trace、score、report 和 decision 的引用关系。保留必要公式、表格、架构图和代码，但放在读者已看到待解决问题之后。

旧 progress 记录没有用来决定本章是否跳过或定稿。章节设计目录中未找到第七册第十二章的独立 02a 文件；此处仅依据简介、目录和当前章节结构保留范围。

## 研究与正文决策

本轮联网研究记录：[第十二章评估体系工程落地证据](../../research/book-07-evaluation-experiments/book07-evaluation-system-engineering-evidence-2026-11-26.md)。

本轮阅读 Anthropic Agent eval 实践指南、OpenAI 收据审核 eval-driven system design、MLflow 当前 GenAI evaluation datasets 与 CI regression testing 文档、OpenAI evaluation best practices/datasets 和官方弃用页、OpenTelemetry GenAI evaluation event 草案。正文把任务创建、稳定环境、合理 grader、trace 检查和业务成本映射作为工程做法；将平台文档作为可变实现示例，将 OpenTelemetry 标为 Development；不把小规模样例数、产品 API、合成阈值写成行业标准。

## 已完成的正文调整

- 在公式和抽象记录前先展示合成的错年份引用记录，再归纳一次评估应保存的对象；总体分数和切片公式改为在具体版本差异与分母问题之后出现。
- 为任务契约补上企业知识助手的填写示例；补充 benchmark、golden set、regression suite 的区别和真实失败进入回归集的条件。
- 用错年份回答做 judge 校准示例；为离线/线上比较补上实验卡；为失败分析补上每次只改变一个条件的复测表，并限制可作出的因果结论。
- Eval Platform 部分新增 sample、run、attempt、trace、score、report 和 decision 的贯通样例，说明版本血缘、重复投递和外部副作用边界；将模型状态拆成输入校验、执行、评分和结果成熟四个维度。
- 完整性 Demo 代码前新增预期结果表，解释评估计划缺项和成本门禁怎样共同触发 hold。示例分数、权重与阈值均标为教学合成值。
- OpenAI Evals 产品时间表更新为 2026-11-26 核验的官方公开状态；补入 Anthropic 的 Agent eval 团队实践，并保留来源类型、版本变化和外推限制。

## 验收与遗留项

- 章节标题与 HEAD 对比：58 个标题文本、层级和顺序完全一致。
- Markdown 静态扫描：18 个围栏全部闭合，其中 math 4 个、Mermaid 1 个、Python 1 个；行内数学美元符号 26 个、成对；28 条 Markdown 链接中 11 条为本地链接，均存在。
- git diff --check：对正文、research 证据记录和本 progress 记录通过。
- Demo 数值人工复核：计划覆盖率 23/27≈0.852，加权分 4.626/5.7≈0.812，盲评偏好率 8/12≈0.667；门槛判断和 hold 动作一致。
- Demo Python 未运行；本轮未运行测试套件。
- python3 scripts/build_pdfs.py --dry-run --book book-07-evaluation-experiments 未完成，环境缺少 Pandoc。GitHub 与 PDF 上 math/Mermaid 的实际渲染均未验收；不得标记为已渲染通过。
- 第七册第十二章未找到独立 02a 章节契约文件；正文标题、职责和顺序未改变，范围依据为本册简介、目录及现行章节结构。
- 下一步直接检查第七册第十三章并持续推进第七册后续章节，再按既定目标推进第八至第二十四册。
