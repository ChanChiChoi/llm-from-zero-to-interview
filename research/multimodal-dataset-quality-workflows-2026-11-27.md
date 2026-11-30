# 多模态数据质量工作流实践证据（2026-11-27）

## 研究问题与范围

- 问题：如何把“这段语音/视频数据能不能用于目标任务”拆成可追踪的检查、依赖、人工复核和下游验收，避免一开始把章节讲成指标与公式清单。
- 检索日期：2026-11-27。检索 ACL Anthology、arXiv、课程/工程资料；搜索词包括 `speech dataset data quality verification workflow`, `multimodal data pipeline beginner`, `audio video alignment data quality`。
- 本记录只保存新知识事实和来源边界。教学顺序是本项目的编辑决定，记于相应 `progress/` 记录。

## SpeechQM-Agent

- **来源/版本：** Rishabh Kumar 等，《Rolling Out Data Quality Overnight, without losing the plot: A Multi-Agent System for Speech Data Quality Management》，Findings of ACL 2026，ACL Anthology `2026.findings-acl.2062`，v2，2026-07。阅读范围：正式论文摘要、引言及 Figure 1、方法 §2、结果 §5、限制章节；[Anthology 页面](https://aclanthology.org/2026.findings-acl.2062/)、[PDF](https://aclanthology.org/2026.findings-acl.2062.pdf)。
- **来源支持：** 系统把自然语言请求分解成原子检查，构造带依赖的执行图，调用或获取相应工具，监控中间产物/失败并生成结构化报告。示例链条包括采样率检查、损坏检测、转录和从转录进行领域分类；转录必须先于领域分类。论文把确定性检查（如格式、采样率、损坏）与语义检查（如语言、领域、转录合理性）分开，并允许用户按目标配置 profile/阈值。失败或低置信中间结果会触发重试、换工具或人工检查。
- **作者报告的结果及口径：** 论文称 24 个数据质量管理任务覆盖音频/元数据和文本内容；在作者的评估配置中，系统与专家验证约有 80–90% 一致度，成本与时间低于完整人工质检的 20%。同一研究报告：匹配小时数和训练配置下，Bhashini 随机子集的 ASR WER 为 12.9，SpeechQM-Agent 筛选子集为 9.8；这是作者特定语料与模型实验，不是所有质量流程的通用收益。真实供应商审计披露其 12,000 小时多供应商语料中当前已验证 6,000 小时，其中 1,950 小时标记为问题项；不能把已验证的 6,000 小时比例说成全部语料结论。
- **证据边界：** 正式会议论文，结果是 source-backed，不代表本地复现。论文局限指出系统依赖规划模型，小模型在其低资源语种场景下表现差；当前评估聚焦 audio-transcript，尚未覆盖更广泛的多模态对话/语音翻译，也不识别大语料中的口音/方言不均衡；大规模运行仍需要优化。阈值和采样率目标依 ASR、TTS 或电话语料用途而变，论文给出的示例配置不能作为跨任务标准。本章只借其“需求→依赖检查→结构化报告→人工/下游验证”的工作方法，不把它称为通用多模态系统。

## 面向实践学习者的组织样本

- **来源：** DeepLearning.AI，Gilberto Hernandez（Snowflake）《Building Multimodal Data Pipelines》，课程页面：[课程介绍与目录](https://www.deeplearning.ai/alpha/short-courses/building-multimodal-data-pipelines/)；检索于 2026-11-27。阅读课程目标、受众前置和七课目录。
- **可观察的组织方式：** 课程沿转录/OCR/语义检索、视频处理与带时间戳场景描述、再到音频/幻灯片/视频联合检索逐步扩展；内容围绕可查询的数据管线，而不是先列数学指标。
- **边界：** 课程页面只证明其公开教学大纲如此安排，不证明该安排的学习效果，也不支持生产系统的性能或可靠性结论。它仅作为实践型课程组织参照。

## 正文采用范围

- 纳入第九章 §17 的质检依赖示例与自动/人工核验分层。确切性能数字仅作为来源条件内的单项研究报告，重点说明质检系统仍需独立抽样和目标任务验证。
- 不引入 SpeechQM-Agent 的内部模型/Agent 架构细节，不迁移论文中特定采样率、阈值或 ASR 收益作为通用建议；也不把课程页面的目录当成学习效果证据。
