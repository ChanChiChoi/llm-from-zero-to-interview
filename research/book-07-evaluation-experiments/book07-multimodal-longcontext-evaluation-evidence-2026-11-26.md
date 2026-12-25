# 多模态与长上下文评估：方法与基准证据

检索日期：2026-11-26；补充核验日期：2026-11-27、2026-11-30。本记录保留本章使用的来源事实和证据边界；章节内容调整与交接写入 progress/。

## 评分协议与方法口径

### VQA v2 多标注答案软分数

- **来源：** GT-Vision-Lab，[VQA 官方评测代码 vqaEval.py](https://github.com/GT-Vision-Lab/VQA/blob/master/PythonEvaluationTools/vqaEvaluation/vqaEval.py)，2026-11-30 复核 master 分支。
- **来源支持：** 评估器逐一留出参考答案，在其余参考答案中计算匹配数，按 min(1, matching_count / 3) 计分，再对留出答案求平均；答案还会经过该实现中的标点、数字/冠词和缩写处理。
- **证据等级：** source-backed（benchmark 官方公开代码）。
- **边界：** GitHub 链接指向可变 master 分支，复现时应记录提交 hash。该答案归一化和多标注员合同只适用于对应 VQA 数据和评测器，不能推广到所有 VQA 或业务字段。

### DocVQA 的 ANLS

- **来源：** Google Research [Pix2Struct metrics.py](https://github.com/google-research/pix2struct/blob/main/pix2struct/metrics.py)，2026-11-30 复核 main 分支；查看 `anls_metric` 与聚合代码。
- **来源支持：** 公开实现先计算编辑距离除以两字符串较长者的字符数；DocVQA 阈值为 0.5；低于阈值时得分为 1 - normalized_ld，否则为 0；多参考答案取最高分并在样本间聚合。实现注释指出未发现官方评测脚本，因此正文称其为“公开实现”，不将其描述为唯一官方口径。
- **证据等级：** source-backed（公开评测代码）。
- **边界：** 代码分支可变，字母大小写、空格、答案集聚合等行为应以固定 revision 的完整 evaluator 为准。ANLS 是答案字符串评分，不直接判定输出中的解释是否忠实，也不保证分数能代表任意字段抽取任务。

### 提示后缀与答案格式对 DocVQA 分数的影响

- **来源：** Srinivas Harish, “Most of a Document-VQA Score Is Answer Formatting,” [ACL Anthology, DocInsights 2026](https://aclanthology.org/2026.docinsights-1.6/)，2026-10 发表，2026-11-30 复核页面与摘要。
- **来源支持：** 论文摘要报告，在作者指定的 Qwen2.5-VL-3B 与 harness 实验中，仅移除简短作答提示后缀，DocVQA ANLS 从 94.2 变为 7.5；论文还比较后缀、答案后处理及其它评分器，并报告 hosted-model 子集上的差异。
- **证据等级：** source-backed（同行评审 workshop 论文和特定实验）。
- **边界：** 结果绑定论文的数据子集、模型、提示、解析和评分代码。它证明答案格式可能显著改变该评估协议的分数，不证明所有 DocVQA 结果无效，也不表示替代评分器适用于所有文档任务。

### ASR 的 WER

- **来源：** NIST，[OpenASR20 Evaluation Plan v1.5](https://www.nist.gov/system/files/documents/2021/08/03/OpenASR20_EvalPlan_v1_5.pdf)，2026-11-30 复核。
- **来源支持：** WER 将替换、删除和插入的词数相加，再除以人工参考稿的总词数；该评测方案也说明使用 SCTK/sclite 评分。
- **证据等级：** source-backed（NIST 评测协议）。
- **边界：** 参考词数、分词、文本规范化、对齐和可选删除标注会影响计数。中文 CER/WER 或业务关键实体需要明确自己的切分和规范化方式。

### CER 的字符口径

- **来源：** TorchMetrics 1.9.0，[Char Error Rate 文档](https://lightning.ai/docs/torchmetrics/stable/text/char_error_rate.html)，2026-11-30 复核 stable 文档。
- **来源支持：** 文档将 CER 定义为字符级替换、删除、插入数量之和除以参考字符数，并说明参考字符数由替换、删除和正确字符组成。
- **证据等级：** source-backed（公开指标实现文档）。
- **边界：** 文档用于核对常见 CER 口径，不规定 OCR 或中文业务的文本规范化、字符单位和关键字段验收规则。

## 图像与视频定位指标

### 区域 IoU 的定义与讲解例子

- **来源：** Google for Developers，[Machine Learning Glossary: intersection over union](https://developers.google.com/machine-learning/glossary)，2026-11-30 复核；COCO，[Detection Evaluation](https://cocodataset.github.io/dataset/detection-eval.htm) 与[官方评估代码](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)。
- **来源支持：** Google 词汇表将 IoU 定义为两个集合交集与并集的比值，并用预测框和参考框重叠面积作图示例；COCO 将 IoU 用于检测框/分割区域的评估，并在公开评估协议中按多个 IoU 阈值汇总 AP。
- **证据等级：** source-backed（官方教学资料与 benchmark 评估说明/代码）。
- **边界：** $10\times10$ 像素、横移 5 像素的算例是解释交并关系的教学设定，不是数据集实验结果；COCO 的 AP 阈值不是任意企业任务必须采用的阈值。

### 时间区间 tIoU 与阈值

- **来源：** ActivityNet，[官方检测评估代码](https://github.com/activitynet/ActivityNet/blob/master/Evaluation/eval_detection.py)，2026-11-30 复核 master；Google for Developers，[Machine Learning Glossary](https://developers.google.com/machine-learning/glossary) 对 IoU 的教学解释。
- **来源支持：** ActivityNet 评估代码把预测片段和参考片段作为时间区间处理，并通过一组 temporal IoU thresholds 计算检测 AP；代码默认阈值为 0.50 至 0.95。
- **证据等级：** source-backed（benchmark 官方评估代码）。
- **边界：** threshold 列表属于 ActivityNet 的任务协议，不是所有视频定位任务的统一成功线。正文中的 $[10,20]$ 秒与 $[15,25]$ 秒是教学算例；区间端点和成功阈值需要在目标评估协议中固定。

## 代表性 benchmark 的任务范围

### 图像、文档、图表、音频和视频

- **ChartQA：** [原始论文](https://arxiv.org/abs/2203.10244)说明数据包括人工问题和根据人工图表摘要生成的问题，涵盖图表视觉、逻辑和算术问题。证据仅说明该 benchmark 的题型设计，不代表所有业务图表。
- **MMMU：** [原始论文](https://arxiv.org/abs/2311.16502)介绍跨六大学科的多模态专业问题，包含不同类型图像材料。它适合检验知识密集的多模态题，不等于企业任务验收。
- **AudioBench：** [原始论文](https://arxiv.org/abs/2406.16020)覆盖 8 类任务和 26 个数据集，包括语音理解、音景理解和副语言理解。结论限于论文数据和模型。
- **Video-MME：** [CVPR 2025 论文](https://arxiv.org/abs/2405.21075)报告 900 个视频、约 254 小时及 2,700 个问答，视频长度从 11 秒至 1 小时，并将字幕/音频设置纳入评估。采帧和模型输入协议会影响结果。
- **MLVU：** [原始论文](https://arxiv.org/abs/2406.04264)面向多任务长视频理解，覆盖多种视频类型和时长。其题目分布不代表目标业务场景。
- **LVOmniBench：** [原始论文](https://arxiv.org/abs/2603.19217)介绍 275 段 10–90 分钟视频与 1,014 个问答，聚焦长时音视频跨模态理解、长期记忆、时间定位和细粒度理解。作者报告的模型比较绑定其数据、模型和采样设置。
- **LongShOTBench v2：** [arXiv v2](https://arxiv.org/abs/2512.16978v2)介绍长视频上的意图驱动开放题、单轮/多轮对话、多模态推理和工具使用，并以分项 rubric 支持诊断。评测器与数据分布会影响模型分数；不能把单一汇总结果当作通用排名。
- **MMLongBench-Doc：** [原始论文](https://arxiv.org/abs/2407.01523)报告 1,062 个专家标注问题，建立在 130 份长 PDF 上；问题可依赖文本、图像、图表、表格和版面线索，33.2% 需要跨页证据。论文任务和企业文档的版式、来源及标注不同。

### 长上下文任务

- **Lost in the Middle：** [原始论文](https://arxiv.org/abs/2307.03172)在多文档问答和 key-value retrieval 任务中研究相关信息位置变化，并报告中间位置可能导致表现下降。结论绑定作者的任务、模型和上下文设置。
- **RULER v3：** [原始论文](https://arxiv.org/abs/2404.06654v3)扩展 vanilla NIAH，使用可配置长度和复杂度，并加入多种 needle、变量跟踪和聚合任务。论文报告仅靠 vanilla NIAH 不能证明模型能维持其它长上下文任务表现。
- **NoLiMa v3：** [原始论文](https://arxiv.org/abs/2502.05167v3)降低问题与目标事实的词面重合，以诊断通过直接字符串线索完成检索的捷径。它仍主要是受控检索测试，不是通用长文理解评估。
- **LongBench v2：** [原始论文](https://arxiv.org/abs/2412.15204)介绍 503 道选择题、6 类长上下文任务，包括单/多文档问答、长对话、代码库和结构化数据理解；摘要报告上下文从 8K 到 2M words。分数绑定其题目、样本及选择题协议。
- **LongBench Pro v1：** [原始论文](https://arxiv.org/abs/2601.02872v1)介绍 1,500 条中英文自然长上下文样本，涵盖 11 个主任务、25 个次任务，输入长度 8K–256K tokens，并以任务、长度和难度切片。论文构造与评估设定限制外推到未覆盖的企业语料。
- **位置与长上下文评测：** Zhang et al., [Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks](https://arxiv.org/abs/2605.23170)，arXiv v1，2026-05-22。摘要报告作者审查了 11 个长上下文 benchmark，没有发现一个同时控制推理任务位置、背景材料和上下文长度；受控实验在特定模型与任务上观察到末尾到中间位置移动后的下降。
- **证据边界：** 该结果是预印本作者的 benchmark 审查和特定模型/任务实验，不是对所有榜单、模型或企业数据的独立全量审计。章节据此建议显式交叉控制三个因素，不把论文中的降幅外推成通用退化比例。
