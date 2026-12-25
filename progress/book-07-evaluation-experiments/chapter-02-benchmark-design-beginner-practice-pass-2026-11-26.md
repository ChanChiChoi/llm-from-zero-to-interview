# 第七册第二章：Benchmark 设计精修记录

日期：2026-11-26

## 本轮范围与判断

完整阅读了第二章正文、第七册简介与目录，并按当前写作规范 02 的锚点要求检查讲解路径。章节中心仍是把业务目标变成可执行、可复核、能支持发布判断的 benchmark；本轮保留中心和章节层级，直接在 `chapters/02-benchmark设计.md` 精修。原文已有企业退款问答贯穿案例、任务契约、样本记录、指标算例、运行清单、错误排查表和端到端设计；这些内容已经偏实战，保留其有效路径，没有为了变动而重写已清楚的段落。

## 正文调整

- 用“上线问题 → 任务契约 → 样本 → 采样 → 判分与指标 → 协议 → 回归决策”的流程锚点串联章节，并补齐 benchmark、RAG、测量对象、Agent、评分标准、gold、schema、数据血缘、token、prompt、holdout、IRT、沙箱、LLM judge、分词器、bootstrap、模型卡、harness 和 runner 的首次解释。
- 在样本 JSON 后解释字段组的工程用途，并说明开发集、验证集、最终保留集如何分工；提醒示例样本数不是通用最低门槛。
- 把 IRT 描述收束为可选的跨模型/题目校准工具，先引导读者检查逐题和业务切片，保留模拟研究边界。
- 将 LLM judge 校准改成可执行步骤：人工双标、领域仲裁、分维度和切片比较、修 rubric 或保留人工复核。
- 把知识库完整设计的指标清单改为“信号—回答的问题—优先排查处”表，使检索、引用、权限、任务完成、延迟和成本能对应到排障动作。
- 解释示例代码里的 `similarity` 是上游生成的分数，示例程序只做阈值标记，不做相似度计算，也不能证明发生污染。
- 在延伸阅读中补入 OpenAI 与 Anthropic 的工程实践指南，作为任务化评测和多轮 Agent 评测的实践参考；来源性质和适用边界已写入 research 记录。

## 研究证据

本轮联网复核 GPQA 原论文的主集与 Diamond 筛选条件、IFEval strict/loose 计分边界、LiveBench 官网最新公开快照、榜单协议扰动研究、IRT 模拟研究，以及 OpenAI 托管 Evals 时间表。另读 OpenAI Evaluation best practices 与 Anthropic Agent evals 实践指南，来源阅读范围和结论边界记录在 `research/book-07-evaluation-experiments/book07-benchmark-design-evidence-2026-11-26.md`。

## 静态检查与边界

- `git diff --check` 针对第一章、第二章及研究记录通过。
- 第二章 fenced block 标记共 18 行，为成对数量；章节内相对链接指向现存的第三章和 research 文件。
- 未运行代码、测试、PDF 构建或读者试读。示例代码仍标明静态审阅。
- 顺手把第一章“model ID / revision”改成“模型 ID、精确版本号（revision）”，与上一章已核对的 runner 定义一致。

## 后续

继续逐章阅读并精修第七册第三章；本记录只交代本轮改动，不作为跳过任何后续章节或书册的依据。
