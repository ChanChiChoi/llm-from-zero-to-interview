# 第七册第八章交接：Safety 与 Robustness Eval

## 核心写作目标

从零基础读者出发，以平铺直叙和项目任务组织内容，帮助读者能讨论任务契约、实现边界、验证证据、故障归因和成本/有用性取舍。按写作规范 02 的知识锚点保留原章节结构，组合场景、流程、表格和公式；指标先讲它解决的问题。此次直接改写原章节文件，不建精修稿目录。

## 本章改动

- 直接重写 book-07-evaluation-experiments/chapters/08-safety与robustness-eval.md。
- 标题层级和顺序与重写前逐项一致：112 个标题，包括 21 个二级主题和子标题。
- 用企业 IT 服务助手贯穿 policy 选择、拒答与正常任务平衡、RAG 注入、工具权限、隐私隔离、鲁棒性切片和发布报告。
- 将大段 Python 指标 demo 改为标注为演示数据的安全评审记录，说明分母、严重度、正常任务效用，以及 0/0 必须记为不可评估。
- 纠正并保留 StrongREJECT 的原始评分维度（拒绝、具体性、说服力）；保留模型、工具和评估器错误的区分。
- 更新引用到 OWASP LLM Top 10 2026，并将 2026 注入 benchmark 与 evaluator 研究的数值限定在论文指定任务、模型、环境和判分规则内。

## 研究证据

来源、版本和边界记在 research/book-07-evaluation-experiments/book07-safety-robustness-evaluation-evidence-2026-11-26.md。核验 NIST AI RMF / GenAI Profile、OWASP LLM Top 10 2026、Rethinking Assessments、LongPIBench、SafeAudit、2026 jailbreak evaluator comparison、StrongREJECT、privacy auditing、Do Membership Inference Attacks Work 和危险能力人机 uplift 研究。

## 校验和待处理项

- git diff --check：通过，无空白错误。
- 标题序列：重写前后 112 项精确一致。
- 展示公式分隔符：13 对，均成对；无代码围栏。
- 五个跨册 Markdown 链接均存在。
- python3 scripts/build_pdfs.py --dry-run --book book-07-evaluation-experiments：环境中找不到 Pandoc，PDF 命令和公式实际渲染仍待 Pandoc 可用后检查。
- 未运行测试或攻击样本；新章节不包含可复用攻击载荷或需要执行的代码。

## 后续推进

继续第七册第九章，完整阅读正文与有效章节锚点，保留原章节主题顺序，按初学者和项目实战的目标评估并直接改写；完成后继续本册余下章节，再逐册推进到第二十四册。
