# 第1章 Safety 与 Alignment 总览：小白实战讲解复核（2026-11-27）

## 本轮处理

- 直接修改 `book-08-ai-safety-alignment/chapters/01-safety与alignment总览.md`，保留总览章主题和主要结构。
- 将“从行为目标到可测指标”改为先看企业知识助手的 8 条教学样本，再说明漏拒、拒答准确率、误拒和安全替代质量的分母与结果；保留公式，但放到读者已看到的具体计数之后。
- 将 HHH 加权式移到未提供合同的问答案例之后，并明确它只是分析辅助，不能替代授权、隐私或发布门槛。
- 增加对抗成功率、工具越权率和严重度加权风险的手算例子；保留按样本、策略版本和证据来源追溯的工程要求。
- 将学习目标改成能沿“任务与后果—风险—控制—证据—发布边界”解释安全方案，并增加项目评审/面试练习。
- 更新 Model Spec、NIST、Anthropic 和 Google DeepMind 官方资料的复核日期；研究来源和版本边界写入 `research/跨册专题/训练与优化/safety-alignment-overview-2026-11-03.md`。

## 依据与取舍

- 按写作规范 02 的知识锚点，用一个安全回归样本集串起行为目标、指标和部署决策；本轮只调整讲解顺序和锚点，不更改本章中心。
- 2026-11-27 浏览官方来源确认 Model Spec 最新公开变更记录仍为 v2026.10.29、NIST AI RMF 1.0 仍在修订、Anthropic RSP 仍列 v3.4、Google DeepMind 框架仍列 v3.1。规范页面说明发布者期望或流程，不作为系统已安全的实测证明。
- 研究来源：
  - https://model-spec.openai.com/2026-10-29.html
  - https://github.com/openai/model_spec/blob/main/CHANGELOG.md
  - https://www.nist.gov/itl/ai-risk-management-framework
  - https://genai.owasp.org/resource/agent-control-standard-acs/
  - https://www.anthropic.com/responsible-scaling-policy
  - https://deepmind.google/frontier-safety/

## 检查

- `git diff --check`：通过。
- 本章和研究记录：代码围栏与本地 Markdown 链接静态检查通过；本轮未发现失配围栏或断开的本地链接。
- 未运行章节代码或自动化测试。代码与公式渲染未在目标 PDF 平台确认；此前 PDF dry-run 因环境缺少 `pandoc` 未能启动。

## 后续

- 继续精修第2章及第八册后续章节，再推进第九册及以后；不以旧 progress 记录决定跳章。
- 保持初学者先能跟住一个任务，再掌握风险分类、验证证据、运行时控制和发布取舍的讲解顺序。
