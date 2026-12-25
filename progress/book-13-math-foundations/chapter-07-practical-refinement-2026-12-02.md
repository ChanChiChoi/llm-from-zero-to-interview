# 第七章《贝叶斯与不确定性》精修记录（2026-12-02）

## 本章契约

本章帮助读者判断模型的信号是否能支持行动：先区分 token、命题和端到端任务概率，再结合证据、校准、风险与动作成本决定回答、验证、澄清、转人工或弃答。完整系统评估设计仍由第七册承担。

## 精修方向与内容

- 保留章节中心、标题和知识范围，直接在原章节文件内修改。
- 在开篇给出合同助手从“可检验命题—证据更新—校准判断—成本动作”的排查路线，明确概率输入须有数据来源，不能把模型自报信心当成证据。
- 将贝叶斯更新、语言模型目标、MLE/MAP、token 概率、熵、自洽性、校准、Beta 后验、claim 级支持、RAG 召回、验证器、覆盖率/风险、动作选择和 conformal 的公式前置问题改为具体合同问答场景；不删除数学表达和定义域说明。
- 增加代码跟读路径、错误成本小例子和资深工程师面试演练；保留章内原有事故分析及实验结果，不运行示例代码。
- 将语义校准引用更新为 ICLR 2026 官方 proceedings 页面；核对 Tao 预印本、ACL 2026 TRIVIA+、Nature 2026 计分激励和 conformal abstention v1 的证据边界。研究事实与来源版本见 `research/book-13-math-foundations/bayesian-uncertainty-engineering-evidence-2026-12-02.md`。

## 涉及文件

- `book-13-math-foundations/chapters/07-贝叶斯与不确定性.md`
- `research/book-13-math-foundations/bayesian-uncertainty-engineering-evidence-2026-12-02.md`

## 静态检查记录

- 对章节、研究记录和本记录执行 `git diff --check`。
- 检查 Markdown 代码围栏、相对链接目标、章节标题和尾随空格。
- 不运行章内 Python 示例，不运行测试或构建。
