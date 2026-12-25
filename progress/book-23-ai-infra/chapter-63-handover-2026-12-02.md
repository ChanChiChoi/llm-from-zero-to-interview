# Book23 第63章交接：Reasoning/Agent 单位成本

日期：2026-12-02

## 本次完成

- 重写 book-23-ai-infra/chapters/63-reasoning-agent-unit-cost.md，将原稿重复的成本公式、例子、预算状态机和路由段落收束为14节。
- 新建章节契约 写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/63-reasoning-agent-unit-cost.md，与正文的14个编号标题对应。
- 新增研究记录 research/book-23-ai-infra/book23-reasoning-agent-unit-cost-2026-12-02.md。
- 新口径以固定任务 cohort 为分子/分母边界：所有尝试的已发生归属成本除以通过业务及安全验收的唯一 task 数。零成功 cohort 报告无定义；实际直接成本、共享成本分摊和潜在业务风险分别说明。
- 内容链接到第48章成本治理、第61章容量规划、第62章 KV/state、第33章重试降级与第22册工具超时/幂等章节。未查看此前 progress/ 记录，也未查看或构建 PDF。

## 研究来源与证据边界

- FinOps Foundation Unit Economics 和 FinOps for AI Overview：资源效率单位与业务结果单位。
- OpenAI Reasoning/Token Counting 官方文档：特定 API 的 reasoning/output usage 字段边界。
- TheAgentCompany（NeurIPS 2025）：可执行检查点和任务完成度的研究方法。
- When Is Smaller Greener?（2026 预印本）：按成功任务评估成本/能源/时间的研究框架；pilot 范围有限。
- 未采用供应商价格；示例数值为任意成本单位，未复现研究或生产基准。

## 校核记录

- 正文与契约的编号标题一一对应（63.1–63.14）。
- 已检查正文/契约编号标题一一对应、本章所有相对 Markdown 链接目标存在、数学定界符成对；正文无代码围栏。git diff --check 通过。不运行 PDF 构建；公式排版未通过目标渲染器预览。
- 本交接只记录第63章本次变更，不代表第23册已全册完成。下一步应按用户要求继续完成第23册全部配套指南、导航、章节契约目录和全册最终核查；在该工作全部结束前不得开始第24册。
