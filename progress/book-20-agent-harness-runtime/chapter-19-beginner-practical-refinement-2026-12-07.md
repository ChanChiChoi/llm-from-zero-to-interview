# 第20册第19章精修记录

日期：2026-12-07  
文件：book-20-agent-harness-runtime/chapters/19-harness-aware-evaluation.md

## 修改内容

- 在原章节文件中重写正文，保留 Harness-Aware Evaluation 的核心范围：比较完整配置、检查模型与 harness 配对、区分交付和过程限制、使用 Trace 定位、分别报告质量/成本/泛化。
- 以登录重定向修复任务串联任务定义、干净初态、harness 变更、约束验收和面试回答；用日常语言解释 task、trial、trajectory、outcome，避免一开始进入模型分解公式和论文数字。
- 将统计方法落到操作流程：先确定比较问题，再固定条件、交叉比较、按任务类型拆结果、留出新题、核实轨迹证据；保留小型教学数字并明确它们不是实验结果。
- 更新并限制引用研究结果的适用范围；研究卡和版本边界见 research/book-20-agent-harness-runtime/book20-ch19-practical-harness-evaluation-evidence-2026-12-07.md。

## 静态检查与边界

- 检查章节编号、表格结构、相对链接和文内来源链接。
- git diff --check：通过。
- 未运行 Agent、benchmark、测试或 PDF 构建；本章不含数学公式，版面仍未作 PDF 验证。
