# 第20册第17章精修记录

日期：2026-12-07  
文件：`book-20-agent-harness-runtime/chapters/17-long-running-agent与checkpoint.md`

## 修改内容

- 直接替换原章节正文，保留 17.1–17.12 的章节锚点和“长任务中断后恢复”核心范围。
- 用一次代码升级、CI 结果和创建代码审查回执丢失的教学任务贯穿全章，先讲具体故障，再逐步解释 checkpoint、待办记录、幂等、unknown、worker 接管和版本漂移。
- 将恢复状态、真实工作区/远端事实、模型对话和 Trace 分开解释；加入可查询与不可安全重试的恢复步骤、故障注入检查表及面试回答结构。
- 复核并刷新 Temporal、LangGraph、AWS、DynamoDB、RFC、MIT 课程资料和两篇预印本的适用边界；新增研究证据见 `research/book-20-agent-harness-runtime/book20-ch17-long-running-checkpoint-recovery-2026-12-07.md`。

## 静态检查与边界

- 检查章标题、17.1–17.12 编号、Markdown 链接和公式源文本；修复 RFC 9110 链接标记。
- `git diff --check`：通过。
- 公式 `$100{,}000-72{,}000=28{,}000$` 的 Markdown 数学源语法保留并检查；本机缺少 Pandoc，PDF 构建预检失败，因此未验证公式渲染、断行和字体效果。
- 未运行测试或章节示例；章节为教学设计，不代表仓库 Runtime 实现。
