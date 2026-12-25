# 第20册第18章精修记录

日期：2026-12-07  
文件：book-20-agent-harness-runtime/chapters/18-context-folding上下文折叠.md

## 修改内容

- 直接重写原章节正文，保留上下文折叠主题，并从长任务输入过长的实际问题开始讲。
- 用 task-42 的用户限制、版本绑定 CI 结果和回执未知的审查动作贯穿材料分类、摘要、验证与恢复；把上下文、会话历史、checkpoint、Trace、工作区和 Artifact 用日常语言区分。
- 将原来的多层分类和较长研究结果压缩为新手可执行的交接步骤、四种材料处理方式、输入预算算例、交接摘要、恢复查询清单和面试回答模板。
- 复核 Anthropic Messages API 压缩、OpenAI Agents SDK session 与 token counting 的当前文档；更新研究边界。证据与当前支持范围见 research/book-20-agent-harness-runtime/book20-ch18-context-folding-evidence-2026-12-07.md。

## 静态检查与边界

- 检查章节标题编号、摘要代码围栏、相对链接和公式源文本；第 18 章原有 18.1–18.14 主体锚点保留，并增加资料与证据边界。
- git diff --check：通过。
- 预算公式的 Markdown 数学源文本已检查；本机缺少 Pandoc，PDF 构建预检未通过，因此公式的 PDF 渲染、断行和字体未验证。
- 未运行测试、SDK 或真实 Provider API；task-42 为教学例子。
