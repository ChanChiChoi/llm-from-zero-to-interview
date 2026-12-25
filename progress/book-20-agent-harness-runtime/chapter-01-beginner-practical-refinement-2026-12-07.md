# 第二十册第一章精修记录

- 章节：`chapters/01-harness总览.md`
- 处理方式：保留章节中心和已有标题结构，围绕 Coding Agent 修复未登录请求的教学任务补充解释。
- 主要调整：明确任务验收约定；把首轮测试仍返回 200 后的定位步骤写成沿测试 URL 查路由和实际认证入口；首次使用时解释 trace、span、handoff、provider、schema、artifact、标准输出/错误输出等词；把固定工作流与动态 Agent 的选择落实到本章任务，并说明延迟、费用、可预测性和排错成本的取舍；扩写 Harness 面试回答，使其围绕目标、权限、执行结果和验收证据展开；为 checkpoint 和幂等键补充读者可理解的解释。
- 研究：当前 SDK 行为和安全边界的公开证据记录于 `research/book-20-agent-harness-runtime/book20-ch01-harness-current-evidence-2026-12-07.md`。对厂商 SDK 的说明限定为具体实现；Anthropic 2024 文章只用作架构取舍参考，并保留网页关于工具生态已变化的提示。
- 静态检查：`git diff --check` 通过；章节标题层级、代码围栏、显示公式定界符、Markdown 表格、本地链接和空白静态检查通过。未运行测试套件。
- 构建与 PDF：本次未改构建配置，也未执行 PDF 构建；章节内公式/图表的 PDF 排版效果未核验。
