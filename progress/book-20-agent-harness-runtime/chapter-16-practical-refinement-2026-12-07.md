# 第20册第16章精修记录

日期：2026-12-07  
文件：book-20-agent-harness-runtime/chapters/16-harness实战坑与面试题.md

## 修改内容

- 完整复读本章，保留 16.1–16.10 的教学顺序和并发编辑故障主线。
- 解释 URL 查询参数被直接拼接时如何拆错，以及目标地址校验为何要与参数编码分开。
- 新增带版本前置条件的文件写入做法，并将它转成回归：版本未变则写入；版本变化则拒绝、重读和合并。
- 更新 Agents Python SDK guardrail 的当前范围，明确内置 ShellTool/ApplyPatchTool 不受 FunctionTool guardrail 管线自动保护。
- 更新 Trace 延迟导出、失败批次、ADK 日志、模型调用 timeout、错误遥测与环境模拟等说明，并补齐术语解释。
- 本轮检索证据和未验证边界见 research/book-20-agent-harness-runtime/book20-ch16-harness-failure-diagnostics-2026-12-07.md。

## 静态检查

- git diff --check：通过。
- Markdown 围栏、章节标题、相对链接：已检查。
- 未运行测试、Agent SDK、云端服务或 PDF 构建。
