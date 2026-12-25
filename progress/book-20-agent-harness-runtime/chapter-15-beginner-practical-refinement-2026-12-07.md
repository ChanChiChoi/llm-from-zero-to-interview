# 第20册第15章精修记录

日期：2026-12-07  
文件：book-20-agent-harness-runtime/chapters/15-agent-harness系统设计.md

## 修改内容

- 在原章节文件中直接重写正文，保留 15.1–15.16 的章节顺序和系统设计范围。
- 以“登录接口把无效会话当成服务器错误”的教学任务贯穿需求契约、架构边界、执行、验收、恢复、部署和面试回答。
- 调整讲解顺序，先说用户问题和成功证据，再介绍 Runtime、权限、工作区、状态对象等术语。
- 将 Session、Task、Run、Workspace、Artifact 等概念放入任务流程中解释；保留幂等、未知副作用、独立验收等实战边界。
- 容量估算先说明单位和具体场景，再展示平均工作槽位的换算；不把示例数值写成推荐配置。
- 对当前平台文档和框架行为重新检索，记录在 research/book-20-agent-harness-runtime/book20-ch15-agent-harness-system-design-evidence-2026-12-07.md。

## 静态检查

- git diff --check：通过。
- Markdown 围栏、章节标题顺序及本章相对链接：通过。
- 未运行测试、Agent SDK、集成或 PDF 构建。
