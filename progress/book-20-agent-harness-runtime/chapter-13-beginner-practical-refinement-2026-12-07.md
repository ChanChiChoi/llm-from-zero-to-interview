# 第二十册第13章精修记录（2026-12-07）

## 目标

贯彻本轮全书精修核心：主要面向小白读者，讲法平铺直叙、偏工程实战，帮助读者形成能与企业资深项目工程师面试官讨论的能力。第13章保留章节主题和结构，用一项真实感较强的认证修复任务贯穿产品比较。

## 本次修改

- 直接重写 `book-20-agent-harness-runtime/chapters/13-codex与主流coding-agent对比.md`，保留原有 0、13.1—13.22 编号和顺序。
- 统一教学任务：缺失 bearer token 时接口误返 HTTP `200`，目标改为 `401)、补回归测试、保留有效 token 行为且不执行 `git push`。
- 将比较内容改写为入口、执行位置、权限、改动、验证和交接的实际检查步骤；减少术语罗列和重复表格。
- 按 2026-12-07 的官方资料更新 Codex 环境选择、Claude Code 执行环境、OpenCode v2.4.5、SWE-agent/mini-SWE-agent 生命周期、OpenHands Canvas/backend，以及 Cursor 到 Grok Build 的产品名称变化。
- 增加 SWE-bench Verified 官方后续审计背景，避免把旧 benchmark 分数当成通用产品排名。
- 未运行任何被比较产品或 benchmark；未修改书册导航或 PDF。

## 新增证据记录

- [产品公开合同和证据边界](../../research/book-20-agent-harness-runtime/coding-agent-product-comparison-evidence-2026-12-07.md)

该记录只整理新核验的公开事实、来源和限制，不保存章节修改历史。

## 静态验收

- `git diff --check`：通过（首次检查发现文件末尾额外空行，已修复）。
- Markdown 静态检查：代码围栏成对；本章和证据记录中的本地链接均存在。
- 未运行自动化测试或构建 PDF。

## 后续

继续精修第14章 MCP、A2A 与 Harness 集成，再继续本册后续章节和后面的书册；持续按小白可理解、工程实践优先、面试能讲清楚的目标推进。此任务不读取旧 progress 记录；下一章根据当前章节正文、书册目录契约和写作规范处理。
