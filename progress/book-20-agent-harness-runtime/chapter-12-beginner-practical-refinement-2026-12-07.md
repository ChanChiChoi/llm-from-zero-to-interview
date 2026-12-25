# 第 20 册第 12 章精修记录

日期：2026-12-07  
目标：围绕“沿一项修复任务追踪 OpenCode V2 的配置、工具授权、状态证据与宿主隔离边界”，把讲解改成小白能跟随、工程师能用于面试讨论的实战解释。  
工作方式：中心思想不变重写；本次没有读取既有 progress 记录。

## 完成内容

- 直接修改 [第 12 章正文](../../book-20-agent-harness-runtime/chapters/12-opencode架构分析.md)，保留原有编号标题和章节顺序。
- 全章统一使用“未登录请求误返 200、目标应为 401”的认证修复任务，把配置、项目指令、Agent、工具、权限、组织策略、宿主执行、Session、Snapshot、Compaction 和验收串成一条可追踪路径。
- 将流程图与阶段证据表组合使用，解释模型请求、权限决定、真实执行和独立验收之间的差别。
- 对 HTTP 状态码、Agent、Runtime、MCP、Session、Snapshot、Compaction、Code Mode、CI、JSONL 等首次出现的术语补充直白解释；移除公式先行和抽象术语堆叠的写法。
- 将版本固定到检索时最新正式发布 v2.4.5（release commit 891bb1b），并按当前官方文档重核配置、权限、policy、工具、Agents、MCP、Web/SDK/API、Snapshot 和 Compaction 合同。
- 按官方当前文档校正工具策略判断顺序：Agent 权限与已保存批准之后仍可能被组织 tool policy 硬拒绝。
- 补充 Cloudflare 公开的 CI 代码审查工程案例，明确其为特定系统和一个月自报数据，且案例早于 OpenCode V2，不作为 V2.4.5 API 合同或普遍效果。
- 本轮产品事实和工程案例来源记录在 [OpenCode v2.4.5 研究记录](../../research/book-20-agent-harness-runtime/opencode-v2.4.5-runtime-public-contracts-2026-12-07.md)。

## 未覆盖范围与下一步

- 没有运行 OpenCode、模型、MCP、插件、认证测试或 PDF 构建；正文明确标注示例为教学构造。
- 第 12 章完成后继续第 13 章，再按当前 goal 继续检查后续册，不以本章作为全局任务终点。
- 下一章为《Codex 与主流 Coding Agent 对比》。继续前完整阅读章节正文和当前目录契约，不使用旧 progress 记录作为工作路线。

## 本轮验收

- 保留原章的 12.1—12.15 编号标题及顺序。
- 静态 Markdown 检查通过：正文 216 行、Mermaid 围栏平衡、18 个 Markdown 链接；研究和记录文件的本地链接均可解析。
- Git 空白/补丁检查：git diff --check 通过。
- 自动化测试、PDF 构建：未执行。
