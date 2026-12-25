# 第15章专项前沿评测簇：小白实战讲解复核（2026-11-27）

## 本轮处理

- 直接修改 `book-07-evaluation-experiments/chapters/15-specialized-frontier-eval-cluster.md`，保留本章评测簇主题和章节结构。
- 在报告模板后补入代码 Agent 试点流程：从任务范围和风险切片、可检查成功状态、评测器小试跑、受控比较，到失败归因和灰度回退。示例同时给出面试沟通顺序，帮助读者把术语落到工程动作。
- 补充 Terminal-Bench 2.0 到 2.1 的修订案例，并把后续版本演进作为“评测器、依赖与资源条件会改变结果”的工程证据。为章节资料区加入官方版本说明及本章本轮研究记录链接。
- 在 `research/book-07-evaluation-experiments/book07-specialized-frontier-eval-evidence-2026-11-26.md` 追加 2026-11-27 版本核对，只记录来源事实和证据边界。

## 依据与取舍

- 按写作规范 02 的知识锚点，沿同一个代码 Agent 试点串起任务契约、环境、harness、成本、安全、失败轨迹和发布决策；不新增抽象公式，也不把已有章节改写成纯榜单介绍。
- Terminal-Bench 官方资料说明 2.1 修订 89 个任务中的 28 个，涉及依赖变化、资源不足和题面/测试不一致；官方更新页截至 2026-11-27 已列出 4.1。章节因此要求引用时标清具体版本，不把版本差异误读为模型能力变化。
- 研究来源：
  - https://www.tbench.ai/news/terminal-bench-2-1
  - https://www.tbench.ai/news/terminal-bench-3-0
  - https://www.tbench.ai/news

## 检查

- `git diff --check`：通过。
- 第15章与研究记录：本地 Markdown 链接和代码围栏静态检查通过；本章新增报告链接均可解析。
- 未运行章节代码或自动化测试。此次变更没有修改公式；PDF/公式渲染未执行。此前仓库 PDF dry-run 因环境缺少 `pandoc` 未能启动。

## 后续

- 继续检查第七册后续正文，再推进第八册及后续册；不以旧 progress 记录决定跳章。
- 后续章节仍按小白可跟做、工程场景清楚、能说明验证与失效边界的标准逐章处理。
