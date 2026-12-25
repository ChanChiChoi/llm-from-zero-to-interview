# 第二十册第二十四章精修记录

- **范围**：直接重写原章节 `chapters/24-claude-sonnet-5.5-thinking-state与安全路由.md`，中心仍是 Sonnet 5.5 工具循环中的状态续接与拒答后路由；保留原章编号和五段结构，未创建精修稿文件夹。
- **原稿问题**：接口事实集中在大段约束、模型兼容矩阵、账户边界和论文评测讨论里，初学者难以先看懂一次工具回合实际怎样发生，也不易判断哪些记录能证明文件操作和测试真正完成。
- **重写方式**：以教学工单 742 为贯穿案例，跟踪工作区 `r17`、`r18`、`r19`；按“模型提出工具调用—宿主授权和执行—回传结果—保留对话块—恢复后检查当前版本”展开。将 `thinking` block、`tool_use`、`tool_result`、工具执行回执、工作区版本和验收结论分开解释。保留 `between_tools`、强制工具选择限制、前缀/模型/账户不匹配、refusal/fallback 的当前实用合同，删去偏研究介绍的 monitorability 论述和冗长评测材料。
- **教学锚点**：组合真实问题/工单场景、连续状态轨迹、接口块示意、排障条件表述与面试回答提纲；公式不是本章所需表达形式。
- **章节契约**：沿用 `目录.md` 对本章的范围摘要和原章标题/顺序；仓库没有第二十册对应的章节级 02a 大纲文件，本轮不扩展或重定本章职责。
- **事实核验**：按 2026-12-07 查阅 Anthropic Sonnet 5.5、Thinking、Preserved thinking、Prefix checks、Tool use、Refusals and fallback 官方文档。来源事实及边界另记于 `research/book-20-agent-harness-runtime/claude-sonnet-5.5-thinking-state-and-routing-evidence-2026-12-07.md`。未调用实际 API/SDK，未运行测试或构建。
- **校验**：`git diff --check` 通过；本章 14 个 Markdown 链接中的 5 个本地链接均存在；代码围栏成对；本章、研究记录和进度记录均未发现行尾空格或软连字符。未运行测试、SDK/API 调用或构建。若后续 provider 或接口发生变化，须按该实际调用面重新核对。
