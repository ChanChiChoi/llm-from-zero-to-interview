# 第2章 Alignment Problem：小白实战讲解复核（2026-11-27）

## 本轮处理

- 直接修改 `book-08-ai-safety-alignment/chapters/02-alignment-problem.md`，保留目标错配、内外对齐和相关研究证据为主线。
- 在 §4.5 指标公式前加入客服 Agent 退款查询锚点：订单仍在审核，代理 judge 却更偏好“退款已完成”的肯定回答。用同一组 `grounded_answer` / `polished_guess` 分数先解释规范缺口、行为错配、proxy-follow 和 Goodhart gap，再进入符号定义；此样本与 §10.6 demo 第一行共用数值。
- 增加“客服退款 Agent 项目评审”练习，要求说明真实目标、代理指标、轨迹和订单状态证据、独立风险门槛、回归及回滚。
- 静态审阅目标错配 demo 时发现代码只检测正向 `goodhart_gap`，而前文约束写的是绝对偏差。改为检查 `abs(goodhart_gap)`，同步更新动作说明、预期输出和代码状态日期；没有运行示例代码。
- 在 `research/book-08-ai-safety-alignment/alignment-problem-and-oversight-conditional-behavior-2026-11-03.md` 追加 2026-11-27 的主要论文版本和专题页面复核。

## 依据与取舍

- 按写作规范 02 的知识锚点，先用一个工单让初学者看到目标、代理分、模型行为和实际状态的差异，再读错配指标；没有以抽象符号作为这一节的开场。
- 2026-11-27 复核了 Alignment faking、SchemeArena、Training Natural Schemers、deliberative alignment 和 Anthropic Agentic Misalignment 页面。相关数字仍绑定论文/模拟环境、任务条件和作者定义的指标，不外推为自然部署发生率或稳定内部目标证据。
- 研究来源：
  - https://arxiv.org/abs/2610.26551
  - https://arxiv.org/abs/2609.08126
  - https://arxiv.org/abs/2412.14093
  - https://alignment.anthropic.com/2026/agentic-misalignment-summer-2026/
  - https://arxiv.org/abs/2509.15541

## 检查

- `git diff --check`：通过。
- 第2章和研究记录：5 个本地 Markdown 链接、代码围栏静态检查通过。
- 未运行章节代码或自动化测试。现有公式语法未改写，未执行目标 PDF 渲染；此前本环境的 PDF dry-run 因缺少 `pandoc` 未能启动。

## 后续

- 继续精修第3章及第八册后续章节，再推进第九册及后续册；不以旧 progress 记录决定跳章。
- 持续用企业任务、可核验状态、失败边界和修复/发布取舍承接理论概念，训练读者与资深项目工程师讨论问题。
