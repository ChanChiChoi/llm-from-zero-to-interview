# 第十七册第七章 Code Agent：工程闭环与评估证据

检索与复核日期：2026-12-04

研究问题：核验 Code Agent 的仓库任务闭环、测试与交付边界、命令隔离、软件工程 benchmark 口径，以及适合初学者理解“issue 到可复核 patch”的工程讲解材料。新例子“空白密码被登录校验接受”是教学合成任务，不对应真实项目或漏洞。

## 研究范围和检索方式

- 检索平台：arXiv、Anthropic 官方工程博客与 Claude Code 文档、OpenAI 官方 Agents API 文档、Terminal-Bench 官方网站和 GitHub release、Qwen 官方博客。
- 检索主题：SWE-bench、SWE-agent、coding agent practical workflow、tests and correctness limits、agent sandbox/security、Terminal-Bench release versioning、long-horizon coding tasks。
- 核验方式：优先查看论文摘要/任务设定、官方文档正文、官方 benchmark 发布页与 release notes；将论文实验、厂商教程、benchmark 维护和产品能力分开记录。
- 使用边界：这些材料支撑具体方法、接口或任务集描述；不能证明某种讲解安排对所有读者有效，也不能替目标仓库、模型、Harness 或权限配置给出生产验收结论。

## 代码任务与操作闭环

- Jimenez et al., [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770), arXiv 2023。论文任务从真实 GitHub issue 和对应仓库出发，要求模型编辑代码库解决问题；首版包含来自 12 个 Python 仓库的 2,294 个问题。支持“代码 Agent 任务涉及读懂 issue 与仓库并形成 patch”的定位；论文结果限于其时间点的模型、仓库和评测设置。
- Yang et al., [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793), arXiv 2024。论文将终端/仓库交互界面作为 Agent 的重要设计变量，并在 SWE-bench 等任务评测。它支持“工具接口和环境会影响 Agent 行为”的研究主张，不提供通用产品实施配方或跨 benchmark 保证。
- Anthropic, [Claude Code Best Practices](https://www.anthropic.com/research/claude-code-best-practices) 与当前指向的[官方最佳实践文档](https://code.claude.com/docs/en/best-practices)，访问日期 2026-12-03。官方材料建议按问题先检查代码库、规划、实施并用测试或其他目标验证；同时将建议标为可按工作流调整的经验。它可作为工程实践例子，不证明对所有团队或用户的普遍效果。
- OpenAI, [Sandbox security](https://developers.openai.com/api/docs/guides/agents-api/environments/security) 与 [Sandbox Agents](https://developers.openai.com/api/docs/guides/agents/sandboxes)，访问日期 2026-12-03。文档说明隔离环境、限制网络和保护凭据等产品部署注意事项，也指出 Agent 生成的代码可访问其运行环境可见的文件、凭据和网络。它描述 OpenAI Agents API 的安全建议，不应泛化成所有沙箱必然提供的保证。

## 测试、验收与评估

- Ma et al., [SWE-Proof: Can Language Models Resolve Real-World Issues with Machine-Checked Proofs?](https://arxiv.org/abs/2609.21190), arXiv 2026-09-18 预印本。作者把形式化规格和机器检查用于 500 个 SWE-bench Verified 问题，并报告在其两个前沿模型与实验设置中，测试通过的 patch 仍有一部分存在反例。该报告支持“测试通过只说明指定测试集通过，不能自动证明所有行为正确”；不能把论文中的比例当成所有代码 Agent 或日常修复任务的总体失败率。规格忠实性本身也仍是作者指出的困难。
- Terminal-Bench, [v4.1.0 release](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0)，发布于 2026-11-03。release 说明包含 verifier 修正、可复现性改进、对 reward hacking 的加固，更新 66 个任务且没有新增或移除任务，并发布 63 个任务的 CPU-only 数据集。这表明 benchmark 及其验证器会演进；跨版本比较需要记录固定 release 和 verifier。它不是 Code Agent 的一般成功率结论。
- Terminal-Bench, [Challenges](https://www.tbench.ai/news/terminal-bench-challenges)，发布于 2026-06-18。官方介绍把这些任务定位为长时程、token 密集的单任务项目，并报告特定挑战中的测试结果和失败模式。该材料支撑长任务和短 issue benchmark 的任务规模差异，不代表所有长期 Agent 工作都具有相同成本或难度。

## 发布方长任务案例

- Qwen Team, [Qwen3.7: The Agent Frontier](https://qwen.ai/blog?id=qwen3.7)，发布于 2026-05-20。发布方报告其 Qwen3.7-Max 在 T-Head ZW-M890 PPU 上优化 SGLang Extend Attention，约 35 小时运行 432 次 kernel evaluation、进行 1,158 次工具调用，最后相对指定 Triton reference 报告多 workload 几何平均 10.0x 加速。发布方还报告 KernelBench L3 的 1.98x 中位逐题 speedup（相对 PyTorch eager）和 96% 快于 `torch.compile` 的题目比例；该组 50 道题在 H100 上测量，不能与 PPU 的 10.0x 合并比较。章内数字均按发布方报告呈现，不是独立复现；benchmark、硬件和 reference 改变时不能横向挪用倍数。

## 当前模型接口合同复核

截至 2026-12-04，重新检索并核对了章节 7.24 的动态 API 快照：

- OpenAI, [GPT-6.1 Sol model page](https://developers.openai.com/api/docs/models/gpt-6.1-sol)、[GPT-6 Luna model page](https://developers.openai.com/api/docs/models/gpt-6-luna) 与 [reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)：GPT-6.1 Sol 的工具调用需使用 Responses API；GPT-6 Luna 在 Chat Completions 下只有 `reasoning_effort=none` 时支持 function calling。以具体模型页和请求模式为准。
- Anthropic, [Claude Opus 5.5 changes](https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5)：thinking 不能关闭，forced tool choice 不支持，thinking blocks 与模型/对话上下文有关；页面还记录 on-demand compaction 的 beta 状态。均为该模型的接口合同，不应泛化到其他型号。
- Google, [Interactions API streaming](https://ai.google.dev/gemini-api/docs/streaming) 与 [multi-turn interactions](https://ai.google.dev/gemini-api/docs/get-started)：工具调用和 thought/model output 以有序 steps/events 返回；`previous_interaction_id` 可连接服务端会话。会话 ID 不代替应用侧工作区、授权和任务状态。
- xAI, [Grok 4.7 release notes](https://docs.x.ai/developers/release-notes?section=grok-47)：Responses API 返回 `reasoning.encrypted_content`。这是不能按普通可读文本处理的接口字段，不表示工具动作已经执行。

## 未验证边界

- 空白密码例子、路径名、任务契约、patch 状态和单测结果均为教学设定，未对应真实仓库；本轮未执行章节中的 Python audit demo、测试或构建，只做了 Markdown、链接和代码文本的静态检查。
- 本轮未复现 SWE-bench、SWE-agent、SWE-Proof、Terminal-Bench 或 Qwen kernel 优化案例。
- 不同产品的 approval、sandbox、权限和状态持久化是版本相关的接口合同；章节 7.24 已标注本轮复核日期，后续实施时仍要核对目标产品更新。
- 测试是否足够取决于任务契约、测试覆盖和独立验收；本章例子只能示范如何暴露需求缺口，不能声称一组单测证明代码无缺陷。
