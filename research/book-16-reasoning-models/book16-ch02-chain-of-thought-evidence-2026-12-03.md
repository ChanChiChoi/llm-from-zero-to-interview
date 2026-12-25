# Chain-of-Thought：方法证据与解释边界

记录日期：2026-12-03

## CoT 提示的收益依赖任务

- 来源：Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903v6)，重点核对实验结果、消融和讨论部分。
- 来源支持：作者在其测试模型与数据集上报告，多步、较复杂任务的收益通常更大；最简单的单步子集上，提升很小或略有下降。消融实验还比较了只生成用于延长计算的符号、以及先答后写 CoT 的形式；这些变体没有复现标准 CoT 的主要收益。
- 证据等级：source-backed（论文实验）。
- 适用边界：结果绑定当时的模型、数据集、示例、提示和评测协议。它支持按任务切片评估，不证明现代模型或生产请求必然出现相同幅度的收益，也不说明长文本越长越有效。

## Zero-shot CoT 与 scratchpad

- Kojima et al., [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916v4)，论文中的 zero-shot CoT 将生成推理文本与抽取最终答案分成两阶段，并在特定算术、常识、符号与逻辑任务上评估。该结果说明提示可能诱发逐步输出；它不保证知识充分、计算正确或跨模型稳定。
- Nye et al., [Show Your Work: Scratchpads for Intermediate Computation with Language Models](https://arxiv.org/abs/2112.00114)，研究模型用中间状态追踪算术和 Python 程序执行的任务。scratchpad 是模型可继续使用的计算工作区，不等同于面向用户的完整解释；报告结果限于论文中的合成/程序任务和模型设置。
- 证据等级：source-backed（原始论文）。

## 可执行计算与解释忠实性

- Chen et al., [Program of Thoughts Prompting](https://arxiv.org/abs/2211.12588v4)：模型生成带变量含义的程序，由外部解释器执行部分数值计算。证据支持在论文所测数值任务中将语言建模与精确执行分开；不能据此推断程序自动安全、参数抽取正确或所有任务都适合程序化求解。
- Lyu et al., [Faithful Chain-of-Thought Reasoning](https://arxiv.org/abs/2301.13379v3)：方法将问题转成自然语言子问题与符号程序，再由外部 solver 求解；这能让其所定义的程序轨迹忠实对应该流水线，但不能证明模型生成程序的翻译过程本身可解释，也不保证轨迹或答案正确。
- Turpin et al., [Language Models Don’t Always Say What They Think](https://arxiv.org/abs/2305.04388v2)：在其指定模型、提示和偏置特征实验中，CoT 文本可连贯但遗漏影响输出的输入特征。结果支持“不把可见文字当成忠实证明”，不支持断言所有模型解释都属事后合理化。
- 证据等级：source-backed（原始论文中的特定方法和实验）。

## 当前公开接口的返回合同

- OpenAI [Reasoning models](https://developers.openai.com/api/docs/guides/reasoning)，访问日期 2026-12-03：`reasoning.effort` 的可用值和默认值按模型变化；reasoning tokens 不经 API 作为可见文字返回，但占用上下文并计入输出 token。文档称 reasoning summary 需显式请求，summary 设置也因模型而异。
- Anthropic [Thinking](https://platform.claude.com/docs/en/build-with-claude/thinking) 与 [Preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)，访问日期 2026-12-03：`thinking.display` 按当前模型和配置控制返回摘要、省略内容或特定进度更新；摘要不是 raw chain of thought。多轮/工具流程中的签名与 thinking block 需按 API 协议传递。
- 证据等级：source-backed（官方 API 文档）。
- 适用边界：以上仅是指定供应商文档中的接口合同，不能用于推断隐藏状态的全貌、其他供应商实现或跨模型通用预算单位；文档会更新。

## 教学组织参考

- [Aalto OpenCS：Reasoning Through Problems](https://opencs.aalto.fi/en/courses/introduction-to-large-language-models/part-5/6-reasoning-through-problems)，访问日期 2026-12-03。该课程以生活中的配方比例题引出任务，再展示 few-shot 提示及一个失败答案，并将 CoT、reasoning model 与适用场景放在同一教学单元。它可供设计“具体任务—走查过程—检查错误—讨论适用边界”的讲解路径参考；课程页面本身不证明该组织形式普遍提升学习效果。

CoT 忠实性、步骤扰动与轨迹安全的后续证据见 [`research/跨册专题/评测与安全/test-time-compute-and-evaluation-2026.md`](../跨册专题/评测与安全/test-time-compute-and-evaluation-2026.md) 中 FACT-E、Hidden Thoughts 和 TRACE 条目。
