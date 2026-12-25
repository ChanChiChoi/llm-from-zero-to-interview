# 第20册第18章上下文折叠：当前资料与证据边界

检索日期：2026-12-07  
证据状态：source-backed。核对了当前官方 API/SDK 文档和公开研究。资料分别支持对应产品合同或作者报告的实验结果；不证明本仓库 Runtime 的实现，也不代表所有模型和 Agent。

## 研究范围

第18章讲长任务里怎样缩短下一轮模型输入，同时保留继续工作需要的用户规则、版本绑定事实、来源入口和未决副作用。本轮重点核对：

- “模型输入”“会话历史”“任务状态”“外部服务事实”的产品边界。
- Anthropic Messages API 压缩 block 和阈值压缩的当前合同。
- OpenAI Agents SDK 当前 session 历史选择与取消期间缺失工具回执的边界。
- 请求级 token 计数能力。
- 长任务基准对折叠策略、约束保留及其边界的近期研究结果。

## 官方产品合同

| 内容 | 来源支持 | 适用边界 |
|---|---|---|
| Anthropic Messages API 按需压缩返回带 signature 的 compaction block，后续请求要按原样携带；摘要 block 替代被总结的旧消息。该能力当前标为 beta，需带对应 beta header；文档的模型/平台支持表可能变化。 | [Compaction on demand](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)，访问日期 2026-12-07。文档还说明 block 顺序、重复 block、未完成工具调用及 preserved thinking 等限制。 | 只代表该 API 版本、beta header、模型和托管平台的合同。不能把 block 当作任意可编辑的通用摘要，也不能假设图片、文件等旧内容会自动随摘要保留。 |
| Anthropic 的阈值压缩是另一条产品路径；Messages API 当前通过 context edit 配置，Managed Agents 有单独行为。 | [Compaction at a token threshold](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)，访问日期 2026-12-07。 | 与按需压缩的 block/请求方式不同；文档显示不同产品、API 和平台适用方式各异，使用前应查当前页面。 |
| OpenAI Agents SDK Session 可在每轮取回并保存对话项；session_input_callback 控制取回历史与新输入如何合并为本轮模型输入，SessionSettings(limit=N) 限制本次取回的最近 session item 数。筛选旧历史不会再次保存为新消息。 | [Agents SDK Sessions](https://openai.github.io/openai-agents-python/sessions/)，访问日期 2026-12-07。 | 这是 Python SDK 当前文档描述的 session 语义。控制输入历史不等于验证工作区/远端状态，也不等于完整任务 checkpoint。 |
| 被取消或超时的 run 可能在工具已执行时缺少会话中的工具调用或回执；恢复时应查业务服务，并按服务合同复用幂等键或人工对账。 | 同一 Sessions 文档的 “Missing tool results after cancellation” 部分，访问日期 2026-12-07。 | 该说明针对 SDK session 记录；某个工具实际执行状态必须从执行端或服务端确认，不能从历史缺项推出“没执行”。 |
| OpenAI Responses API token counting endpoint 接收与请求相同格式的输入并计数结构 token；可覆盖相应文本、工具、图片、文件和 conversation 输入。 | [Counting tokens](https://developers.openai.com/api/docs/guides/token-counting)，访问日期 2026-12-07。 | 只适用于当前 API 的请求形态和支持范围。其他 Provider、缓存、工具包装及部署限制需使用其自身计数/usage 合同。 |

## 长任务压缩研究

### DeepSeek-V3.2 Search Agent

- 来源：[DeepSeek-V3.2 技术报告，arXiv:2512.02556v1](https://arxiv.org/html/2512.02556v1)，§3.2.1、§4.4；访问日期 2026-12-07。
- 报告在 Search Agent/BrowseComp 设置中比较 Summary、丢弃最早 75% 工具历史、丢弃所有旧工具调用，以及 Parallel-fewest-step，并在该实验中当 token 使用超过窗口 80% 时触发 context management。
- §4.4 报告 Summary 将平均步数扩展到 364，最多“performance improvement up to 60.2”；Table 2 的 BrowseComp Pass@1 列则报告基线和管理后的分数。图中 60.2 是该实验的分数值口径，不能写作普遍的 60.2% 提升。
- 边界：固定模型、搜索工具、BrowseComp 和作者预算；80% 是触发配置而非推荐阈值。结果不比较本章的恢复安全、用户限制保留或外部副作用状态。

### Benchmarks Are Surprisingly Compaction-Friendly

- 来源：[arXiv:2610.31778v2](https://arxiv.org/abs/2610.31778v2)，2026-11-20 修订；访问日期 2026-12-07。
- 作者固定 OpenCode scaffold，以三种前沿模型测试 PaperBench、ProgramBench、PostTrainBench，并分析 SWE-chat 用户会话。摘要报告：ProgramBench 首轮压缩平均漏掉约三分之一反作弊规则；SWE-chat 中“怎样工作”和“哪些不能做”的过程指令，比要构建的功能要求更容易丢失，约为六倍。固定 scaffold 的不同策略没有展示对所有模型/任务一致的优势。
- 边界：结论绑定论文任务、模型、prompt、judge、两次运行的部分实验设置和约束抽取方法；论文自己指出当前 benchmark 可从磁盘恢复不少任务进展，却不能恢复只存在用户指令中的规则。不能把样本比例当成生产系统的普遍错误率。

### The Compaction Cliff in Long-Running AI Agent Memory

- 来源：[arXiv:2608.22752v1](https://arxiv.org/abs/2608.22752)，arXiv 页面列出 CIKM 2026 论文关联；访问日期 2026-12-07。
- 作者提出按信息类型路由保留策略，并报告 TypeCompact、TypeDecompose、TypeRetrieve 在其公开 corpus 和下游任务上的结果。研究支持把规则、程序性信息、偏好和经历区别处理作为一个可测试方案。
- 边界：分类器可能漏标，预算不足时不能保证所有规则保留；数据集抽取、类型标注、检索实现和评估口径均影响数字。论文数字不构成任何产品压缩机制的普遍保证。

### AutoCompact

- 来源：[AutoCompact, arXiv:2610.02163v1](https://arxiv.org/abs/2610.02163)，2026-10-01 提交；访问日期 2026-12-07。
- 作者训练 coding agent 联合学习何时折叠、摘要要保留什么、折叠后如何继续；摘要报告在 SWE-bench Verified、SWE-PolyBench Verified 上相对其 base 设置提高 9.2、5.0 个百分点。
- 边界：这些数绑定作者固定的 Qwen3-Coder-30B-A3B-Instruct、REPL scaffold、训练轨迹、预算与验证设置。它说明折叠时机和后续行为可纳入训练研究，不能推出任意模型/Agent 都能取得同样收益。

## 组织方法和教学边界

章节按“一个任务过长—区分材料—选择处理方式—计算预算—整理交接单—核对来源—恢复查询—评估与面试”的顺序展开。借鉴[写作规范中的小例子范例](../../写作规范/参考资料/示例/第五册第七章-7.4-Collective-communication.md)：沿用同一组具体对象逐步解释不同动作，并让例子只承担它能解释的范围。此组织选择是教学设计，不是学习效果实验。

## 未验证边界

- task-42、CI job、revision、审查操作及全部预算是教学构造；没有在本仓库 Runtime 或真实 Provider 上运行压缩/恢复流程。
- 论文中的分数、错误率、基准通过率和效率只按来源的任务设置描述，不合并成统一排名。
- 2026 年模型、API beta、托管平台、SDK 版本和支持范围会变化；实际接入前应按部署环境与锁定版本重新核对官方文档。
- 第18章的数学公式仅核对 Markdown 源文本；本机缺少 Pandoc，未检查 PDF 中的公式字体、换行与排版。
