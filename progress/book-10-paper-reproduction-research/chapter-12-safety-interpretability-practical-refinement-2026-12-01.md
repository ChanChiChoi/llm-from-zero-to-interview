# 第十册第十二章精修记录（2026-12-01）

- 正文：直接重写 `book-10-paper-reproduction-research/chapters/12-safety-interpretability论文线.md`，保留章节中心“安全行为、内部表征和模型干预分别支持哪些结论？”及其证据记录产物。
- 读者目标：为声明前置的小白解释论文证据，同时使其能与资深项目工程师讨论安全评估、内部机制、数据治理、失败边界和成本取舍。
- 原稿断点：全文 1,286 行，多个论文线和工程治理主题接续堆叠，公式/代码演示把注意力从“每种证据能支持什么结论”移开；红队文本、Agent 工具尝试与服务端状态容易被混成一个成功标签。
- 重写支架：以企业代码助手和数据删除请求作为贯穿场景；用主张—证据对照表界定结论，用一次可追踪的红队状态轨迹区分回答、工具尝试、服务端拦截和最终副作用；用 induction-head 小序列解释机制对象；用模型编辑/遗忘/水印对比表与审计步骤连接研究主张和工程动作。公式和未执行代码示例已移除，保留机制、控制组和证据边界。
- 研究依据：本轮核对 Concrete Problems、两篇模型生成评估论文、Microsoft 100 产品红队经验、Microsoft Foundry 红队规划指南、REDAgentBench、Induction Heads、ROME/MEMIT、SAE/SAEBench/SANITY Checks、SISA、Who’s Harry Potter、训练数据记忆/提取、DP-SGD、KGW 水印与 C2PA 2.5。逐项支持范围见 `research/book-10-paper-reproduction-research/safety-interpretability-evidence-2026-12-01.md`。
- 取舍：保留安全主张、红队、模型写评估、归因、局部因果干预、SAE、模型编辑、近似遗忘、隐私记忆和来源标记；删去重复推导、公式、未运行演示、与交付主张关系较弱的最新工具清单和重复结论。章节中心与主标题层级未变。
- 校验：当前章节主标题/编号保留；公式数 0、代码围栏 0；检查 Markdown 链接目标和段落结构；运行 `git diff --check`。PDF dry-run 因环境缺少 Pandoc 未完成，PDF 视觉验收待有构建环境后进行。没有代码示例需要运行。
- 后续：第十二章正文精修完成。第十三章仍待继续精修，本轮书系 goal 仍从第六册向后推进，未完成整册/全书目标。
