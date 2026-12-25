# 第七册第二章 Benchmark 设计证据

核验日期：2026-11-26。本记录只保存来源事实、阅读范围和证据边界。

## 代表性设计路线

- **GPQA。** 来源：Rein et al., [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://arxiv.org/abs/2311.12022)，arXiv v1。摘要报告题目由生物、物理和化学领域专家撰写；专家正确率约 65%，事后扣除专家确认的明确疏忽后约 74%，高水平非专家在允许访问网络的验证设置下约 34%。论文正文报告 Extended 546 题、主集 448 题、Diamond 198 题；主集和 Diamond 验证者准确率受到题目筛选影响。
  - **阅读范围：** 摘要、§2.3 Dataset Splits 和 §3.1 Question Objectivity；核对了主集、Diamond 的筛选条件及子集分数存在的选择效应。
  - **边界：** 数字绑定论文指定的题目、学科、验证者和流程。74% 是专家准确率的调整估计，不是题目客观率；不同子集的分数不能当作同一总体直接比较。

- **IFEval。** 来源：Zhou et al., [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911)，arXiv v1。论文说明其检查可验证的自然语言约束；全文报告 25 类约束和 541 个 prompts，并区分逐项 instruction 与整条 prompt 的 strict/loose 计分。
  - **阅读范围：** 摘要、§2.2 IFEval metrics；核对 strict/loose 的判定关系、prompt-level/instruction-level 两种分母，以及规范化降低假阴性同时可能增加假阳性的边界。
  - **边界：** 程序能检查的是明确约束，不等于答案事实正确、对用户有帮助或覆盖一般指令遵循能力。loose 规则是特定实现的补充口径，应用时需复核规范化产生的误判。

- **LiveBench。** 来源：White et al., [LiveBench v2](https://arxiv.org/abs/2406.19314v2)，2025-04-18 修订版；另于 2026-11-26 查看[项目主页](https://livebench.github.io/)。论文描述近期题源、自动核验和按月更新题目；访问日项目主页将 LiveBench-2026-01-08 列为最新公开快照，并说明题目定期更新、约每六个月完整刷新。
  - **边界：** 论文设计和当前主页维护状态是不同时间层的事实；滚动更新降低静态题集风险，但不能证明零污染。复现实验要保存实际下载的快照、数据哈希、运行日期和评分代码。

- **多选协议敏感性。** 来源：Alzahrani et al., [When Benchmarks are Targets: Revealing the Sensitivity of Large Language Model Leaderboards](https://arxiv.org/abs/2402.01781v2)，ACL 2024 camera-ready。作者在其测试的多选 benchmark、模型和协议扰动中观察到，改变选项顺序或答案提取方式等细节，榜单名次最多移动 8 位。
  - **边界：** 8 位是作者所测设置的最大观察值，不可外推为任意 benchmark 的预期偏差。新项目应固定主协议，再对语义保持的实现细节做局部敏感性检查。

## AI benchmark 中 IRT 推断

- **来源与版本：** Jiang et al., [Can We Trust Item Response Theory for AI Evaluation?](https://arxiv.org/abs/2607.15190v3)，arXiv v3，2026-10-16 修订；arXiv 页面标注 NeurIPS 2026 Evaluations and Datasets Track poster。
- **阅读范围：** 摘要。
- **来源支持：** 作者以六个常用 LLM benchmark 的数据特征为基础，比较三类 IRT 模型和四种估计器，在 18,000 个模拟运行中分析计算可行性以及排名、预测表现和题目特征推断。摘要指出，模型数量较少或能力分布非正态时，可扩展估计器仍可能给出不可靠的题目级或排名推断；经典估计器在较大 benchmark 上可能计算不可行。
- **证据边界：** 这是仿真研究，受选择的 benchmark、响应生成机制、估计器和假设限制。它不证明 IRT 普遍无效，也没有替具体企业项目给出固定最低模型数量。正文仅用作“不要只凭一个拟合参数自动筛题”的边界提醒。

## 托管评测平台动态状态

- **来源：** OpenAI 官方 [Working with evals](https://developers.openai.com/api/docs/guides/evals) 与 [Deprecations](https://developers.openai.com/api/docs/deprecations)，2026-11-26 访问；网页没有固定文档 revision。
- **阅读范围：** Evals 指南中的迁移说明和官方下线时间表。
- **来源支持：** 官方页面说明既有托管 Evals 于 2026-10-31 转为只读，dashboard、API 和 graders 计划于 2026-11-30 关闭。
- **证据边界：** 这是访问日的托管产品时间表，不是评估方法或开源 eval 仓库生命周期；具体账户和资源状态应以该账户及官方文档为准。

## 工程团队的评测工作流

- **来源与版本：** OpenAI 官方 [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)，2026-11-26 访问；动态文档，无固定 revision。
- **阅读范围：** 评测流程、设计提示、文档问答示例；未将特定产品 API 当作长期不变的工程要求。
- **来源支持：** 文档建议先定义目标，再收集与目标有关的数据、确定指标、运行比较，并持续把新问题加入评测；还建议按真实任务设计样本、记录开发日志、自动化可确定的判分，并用人工反馈校准自动评分。它给出的文档问答案例把生产数据、领域专家题和历史记录组合使用。
- **证据边界：** 这是提供方的工程指导，不是独立比较研究，也不证明某种固定流程对所有任务都最优。正文可借鉴“目标—样本—判分—比较—持续维护”的解释路径，具体门槛仍由任务和业务风险决定。

- **来源与版本：** Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，2026-01-09 发布，2026-11-26 访问。
- **阅读范围：** 评测结构与 Agent 评测路线；该文属于工程实践指南。
- **来源支持：** 文档区分 task、trial、grader、transcript、outcome、evaluation harness 和 agent harness；指出多轮工具任务应记录完整交互，并检查环境最终状态，不能只读 Agent 的最终文字；由于模型输出会变化，可对同一 task 运行多次 trial。
- **证据边界：** 这些定义和路线来自 Anthropic 的实践总结，不构成跨模型、跨任务的受控效果比较。正文将它们用于解释多轮任务要保存什么、如何避免“口头说完成”被误记为实际完成；具体重复次数仍需按波动、成本和风险确定。
