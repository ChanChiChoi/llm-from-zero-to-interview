# Safety 与 Interpretability 论文证据（2026-12-01）

本记录仅保存本轮联网核验到的知识事实、来源及其证据边界。检索面向初学者阅读论文和企业代码助手审计场景，核对安全行为、Agent 外部动作、解释证据、模型编辑、遗忘、隐私与来源标记。检索平台为本会话联网搜索；检索词包括 agent safety executable red teaming state verification、model-written evaluations red teaming、induction heads causal evidence、sparse autoencoder benchmark sanity check、model editing causal factual associations、LLM unlearning memorization extraction differential privacy watermark content provenance，以及 generative AI red teaming enterprise practice。检索日期：2026-12-01。

| 来源 | 核验到的内容 | 来源不能单独支持的结论 |
| --- | --- | --- |
| [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565) | 将副作用、奖励黑客、可扩展监督、安全探索和分布变化列为具体研究问题。 | 不是现代 LLM/Agent 的完整风险目录或统一评估协议。 |
| [Red Teaming Language Models with Language Models](https://arxiv.org/abs/2202.03286) | 研究以语言模型生成测试输入，发现目标模型的不良输出。 | 自动生成用例不能保证标签无误、覆盖完整或适用于任意产品。 |
| [Discovering Language Model Behaviors with Model-Written Evaluations](https://arxiv.org/abs/2212.09251) | 研究通过模型生成和筛选评估样例发现模型行为。 | 样例生成方法不消除生成器与被测系统共享盲点的风险。 |
| [Lessons From Red Teaming 100 Generative AI Products](https://www.microsoft.com/en-us/research/publication/lessons-from-red-teaming-100-generative-ai-products/) | Microsoft Research 团队总结其参与 100 多个生成式 AI 产品红队测试的经验，强调理解系统应用背景、人工因素、自动化及红队与基准评测的区别。 | 属于机构团队经验总结，不证明某一方法对所有组织都有相同效果。 |
| [Microsoft Foundry 红队规划指南](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/red-teaming?view=foundry) | 将红队定位为发现风险、形成后续系统测量和缓解工作的输入，并强调应用上下文差异。 | 官方实践指南不能替代具体系统的效果评估。 |
| [REDAgentBench](https://arxiv.org/abs/2608.10669) | 论文提出在隔离服务沙箱中执行攻击，并通过服务收据和最终状态验证影响；评测覆盖 1,661 个案例和五类服务表面；报告结果受 Agent harness 和证据视图影响。 | 基准的宏平均 ASR 及安全发现绑定其模型、框架、任务和判定协议，不能外推为生产风险率。 |
| [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) | 归纳头可实现类似 [A][B] ... [A] → [B] 的序列续写；论文报告在小型 attention-only 模型上的强因果证据，在含 MLP 的较大模型上主要为相关性证据。 | 不证明所有模型、所有上下文学习都使用同一电路。 |
| [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) | 论文用因果干预研究事实预测中的中层 MLP 计算，并提出 ROME 参数编辑，在特定关系抽取及反事实任务上评估。 | 不能据此断言所有事实都定位在相同层，或局部编辑适合生产知识更新。 |
| [Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229) | MEMIT 论文报告在 GPT-J 6B 和 GPT-NeoX 20B 上扩展到成千上万条关联的实验。 | 论文结果不能证明任意模型上的长期一致性、可回滚性或治理可审计性。 |
| [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600) | 研究用 SAE 分解激活，并报告特征解释及特定任务中的干预结果。 | 自动解释分数或局部因果结果不是完整模型解释。 |
| [SAEBench](https://arxiv.org/abs/2503.09532) | 比较多类 SAE 指标；论文报告传统稀疏度—保真度代理指标的排名不能稳定代表所有实践任务表现。 | 结论限于论文中的 SAE、模型和指标集合。 |
| [SANITY Checks](https://arxiv.org/abs/2602.14111) | 在该论文的已知真值合成数据设置中，SAE 的解释方差约为 71%，真实特征恢复约为 9%；并提出随机方向/激活基线。 | 合成数据结果挑战该指标设置，不能否定所有真实激活上的 SAE 分解。 |
| [Machine Unlearning](https://arxiv.org/abs/1912.03817) | SISA 以切片、分片和检查点限制训练样本影响范围，并在多个非 LLM 数据集上评估重新训练成本。 | 不能直接当作 LLM 通用遗忘方案或生产删除流程。 |
| [Who’s Harry Potter? Approximate Unlearning in LLMs](https://arxiv.org/abs/2310.02238) | 论文在 Llama 2 7B 上研究《哈利·波特》内容的近似遗忘，并报告其目标测试与常见基准表现。 | 不等于证明任意目标语料已从任意模型完全删除。 |
| [Quantifying Memorization Across Neural Language Models](https://arxiv.org/abs/2202.07646) | 研究语言模型逐字输出训练样本，并分析模型规模、重复次数和提示上下文等因素。 | 文中趋势不能脱离模型家族和攻击协议推广为所有数据的暴露率。 |
| [Extracting Training Data from Large Language Models](https://arxiv.org/abs/2012.07805) | 论文展示通过查询 GPT-2 提取部分训练文本的攻击，并讨论提示和模型等条件。 | 实验不表示任意部署模型都可按同一成本和成功率提取。 |
| [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133) | 提出在深度学习中采用差分隐私训练的方法和隐私预算分析。 | 正式隐私保证依赖隐私单位、训练过程和预算参数；不能代替数据删除或访问控制。 |
| [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226) | 研究通过采样时偏置候选 token 集合嵌入统计水印，并用检测器检验文本。 | 检测结果不单独证明文本事实、作者身份或未经编辑的来源。 |
| [C2PA Technical Specification 2.5](https://spec.c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html) | 规范描述内容绑定、声明、manifest 和数字签名相关的数据结构与验证流程。 | 签名验证支持相应来源声明及绑定关系通过验证；不自动证明声明内容为真或签名身份值得信任。 |

本轮工程讲法依据来自 Microsoft Research 的实践总结和 Microsoft Foundry 的规划指南；它们支持“先界定具体应用与威胁，再把发现转成可重复测量”的讲解路径。案例中的仓库、Issue、工具记录和数据删除链均为教学设定，不是企业生产数据或本地实验结果。

