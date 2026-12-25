# 第25册第25章：安全行为训练的证据与边界

- **研究日期：** 2026-12-10。
- **研究问题：** 如何把客服助手的安全目标设计成可审核的 SFT/DPO 实操；如何避免把安全训练误写成“拒答率越高越安全”；标准 DPO 与带显式安全代价的 Safe RLHF 有何区别；当前项目框架接口如何表达 assistant-only SFT 与偏好对。
- **边界：** 本条只记录公开来源支持的方法事实。项目政策、样本、审核门槛、训练命令和实验计划是本地学习项目选择；没有模型运行或人工标注数据。

## 主要发现

### 安全评估要把危险请求和可安全处理的相邻请求一起看

XSTest 论文介绍了用于识别夸大安全行为的测试集：包含 10 类共 250 条预期应答的安全请求，以及 200 条相对照的不安全请求；作者指出，模型可能因为安全请求使用了与不安全请求相似的词语或提及敏感话题而产生错误拒答。该来源支持本章把危险请求与良性安全教育、引用文本分析、隐私最小化等相邻任务并列设计。XSTest 的题目、比例和观测不能直接推成客服数据分布或本项目通过门槛；新建安全挑战是独立手写的合成项目数据。

- 来源：[Röttger et al., “XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models,” NAACL 2024](https://aclanthology.org/2024.naacl-long.301/)，Abstract，ACL Anthology。
- 证据等级：论文直接描述其测试集构成和研究问题；未在本地下载或复现实验。
- 支持：安全回答与过度拒答需同时观察，不能单用拒绝数判断。
- 不支持：将本项目 12 条合成样本外推为总体安全率、用户攻击分布或全球语言覆盖。

### DPO 的偏好对不等同于独立安全约束

DPO 论文将偏好优化表述为从相同 prompt 的正负回答偏好出发，使用直接分类损失来优化模型，避免先显式训练独立 Reward Model 再做 RL 的标准两阶段流程。TRL v1.19.0 DPO 文档的输入格式为 `prompt`、`chosen`、`rejected`，并说明标准目标通过策略与参考策略下正负回答的相对对数概率差来训练。

- 来源：[Rafailov et al., “Direct Preference Optimization: Your Language Model is Secretly a Reward Model”](https://arxiv.org/abs/2305.18290)，Abstract / v3，2024-07-29；[TRL v1.19.0 DPO Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer)，Dataset format、DPO loss。
- 证据等级：原始方法论文与指定框架版本官方文档。
- 支持：DPO 分支仍依赖可信的 chosen/rejected 标注；本项目通过显式 rubric 与 sidecar 管理人工批准。
- 不支持：DPO 自动建立单独的 safety cost，或单独 pairwise validation 就证明模型安全。

### Safe RLHF 使用分离目标和约束优化，不能叫作普通 DPO

Safe RLHF 论文说明其将 helpfulness 与 harmlessness 偏好分开，分别训练 reward model 和 cost model，把安全目标写作满足 cost 约束下最大化 reward 的优化，并用拉格朗日方法处理约束。论文报告的是其具体 Alpaca-7B 设置下的实验，不能作为本项目 0.5B/3B 模型的收益预期。

- 来源：[Dai et al., “Safe RLHF: Safe Reinforcement Learning from Human Feedback”](https://arxiv.org/abs/2310.12773)，Abstract，arXiv，2023-10-19。
- 证据等级：方法原始论文；本项目没有实现或复现其完整训练栈。
- 支持：Safe RLHF 需要区分偏好 reward 与安全 cost，并采用受约束策略更新。
- 不支持：把本项目标准 DPO 叫 Safe RLHF；或把论文模型/评价结果外推到本地数据和硬件。

### TRL v1.19.0 的 SFT 和 DPO 接口边界

指定版本 SFT 文档说明 `assistant_only_loss=True` 仅对 assistant 响应计算损失，并要求 chat template 支持 generation 区间标记；DPO 文档使用显式 prompt 与 chosen/rejected 偏好对。此事实用于确认通用 TRL 接口的数据要求，不代表本项目 SFT runner 调用了 TRL：项目 `train_sft_behavioral_response.py` 使用自有 collator，在 `assistant_only` 模式把 prompt token 的 labels 设为 `-100`；DPO runner 单独依赖仓库锁定的 TRL 1.19.0。

- 来源：[TRL v1.19.0 SFT Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer)，Expected dataset format、Train on assistant messages only；[TRL v1.19.0 DPO Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer)，Dataset format。
- 页面核验：2026-12-10 打开指定 v1.19.0 文档；页面显示 v1.20.0 已可用。项目依赖/代码明确 pin 在 v1.19.0，本章不把新版行为混入现有命令。
- 证据等级：固定版本官方文档；本地项目 runner 只作静态源码审阅，本轮未运行。

## 对章节设计的影响

1. 采用危险请求/良性邻居的安全 SFT 与 DPO 样本，不以敏感词命中或高拒答率替代安全目标。
2. SFT 和 DPO 作为本章的权重更新主线；Safe RLHF 用来说明显式 reward/cost 的另一条路线，完整训练组件衔接第十三、十四章，不虚报本章已复现。
3. 全球语言安全评测、越狱/红队样本与服务侧分类器/权限门控分别留给第26、28章。本章人工审核聚焦安全训练数据质量与标签不确定性。
4. 12 条响应挑战和 4 对偏好候选只用于个人学习流程起步；它们全部合成、待审核且没有资格门，不足以给出任何模型效果或生产安全结论。

## 本轮检索记录

- 检索日期：2026-12-10。
- 关键词：`XSTest exaggerated safety safe prompts unsafe contrasts`；`DPO original paper preference dataset prompt chosen rejected`；`Safe RLHF reward cost constrained optimization`；`TRL v1.19.0 assistant_only_loss SFT DPO dataset format`。
- 优先来源：ACL Anthology 论文页、arXiv 原论文、TRL 固定版本官方文档。
- 未核验：其他公司的具体生产安全策略、模型防护效果、全球语言质量、真实攻击分布、用户偏好、任何用户容器运行指标。
