# 第30章机器遗忘：方法与教学组织证据

## 检索范围

- 日期：2026-12-11。
- 主题：LLM 机器遗忘的定义、GA/NPO 目标、retained utility 评估、工程实现入口与面向实践读者的组织方式。
- 检索词：`machine unlearning LLM NPO gradient ascent retain set`, `TOFU task fictitious unlearning`, `MUSE six-way unlearning`, `open-unlearning reproduction`, `machine unlearning lesson LLM PyTorch`。
- 过滤原则：算法定义与效果用原始论文核验；方法/指标范围参考 benchmark 论文和其作者代码库；课程站点只作为教学序列示例，不能支持算法效果或行业普及度。

## 已核实发现

### TOFU：让“训练过以后再忘掉”成为可检查任务

Maini 等人的 TOFU 论文（arXiv:2401.06121；NeurIPS 2024）构造虚构作者资料，用其微调模型后指定 profile 子集为 forget set。论文比较 forget quality 与 model utility，并使用只在 retain set 上训练的模型作为参考。作者报告现有基线难以在遗忘与效用间同时表现理想；论文讨论 retain data 对方法结果的作用及知识关联造成的副作用。

- 原始论文：[TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121)
- 会议版本：[OpenReview PDF](https://openreview.net/pdf/3bf69d9adc794c9623de601635cffc8a571d7c9a.pdf)
- 支持范围：合成微调数据、forget/retain 对照、多个评估维度和特定实验结论。
- 不支持：任意模型/语料的安全删除保证、企业数据治理方案或当前第25册实验结果。

### GA 与 NPO：损失目标和效果边界

Zhang 等人提出 Negative Preference Optimization（NPO），将 forget answer 当作不希望模型输出的负向回答，通过固定 reference 概率比构造自限式遗忘目标。论文将 GA 作为重要基线，分析其在部分设置下可能出现的模型效用崩塌；NPO 论文实验报告在其 synthetic/TOFU 设置上取得更好的 forget/retain 平衡与输出可读性。项目正文采用论文 NPO 目标的 sequence log-prob 形式，额外使用 retain-set next-token loss；这不等于复现论文全部训练和比较方案。

- 原始论文：[Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning](https://arxiv.org/abs/2404.05868)
- 核验位置：论文 §2 的机器遗忘/GA 定义，§3 的 NPO 推导，TOFU 实验章节，以及附录中的 `NPO+RT`/retain-loss 分析。
- 论文报告的 NPO 优势限于作者的模型、forget fraction、数据和训练配置，不能外推成“GA 必然崩溃”或“NPO 一定更好”。
- GA+retain 与 NPO+retain 中保留项的系数、答案长度归一化、reference checkpoint、学习率和训练步数都影响权衡。

### MUSE：不能只看一个答案能否精确复现

MUSE 将 LLM 遗忘评估拆成六项：无原文逐字记忆、无目标知识记忆、降低隐私泄漏、保留非目标效用、能扩展到不同删除请求规模、能处理连续删除请求。论文在其模型和数据集上发现多种算法在部分 forget 指标上有改善，但效用、隐私和顺序请求仍有问题。

- 原始论文：[MUSE: Machine Unlearning Six-Way Evaluation for Language Models](https://arxiv.org/abs/2407.06460)
- 支持范围：评估维度设计、其 benchmark 上特定模型/方法的观察。
- 不支持：把精确字符串不匹配直接等同于隐私保证，或将本地小样本结果称为完整 MUSE 评测。

### 开源工程实现与复现边界

作者团队的 [`locuslab/open-unlearning`](https://github.com/locuslab/open-unlearning) README 当前说明该仓库已取代旧 TOFU repo，并集中实现 TOFU/MUSE/WMDP/DUET 数据、GA/NPO/DPO/RMU 等方法及多种遗忘和保留指标。其 [`repro.md`](https://github.com/locuslab/open-unlearning/blob/main/docs/repro.md) 明确列出运行使用的硬件、训练配置，并说明单卡等设置变化会影响结果。仓库 `main` 为动态引用，本记录未固定 commit；它用于识别实践中要同时管理 dataset split、方法配置、目标模型和 evaluator 的工程合同，不用于复用其未锁定实现或宣称生产方案。

该 repo 的结果不迁移到本项目 0.5B 模型。第25册自定义 runner 专门保持 bundle/hash、方法和同模型 dev/holdout 条件可见；模型更新只生成新 checkpoint，不负责删除其他系统中的源数据或旧 artifact。

## 教学组织参考

一个公开实践型课程 [`Machine Unlearning`](https://machine-unlearning.shreyanbasuray.com/lessons/) 依次组织“删除不等于遗忘”、重训参照、SISA、近似遗忘、LLM 事实遗忘和可选 PyTorch notebook；其 lesson index 提供问题—代码—评测顺序。只将此作为教学组织参考，不据此断言最佳课程编排或某算法有效。

这一组织思路支持当前实战顺序：先制造可观察记忆，再用 retain-only retrain 做参照，接着跑 GA/NPO，再看 forget 与 retain 两侧输出。每个阶段都留下失败样本和继续拆章的入口，正文不从术语分类或论文时间线开始。

## 本项目的实施决定与推断边界

- 使用手写虚构 profile；不使用真实客户信息或 ABCD 用户语料。
- 目标集合由人工 sidecar 确定；准备工具绑定源 hash 和逐条审核计数。候选初始状态为 pending review，训练/评估资格关闭。
- 先做 all-profile SFT，再从同一基座和训练配置做 retain-only SFT 参考；之后比较 GA+retain 与 NPO+retain。代码实现为单卡/CPU可移植的低秩实验，不声称等价于 full fine-tune 或理论 exact unlearning。
- 评估记录 target exact-string echo、target answer sequence log-prob、retain exact-answer match 与原始输出。字符串和目标答案概率只是有限行为探针，不能证明知识不可恢复。
- profile 级 dev/holdout 规定只隔离查询措辞和 family 的评估分配；两类 profile 的训练样本仍先用于初始 SFT。Holdout 不是未见过的客户实体泛化集。
- 本轮检索未找到可核验的公开生产级客服 LLM 删除案例，可支持具体流程/成本。正文因此只写论文基准、作者开源 runner 和本项目合成练习，不把它们包装成企业经验。
- 实际训练、GPU、人工审核、holdout 和工件处置尚未执行。若用户运行出现 profile 间迁移、反复申请、缓存/RAG 同步或恢复攻击等新问题，先登记证据，再决定是否扩大脚本、章节或总纲范围。
