# 第30章：机器遗忘候选的逐条审核记录——研究证据

**研究日期：** 2026-12-15

**范围：** 第25册机器遗忘合成数据审核包。

**研究问题：** 怎样让审阅者针对每条候选检查其内容、标签和来源，并让后续 bundle 准备能核对审核对应的确切候选版本？

## 一手来源

### Datasheets for Datasets

Gebru et al., [*Datasheets for Datasets*](https://arxiv.org/abs/1803.09010), arXiv:1803.09010。论文建议数据集文档说明动机、组成、收集过程、推荐用途等，以便数据集创建者和使用者沟通。它支持保留样本内容、来源和标签上下文；论文没有要求本项目采用 JSONL、哈希绑定或以下具体 checklist。

### NIST AI RMF

NIST 的 [AI RMF Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) 将数据选择/收集、测试评估考量和人类监督过程纳入风险映射与记录；[AI RMF Playbook 的 Manage 建议](https://airc.nist.gov/airmf-resources/playbook/manage/)列出记录数据来源、转换、标签、限制和元数据，并建立追踪数据集修改的程序。它们支持记录来源与人工审核责任，但不规定本项目的字段、哈希算法、审批阈值或双人审阅要求。

## 对项目的工程决策

原 unlearning approval sidecar 只由总体 `all_candidate_rows_reviewed=true` 声明 48 行已审，bundle builder 无法核对具体行的决定或检查项；审阅者还要在候选 JSON 与审批模板之间切换。修订后的审核包为每行提供 prompt、answer、profile facts、样本类型、split、attack surface、来源行 hash 和上下文 hash，并保留逐项 checklist 和决定。bundle builder 重新从当前候选文件构造上下文，核验精确行集合与 hash，再允许导出。

逐行 schema、六项 checklist、SHA-256 绑定和“全部获批才可导出”门是本项目的本地工程选择，不是 NIST 或论文的规范要求。哈希只能发现已绑定内容变化，不能证明事实正确、reviewer 有资质或审核独立；真人审核、样本质量与目标机器实验仍待完成。
