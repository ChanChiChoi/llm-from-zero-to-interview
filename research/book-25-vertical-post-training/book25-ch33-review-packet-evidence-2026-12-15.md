# 第33章：多模态样本审核上下文与数据血缘——研究证据

**研究日期：** 2026-12-15
**范围：** 第25册客服截图附件支线的人工样本审核模板。
**研究问题：** 审核者需要看到哪些上下文，才能核对合成图像样本本身并留下可追溯的审核记录？

## 一手来源与支持范围

### 1. Datasheets for Datasets

- Gebru et al., [*Datasheets for Datasets*](https://arxiv.org/abs/1803.09010), arXiv:1803.09010。
- 论文提出数据集文档应说明动机、组成、收集过程、推荐用途等，并强调数据集创建者与使用者需要能沟通这些信息。其问题框架还覆盖预处理、清理、标注、分发和维护。
- 这支持审核材料保留数据内容、来源/转换和标签上下文，便于创建者与使用者检查数据适用性；论文没有规定本项目所用的 JSONL 字段、逐图审核界面或哈希算法。

### 2. NIST AI RMF

- NIST，[AI RMF Playbook：Manage 3.2](https://airc.nist.gov/airmf-resources/playbook/manage/)，以及 [AI RMF Core：Map、Measure](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/)；AI RMF 1.0 的官方出版入口为 [NIST AI 100-1](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)。
- Playbook 建议记录数据来源、来源起点、转换/增强、标签、依赖、限制和元数据，并检查数据收集/处理是否符合数据集目的。AI RMF Core 列出在所选上下文中记录任务与方法、数据选择/收集相关的测试评估考虑，以及定义并记录人类监督安排等结果。
- 这些材料支持保留审核上下文和责任记录；AI RMF 与 Playbook 是自愿框架/建议，不规定本项目模板的具体字段或审核门阈值。

## 项目落地与边界

当前多模态审核模板 v0.1 只有 sample ID、family、split 和 image hash。审核者必须在模板、源草案和 PNG 目录之间来回定位，题目、target、字段标签和图片版本也没有作为同一份审核上下文呈现。

项目修订版把题目、target、可见/不可见字段、不可声称内容、安全标签、system policy、图片路径与图片 hash 放入模板的 `review_context`，并计算 `review_context_sha256`。审核者在独立字段完成渲染与模糊、target 图像依据、字段标签、隐私/指令边界、family/split 等检查。导出器将审核上下文与当前源草案和图片重新比对；已批准样本必须完成所有适用检查。

上下文快照、结构化 checklist 和 hash 绑定是本项目降低跨文件误审与过期审批风险的工程控制，不是论文或 NIST 要求，也不是质量保证。它们不能证明 target 正确、审核者专业或标签无争议；所有候选仍需真人逐张审核，小型合成样本也不能证明生产质量。
