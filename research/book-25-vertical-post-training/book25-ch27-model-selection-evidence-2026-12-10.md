# 第27章跨阶段模型选型：研究与项目证据（2026-12-10）

## 本轮问题

第27章原章纲准备横向比较多种后训练 checkpoint，但项目中现有评估入口的比较范围不同。需要决定正文是否可以承诺一个统一排名器，以及选型记录要保存哪些证据。

## 一手来源

1. Liang et al., [Holistic Evaluation of Language Models (HELM)](https://arxiv.org/abs/2211.09110), arXiv:2211.09110, 2022-11-16。论文把评估明确为场景与指标的设计空间，并在可行时对同一核心场景测量 accuracy、calibration、robustness、fairness、bias、toxicity、efficiency 等多个维度；同一套标准化条件下复测使模型结果更可比，同时暴露指标取舍。这里借鉴“先固定场景/条件，再看多个指标”的工程原则，不把 HELM 的基准、分数或覆盖率迁移到客服项目。
2. Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), arXiv:1810.03993 / FAT* 2019。论文建议模型报告说明预期用途、评估程序、与应用相关的条件切片、性能特征及局限。项目据此把候选模型、数据/评估版本、语言与 challenge-family 切片、成本和已知边界纳入交付记录；小型人工合成挑战不能代表人口或生产用户群体。

## 本仓库的可核实接口边界

- `projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py` 只在 `target_mode`、`task_boundary`、基座与 revision、数据清单 hash、eval 文件/lineage hash、样本数、loss scope、序列长度与 generation 上限一致时对照训练报告。输出有 exact action accuracy、macro-F1、valid JSON、可训练参数、峰值显存、耗时和 adapter/checkpoint 大小；它不提供跨 DAPT、偏好优化、红队、人设等任务的统一成绩。
- `projects-25-vertical-post-training/customer-support-workflow/scripts/run_redteam_eval.py` 为多个模型在同一个已批准 split 上推理、生成混合盲审包、校验人工评分并按 run/language/family 汇总；它可以形成 Base/SFT/DPO 红队内的直接比较，但只回答该红队合同下的问题。
- 现有脚本并不输出可互换的统一 metric schema。若样本/任务/裁判不同，数值不能拼成一个排行榜。第27章新增的 selection record 因而只校验血缘、匹配合同、必要 gate、holdout 时序和决策证据；它不会自动排序或替代人工审阅。

## 证据边界与待验证项

本记录依据论文页面和当前仓库源码审查，没有目标机器运行报告、完整跨阶段 predictions 或 checkpoint。脚本接口静态存在不证明评估已执行。选择结论必须等待人工审核、真实的 Base/训练分支输出、适配器或权重 hash、资源报告和 dev 盲审；holdout 只能在决策冻结后查看。样本很小或合成时只能定位可复现错误，不能据此推断生产率、语言人口表现或全球安全性。
