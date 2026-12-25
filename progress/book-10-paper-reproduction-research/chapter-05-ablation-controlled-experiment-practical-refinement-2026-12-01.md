# 第十册第五章精修记录（2026-12-01）

## 修改范围

- 正文：`book-10-paper-reproduction-research/chapters/05-ablation与controlled-experiment.md`
- 对照 `目录.md` 章节契约：用控制实验检验组件主张并排除替代解释；交付比较契约、消融设计和结果解释。
- 本次逐段阅读原章全文；不参考旧 progress 对章节覆盖或内容取舍的记录。

## 精修处理

- 以企业 RAG 问答里 reranker 与 citation verifier 的上线判断为贯穿场景，先明确问题与工程门槛，再落到因子组合、运行记录和决策。
- 保留比较单位、机制假设、替代解释、remove/replace/scale/data/loss/inference/robustness 七种消融、二因素交互、预算公平、配对波动、代理实验、伪消融、报告和面试表达。
- 将潜在结果记号、交互回归公式、样本量推导、复杂 bootstrap 代码及重复长算例收敛为场景、四格表、逐题迁移、预算表和执行卡；不再保留未运行 Python demo。
- 交互先通过“reranker 在有无 verifier 时分别增加多少”直观解释，再谈交互；不从公式起讲。
- 保留小模型 proxy 的边界，并增加资源晋级规则；示例数字均标明是构造数据。
- 原章节共 18 个主要编号；修订后继续保留 1—18 连续结构，未改变 `目录.md` 章节契约。

## 研究依据

- 新增证据记录：[消融与受控实验的设计证据](../../research/book-10-paper-reproduction-research/ablation-controlled-experiment-evidence-2026-12-01.md)。
- 核对 Google Tuning Playbook 对研究因素、待优化参数和固定参数的区分及指南前提。
- 核对 NIST 区组、全因子、分数因子 aliasing 和 foldover 的原始统计方法说明。
- 核对 Hagmann 等人关于 ML 训练与数据变异的推断可复现性研究，并限定其统计方法适用范围。
- 核对 Lightman 等人关于大规模监督数据不可直接比较，以及小规模 surrogate ablation 的具体设计。
- 核对 NeurIPS checklist 对复现路径、实验设置、统计误差和计算资源的报告条目。

## 静态验收

- 主要章节从 1 到 18 连续；结构匹配本册目录契约。
- 19 个 Markdown 链接中，17 个外部来源、2 个本地章节链接；本地链接解析检查无失效项。
- 正文无代码围栏或公式围栏；`git diff --check` 通过。
- 未运行 Python 示例或自动化测试。
- `python3 scripts/build_pdfs.py --dry-run --book book-10-paper-reproduction-research` 因环境缺少 Pandoc 未能生成构建命令；未构建 PDF。

## 后续

按书内顺序继续精修第十册第六章《负结果与实验报告》。
