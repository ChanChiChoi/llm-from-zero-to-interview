# 第 25 册现行客服工程

第十八章：[GPU 采集和动作头更新](scripts/ch18_dagger.py)冻结 Qwen3 编码器，从第十五章训练和开发起点分别运行三版策略。[离线回放](scripts/ch18_audit.py)核对状态转换，导出[纠错记录](artifacts/ch18-dagger/corrections.jsonl)和[审核结果](artifacts/ch18-dagger/audit.json)。[正文](../../book-25-vertical-post-training/chapters/18-用DAgger收集策略实际遇到的纠错状态.md)给出执行命令和模拟边界。

第十七章：[GPU 全量改写](scripts/ch17_evolve.py)与[离线审核、规则对照](scripts/ch17_review.py)独立读取第十五章训练集。[正文](../../book-25-vertical-post-training/chapters/17-用Evol-Instruct增加任务难度.md)给出执行命令；[统计](artifacts/ch17-evolution/report.json)、[模型候选](artifacts/ch17-evolution/candidates.jsonl)和[规则对照](artifacts/ch17-evolution/control.jsonl)按来源配对使用，不直接拼接。

第十六章：[逐行生成](scripts/ch16_expand.py)读取第十五章训练集，在 CUDA 上生成[第一轮](artifacts/ch16-self-instruct/generation/round1.jsonl)和[第二轮](artifacts/ch16-self-instruct/generation/round2.jsonl)。[离线审核](scripts/ch16_review.py)核对来源、复算答案、跨轮去重，输出[候选](artifacts/ch16-self-instruct/candidates.jsonl)、[逐条记录](artifacts/ch16-self-instruct/audit.jsonl)和[统计](artifacts/ch16-self-instruct/report.json)。[正文](../../book-25-vertical-post-training/chapters/16-用Self-Instruct扩充任务种类.md)给出运行命令。候选尚未合并进训练集。

第十五章的[全量构造脚本](scripts/ch15_build.py)读取第十四章种子与冻结开发题索引，输出到 [ch15-seeds](artifacts/ch15-seeds/report.json)。运行命令、划分边界和 基础行为及库存、款项对照的判据见[第十五章](../../book-25-vertical-post-training/chapters/15-盘点数据缺口并构造可核查的种子.md)。扩写只使用 `train.jsonl`；`audit.jsonl` 供核查，不作为模型输入。

第十四章从仓库根目录运行 `scripts/ch14_build.py` 与 `scripts/ch14_model_check.py`（脚本路径相对于本工程，均需本册虚拟环境及 `--model-dir`）。[章节内有完整命令](../../book-25-vertical-post-training/chapters/14-确定第一批种子样本要教的行为.md)；[本轮数据产物](artifacts/ch14-data/)区分历史盘点、冻结诊断题、模拟训练/验证数据和模型前向检查。

第十一章从仓库根目录执行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch11_handoff.py`，根据已有实测记录生成[三张交接表与来源摘要](artifacts/ch11-handoff/)，无需 GPU。

第十章的[运行命令与实测示例](../../book-25-vertical-post-training/chapters/10-在同一份业务输入上运行规则与通用模型.md)使用本册虚拟环境、CUDA 和本地 Qwen3-1.7B 权重。[基线结果](artifacts/ch10-baselines/)可以直接查阅，无须下载模型。

828 题共用一份答卷。`ch10_review.py` 以独立模型生成 `auto-review.tsv`；`ch10_tally.py` 校验冻结题面、判据和答卷的摘要后，结合 `checked.json` 输出 `review.tsv`，并按任务和事项计数。后者只需 Python 标准库。

第 1–6 章是需求分析，没有运行脚本。第 7–9 章使用 Python 标准库，从**仓库根目录**按需执行：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch07_inspect_abcd.py
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch08_audit_coverage.py
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch09_prepare_baseline_cases.py
```

三份脚本分别对应数据剖析、覆盖盘点、当前版基线题准备。先按[数据清单](manifests/abcd-v1.1.json)准备 `data/abcd_v1.1.json.gz`。第九章的[开发测评题包](artifacts/baseline-dev-v2/)可直接查看；重新运行生成器会更新同一目录，不训练或评测模型。旧版实验不属于现行步骤，见[归档](../archives/)。
