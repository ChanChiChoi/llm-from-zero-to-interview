# 第 25 册现行客服工程

第十章的[运行命令与实测示例](../../book-25-vertical-post-training/chapters/10-在同一份业务输入上运行规则与通用模型.md)使用本册虚拟环境、CUDA 和本地 Qwen3-1.7B 权重。[基线结果](artifacts/ch10-baselines/)可以直接查阅，无须下载模型。

第 1–6 章是需求分析，没有运行脚本。第 7–9 章使用 Python 标准库，从**仓库根目录**按需执行：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch07_inspect_abcd.py
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch08_audit_coverage.py
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/ch09_prepare_baseline_cases.py
```

三份脚本分别对应数据剖析、覆盖盘点、当前版基线题准备。先按[数据清单](manifests/abcd-v1.1.json)准备 `data/abcd_v1.1.json.gz`。第九章的[开发测评题包](artifacts/baseline-dev-v2/)可直接查看；重新运行生成器会更新同一目录，不训练或评测模型。旧版实验不属于现行步骤，见[归档](../archives/)。
