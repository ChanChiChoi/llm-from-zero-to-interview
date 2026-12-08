# 银行客服工单分流项目

这是第二十五册贯穿全书的单一项目：读取一条英文客服消息，预测固定意图标签，再由业务配置把它路由到人工队列。模型不读取账户资料、不回答金融问题，也不执行账户动作；标签无效或系统异常时由服务层回退给人工。

## 可复现数据与署名

练习数据来自 [PolyAI/BANKING77](https://huggingface.co/datasets/PolyAI/banking77)。数据卡声明 CC BY 4.0；它适合重跑英语意图分类基线，不代表某家银行的生产工单。原始 CSV 固定到 PolyAI 仓库 commit `9d081458ff52e53cf7e848f414e6e9344e4e6696`，配置文件锁定每个文件的行数和 SHA-256。署名与许可入口见 [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md)。

下载的数据、派生拆分和原始文本只保存在本地 `data/`，已由 `.gitignore` 排除。仓库提交数据版本配置和聚合评估报告，不提交原始数据副本。

## 运行数据审计与首个基线

需要 Python 3.12 及 `uv`。在项目目录运行：

```bash
uv sync --frozen
uv run python -m bank_routing.data
uv run python -m bank_routing.baseline
```

数据命令从固定 commit 获取 `train.csv` 和 `test.csv`，核对哈希、行数、字段和 77 个意图，再从官方训练集分层切出 1,000 条验证样本（seed 42）。完整性审计会读取测试集来核对字段、行数、类别计数、重复文本和训练/测试精确文本交集；测试行不用于训练、模型/阈值选择或模型指标计算。具体本地快照写入 `data/processed/manifest.json`。

基线对照多数类预测和 TF-IDF + LinearSVC，使用验证集，并生成 [聚合指标 JSON](reports/baseline-validation.json) 和 [逐意图指标 CSV](reports/baseline-validation-per-class.csv)。聚合报告另含真实意图到预测意图的高频错分对，不保留原始消息文本。

## 首轮运行结果

2026-12-03，在锁定数据和 `scikit-learn 1.9.1` 下，验证集 1,000 条、覆盖 77 个意图：

| 方法 | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| 多数类 | 0.0190 | 0.0005 | 0.0007 |
| TF-IDF + LinearSVC | 0.8910 | 0.8914 | 0.8909 |

固定数据审计发现官方训练集、官方测试集及派生验证集都覆盖 77 类；本次精确字符串检查未发现 split 内重复文本，也未发现训练/验证或原始训练/官方测试之间的完全相同文本。它不检查语义近重复。

这是一次公开基准上的初始验证结果，不是官方测试结果、企业效果或上线结论。LinearSVC 的分数也不是校准概率；当前没有据此设置人工复核阈值。后续若调整特征或模型，使用验证集做选择，候选和口径固定后再评估官方测试集，并在报告中披露此前进行过的数据完整性审计。

## 生成意图目录与路由决策

```bash
uv run python -m bank_routing.catalog
uv run python -m bank_routing.routing \
  --request-id demo-request-001 \
  --model-revision contract-demo-model \
  --intent card_arrival
```

目录生成器从固定训练集的 manifest 读取 77 个源标签和样本数，输出 `configs/intent-catalog.json`。定义、近邻类别、负责人和审批状态留给业务人员核定；当前 77 类都未审批。目录版本绑定源 revision 和内容哈希，路由程序读取时会复核该哈希。`configs/routing-policy.json` 也保持草稿，队列映射为空、自动路由关闭。因此上面的合同演示会返回 `manual_review`，不会连接或写入真实队列。

## 项目目录

- `configs/banking77-source.json`：源仓库 commit、文件哈希、行数、许可入口和引用。
- `src/bank_routing/data.py`：下载、完整性检查、字段/标签审计、验证集切分和 manifest 生成。
- `src/bank_routing/baseline.py`：多数类和 TF-IDF/LinearSVC 验证集比较。
- `src/bank_routing/catalog.py`：从锁定 manifest 生成待业务确认的 77 类意图目录。
- `src/bank_routing/routing.py`：白名单校验、版本化策略决策和 fail-closed 人工复核。
- `configs/intent-catalog.json`、`configs/routing-policy.json`：标签目录与路由策略草稿。
- `reports/`：可提交的聚合评估结果；原始预测文本不写入报告。
- `data/`：本地数据快照、拆分和 manifest，不提交。
- `artifacts/`：后续训练产生的本地模型产物，不提交。

当前完成了数据快照、首轮审计、传统分类基线，以及默认人工复核的路由合同演示。真实意图定义、队列映射和业务审批尚未提供；模型 SFT、生产 API、灰度监控与回滚仍按书中后续章节逐步实现。本项目不把尚未完成的部分描述成上线系统。
