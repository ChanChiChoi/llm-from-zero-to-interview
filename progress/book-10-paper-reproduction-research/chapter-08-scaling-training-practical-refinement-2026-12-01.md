# 第十册第八章精修记录（2026-12-01）

## 修改范围

- 正文：book-10-paper-reproduction-research/chapters/08-scaling与训练论文线.md
- 对照目录契约：判断 scaling 和训练论文规律成立的数据、计算和系统条件，形成规律假设、复现实验和预算边界表。
- 从头阅读原章节全文；未参考旧 progress 记录判定跳过范围；直接替换原章节正文。

## 精修处理

- 用企业代码助手训练和服务预算串起参数、token、数据质量、训练计算、任务能力与推理成本。
- 保留 Kaplan/Chinchilla 的问题差异、数据 mixture/合成数据、预训练与后训练/test-time compute、稳定性、分布式训练与生命周期成本。
- 把幂律、计算口径、梯度噪声和训练预算 demo 等公式/代码密集部分，重写为预算表、训练曲线解释和一组标明为教学构造的参数/token 候选。
- 将训练 spike 和强扩展示例改成可复查的排查/测量流程；保留具体结果时明确论文或教学设置边界。
- 删除原未运行的 Python budget demo 和重复计算推演；不新增可运行代码或公式围栏。
- 章节主标题保持连续并调整为 1—15；目录契约未改变。

## 研究依据

- 新增证据记录：[Scaling 与训练论文的预算、质量和系统证据](../../research/book-10-paper-reproduction-research/scaling-training-budget-quality-systems-evidence-2026-12-01.md)。
- 核对 Kaplan 与 Chinchilla 原始研究的实验对象和预算结论，限定固定 compute 结果的外推边界。
- 核对 Beyond Chinchilla 对推理请求规模的成本模型和 test-time compute 随任务难度变化的研究。
- 核对 2025—2026 数据配比、数据质量和合成数据研究，并保留语料、质量代理、训练预算等适用边界。
- 核对量化与 loss spike 的 2026 预印本、ZeRO 状态分片和 MegaScale 大规模训练系统报告。

## 静态验收

- 主要章节从 1 到 15 连续。
- 29 个 Markdown 链接：27 个外部来源、2 个本地链接；本地链接解析无失效项。
- 正文无代码或公式围栏；git diff --check 通过。
- 未运行代码示例或自动化测试。
- PDF dry-run 因环境缺少 Pandoc 失败；未生成 PDF。

## 后续

按书内顺序继续精修第十册第九章《Alignment 与 Preference Optimization 论文线》，重新阅读正文、契约和相关规范，并按当前写作规范研究其主张和证据边界。
