# 第十册第四章精修记录（2026-12-01）

## 修改范围

- 正文：`book-10-paper-reproduction-research/chapters/04-实验复现方法.md`
- 对照章节契约：问题为“怎样定义复现目标并对齐关键实验条件？”，交付物为“复现协议、运行记录和差异诊断”。
- 按用户要求忽略既有 progress 中对本章的旧记录；本次以当前正文、`目录.md` 章节契约、写作规范 02 锚点和新查的一手资料为依据。

## 精修处理

- 用一个长文档问答 reranker 项目串起“定义主张—对齐对象—分阶段运行—诊断差异—汇报决策”的流程；以 FlashAttention 作为局部 kernel 与端到端收益的对照案例。
- 保留复现层级、baseline、公平预算、数据/模型/环境/评估对齐、缺代码/数据、负结果、报告和冻结 baseline 等章节责任。
- 将重复出现的差异、资源和报告解释合并，减少原稿中反复改写同一规则的长算例。
- 原“复现判定的 Python demo”改为“运行卡”，展示 RunID、唯一变量、固定条件、产物、未知项和决策如何连接。原 demo 只比较单指标与容差，容易被误读为自动判定复现成功；运行卡更贴合本章契约，也便于新手用于项目记录和面试陈述。
- 将公式优先的解释改为场景、表格、逐步检查和构造数字；构造数值明确标注为教学示例。正文不再包含公式、程序代码或 Mermaid 图。
- 保留原 22 个主要章节编号，修订第 18 节标题和内部教学组织；目录契约无需修改。

## 研究依据

- 新增证据记录：[复现实验协议与性能测量证据](../../research/book-10-paper-reproduction-research/reproduction-protocol-and-kernel-benchmark-evidence-2026-12-01.md)。
- 核对 NeurIPS checklist 与 code/data 指南的范围，避免将会议作者要求写成普适强制政策。
- 核对 NeurIPS 2026 MLRC 当前征稿范围，并在正文限定为当年专题说明。
- 核对 PyTorch 2.15 关于随机性、CUDA 异步计时、benchmark 预热/同步和 SDPA backend 选择的官方文档；保留版本边界。
- 核对 FlashAttention 原论文与 pass@k 原论文，正文对论文证据范围作条件化表达。

## 静态验收

- 主要章节从 1 到 22 连续；章节编号与 `目录.md` 契约一致。
- 23 个 Markdown 链接中，20 个外部链接、3 个本地章节链接；本地链接解析检查未发现失效项。
- 正文无公式围栏、代码围栏或 Mermaid 图；`git diff --check` 通过。
- 本章 PDF dry-run 因环境缺少 Pandoc 未能生成构建命令；未构建 PDF。
- 未运行示例代码或自动化测试。

## 后续

按全书顺序继续精修第十册第五章《Ablation 与 Controlled Experiment》，不依据旧 progress 跳章。
