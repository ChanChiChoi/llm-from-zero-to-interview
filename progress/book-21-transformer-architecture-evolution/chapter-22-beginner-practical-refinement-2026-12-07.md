# 第二十二章精修记录（2026-12-07）

## 本次目标

按当前写作规范 02 和有效章节设计，面向初学者解释 Dense/MoE 的训练与服务成本；保留资深工程面试需要的指标口径、比较条件和论文证据边界。保留 22.1–22.6 六节中心，直接重写原章节文件。

## 已完成

- 重写 `book-21-transformer-architecture-evolution/chapters/22-Dense与MoE训练服务trade-off.md`。先区分总参数、激活参数、权重驻留和实测结果，再沿训练 step、expert 通信、prefill/decode 服务过程解释成本，最后给出按任务、质量目标和 SLO 对齐比较的评审顺序。
- 以标注为教学示例的 expert 收件量说明长尾等待和 padding；将论文的 MegaBlocks、DeepSeek-V3、Megatron-Core、DuoServe-MoE 与 METRO 数据限定在各自模型、设备、负载和基线下。
- 新增[研究记录](../../research/book-21-transformer-architecture-evolution/dense-moe-training-serving-cost-evidence-2026-12-07.md)，分别记录论文事实和教学组织推断。

## 静态验收

- 22.1–22.6 标题完整，保留章节契约的参数、训练、通信、服务、比较与决策职责。
- 章节无代码围栏、公式块或行尾空白，文件以换行结尾。
- 章节内所有本地链接均存在。
- `git diff --check` 通过。
- 未运行测试或构建。

## 后续

继续第二十三章；逐章读取当前正文和有效章节设计，沿用当前写作规范 02 的教学锚点，不由旧 progress 记录决定跳章。
