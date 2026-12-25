# 第二十四章精修记录（2026-12-07）

## 本次目标

依照当前写作规范 02 和有效章节设计，保留核分解、因果前缀状态、复杂度条件、softmax 边界和有限状态含义；让初学者先看到机制解决的实际问题，再阅读数学推导。直接改写原章节文件。

## 已完成

- 重写 `book-21-transformer-architecture-evolution/chapters/24-Linear-Attention基本思想与核技巧.md`：以助手检索历史维修记录为场景解释 query/key/value、因果前缀和成对计算；先说明固定特征内积如何改变求和顺序，再用两个合成位置展示内容状态、归一化状态和 query 读出。
- 保留并澄清数学边界：精确的是对选定 kernel 的代数重排；有限特征近似 softmax 是另一问题；固定维度下 attention 汇总关于序列长度线性，但训练中间量、其他模型层和设备实测不能由状态形状单独推断。
- 新增[研究记录](../../research/book-21-transformer-architecture-evolution/linear-attention-factorization-practical-evidence-2026-12-07.md)，核验 Katharopoulos 等人的原始论文、Performer 和课程讲义，并区分数学推断与论文结论。

## 静态验收

- 24.1–24.6 标题完整，章节契约的核分解、递推、复杂度、kernel 边界和状态访问边界均保留。
- 数学围栏与行内分隔符配对；无代码围栏、行尾空白；文件以换行结尾。
- 章节内所有本地链接均存在。
- `git diff --check` 通过。
- 未运行测试或构建。

## 后续

第二十一册已推进至第二十四章；继续第二十二册及之后书册，逐章读取正文和有效章节设计，按当前写作规范 02 的教学锚点精修，不按旧 progress 记录跳章。
