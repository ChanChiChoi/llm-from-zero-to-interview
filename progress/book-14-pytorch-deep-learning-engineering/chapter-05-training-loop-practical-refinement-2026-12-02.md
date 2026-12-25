# 第十四册第五章《训练循环工程》讲解方式精修

## 本轮任务

按当前写作规范 02 对第五章进行主题思想不变的正文精修。以当前[本册简介](../../book-14-pytorch-deep-learning-engineering/简介.md)和[目录](../../book-14-pytorch-deep-learning-engineering/目录.md)中的第五章承诺为契约；不使用旧 progress 记录决定本轮范围或跳过内容。

## 读者路径诊断

原稿覆盖了 loss 分母、累积窗口、裁剪、scheduler、验证、checkpoint 和异常定位，但训练循环速查一开始连续摆出多组公式，读者先要理解符号，再回头在后文寻找这些关系对应的代码动作。前文与后文的算例虽有重复数字，却没有明确约定为同一条状态路径，导致 loss、梯度和恢复训练容易被读成彼此独立的知识点。

本轮将一个含两个 micro-batch 的更新窗口作为主支架：A 有 4 个有效预测 token、mean loss 2；B 有 16 个有效预测 token、mean loss 1。沿这个窗口解释分母如何决定梯度权重、何时累计与裁剪、一次参数更新对应几次 scheduler 更新，以及怎样在验证和恢复环节核对结果。该支架与章节中心一致，没有改变章节级职责或范围。

## 正文修改

正文直接修改：[第五章：训练循环工程](../../book-14-pytorch-deep-learning-engineering/chapters/05-训练循环工程.md)。

- 重写 5.1.1 的开篇教学顺序，以 loss sum 8、16 和分母 20 得到 1.2，并对照 micro-batch 等权的 1.5；随后用状态表追踪清梯度、读入两批、累计反向、裁剪、参数更新、scheduler 与 checkpoint 边界。
- 把原先先列多组公式的 quick reference 改为一个可执行窗口的解释，保留必要公式在各知识点需要处出现；小节层级编号不变，标题调整为符合新讲解路径的表述。
- 在 5.2 交代分类 step 是隔离 API 顺序的局部例子，与全章 causal LM 贯穿算例的关系。
- 在 5.6 补清楚多 micro-batch 窗口应先累积、后整体裁剪；分批裁剪会改变各 micro-batch 梯度的相对占比。
- 在 5.7.3 对齐开篇数字，解释 `loss_sum`、`valid_count` 与 mean loss 缩放的对应，并补入 Transformers 团队公开复盘的梯度累积分母问题及版本边界。
- 在 5.8 限定 scheduler 前进一步的条件是项目按 optimizer step 调度；在 5.9 把日志项改为能定位 batch、真实更新、分母、学习率、裁剪前范数、有效 token 吞吐和资源状态的审计表。
- 在 5.10 复用同一组数字解释验证集 token 聚合；在 5.17 说明完整 demo 使用的窗口 token 数 17、13 与开篇 4、16 数字承担不同检查任务。
- 未改动已有代码和历史验证声明；未运行代码或测试。

## 研究与证据

新增研究入口：[训练循环讲解与机制证据](../../research/book-14-pytorch-deep-learning-engineering/book14-training-loop-practical-anchors-2026-12-02.md)。本轮核对 PyTorch 2.15 的 CrossEntropyLoss、clip_grad_norm_、optimizer/scheduler 与 checkpoint 文档，并查阅 Hugging Face Transformers 团队关于变长 token 梯度累积的第一方复盘。数字例子均明确为教学构造，不推演真实训练性能或泛化收益。

## 验收与未完成项

- [x] 对整章 5 个块公式逐式检查源码、符号与计算口径；开篇公式已移除，保留公式的算例和关系与正文一致。
- [x] 完成整章代码围栏、数学定界符、Markdown 表格、相对链接和引用目标静态检查；backtick 围栏 84 个、tilde 围栏 10 个，均成对；块公式 5 组均成对；章节相对链接目标存在。
- [x] `git diff --check` 对章节正文通过；新研究与进度记录无行尾空格；章节一级结构和小节层级未变，5.1.1 标题按新讲法更新。
- [ ] 实际查看 GitHub 页面或 PDF 对应页面，确认公式和相邻版式渲染；目前未查看目标平台渲染，公式渲染验收未完成。
- [ ] 继续第十四册第六章及后续章节；本记录只覆盖第五章，不表示整册完成。
