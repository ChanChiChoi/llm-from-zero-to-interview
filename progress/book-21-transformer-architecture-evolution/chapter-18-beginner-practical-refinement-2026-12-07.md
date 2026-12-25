# 第 18 章精修记录（2026-12-07）

## 修改文件

- 正文：`book-21-transformer-architecture-evolution/chapters/18-RoPE与长上下文位置外推.md`
- 研究依据：`research/book-21-transformer-architecture-evolution/rope-long-context-extension-practical-evidence-2026-12-07.md`

## 修改方向

保留“RoPE 位置扩展、插值/频率缩放、训练适配、方法比较”的章节中心，重写为面向初学者的工程排查顺序：用合同条款漏检解释上下文上限和有效能力的差别；先用数字例子说明 PI，再用不同快慢位置刻度解释 YaRN 等方法；结合 LongRoPE 和 Llama 3 405B 说明极长窗口需要训练流程；增加可复现实测清单和面试表达。公式推导删除，论文结果均限定到原模型、数据和评测条件。

## 证据与校验

研究来源和各论文的适用边界见研究记录。静态检查确认 18.1–18.6 编号完整，无代码围栏、数学分隔符或尾随空格；本次修改文件的 `git diff --check` 通过。未运行测试或构建。

## 后续

继续检查第 19 章正文和有效章节设计，按当前写作规范的教学锚点精修；不根据旧 progress 条目跳过章节。
