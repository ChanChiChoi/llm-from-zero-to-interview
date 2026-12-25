# 第 19 章精修记录（2026-12-07）

## 修改文件

- 正文：book-21-transformer-architecture-evolution/chapters/19-Sliding-Window与稀疏注意力.md
- 本轮证据：research/book-21-transformer-architecture-evolution/sliding-window-sparse-attention-practical-evidence-2026-12-07.md

## 诊断与重写

旧稿覆盖了窗口边界、层间传播、dilation、global、BigBird、DSA 与技术边界，中心思想和有效大纲一致，但阅读主线更像概念/论文清单：读者能看到术语和公式，不容易沿同一输入比较每种 pattern 究竟能读到什么，也缺少把理论关系数、证据命中和服务速度连起来的操作顺序。

保留 19.1–19.6 的中心思想和边界，按 02 教学锚点重写。以长支持工单为主支架，用同一组位置对照各 pattern 的可见集合；用 W=3 的状态表和两层传递过程走查单层范围与跨层路径；用步骤加教学 trace 解释 DSA 的“打分—Top-K—主 attention”。复杂度放在可见关系讲清之后；最后增加模型适配、业务证据评测和目标硬件 profile 的检查清单及面试表达。

## 本轮研究与校验

本轮重新检索并核验 Longformer、Mistral 7B、Sparse Transformer、BigBird、DeepSeek-V3.2、FlashAttention 原始论文，并阅读 Stanford MS&E 319 课程讲义中的 sparse attention 说明。事实和边界见本轮研究记录。

静态检查确认 19.1–19.6 编号完整、10 个内部链接均存在、无代码围栏/数学分隔符/尾随空格；`git diff --check` 通过。未运行测试或构建。

## 后续

继续检查第二十章正文和有效章节设计；仍按当前写作规范 02 的知识复杂度选择支架，不以旧 progress 记录判断章节是否可跳过。
