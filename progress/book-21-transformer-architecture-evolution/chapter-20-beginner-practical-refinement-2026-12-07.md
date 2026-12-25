# 第 20 章精修记录（2026-12-07）

## 修改文件

- 正文：book-21-transformer-architecture-evolution/chapters/20-FlashAttention与PagedAttention.md
- 本轮证据：research/book-21-transformer-architecture-evolution/attention-kernel-paged-kv-practical-evidence-2026-12-07.md

## 诊断与重写

旧稿技术覆盖完整，中心思想与 20.1–20.6 有效大纲一致；主要断点是方法按名词分别说明，抽象行统计和位置公式出现较早，读者不容易沿一次真实 serving 请求看见不同优化分别改了哪一段工作。

按 02 的知识复杂度选择组合支架：用多请求服务流程串起 prefill、decode、KV 分配与重复前缀；用未归一化权重的两块小例子解释 FlashAttention 为什么要维护可合并的在线统计；用 7-token 请求和 block size 4 的 table 走查逻辑/物理块映射；再用两分支共享尾块的 copy-on-write 轨迹解释正确性。保留 20.1–20.6 大纲职责，公式推导回链第十章；结尾区分 kernel、KV 管理和服务指标，并给出面试表达。

## 本轮研究与校验

重新核验 FlashAttention、FA2/FA3/FA4、Flash-Decoding、PagedAttention 原始材料、vLLM 当前 APC 文档和 PyTorch 2.15 SDPA 文档；使用 Berkeley Scalable AI 课程讲义中的可复算小例子作为教学路线参考。来源和数字边界见本轮 research 记录。

静态检查确认 20.1–20.6 编号完整、局部链接均存在、无代码围栏/数学分隔符/尾随空格；`git diff --check` 通过。未运行测试或构建。

## 后续

继续按当前规范 02 和有效章节契约检查第二十一章及后续章节，不根据旧 progress 记录判断章节是否可以跳过。
