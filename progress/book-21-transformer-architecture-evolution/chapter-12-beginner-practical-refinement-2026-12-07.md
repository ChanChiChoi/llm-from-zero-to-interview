# 第 21 册第 12 章精修记录

日期：2026-12-07

## 范围

- 直接修订原章节：book-21-transformer-architecture-evolution/chapters/12-in-context-learning与显式token检索能力.md
- 保留原有 12.1–12.9 章节边界。
- 以临时故障码映射为贯穿例子，先建立“参数不变、prompt 提供规则”的直觉，再引出符号表达、微调对照、RAG 分工和机制证据。
- 将“是否使用上下文”转为可复核的受控评测：映射反事实替换、规则冲突、示例排列、证据位置、多证据组合和 RAG 分段核查。
- 将 ICL 机制解释限制在论文对应任务与模型范围，保留 attention 解释争议的双方证据。
- 联网检索的发现与边界存放于 research/book-21-transformer-architecture-evolution/in-context-learning-explicit-evidence-practical-2026-12-07.md。

## 内容调整

- 将公式放在具体故障码示例后，并在公式前定义符号。
- 将 attention 公式放在可见信息路径的直觉解释后，并在公式前定义 query、key/value、可见位置集合和 head 维度。
- 明确 ICL 示例会增加输入 token、prefill 计算和延迟，不等同于微调。
- 明确 RAG 的召回/排序与生成时证据绑定需要分开评估。
- 增加短程映射、冲突规则、位置敏感和多证据的企业评测表，以及面试总结。
- 本章定位和知识边界参考原始研究论文；来源、结论与未验证项记录在对应 research 文件。

## 验收状态

- 静态 Markdown 检查：通过。保留 12.1–12.9 共 9 节；14 个 Markdown 链接（3 个本地链接）均有目标；2 组 math fence、2 组 text fence 均闭合；行内数学分隔符配对；`git diff --check` 通过。
- 公式 GitHub/PDF 渲染：未验证，需在目标渲染器中检查。
- 未运行测试或 PDF 构建。
