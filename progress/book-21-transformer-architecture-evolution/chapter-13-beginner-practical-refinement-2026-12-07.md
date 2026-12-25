# 第 21 册第 13 章精修记录

日期：2026-12-07

## 范围

- 直接修订原章节：book-21-transformer-architecture-evolution/chapters/13-长距离依赖与lost-in-the-middle.md
- 保留原有 13.1–13.7 章节边界。
- 用一份跨章节服务合同贯穿“默认规则 + 例外 + 日期条件”的长距离证据组合问题。
- 将 context window、证据是否进入 prompt、定位/绑定/推理、答案依据拆成可排查步骤。
- 引入证据范围、分散度和推理深度，转为可构造的工程测试因素。
- 对比 Needle、RULER、NoLiMa、LongBench 的覆盖范围与盲点；加入企业测试协议、成本和答案依据指标。
- 新鲜研究证据和边界记录在 research/book-21-transformer-architecture-evolution/long-context-position-evidence-practical-evaluation-2026-12-07.md。

## 内容调整

- Lost in the Middle 结论限定在其测试任务、模型与实验设置。
- 保留 LURCH 与 CRE 的新预印本方向，简化统计描述并明确不视为普适因果结论或统一评测标准。
- RULER 部分说明其合成任务种类，同时列出论文自述的位置控制和真实任务对应限制。
- 把长上下文能力评估落到位置切片准确率、证据支持度、失败样例、token、延迟和费用。
- 增加可直接复述给面试官的工作负载评测方案。

## 验收状态

- 静态 Markdown 检查：通过。保留 13.1–13.7 共 7 节；11 个 Markdown 链接（5 个本地链接）均有目标；text fence 闭合；行内数学分隔符配对；`git diff --check` 通过。
- 公式 GitHub/PDF 渲染：本章无公式；Markdown 渲染尚未通过 PDF 构建验证。
- 未运行测试或 PDF 构建。
