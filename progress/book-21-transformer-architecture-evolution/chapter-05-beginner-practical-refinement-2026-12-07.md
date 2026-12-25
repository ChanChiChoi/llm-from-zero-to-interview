# 第五章：FFN、SwiGLU、Gated MLP 与 MoE FFN 入门实战化精修

- 日期：2026-12-07
- 修改范围：主题思想不变，整章重写正文组织；原章节 5.1–5.12 标题编号保留，直接替换原章节内容。
- 写作主线：以一条客服消息经过 attention 后的 token 向量为贯穿对象；先展示 dense FFN 的“扩通道、非线性变换、映回”路径，再用玩具通道值解释 GLU，继而逐项对齐 SwiGLU 的三组投影、参数匹配和代码；最后追踪 MoE token 的 router 选择、dispatch、expert 计算与合并，落到 total/active 参数和设备可访问性。
- 修改诊断：旧稿技术范围覆盖完整，但 FFN、SwiGLU 与 MoE 多以公式和抽象术语开场；MoE 缺少可持续追踪的 token 执行全貌，工程成本散见参数说明，读者容易把 SwiGLU 和 MoE 当作同一类替换。
- 本轮调整：将张量维度和矩阵参数公式放在简单形状/运行路径之后；增加小数值通道门控例子、近等参数算术、top-2 token 轨迹、expert dispatch/combine、权重部署和跨设备成本说明；标明专家编号不等于人类领域标签，并将性能结果限制在原论文/教程条件。保留 SwiGLU PyTorch 最小模块作为形状映射示例。
- 外部证据：research/book-21-transformer-architecture-evolution/ffn-swiglu-moe-beginner-practical-evidence-2026-12-07.md。本轮核对 Transformer、SwiGLU、Mixtral、Switch 原文，以及 Stanford 2026 MoE 讲义和 DeepSpeed 工程教程。
- 静态验收：5.1–5.12 共 12 个章节标题编号保留；3 条本地章节链接目标均存在；数学定界符和代码围栏成对；金额/参数算术与形状说明已静态复核；git diff --check 通过。
- 代码：保留 SwiGLU PyTorch 模块片段，按静态阅读说明输入/输出形状；未运行，未声称可执行验证通过。
- 公式：源码与数学口径需完成静态核对；GitHub/PDF 实际公式渲染尚未核验，公式渲染门禁未完成。
- 余项：第六章及后续本册章节和第六册之后的书册仍待持续精修；本章修改不代表本册或整体目标完成。
