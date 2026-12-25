# 第二十四册第二十四章精修记录

- 日期：2026-12-08
- 范围：直接替换 book-24-llm-inference-engine/chapters/24-tensor-parallel-pipeline-parallel与serving并行.md 正文；未修改 02a 章节契约和标题。
- 核心目标：让具备基本 GPU、Transformer 与 serving 前置的初学者能说清各并行方式的对象、一次请求经过哪些设备，以及如何按负载与拓扑做工程取舍。

## 重写判断

旧稿有相关术语和选型清单，但较早使用公式和概览式结论，TP、PP、DP 的实际请求路径、KV 放置和通信开销之间没有贯穿锚点。部分拓扑建议容易被读成“跨节点 TP 一概不可用”或“DP rank 可无条件独立”。本轮用一套 16-GPU 容量规划问题串起副本扩展与单模型扩展，再分别用层内计算、pipeline 时间线、DP cache locality 和 MoE token 路由展示执行过程。

## 正文处理

- 保留 02a 的 24.0–24.25 全部 26 个锚点，未新增或改动标题层级。
- 将训练并行与 serving 并行目标分开，说明训练论文和 vLLM release 文档各自能支持什么。
- 解释 TP 的层内分片、通信和 KV 布局条件；PP 用 stage 执行表和简化时间线讲清等待与 bubble；DP 用副本布局和 KV cache 命中例子解释路由权衡；EP 用 MoE token dispatch/combine 讲清专家分布。
- 将 vLLM v0.32.0 的单节点 TP、多节点 TP+PP、独立 DP KV cache、DP 路由与 EP 支持写成有版本边界的候选方案，不作无条件性能保证。
- 增加基线、拓扑和代表性 workload 的实际对照指标；删除不需要的公式和代码脚本。

## 研究与校验

- 事实证据见 research/book-24-llm-inference-engine/book24-parallelism-serving-evidence-2026-12-08.md。
- 正文锚点与 02a 列表逐项比对：26/26 匹配。
- 本地 Markdown 链接均存在；代码围栏、公式定界符和行尾空格检查通过；git diff --check 通过。
- 本章没有公式或代码块；没有运行模型、通信基准或 PDF 构建。
- 未进行目标读者试读、部署实验或源码级版本审计；实际模型切分、NCCL 路径、EP 后端与各 rank KV 容量仍须按目标版本和硬件核验。
