# 第 21 册第 3 章：多头投影与 head 作用精修

日期：2026-12-07

## 修改方式与章节契约

本轮采用“主题思想不变重写”，直接改原章节文件。按用户要求未读取历史 progress 记录。本册目录确认本章负责 Q/K/V 投影、多头结构、表示子空间、head pattern/剪枝证据与 KV cache 的基本联系；未发现本章单独的详细 02a 文件，因此保留原有 3.1–3.9 标题层级和章节职责。

## 原稿断点与重写路径

原稿机制正确、证据覆盖充分，但 QKV 张量公式、QK/OV 双线性式、head pruning 文献和近期方法连续出现，日期解析例子与多头结构连接较弱，初学者容易先记住术语却看不到它们在一次输入中的分工。重写将同一日期排查单作为锚点，先用两个明确标为教学假设的读取路线讲多头，再用小形状表跟踪投影、分数、拼接和输出；随后在直觉之后引入 QK 与 OV 公式。

表示子空间改成“同一完整输入的不同投影视角”，说明它不等于输入硬切片、正交坐标或固定语义岗位。Head 证据分成 pattern 观察、行为干预和真实服务收益三类；剪枝说明要区分屏蔽与结构删除，质量、硬件和并发条件需实测。KV cache 用固定总宽度例子说明 Query head 数、每头宽度和 K/V head 数不能混为一谈。

## 本轮证据与交付

- 原章节：book-21-transformer-architecture-evolution/chapters/03-qkv-attention-head与表示子空间.md
- 证据记录：research/book-21-transformer-architecture-evolution/transformer-multihead-head-practical-evidence-2026-12-07.md
- 核心来源：Transformer 原论文 §3.2.2；Stanford CS224N 多头结构讲解；Harvard Annotated Transformer；Clark 等人的 BERT head pattern 研究；Michel 等人的 NeurIPS 2019 剪枝实验；NeurIPS 2025 causal head gating 研究。
- 本章未新增可执行代码；教学场景与矩阵形状均标明为示意，不代表真实模型 head 角色或实测表现。

## 静态验收与未完成项

- git diff --check 通过。
- 本章 9 个二级章节标题与原编号相同；12 个公式围栏成对，行内公式与代码标记平衡。
- 7 个 Markdown 链接中 3 个本地链接均可达；未发现行尾空格。
- 未运行测试、benchmark、模型 API 或 PDF 构建。
- 公式源码已静态检查，但未在 GitHub 页面或 PDF 目标平台逐式视觉确认，公式渲染门禁仍待完成。
