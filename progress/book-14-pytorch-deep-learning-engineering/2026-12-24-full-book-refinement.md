# 第十四册全书复核、结构整理、正文扩写与面试题（2026-12-24）

## 一、范围与四项复核

按全系列统一要求处理第十四册《PyTorch 与深度学习工程》：先联网核查最新资料，复核总纲/目录与章节小节设计，再检查各章中心思想与正文，最后补面试题。此前 2026-12-02 的逐章审计与 anchor refinement 记录保留在 progress/book-14-pytorch-deep-learning-engineering/；本轮在此基础上补全设计目录、修正章节层级、扩写薄节并新增每章面试题。

1. **联网核查**：2026-12-24 检索 PyTorch 官方资料，来源与边界见 research/book-14-pytorch-deep-learning-engineering/book-14-pytorch-deep-learning-engineering-2026-12-24.md。
   - PyTorch 2.15 Release Blog：重写 NCCL2 成默认并带 hang flight recorder/回滚路径、一侧 NIXL 传输 API（标注不稳定/CUDA stream 可捕获）、FSDP2 精度敏感参数 fp32 覆盖/CUDA graph 梯度累积/按参数梯度 dtype 与通信重叠等；写入第 7 章 7.22，限定版本/硬件/API 稳定性。
   - PyTorch 2.14/2.12 torch.compile 编程模型文档（Dynamo 追踪、graph break、guard、重编译、动态形状、fullgraph/error_on_graph_break）与 2026-06-24 ShapesSpec devlog（统一动态形状规格、unbacked、仍在演进）写入第 8 章 8.22；AMP 文档 GradScaler/累积顺序作为第 2/6 章已有依据保留。
   - 正文已有 PyTorch 2.15 API 引用、代码静态/已验证状态与教学示例边界保留；未新增未经本地/目标环境运行的新特性结论。
2. **总纲与目录**：
   - 原设计目录缺少第十四册总纲与章节大纲；新建 写作规范/全套书不同册的章节大纲结构/book-14-pytorch-deep-learning-engineering/：总纲.md、目录.md 和 10 份章节大纲（12 个文件）。
   - 简介.md、目录.md 补“每章末附 8 道面试题（10 章共 80 题）”及覆盖说明。
3. **章节中心思想与小节拆分**：
   - 保留 10 章“张量 → autograd → Module → 数据 → 训练循环 → 混合精度/显存 → 分布式 → debug/profiling → Transformer 实现 → 工程判断”的主线与中心问题，未发现需要新增、拆并或改序的章节。
   - 统一 10 章 H1 为“# 第 N 章：标题”（原用中文数字章号）；修复第 3—8 章章首“## 0. 本章范围与资料”为各自“## N.0”。
   - 修复第 7 章层级：把编号为顶层节的 H3（7.2/7.3/7.5/7.6/7.8/7.9/7.11/7.12/7.14/7.16/7.17/7.18/7.19）提升为 H2，把 7.2.1—7.2.3、7.19.1—7.19.3 由 H4 调整为 H3；全册 H2/H3/H4 编号检查通过。
   - 扩写 18 个偏薄 H3/H4（第 4 章 7 个、第 5 章 2 个、第 6 章 4 个、第 7 章 1 个、第 9 章 4 个），补充 padding/labels/mask、DataLoader worker/顺序/慢加载、训练循环慢/恢复 spike、FP16/验证 OOM、分布式 rank、Transformer 配置/RoPE/transpose/低精度 mask 等机制与排查。
4. **正文与证据边界**：
   - 新增第 7/8 章两段 2026 PyTorch 更新；保留各章 PyTorch 2.15 文档版本、代码/静态 demo 状态、手算/显存/KV/shape 假设和教学边界；未把 release 特性写成所有安装/硬件的性能或兼容保证。

## 二、面试题

- 10 章每章末新增“## 本章面试题”，每题“**Qn：问题**”+“回答要点：”，每章 8 题、8 个回答要点，共 **80 题**。
- 覆盖：Tensor shape/dtype/device/stride/broadcast/view、autograd/叶子/累积/AMP/DDP/checkpoint 边界、Module 注册/state_dict/train-eval、Dataset/DataLoader/padding/packing/sampler/worker、训练循环/有效 token/裁剪/验证/恢复、混合精度/显存/OOM、DDP/FSDP/DistributedSampler/no_sync、debug/profiling/compile、Transformer attention/RoPE/cache/loss、综合工程判断与可复现结论。

## 三、统计与验收

- 正文 10 个文件约 **473,659 字符**（本轮增量约 4.2 万字符，来自 18 个薄节扩写、80 道面试题及第 7/8 章研究段落）；设计目录 12 个文件（总纲、目录、10 份章节大纲）。
- 静态校验：10 章各 1 个 H1、1 个“本章面试题”、8 题/8 回答要点，合计 80/80；代码围栏成对；本地 Markdown 链接 0 失效（排除 fenced code 中误匹配）；标题/章号/编号检查通过；git diff --check 通过。
- 未验证：未运行新增/正文代码或 demo；未重建 PDF；未做公式/表格/Mermaid 目标平台实际渲染与逐式视觉检查；未逐条在线打开外链；PyTorch 2.15 新特性/ShapesSpec 未在安装环境实测或独立复现。

## 四、遗留与交接

1. PyTorch 2.15 Release Blog 中的 NCCL2/一侧传输/FSDP2/NVGEMM 等功能绑定具体版本、硬件/后端与 API 稳定性，后续目标环境需核对安装版本/文档并压测；不要把默认行为/博客结果当集群性能保证。
2. ShapesSpec/compile 动态形状/图断点/重编译仍在演进，需按安装版本、动态 shape 桶与导出/编译入口验证，避免将预览 API 写入生产基线。
3. 章节代码/手算与 demo 保持原静态/已验证标注；环境具备 pandoc/XeLaTeX、GPU/多卡时再做 PDF、公式渲染、CUDA/DDP/FSDP/compile 实测与故障演练。
4. 第十四册本轮完成；按全局队列继续第 15 册。
