# 第 23 册第 8 章精修：网络基础与集合通信

- 日期：2026-12-08
- 范围：直接替换第 8 章原正文；依据当前 02a 标题和中心思想进行主题思想不变重写。
- 核心读者目标：让小白能沿训练 rank 的时间线区分“到达 collective 晚”和“collective 内通信慢”，并据此与资深工程师讨论网络路径、证据、故障边界和优化代价。

## 重写决定

旧稿的知识点覆盖较多，但读者容易先遇到 RDMA、RoCE、InfiniBand 和集合通信名词，再自行拼成完整的排障思路。本次以一次多节点训练的 rank 时间线作为主支架，先判断同步点前后的等待，再沿 GPU/NIC、fabric、collective 逐层解释。三个 rank 的向量演算只用于说明 collective 输入输出；环和树示意展示数据移动组织，不用局部算例替代整体机制。

保留并重组的中心内容包括 RDMA/GPUDirect RDMA、InfiniBand 与 RoCE 的边界、集合通信语义、Ring/Tree、并行策略的通信形状、端到端排障、实际云部署取舍和面试练习。产品版本相关主张明确限定到相应来源；教学数字不充当性能测试。

## 研究与证据

新增来源和证据边界写入 `research/book-23-ai-infra/book23-network-collectives-2026-12-01.md`，涵盖 NCCL、CUDA GPUDirect RDMA、NVIDIA Cumulus Linux、InfiniBand Trade Association、Megatron Core、PyTorch FSDP 及 AWS EFA 文档。正文链接到原始文档和研究记录。

## 静态验收

- 正文保留 02a 的 8.0–8.14 与“证据与教学边界”锚点。
- Markdown 围栏成对；本地研究记录链接目标存在。
- `git diff --check` 针对本章正文与研究记录通过。
- 未运行构建、测试或性能基准；Mermaid 页面渲染和 PDF 渲染未核验。

## 交接

下一章为《存储体系：本地盘、共享文件系统、对象存储和数据湖》。继续直接修改原章节文件，按 02a 锚点和本轮研究重新组织讲解；本记录只说明本章已做工作，不决定后续章节的跳过范围。
