# 第23册第45章交接记录（2026-12-02）

## 状态

第45章已完成精修。下一步顺序处理第46章推理故障定位。第24册仍未开始。

## 本次文件

- 正文：book-23-ai-infra/chapters/45-训练故障定位-loss异常-hang-oom-通信慢和io慢.md
- 新建章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/45-训练故障定位-loss异常-hang-oom-通信慢和io慢.md
- 研究记录：research/book-23-ai-infra/book23-training-fault-diagnosis-2026-12-02.md

## 精修内容

- 完整读过旧稿后，围绕时间线、最早异常 rank、step/batch 与版本证据重组。
- 处理 loss spike、NaN/Inf、参数未更新、hang、OOM、通信、慢 step、数据 I/O、checkpoint/resume 和最小复现。
- 对 PyTorch anomaly detection、CUDA memory snapshot、Profiler、Distributed debug、AMP、DCP 和 NCCL 工具行为按当前官方文档注明适用边界。
- 解释 PyTorch allocator snapshot 对 NCCL/外部分配的可见性限制，以及 profiler/debug 的额外开销。
- 删除固定比例门槛公式和大型合成审计程序；没有添加未校准的统一阈值或环境变量配方。

## 静态检查

- 正文与章节契约的18个二级标题完全匹配。
- 正文254行；8个 Markdown 链接均为 HTTPS；无代码围栏、行尾空格。
- Git diff 空白检查通过。
- 未运行测试、训练、GPU/NCCL 命令、代码或 PDF 构建。

## 后续顺序

继续第46章。第23册全部正文、6个 guide、简介、目录和必要导航完成前，不得开始第24册。本次未读取旧 progress 记录。
