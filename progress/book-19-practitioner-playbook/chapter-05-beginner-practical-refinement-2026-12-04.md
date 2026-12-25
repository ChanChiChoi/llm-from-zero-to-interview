# 第十九册第五章《分布式训练事故的状态与证据》面向初学者的实战精修

精修日期：2026-12-04。状态：正文教学方式调整完成，静态检查完成；继续进入第六章，不以旧 progress 状态决定跳章。

## 本轮目标

按照本次精修核心，面向初学者先建立可跟随的工程问题，再帮助读者达到能和资深项目工程师讨论实现、验证、故障边界与成本取舍的水平。采用平铺直叙的实战讲解，使用 Writing Norm 02 的具体问题、状态/数据轨迹、手算例子和证据表组合锚点，不以公式开篇或用长代码代替解释。

## 正文改动

- `chapters/05-分布式训练事故宝典.md` 的 5.1 先呈现四 rank 教学快照，再提出排查问题；将 rank、phase、collective、token、loss 与 checkpoint 连成一条调查路径。
- 5.3 改为读 collective 调用序列，并保留同一 process group 内的 rank、成员、shape、dtype 和调用顺序要求。
- 5.5—5.7 用同窗四 rank 数据手算输入负载、监督目标与 loss 分母；把 straggler 和通信时长解释成候选线索，不直接判根因。
- 5.9—5.12 以 shard 清单、恢复前后 step/LR 和 pipeline 小例子讲 checkpoint、resume、FSDP/ZeRO 与流水线；保留 API、拓扑和测量假设边界。
- 5.15 把重复指标公式改为“问题—先核对—缺数据处理”速查表。
- 5.16 将原综合审计器替换为短小的 collective 顺序检查片段，并按输入 token、完整 step 时间、通信、loss、checkpoint、resume 逐项解释测量结论与未知边界。
- 修正第五章到第四章精修后审计示例的本地锚点。
- 章节中心和目录契约未变：从 rank、collective、负载关键路径与 checkpoint 证据定位分布式卡死、变慢和恢复偏差。

## 证据与边界

本轮逐项核对 PyTorch 2.15 DDP、NCCL 环境变量、分布式调试、Distributed Checkpoint、FSDP、torchrun 官方文档；NVIDIA NCCL troubleshooting；GPipe 原论文。研究证据另记于[第五章分布式事故诊断研究记录](../../research/book-19-practitioner-playbook/book19-ch05-distributed-incidents-beginner-practical-2026-12-04.md)。教学数据为构造数据；示例代码只静态审阅，没有运行；未做目标集群复现、restore 演练、性能测量或 PDF 构建。

## 静态检查

- 复核章节标题和 5.1—5.20 连续性。
- 复核本章本地 Markdown 锚点、代码围栏和 `git diff --check`。
- 未运行示例代码或自动化测试。

## 下一步

按章节契约继续第六章《SFT 与对齐训练坑》，重新读正文和目录，不以既有进度记录作为跳过依据；继续用初学者能跟上的行为样本、训练轨迹、反事实和实测边界组织解释。
