# 第十四册简介重写（2026-12-30）

## 范围与缘由

- 用户消息（本册原话第 1 条，2026-12-30）：按书名定位、不预设其他范围；只要属于 PyTorch 与深度学习工程的内容都纳入；按第 25 册/第 23 册简介模式重写第 14 册，并提醒需要联网搜索。
- 本轮只改读者侧 `book-14-pytorch-deep-learning-engineering/简介.md`；总纲、目录、正文及其他册未动。
- 按《PyTorch 与深度学习工程》书名完整定位：覆盖 Python/环境/依赖/配置/日志/代码评审、Tensor/存储/stride/设备/算子、autograd/计算图/梯度/高阶/hooks、Module/参数/buffer/初始化/容器/state_dict、Transformer/MoE/多模态/生成组件、Dataset/DataLoader/collate/padding/packing/sampler/worker、训练循环/优化器/调度/验证/checkpoint/恢复、混合精度/FP16/BF16/FP8/数值稳定/量化训练、显存/激活/重计算/offload/KV/OOM、DDP/FSDP2/DTensor/TP/PP/SP/EP/通信、torchrun/弹性/容错/分布式 checkpoint、torch.compile/Dynamo/Inductor/Triton/CUDA Graph、torch.export/ExecuTorch/ONNX/量化/模型转换/边端、性能/profiling/基准/roofline/内核、Debug/NaN/异常/最小复现、测试/CI/回归/可复现/实验追踪/MLOps、RL/RLHF/RLVR/rollout/奖励/验证器/TorchTitan/TitanRL、扩散/生成/多模态/语音/视频/3D 训练、数据/IO/存储/网络/CPU/GPU/容器/云/安全、科学计算/可微编程/图/推荐/时间序列/自定义算子、工程判断/方案比较/故障复盘/协作/文档/生态/前沿，不因现有 10 章或其他册预先缩窄。

## 写法与结构

按第 25 册/第 23 册简介模式重写：

1. 场景开篇：toy 训练能跑但长序列 OOM、FP16/FP8 NaN、DDP 分母/采样器/日志、checkpoint 恢复不一致、torch.compile graph break/重编译/结果不同、量化/导出/边端失败、性能瓶颈定位，引出“对象/契约/shape—手算—代码—验证—失败—边界—工程判断”。
2. 10 类岗位/角色表：Python/ML 学习/转行、模型实现/算法、训练/优化/分布式、推理/部署/性能、数据/训练平台/MLOps、Debug/性能/系统、生成/多模态/RL、编译器/内核/框架、技术负责人/架构/评审、面试官/教师/开源维护者；每行写“真正要作出的判断”和“用什么检查与证据”。
3. 六个工程习惯 + 13 个可靠性判断示例：代码能跑/loss 降、显存估算/OOM、FP16/BF16/FP8/GradScaler、梯度累积/大 batch、DDP loss 变、checkpoint 恢复、torch.compile/CUDA Graph、torchrun elastic 自动续跑、量化/导出/边端、Triton/内核优化、profiler 慢 kernel、loss 正常但实现错、性能/显存优化值不值得。
4. “谁适合读，怎样算读完？”：前置、12 条读者结果、完成标准与现有 10 章/80 题关系。
5. 全书任务清单：
   - 统一验收 5 条（对象/契约/shape/状态、正确性可验证、性能/显存/数值/成本有证据、故障/恢复/可复现/可维护、工程判断与边界）。
   - 第一部分 **A–V 22 组、132 个能力编号**（每组 6 项）：A Python/环境/依赖/配置、B Tensor/存储/设备/布局/算子、C Autograd/计算图/梯度/高阶/hooks、D Module/参数/buffer/初始化/容器、E 模型组件/Transformer/MoE/多模态/生成架构、F Dataset/DataLoader/采样/预处理/数据管线、G 训练循环/优化器/调度/验证/checkpoint/恢复、H 混合精度/浮点/FP8/数值稳定/量化训练、I 显存/激活/重计算/offload/KV/OOM、J 并行/分布式/DDP/FSDP2/DTensor/TP/PP/SP/EP/通信、K 弹性/容错/torchrun/分布式 checkpoint/集群、L torch.compile/图捕获/Dynamo/Inductor/Triton/CUDA Graph、M torch.export/ExecuTorch/ONNX/量化/模型转换/边端、N 性能/Profiling/基准/Roofline/内核/端到端、O Debug/异常/NaN/hook/最小复现、P 测试/CI/回归/数值一致/可复现/实验追踪/MLOps、Q RL/RLHF/RLVR/策略/rollout/奖励/验证器/TorchTitan/TitanRL、R 扩散/生成/多模态/语音/视频/3D 训练、S 数据/IO/存储/网络/CPU/GPU/容器/云/安全、T 科学计算/可微编程/图/几何/推荐/时间序列/自定义算子、U 工程判断/方案比较/故障复盘/协作/文档/代码评审、V PyTorch 生态/库/版本/前沿/社区/证据。
   - 第二部分：一个 PyTorch/深度学习工程改动要留下的 6 类证据表（需求与契约、代码与环境、正确性/数值、性能/资源、故障/恢复/边界、文档/协作/治理），区分模型/训练/算法实现与性能/分布式/编译/部署项目。
   - 第三部分：12 类常见工程现象与责任边界表（能跑/loss 降但结果错、shape/广播/静默算错、梯度 None/NaN/累积、OOM/碎片、FP16/BF16/FP8 问题、DDP loss/挂起、checkpoint 恢复、compile 慢/重编译/结果不同、量化/导出/边端失败、profiler/单次 benchmark、elastic/容错、小实验/论文/版本外推）。
   - 第四部分：5 组 PyTorch 与深度学习工程术语/指标表（张量/自动微分/模块/数据/训练；显存/精度/并行/通信/容错；编译/导出/性能/Debug/测试；RL/生成/多模态/图/科学计算/部署；工程判断/证据/协作/安全/前沿）。
6. “没有大 GPU 和大集群，怎样练习 PyTorch 与深度学习工程？”：CPU/单卡小模型、手算账本/单批/数值梯度/单测、checkpoint/恢复/故障、AMP/量化/重计算/offload 概念与数值、双进程 DDP/elastic/重分片、compile/profiler/Triton/导出/量化边端、玩具 RL/扩散/多模态/图/推荐/时序、记录版本/假设/证据边界。
7. “怎样阅读本书”：现有 10 章路径（1—10）、岗位路径、A–V 查漏、目录链接；保留 10 章/80 题事实。
8. “与其他书的关系”：与第 1/2/3/4/5/6/7/8/9/10/11/12/13/15/16/17/20/21/22/23/24 册分工与交叉；本册保留 PyTorch/深度学习工程完整版图，其他册提供数学/训练/部署/评估/安全/系统/面试机制与判断。
9. “面试题与使用方式”：保留 10 章、每章 8 题共 80 题事实与自测建议（对象/契约/手算/代码/故障/证据/边界）。

## 依据与引用

- 写法依据：第 25 册、第 23 册简介（2026-12-30 版本）。
- 本册旧简介、目录、`写作规范/全套书不同册的章节大纲结构/book-14-pytorch-deep-learning-engineering/总纲.md`、10 章正文与既有 `research/book-14-pytorch-deep-learning-engineering/` 记录（含 2026-12-24 PyTorch 2.15/compile/AMP 研究汇总与各章 anchor 记录）。
- 2026-12-30 做了 8 组 WebSearch，用于确认 FSDP2/DTensor、Performance Tuning、ExecuTorch/torchao、torch.compile/Inductor/Triton/CUDA Graph、FP8/重计算/OOM、torchrun 弹性/容错、TorchTitan/TitanRL、CI/测试等版图信号，结果记入 `research/book-14-pytorch-deep-learning-engineering/book-14-intro-2026-12-30.md`；未采用社区/官方页面的性能/显存/版本/功能结论为通用保证。

## 校验

- 简介约 3.45 万字符（34,549）、424 行、1 个 H1；A–V 共 132 个能力编号唯一且每组 6 项；8 张表格列数一致；内部链接 `目录.md` 有效；`git diff --check` 通过。
- 核对正文 10 章文件、每章 8 题共 80 题，与简介一致；未改正文/目录/总纲；未重建 PDF；未运行代码/训练/性能实验。

## 遗留与后续

1. 现有 10 章与总纲已覆盖张量/autograd/Module/DataLoader/训练循环/混合精度显存/DDP 入门/debug profiling/Transformer 组件/工程判断主线，但新简介按书名扩展为 A–V 132 项完整版图；以下主题在旧稿中较薄弱或仅零散出现，后续需逐项核对并同步总纲/目录/章节：Python 环境/依赖/配置/版本/代码评审、FSDP2/DTensor/TP/PP/SP/EP/通信/弹性/分布式 checkpoint/集群、torch.compile/Dynamo/Inductor/Triton/CUDA Graph、torch.export/ExecuTorch/ONNX/量化/边端、测试/CI/回归/MLOps、RL/RLHF/RLVR/TorchTitan/TitanRL、扩散/生成/多模态/语音/视频/3D 训练工程、科学计算/可微编程/图/推荐/时间序列/自定义算子、安全/供应链/云/容器/成本/生态前沿等。
2. 132 项与现有 10 章的逐项映射尚未建立；若新简介作为核心锚点，应补章节/题组映射和覆盖缺口表。
3. 旧稿中的 PyTorch/API/版本/硬件/性能/显存/兼容数字需按实际环境/目标日期复核；简介中的分类与术语是覆盖地图，不构成正式兼容/性能/安全保证。
