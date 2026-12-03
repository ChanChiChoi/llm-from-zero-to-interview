# 复现实验协议与性能测量证据（2026-12-01）

## NeurIPS 复现与报告资料

- [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)：实验复现部分说明，复现路径可按贡献类型采用代码/数据、复现说明、模型访问或其他适当方式；实验设置应足以理解结果，误差条应说明所代表的变异来源与计算方法，计算资源应说明硬件、内存和时间。该页面是 NeurIPS 作者清单，不应外推成所有会议或企业项目的强制政策。
- [NeurIPS Code and Data Submission Guidelines](https://neurips.cc/public/guides/CodeSubmissionPolicy)：依赖实验结果的主要贡献被强烈建议附代码，代码说明应涵盖训练、评估和依赖；专用硬件或非开放依赖可能使 artifact 无法独立运行，需要解释原因。数据许可和访问限制应予说明。该页面讨论 NeurIPS 投稿，不构成通用的数据共享许可。
- [NeurIPS 2026 Call for Reproducibility](https://neurips.cc/Conferences/2026/CallForReproducibility)：2026 年 MLRC track 范围包括既有结果确认、部分复现、失败复现、泛化、meta-reproducibility 和工具等。此为特定会期的征稿说明，不是所有复现研究的通用定义，也不表示任一失败运行都构成有效负结果。

## PyTorch 2.15 运行与计时边界

- [PyTorch 2.15 Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html)：文档限定随机性保证受软件版本、平台和设备影响，固定 seed 不意味着跨环境逐位一致；确定性算法设置有可用性及性能方面的边界。具体行为以该文档对应的 PyTorch 版本为准。
- [PyTorch 2.15 CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)：CUDA 操作默认可异步提交，未同步的 CPU 计时不能可靠代表 GPU 执行时间；文档给出同步或 CUDA event 的测量方式。
- [PyTorch 2.15 benchmark utilities](https://docs.pytorch.org/docs/2.15/benchmark_utils.html)：`torch.utils.benchmark` 提供预热、重复测量和异步 accelerator 同步支持。使用该工具仍须把输入 shape、负载分布、计时边界和统计口径与研究问题对齐。
- [PyTorch 2.15 scaled dot product attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)：SDPA 可根据输入条件自动选择可用实现；文档指出不同 backend 计算可能得到不同浮点结果，并提供限制所用 backend 的接口。此为 PyTorch API 行为，其他版本和框架需重新核对。

## 方法和指标的一手来源

- Dao 等人的 [FlashAttention 原论文](https://arxiv.org/abs/2205.14135)：提出用 tiling 和 online softmax 减少 attention 的高带宽显存读写；原文将 block-sparse 扩展作为近似 attention 讨论。具体性能结果受论文中的硬件、shape、精度和实现条件约束，不可直接当作其他系统的性能保证。
- Chen 等人的 [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)：代码生成基准采用多候选采样下的 pass@k 估计。复现时应与论文定义、候选采样数及执行测试协议一并对齐，不能把它替换成单次生成成功率。

