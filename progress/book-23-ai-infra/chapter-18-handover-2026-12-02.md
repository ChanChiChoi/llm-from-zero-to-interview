# 第 18 章交接（2026-12-02）

- 章节：分布式训练启动器：torchrun、DeepSpeed、Megatron 和 Ray。
- 处理：重写进程拓扑、rank/rendezvous、torchrun worker group/restart、DeepSpeed launcher 与训练引擎的职责边界、Megatron 并行维度、Ray Train 资源语义、平台 adapter、NCCL 配置验证和故障定位。
- 研究记录：`research/book-23-ai-infra/book23-distributed-training-launchers-2026-12-02.md`；章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/18-分布式训练启动器-torchrun-deepspeed-megatron和ray.md`。
- 研究来源：PyTorch、DeepSpeed、NVIDIA Megatron Core、Ray Train、NCCL 官方文档，链接见章节和研究记录。
- 校验：静态检查 Markdown 围栏、链接和行尾空格；`git diff --check` 通过。未运行代码示例，未读取或构建 PDF。
- 后续：按顺序继续第 19 章；第 23 册未完成前不开始第 24 册。
