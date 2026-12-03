
# 第 18 章研究记录：分布式训练启动器（2026-12-02）

## 研究问题
校准 torchrun、DeepSpeed launcher、Megatron Core、Ray Train 的职责层次；确认 worker/rank/rendezvous 语义、资源映射、网络配置及失败重启边界，避免将 GPU 数、进程数和训练并行维度混为一谈。

## 主要发现
1. **torchrun** 启动并监控本地 worker group，通过 rendezvous 为训练进程提供 rank、world size、master endpoint 等环境变量。worker 失败可按配置重启整个 worker group；membership 变化会重建 group，rank/world size 可能改变。rank 不是稳定的持久身份，训练进度仍需由应用 checkpoint 保存。[PyTorch Elastic Launch](https://docs.pytorch.org/docs/stable/elastic/run.html)
2. **DeepSpeed** 官方 launcher 可使用 hostfile 的节点和 slot 信息启动，也支持 no-SSH 模式及每节点独立 node rank。DeepSpeed 的 ZeRO 等训练优化能力属于运行时/框架能力，与“谁创建 worker”需要分别讨论；集群平台应根据实际控制面决定使用哪种 launcher 入口。[DeepSpeed Getting Started](https://www.deepspeed.ai/getting-started/)
3. **Megatron Core** 提供可组合的数据、张量、流水线、上下文和专家并行策略，训练进程启动仍可通过 torchrun 等工具。简化的密集模型场景可用 `GPU 数 = TP × PP × CP × EP × DP` 表达拓扑因子关系；启用不同策略、分层 DP、虚拟流水线或 framework-specific group 后，平台不能只靠一个乘法替代框架校验。[Megatron Core Parallelism Guide](https://docs.nvidia.com/megatron/parallelism-guide)
4. **Ray Train** 用 `ScalingConfig` 描述 worker 数、GPU/CPU 等每 worker 资源和 placement strategy；`use_gpu=True` 的默认资源语义是每个训练 worker 预留一个逻辑 GPU，可通过 `resources_per_worker` 调整。Ray 会安排 worker 并设置训练分布式环境，但模型/训练代码仍需按所用框架编写。[Ray Train ScalingConfig](https://docs.ray.io/en/latest/train/api/doc/ray.train.ScalingConfig.html)
5. **NCCL** 的 `NCCL_SOCKET_IFNAME` 用于筛选 IP 接口；`NCCL_IB_DISABLE=1` 会禁用 IB Verbs/NetworkDirect 并强制使用其他可用方法（例如 IP sockets）。环境变量是配置意图；不能单凭它证明实际使用了 RDMA、目标网卡或理想拓扑，仍需看 runtime 日志和链路指标。[NCCL Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

## 对正文的修订决定
- 将“launcher 将 GPU 分配一对一转成训练进程”改为显式 profile 下的映射；worker 进程数与 GPU 数未必相等。
- 把 `torchrun`（PyTorch worker-group launcher）、DeepSpeed launcher/engine、Megatron Core 并行体系、Ray Train worker orchestration 分开说明。
- 将 Megatron 的 TP×PP×DP 和 global batch 关系限定在相应简化配置，补足 CP/EP 等并行维度。
- 明确 worker group restart 会丢失未 checkpoint 的进度；elastic membership 变化可能改变 rank 和 world size，数据分片及 batch 语义由应用处理。
- 删除旧稿的虚构 launcher audit 指标、覆盖率门槛、P0 阻断条件及 toy demo。
- 只给示意命令和配置，不承诺与特定集群、DeepSpeed 版本或平台 operator 直接兼容。

## 来源与未验证边界
以上依据厂商/项目官方文档截至 2026-12-02 检索。文档语义随版本演进；具体 CLI flag、launcher backend、GPU 资源命名和容错行为须按部署的锁定版本核验。未在本仓库执行训练或模拟集群；本次只做内容研究和静态 Markdown 检查。
