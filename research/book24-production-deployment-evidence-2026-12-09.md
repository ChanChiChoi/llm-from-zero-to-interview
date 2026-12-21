# LLM serving 生产部署、探针、滚动升级与故障诊断研究证据

- 检索日期：2026-12-09。
- 用途：支撑第二十四册第 58 章对 GPU 容器、CUDA/driver 兼容边界、模型加载、健康探针、worker drain、滚动升级、灰度、NCCL 与生产观测的说明。
- 边界：Kubernetes、NVIDIA、vLLM 文档描述各自版本和运行时的行为；不能从一个框架的端点或默认参数推断所有 serving stack 的实现。本轮未部署 Kubernetes GPU 集群，也未测试升级、warmup、NCCL hang、灰度路由、模型加载或故障恢复。

## 来源与可支持的结论

### Kubernetes probes

- 来源：[Liveness, Readiness, and Startup Probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/)，2026-12-09 检索。
- 支持：startup probe 成功前，Kubernetes 不执行 liveness 和 readiness probe；liveness 失败达到阈值会重启对应容器；readiness 失败会让容器/Pod 不接收 Service 流量，但不因此重启。
- 工程含义：慢启动应用应区分启动完成、存活和接收流量；liveness 应代表不可恢复的进程失效，否则高负载下误重启可能造成级联影响。
- 不支持：Kubernetes 不替模型 worker 定义“模型 ready”检查内容。是否需要检查 engine rank、KV pool、warmup 等由应用约定。

### Kubernetes Deployment rolling update

- 来源：[Update a Deployment Without Downtime](https://kubernetes.io/docs/tasks/run-application/update-deployment-rolling/)，2026-12-09 检索。
- 支持：Deployment RollingUpdate 逐步替换 Pod；`maxUnavailable` 控制升级中最多不可用的期望 Pod 数，`maxSurge` 控制期望副本数之上可额外创建的 Pod 数；百分比有向下/向上取整规则。
- 工程含义：GPU surge 仍须经过 GPU scheduler 的实际容量约束；Kubernetes 参数不保证新旧 GPU worker 能同时放下。
- 不支持：RollingUpdate 本身不等于模型级 Canary 或按请求权重分流，也不能保证请求排空、KV 状态转移或流式请求不中断。

### Kubernetes Pod termination 与 workload rollout

- 来源：[Pod termination](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/)，[Managing workloads](https://kubernetes.io/docs/concepts/workloads/management/)，2026-12-09 检索。
- 支持：Pod 删除有 grace period；preStop hook 会在容器停止前运行，随后 runtime 通常向进程发送 TERM，宽限期到期后仍存活的进程会被强制终止。Kubernetes 的 workload 指南把 canary 描述为新旧版本并行、少量请求路由到新版本的发布模式。
- 工程含义：应用仍需自己处理连接/请求排空和超时；hook 的时长会占用 termination grace period。Kubernetes Pod/Service label 不是模型请求级比例路由的充分实现，LLM group 路由通常还需要明确的策略层。
- 不支持：Pod grace period 不保证长生成请求、SSE 或 GPU kernel 一定在超时前自然结束。

### NVIDIA Container Toolkit 与 CUDA Compatibility

- 来源：[NVIDIA Container Toolkit Install Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)，[CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html)，2026-12-09 检索。
- 支持：宿主机安装 GPU driver；Container Toolkit 负责容器运行时 GPU 集成。CUDA runtime 与 host driver 的兼容依赖具体 toolkit 版本与兼容模式，不能简单要求二者版本号完全相同或任意组合都可用。
- 不支持：本章不提供通用 CUDA/driver/PyTorch/NCCL 版本矩阵，也不声称版本对齐就足以证明所有自定义 kernel、GPU 架构和框架依赖兼容。

### NCCL 2.32.3 Troubleshooting / Diagnostics / Environment Variables

- 来源：[Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)，[Diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html)，[Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)，检索页标注 NCCL 2.32.3，2026-12-09 检索。
- 支持：排查要按 GPU 拓扑、rank、网络接口、初始化与 collective 路径逐层定位；NCCL 新版本提供 RAS/主动诊断能力；调试用环境变量应谨慎，许多 tuning/debug 值不宜长期固化到生产环境。
- 不支持：一次 NCCL diagnostic 或单机 all-reduce 通过，不证明多节点生产网络在所有负载下都正常；本章不指定可复制到任意集群的调优变量。

### vLLM Online Serving 与 Production Metrics，stable 文档

- 来源：[Online Serving](https://docs.vllm.ai/en/stable/serving/online_serving/)，[Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)，2026-12-09 检索。
- 支持：vLLM 文档将 `/health` 用作 API server 和 engine 进程存活检查，将 `/health_generate` 用作 generation readiness 检查，并提供 Prometheus `/metrics`；其生成 readiness 会检查 engine ranks 的生成能力。
- 不支持：这些端点名称、探测行为和是否会触发 dummy forward 是 vLLM 当前实现，不是 Kubernetes 或所有 LLM server 的通用端点契约。dummy generation 探针可能产生 GPU 工作，应评估频率和影响。

## 写作限制与工程判断

1. 把“进程存活”“应用启动完成”“可以接收业务流量”“router 已纳入流量池”拆成不同状态或检查；健康探针的失败动作分别写清。
2. 不在正文硬编码 CUDA、PyTorch、NCCL、driver 的通用版本组合。用目标硬件的兼容矩阵、容器 smoke test、实际 TP/PP warmup 和运行时日志验证。
3. 权重、config、tokenizer、chat template 和 engine 版本组成可追溯的发布单元。大权重全量 hash 校验可带来显著启动 I/O；可在制品入库/同步时校验，再由启动 manifest 与文件元数据验证，具体方案需明示。
4. 模型 warmup 要覆盖实际可服务路径，但不可让健康探针频繁触发重型 GPU forward；将启动 warmup 与周期探针分开。
5. Deployment rolling-update 参数只控制 Kubernetes Pod 替换节奏。GPU surge 容量、并行 group 生命周期、请求 drain、router 权重分流和模型版本回滚由具体平台另外设计。
6. 灰度需比较稳定版和候选版的同类流量：错误、TTFT/ITL、队列、KV 使用、输出长度/结束原因、质量采样。不能仅看 HTTP 500 或 GPU 利用率。
7. NCCL 排障先收集每个 rank 的日志、版本、拓扑与网络路径，再做诊断；不要默认把网上找到的调参环境变量长期留在生产配置。
8. Autoscaling 应把启动时长和可用容量计入，预热/预留/排队策略属于架构决策；没有压测时不承诺扩容能处理突发峰值。
9. 生产配置示例必须标成示例，不能把 TP size、GPU memory fraction、最大 batch token 或 probe 超时当成普遍安全值。
