# 第二十四册：最小 Serving Engine 与测量口径证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 2–15 章；支持 generate API、请求状态、最小执行路径、采样、KV cache、batching、队列、streaming、HTTP 接口和指标定义。
- 证据边界：本轮查阅官方文档和公开基准工具说明，没有在目标 GPU 上执行代码或 benchmark。教学模拟中的 step、token budget 和 toy 模型只说明状态变化，不代表真实毫秒、吞吐、显存容量或线上 SLO。

## 可支持的正文判断

1. `generate()` 是模型库提供的生成 API，不等于“只支持单请求”的服务接口。Transformers 文档包含 batch 输入、多个生成策略、assistant generation 和 streamer；KV cache 也由生成 API 按所选策略管理。在线 engine 的额外职责是跨请求管理调度、资源准入、取消、流式连接和观测。
2. TTFT、TPOT、ITL 和端到端延迟必须写明观测点与分母。vLLM benchmark 文档按客户端首个流事件定义 TTFT，并区分相邻输出事件间隔 ITL 与按输出 token 数计算的 TPOT；一个流事件若包含多个 token，两个指标不会相同。其他工具对同名指标可能有不同口径。
3. `memory_allocated()` 与 `memory_reserved()` 是不同观测量；缓存分配器保留的内存不等于当前活跃张量占用。报告显存时应注明采样接口、设备和统计时点。
4. NVIDIA GenAI-Perf 文档可用于识别 request latency、TTFT、inter-token latency、输入/输出长度与吞吐等报告项；工具输出本身不替代匹配模型、硬件、负载、并发、缓存状态和客户端测量点的实验设计。

## 来源与用途

| 来源 | 版本/机构 | 支持范围 | 不支持的外推 |
| --- | --- | --- | --- |
| [Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | Hugging Face，main 文档，检索于 2026-12-02 | `generate()` 参数、生成策略、batch 与 streamer API | 不说明多租户在线服务的调度、部署或 SLO |
| [Transformers KV cache strategies](https://huggingface.co/docs/transformers/main/kv_cache) | Hugging Face，main 文档，检索于 2026-12-02 | cache 的复用与策略实例 | main 文档不是固定 release 的接口保证 |
| [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM，latest V1 设计文档 | API server、engine core、worker、scheduler 和 KV 协同实例 | 不代表所有引擎或未来 vLLM 版本的固定进程结构 |
| [vLLM benchmark metrics](https://docs.vllm.ai/en/latest/benchmarking/cli/) | vLLM，latest 文档 | TTFT、ITL、TPOT 的客户端测量口径 | 不保证其他 benchmark 工具使用相同口径 |
| [vLLM metrics design](https://docs.vllm.ai/en/latest/design/metrics/) | vLLM，latest 文档 | 队列、prefill/decode 和运行时观测指标实例 | 指标名、类型和实现随版本改变 |
| [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) | PyTorch stable 文档 | allocated 与 reserved memory 的区别 | 不给出特定 serving engine 的 KV 预算 |
| [NVIDIA GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_benchmark/genai_perf.html) | NVIDIA Triton 文档 | 生成式负载基准报告指标 | 单次工具输出不能构成跨系统性能排名 |

## 未验证事项

- 没有运行本书教学代码，因此不将任何伪代码或示例数字描述为可执行结果。
- 没有真实 GPU、模型权重、稳定到达负载或客户端采样实验；性能结论必须在目标环境重测。
- API、metrics 和 cache 行为需要按具体 Transformers/vLLM release 核实，不从 `main`/`latest` 推断旧版本。
