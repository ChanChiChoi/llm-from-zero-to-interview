# Book 24：worker、executor 与 engine 架构研究记录

研究日期：2026-12-08

## vLLM v0.32.0 的 engine、worker 与 model runner 职责

- 来源：[vLLM v0.32.0 Architecture Overview](https://docs.vllm.ai/en/v0.32.0/design/arch_overview/)，版本 v0.32.0。
- 证据等级：一手项目文档。
- 可支持的事实：该版本文档说明 `LLMEngine` 覆盖输入处理、调度、模型执行和输出处理；worker 常见地按一个进程控制一个 accelerator；worker 包含 model runner，负责模型加载/运行及输入 tensor 准备等。
- 适用边界：文档描述 v0.32.0 结构，不代表 vLLM 所有入口或后续版本都保持同样的类和进程边界。正文用此例说明“职责模块可以合并或拆分”。

## Executor 执行抽象

- 来源：[vLLM v0.32.0 Executor API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/executor/)，版本 v0.32.0。
- 证据等级：一手 API 文档。
- 可支持的事实：Executor 抽象可以针对单设备执行，也可以在多设备执行；API 暴露对 worker 的控制、结果收集和健康检查等能力。文档建议 collective RPC 主要传控制信息，数据面使用相应的数据通路。
- 适用边界：这些是 vLLM v1 executor API 的边界，不代表其他引擎的执行器或通信协议。

## TP、PP 和 DP 部署关系

- 来源：[vLLM v0.32.0 Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)。
- 证据等级：一手框架文档。
- 可支持的事实：vLLM 文档说明 TP 与 PP 的多 GPU serving方式及 MP/Ray 等执行后端；DP 面向独立模型副本处理不同请求批次。通信和负载均衡会随组合方式变化。
- 适用边界：正文只做职责级对照，不以简单乘法公式推断所有 V1/V0、多节点、DP/EP 拓扑的进程数量。

## CPU 资源的版本化参考

- 来源：[vLLM v0.32.0 Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)，CPU Resources for GPU Deployments。
- 证据等级：一手框架部署文档。
- 可支持的事实：文档讨论 API server、engine core 和 GPU workers 对 CPU 的需求；对单 API、单 engine core、N 个 GPU workers 给出至少 `2 + N` 个物理核的基础估算，并指出 DP/多 API 会增加需求。
- 适用边界：这是文档中的基线，不是所有服务工作负载的容量公式。实际需求受线程、输入处理、后台任务、并行方式和系统竞争影响。

## 教学边界

- 本章将请求计划到执行设备的路径作为心智模型；单卡/多卡和 TP/PP/DP 用于比较职责，不代表每个 vLLM 版本使用相同进程拓扑。
- 本章未运行代码、测试、模型推理、benchmark 或构建；没有新增性能测量。
