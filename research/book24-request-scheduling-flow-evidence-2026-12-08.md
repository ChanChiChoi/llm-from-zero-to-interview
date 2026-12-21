# Book 24：vLLM 请求调度流程研究记录

研究日期：2026-12-08

## vLLM V1 架构职责

- 来源：[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)，检索日期 2026-12-08。
- 证据等级：一手项目文档，文档内容会随版本更新。
- 可支持的事实：V1 文档将在线 HTTP / 输入处理与流式返回、engine core 的调度和 KV 管理、GPU worker 的模型执行分别说明；同时提到 `LLMEngine`、`AsyncLLMEngine` 等入口和组件。
- 适用边界：文档展示的是当时的 vLLM V1 架构，不代表所有 vLLM 版本、Python 入口或其他 serving 系统都使用同一进程拓扑。章节按职责讲解，不把类名和进程边界当作通用契约。

## 输出处理、停止条件与中止反馈

- 来源：[vLLM v0.32.0 OutputProcessor API](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/engine/output_processor/)，版本 v0.32.0。
- 证据等级：一手框架 API 文档，包含对应版本源码说明。
- 可支持的事实：该版本 OutputProcessor 处理 EngineCoreOutputs、detokenize、建立 RequestOutputs；文档中的实现会检查 stop string，并在 EngineCore 尚未结束请求时产出需要中止的 request ID。
- 适用边界：这是一个具体版本的实现例子，用来说明输出处理与调度之间可能存在反馈；不应把 `OutputProcessor` 的位置、名字或精确中止流程泛化到其他版本和系统。

## 请求指标与阶段排查

- 来源：[vLLM v0.32.0 Metrics](https://docs.vllm.ai/en/v0.32.0/design/metrics/)，版本 v0.32.0。
- 证据等级：一手框架文档。
- 可支持的事实：文档列出 TTFT、inter-token latency、request-level TPOT、端到端延迟、队列时间、prefill/decode 时间和 KV Cache 使用指标；指出每次 streaming 输出事件之间的延迟与请求级 TPOT 的统计对象不同，输出合并多个 token 时二者可能不同。
- 适用边界：指标名和统计细节属于 v0.32.0，不作为其他系统的通用命名或定义。章节只用它们说明分阶段观测方法。

## 教学轨迹与未验证边界

- 请求生命周期示例假设 prompt 10 tokens、输出上限 4 tokens、KV block size 为 4，不做前缀复用，并按实际处理长度增量申请 block。该例只用于追踪状态、KV 写入和 block 扩展，不代表 vLLM 的真实资源预留方式。
- 本次没有运行示例代码、测试、模型推理、benchmark 或构建；章节没有新增实测结论。
