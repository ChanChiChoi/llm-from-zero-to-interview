# SGLang Runtime 总览：研究证据与边界

检索日期：2026-12-09  
目标章节：`book-24-llm-inference-engine/chapters/27-sglang-runtime总览.md`  
证据用途：核对 SGLang Runtime 的入口、请求路径、cache、结构化输出和监控表述。此文件只记录技术知识和来源证据；章节修改范围与验收状态记录在 `progress/`。

## 结论摘要

1. 官方文档当前提供 OpenAI 兼容 API、native runtime API 与直接调用引擎的 Offline Engine API；`/generate` 属于较低层的生成接口。接口能力和字段需按部署版本确认。
2. 从工程职责上，可把一条请求理解为输入准备、请求状态与调度、KV cache 管理、模型执行、采样及输出。当前代码的进程/模块组织可作为实现样本，不能当作所有版本固定的部署图。
3. RadixAttention 论文的核心设计包括按前缀组织 KV 状态、缓存查找/复用和回收；这应与执行 attention 数学计算的 backend/kernel 区分。
4. 结构化解码可以约束输出语法或格式，但不验证事实和业务含义。
5. 当前官方生产指标文档列出 TTFT、端到端延迟、排队与运行请求数、token 用量和 prefix cache hit 等监控数据；启用参数、指标名、标签和计时边界是版本相关信息。

## 来源与证据

| 来源 | 证据等级 | 可支持的表述 | 边界 |
|---|---|---|---|
| [SGLang 官方文档首页](https://docs.sglang.io/) | A：项目官方文档 | SGLang 定位为 LLM serving framework；官方当前文档的功能范围包括 API serving、prefix caching、并行推理等 | 首页为滚动文档，不能推断具体版本默认值 |
| [OpenAI API 文档](https://docs.sglang.io/docs/basic_usage/openai_api.md) | A：项目官方文档 | SGLang 提供 OpenAI-compatible API 接入路径 | “兼容”不保证所有 API、字段和边缘行为完全等价 |
| [Native API 文档](https://docs.sglang.io/docs/basic_usage/native_api.md) | A：项目官方文档 | Runtime native endpoints 当前包括 `/generate`、`/model_info`、`/server_info`、`/health`、`/tokenize`、`/detokenize` 等 | 具体路径与参数需随版本复核 |
| [Sampling Parameters 文档](https://docs.sglang.io/docs/basic_usage/sampling_params.md) | A：项目官方文档 | `/generate` 是相对底层的 runtime endpoint；文档说明文本、input IDs、采样参数、stream 与 grammar 等能力；OpenAI 兼容层承担较高层的 chat template 处理 | 参数支持、默认值和约束组合会随版本变化；不得泛化到任意入口 |
| [Offline Engine API 文档](https://docs.sglang.io/docs/basic_usage/offline_engine_api.md) | A：项目官方文档 | 可在不启动 HTTP server 的情况下直接调用引擎；文档覆盖同步/异步与流式/非流式用法 | 不是免除显存、并发、重试和资源生命周期设计的保证 |
| [Frontend 教程](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md) | A：项目官方文档 | 当前教程展示 Python frontend 中的 `gen`、`fork` 与控制流，并说明其可连接本地服务或外部后端 | 编排接口不等于后端 runtime；教程语法随版本变化 |
| [Structured Outputs 文档](https://docs.sglang.io/docs/advanced_features/structured_outputs.md) | A：项目官方文档 | 当前文档覆盖 JSON Schema、regex、EBNF 和 grammar backend；约束在生成过程中生效 | 文档说明 backend 与配置可能变化；语法符合约束不表示语义或事实正确 |
| [Attention Backend 文档](https://docs.sglang.io/docs/advanced_features/attention_backend.md) | A：项目官方文档 | 支持多个 attention backend；自动选择为 best effort，兼容性受硬件、模型和配置限制 | 不应据此得出某个 backend 在所有负载上更快 |
| [Server Arguments 文档](https://docs.sglang.io/docs/advanced_features/server_arguments.md) | A：项目官方文档 | 当前启动参数涉及静态显存分配、运行/排队请求上限、chunked prefill 与 metrics 等控制 | 参数名、默认值及行为是版本实现信息；正文未把默认值写成通用建议 |
| [Production Metrics 文档](https://docs.sglang.io/docs/references/production_metrics.md) | A：项目官方文档 | 当前文档列出 TTFT、端到端延迟、请求数、token 数、prefix cache hit 等 Prometheus 指标；启用方式含 `--enable-metrics`；TTFT 计时边界和 TPOT 指标有明确说明 | 文档滚动更新；指标存在性、标签及定义须对照线上部署的 `/metrics` |
| [Observability 文档](https://docs.sglang.io/docs/advanced_features/observability.md) | A：项目官方文档 | 当前文档说明默认不记录请求内容；可通过请求日志或 dump/replay 进行调试 | 启用日志或请求 dump 会改变敏感数据暴露面，须按部署数据治理规则处理 |
| [SGLang 论文](https://arxiv.org/abs/2312.07104) | B：同行评审论文预印本/论文记录 | 原始 SGLang 系统提出 frontend language 与 runtime 配合，使用 RadixAttention 做 KV cache 前缀复用，并支持受约束生成 | 论文实验结果仅适用于论文报告的模型、负载和硬件，不能直接推断当前生产系统的普遍速度 |
| [SGLang 官方仓库 HTTP server 源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) | A：项目官方源码，主分支 | 当前主分支可观察 HTTP server、engine、tokenizer/scheduler 等实现部件 | 主分支会变化；实现存在不同运行模式，不能把某一进程边界当作稳定架构合同 |

## 对章节表述的约束

- 请求路径描述职责与排障顺序，不把它宣称为所有版本固定的单线程顺序或进程图。
- 把 Radix cache 的前缀 KV 复用和 attention backend/kernel 分开解释。
- 将 prefix cache 收益表述为条件性复用：需要 token 前缀相同且缓存状态仍可用；不声称永久缓存或免除后续 decode。
- 将 structured output 的保证限定为受支持约束下的格式/语法，不把它当成事实校验。
- 将指标名称、计时边界、参数和进程拆分标为版本相关；对当前文档信息注明检索日期。
- 对框架比较只描述工程关注点与选型验证，不移植论文跑分作为普遍结论。
