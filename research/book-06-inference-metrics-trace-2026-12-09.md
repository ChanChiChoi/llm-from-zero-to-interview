# 第六册第 2 章：推理指标与请求追踪研究证据（2026-12-09）

## 研究问题

核对推理服务中客户端首内容、模型首输出、ITL、request-level TPOT、E2E 的可区分口径；核对单次模型生成指标和多轮工具任务指标之间的边界；为章节里的 trace 指标演示建立资料依据。

## 核心证据

1. **指标名不保证跨工具使用同一口径。** vLLM 当前 benchmark 文档把 client TTFT 定义为发送请求至收到首个流式输出，把 ITL 记录为连续输出事件之间的间隔，把 request-level TPOT 计算为（E2E − TTFT）/（输出 token 数 − 1）。同一文档明确提示比较工具时要核对测量点和公式。该公式按其 benchmark 口径理解，不是通用标准。  
   来源：[vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)

2. **模型开始输出与用户看到正文可能不是同一时间。** vLLM 当前逐请求文档区分 time_to_first_token_ms 与 time_to_first_content_token_ms；首个 token 可能是 reasoning 或 tool-call 输出，首段正文晚些出现。该文档还说明，单次生成计时不代表多轮工具工作流的最终完成时间，部分多轮生成场景不会返回该指标。  
   来源：[vLLM Per-Request Metrics](https://docs.vllm.ai/en/latest/features/per_request_metrics/)

3. **ITL 和 request-level TPOT 可因事件打包及聚合方式而不同。** vLLM 指标文档说明 ITL 按流式输出事件记录，TPOT 按完成请求记录；一次事件包含多个 token 时，ITL 不会为事件内的每个 token 额外生成样本。对零或单 token 输出的请求，Prometheus TPOT histogram 与 benchmark 汇总可能采用不同处理方式。  
   来源：[vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)

4. **客户端时间还包含前后端路径，不等于 GPU 推理时间。** vLLM benchmark 文档把 client TTFT 与服务端队列/TTFT、前处理及网络开销分开描述，并提示逐请求指标会增加服务端 CPU 开销。服务实测应注明客户端/服务端起止点以及是否启用逐请求诊断数据。  
   来源：[vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)

## 未验证边界

- 本章 trace 代码中的请求时间、token 数、服务端 span 和模型参数均是合成教学输入，不代表真实 GPU、引擎或生产服务性能。
- vLLM 在线文档为动态资料；对具体指标字段和配置的引用应绑定实际部署 release。
- 这些资料不能为所有推理引擎、API 后端、事件打包方式或多轮工具工作流定义统一的 TTFT/TPOT 标准。

