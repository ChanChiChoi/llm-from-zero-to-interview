# Book 24 第 33 章研究证据：SGLang 与 vLLM 架构对比

- 检索日期：2026-12-09
- 用途：精修 book-24-llm-inference-engine/chapters/33-sglang和vllm的架构对比.md
- 研究范围：共同请求路径、KV cache、scheduler、API 入口、structured output、tool calling、speculative decoding 和选型方法。

## 主要证据

### 基础设计论文

- [PagedAttention: Efficient Memory Management for Large Language Model Serving](https://arxiv.org/abs/2309.06180)
  - 作为 vLLM 按块管理 KV cache 的基础设计来源。
  - 论文结论属于其模型、硬件、服务实现和实验设置，不外推成当前所有 workload 的性能排名。
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
  - 论文描述 frontend/runtime、复杂 LLM program、多次 generation 和 RadixAttention 等设计。
  - 用于说明该系统的代表性设计思路，不把论文发布时期的项目定位写成当前功能排他边界。

### vLLM 当前官方文档

- [Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
  - 文档描述 online serving、offline LLM interface、V1 API server / engine core / GPU workers 架构。
  - V1 scheduler 按每步 token budget 安排运行中与等待请求，文档称同一循环处理 chunked prefill、prefix caching 和 speculative decoding。
- [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
  - 当前文档描述 APC 复用 prompt 开头已经缓存的最长完整 block 序列；多轮消息需保持 token 相同并在末尾追加，才适合复用。
  - 文档还包含 hybrid Mamba、prefix-match-unit 等实现条件，故章节避免把所有 cache 粒度概括成永远固定的 block 规则。
- [Tool Calling](https://docs.vllm.ai/en/latest/features/tool_calling/)
  - 文档流程明确包含定义工具、将相关上下文放入消息、由应用逻辑处理 tool calls。
  - 工具 parser、chat template、tool choice、strict/schema 行为随模型和服务配置变化。
- [Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/)
  - 当前文档列出 structured output 路径和 grammar backend 配置；兼容性需按配置确认。
- [Speculative Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
  - 当前文档列出多种推测解码方法和配置；本章只比较方法类型与评估方式，不宣称某种方法固定更快。

### SGLang 官方 v1.0.0 与当前文档

- [Tool Parser](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/tool_parser.mdx)
  - parser 和 chat template 要和模型输出格式配套；工具调用由客户端/应用处理。
- [Structured Outputs](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/structured_outputs.mdx)
  - v1.0.0 文档提供 JSON Schema、regex、EBNF 和多种 grammar backend 选项。
- [Speculative Decoding](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)
  - v1.0.0 文档列出 EAGLE、MTP、DFLASH、standalone 和 NGRAM 等支持路线，并提示部分组合有兼容限制。
- [Hyperparameter Tuning](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/hyperparameter_tuning.mdx)
  - 共享前缀多时可尝试 LPM 调度；文档也指出重排请求可能增加调度开销。
- [Native APIs](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/native_api.mdx)
  - 当前文档列出 OpenAI-compatible API 之外的 native server API（包括文本生成入口）。

## 编辑结论与边界

- 将对比主线改为共同请求路径和各组件职责，避免把 PagedAttention 与 RadixAttention说成同一抽象层的直接胜负关系。
- 更新过时的能力二分：当前 vLLM 官方文档同样列出 structured outputs、tool calling 和多种 speculative decoding；SGLang 也有版本相关的支持范围。
- 将选型写成“目标模型与版本兼容性 + 代表性 workload 实测 + 运维成本”的判断过程。
- API 文档 latest 和 SGLang main 分支会变化；本文中对应具体实现的说法都注明版本或链接来源。
- 未部署两套 runtime；未运行 benchmark、测试或推理；没有性能排名、命中率或延迟收益的本地实测结论。

