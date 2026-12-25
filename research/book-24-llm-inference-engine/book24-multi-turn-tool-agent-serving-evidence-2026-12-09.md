# Book 24 第 32 章研究证据：多轮、工具调用与 Agent Serving

- 检索日期：2026-12-09
- 用途：精修 book-24-llm-inference-engine/chapters/32-multi-turn-tool-use和agent-serving支持.md
- 范围：工具调用的协议分工、SGLang parser 与结构化约束、前缀缓存和路由、Agent 工具权限
- 说明：本记录只保存本章新检索到的技术依据和边界；章节审阅状态写在对应 progress 记录中。

## 主要证据

### SGLang v1.0.0 文档

- [Tool Parser](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/tool_parser.mdx)
  - 文档按模型族列出 parser，部分模型还建议配套特定 chat template；不能把 parser 清单当成不随版本变化的标准列表。
  - `--tool-call-parser` 用于解释模型输出。文档的示例把解析得到的工具调用交给客户端函数执行，并回传 tool 结果。
  - 流式调用参数按 call index 收集，并等最终 `finish_reason` 再判断能否使用；到达长度上限或自定义 stop 序列时，参数可能不完整。
  - v1.0.0 文档明确展示 `tool_choice="required"` 和命名函数选择；XGrammar 后端支持更完整，其他语法后端可能不完全支持。
- [Structured Outputs](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/structured_outputs.mdx)
  - 文档说明 JSON Schema、正则和 EBNF 的约束方式，并列出 XGrammar、Outlines、Llguidance 后端及其支持差异。
  - 这些约束解决输出形式问题，不能替代事实检查、授权或业务规则。
- [OpenAI API - Completions](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/basic_usage/openai_api_completions.mdx)
  - Chat Completions 会应用 tokenizer 提供的 chat template；可用 `--chat-template` 指定自定义模板。
  - 本章据此说明模板会影响实际模型输入与 token 前缀，不据此推断业务会话或工具操作由推理服务持久化。

### SGLang 论文与路由

- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
  - 论文描述了多次生成调用、控制流、RadixAttention KV cache reuse 和结构化解码的系统设计。
  - 论文性能结论属于论文发布时的模型、硬件、基线和实验条件；本章不把论文吞吐数字写成当前部署承诺。
- [SGLang Router README](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md) 和 [Router Architecture](https://github.com/sgl-project/sglang/blob/main/sgl-router/ARCHITECTURE.md)
  - 当前 main 文档分别定义 cache-aware 路由（倾向选择有较长缓存前缀的实例）和 session-aware 路由（按 session header 保持实例亲和）。
  - 路由有负载策略、准入和回退条件；粘性路由不保证缓存未被淘汰，也可能造成负载偏斜。
  - main 分支文档会变化，本章将它标成当前路由实现参照，不将参数和实现描述为 v1.0.0 稳定接口。

### API 协议示例与安全边界

- [DeepSeek Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)
  - Chat Completions 示例中，客户端收到工具调用后运行客户端提供的函数，将结果作为对应 tool message 送回；模型本身不执行示例函数。
  - 工具消息形状和回放要求属于具体 API 协议。
- [DeepSeek Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)
  - 对带 `tools` 的 thinking 请求，文档要求后续请求按协议带回先前的 `reasoning_content`，并说明不遵循可能导致 400。
  - 这作为供应商与模型协议随版本变化的例子；不能推广成 SGLang 或所有 chat API 的通则。
- [OWASP Top 10 for LLM Applications v2.0, LLM06:2025 Excessive Agency](https://genai.owasp.org/download/43299/?tmstv=1731900559#page=26)
  - 说明 Agent 可通过扩展/工具操作外部系统，风险可能来自功能、权限或自主程度过宽。
  - 建议限制工具和权限、按用户上下文操作，并对高影响行为增加独立审批。本章据此强调模型调用只是建议，应用/工具层负责授权。

## 未验证边界

- 未在本机部署或运行 SGLang，也未测试不同模型、parser、grammar backend 或路由配置。
- 未测量 SGLang v1.0.0 或当前 main 的吞吐、缓存命中、端到端延迟或资源占用。
- 本章对 scheduler、Agent loop、错误恢复和任务指标的内容是跨组件工程设计建议；除明确标出版本的接口行为外，不声称这些能力由 SGLang 单个进程自动实现。
- API 文档会继续更新；部署前应按锁定版本复查工具消息字段、reasoning 字段、模板和语法后端兼容性。
