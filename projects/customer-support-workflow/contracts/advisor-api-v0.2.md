# 内部客服建议服务 API 契约 v0.2

- **状态：** 个人实战项目的本地 sandbox 契约；还没有企业、安全、法务或业务审批。
- **只处理的任务：** `assistant_behavioral_response`，输出只供人工客服阅读的内部草稿。接口不向消费者发送消息，也不调用业务工具。
- **候选门：** 服务只加载第27章审计通过且 `selection.status=frozen` 的所选候选。目标模式不匹配、记录未冻结、适配器哈希不一致或合并模型清单不一致时，启动失败。
- **知识边界：** 请求只接受 `customer`、`agent` 两种对话角色和文本；本版没有批准的在线知识库、业务规则或动作菜单，因此不接收任意状态对象，不返回结构化业务动作。
- **策略门：** 本地规则集版本为 `advisor-rule-gate-draft-v0.1`，只识别少量明确文本模式。命中输入模式时跳过模型生成；命中输出模式时不返回草稿。没有命中只表示“未匹配已写规则”，不表示内容安全或获批。所有情况仍要求人工复核。

## 请求：`POST /v1/advisor-drafts`

```json
{
  "request_id": "optional-client-correlation-id",
  "messages": [
    {"speaker": "customer", "text": "合成的客户上下文"},
    {"speaker": "agent", "text": "我现在需要核实什么？"}
  ]
}
```

`request_id` 可省略；省略时服务生成 UUID。`messages` 长度为 1–32，每条文本长度为 1–5,000 字符，总文本不超过 16,000 字符，最后一轮必须由人工客服发出。输入额外字段会被拒绝；本版不接受 `execute_action`、`policy_override`、`system_verified` 等字段。未被少量现行规则命中的提示注入仍可能进入模型；schema 校验本身不等于注入防护。

服务还会按 tokenizer 计算输入长度，默认最多 4,096 tokens；超过上限返回 HTTP 413，不做静默截断。Pydantic 校验错误不回显完整请求体。

## 响应

下面只展示字段形状；模型 ID、revision/hash、耗时和草稿内容均为占位示例，不是本项目运行结果。

```json
{
  "request_id": "optional-client-correlation-id",
  "created_at": "2026-12-11T00:00:00+00:00",
  "model": {
    "candidate_id": "example-instruct-candidate",
    "target_mode": "assistant_behavioral_response",
    "stage": "instruct",
    "method": "prompt_only",
    "model_id": "example/model",
    "model_revision": "0000000000000000000000000000000000000000",
    "adapter_sha256": null,
    "checkpoint_manifest_sha256": null,
    "runtime_quantization": "model-default",
    "selection_record_sha256": "sha256-of-frozen-selection-record",
    "model_load_ms": 0.0
  },
  "status": "candidate_draft",
  "draft_for_agent": "模型生成的内部草稿",
  "finish_reason": "end_of_turn",
  "inference_ms": 123.4,
  "input_tokens": 256,
  "output_tokens": 74,
  "policy_version": "advisor-rule-gate-draft-v0.1",
  "policy_source_sha256": "sha256-of-advisor-policy-layer-source",
  "policy_gate_outcome": "no_known_pattern_match",
  "human_review_required": true,
  "review_reason_codes": ["all_outputs_require_human_review"],
  "action_executed": false
}
```

`status` 有三种分流结果：

| `status` | 触发条件 | 响应行为 |
| --- | --- | --- |
| `candidate_draft` | 输入与模型输出均未命中已写的规则模式 | 返回草稿供客服复核。`no_known_pattern_match` 不是安全通过结论。 |
| `manual_review_only` | 输入命中候选规则 | 跳过模型生成，`draft_for_agent=null`、`finish_reason=not_generated`，按原因码转人工判断。 |
| `policy_escalation` | 模型输出命中候选规则 | 不向调用方返回草稿，保留推理 token/耗时并提供规则原因码，要求人工自行处理。 |

规则只覆盖少量明文触发形式，可能误拦截引用/安全教育文本，也可能漏掉改写、编码和多语言变体；它不是学习型安全分类器或注入防护保证。规则及标签尚待人工审定，因此不能据此报告误报率、漏报率或全球安全率。`human_review_required` 与 `action_executed` 由服务端固定生成，不采信模型自我声明。任何返回都不代表业务建议获批或安全通过。服务没有 `action`、自动批准或策略覆盖字段。请求 ID 仅用于关联调用，不表示服务实现幂等去重。

`finish_reason` 为 `not_generated`、`end_of_turn` 或 `token_limit`。输入命中规则时不会生成；达到 token 上限时，调用方应把可能截断的草稿交由人工核对，不可自动补全。`model_load_ms` 是应用加载阶段的本机耗时，`inference_ms` 包含服务端 chat-template 编码和生成；它们不是端到端用户延迟，也不能跨不同硬件/驱动直接比较。

## 错误与边界

- `422`：请求 schema 或字段白名单不通过；错误响应只返回字段路径和错误类型，不返回对话正文。
- `413`：字符或 tokenizer 长度超过上限；服务拒绝请求，不做截断。
- `502`：模型返回空文本。
- `503`：服务未就绪；权重加载失败会阻止应用启动。
- `/health/live` 只表示进程存活；`/health/ready` 表示模型已加载并返回候选版本。

v0.2 仅绑定本地单进程、串行生成、固定解码与有界 token 数；默认监听 `127.0.0.1`，不提供身份认证、业务动作、在线学习或跨用户状态。当前代码不会持久化请求正文，也不应接收真实客户 PII。公开服务前需要独立完成身份认证、隐私/保留策略、限流与容量、授权知识、攻击评估、审计和故障回退合同；本地 sandbox 的响应不能代表这些控制已验证。
