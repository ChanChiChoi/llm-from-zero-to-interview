# 第 57 章 OpenAI-compatible API、流式协议、错误码和限流鉴权

## 中心思想与范围

本章定义教学版 OpenAI-compatible API 的稳定边界，覆盖请求字段、流式事件、错误码、取消、usage、限流与鉴权，说明协议兼容要验证语义与状态生命周期而非只检查 HTTP 状态码。

## 结构与知识范围

### 57.0 本讲范围与资料

本章聚焦教学版 serving engine 如何暴露 OpenAI-compatible API 的稳定工程边界。

### 57.1 本章目标

本节列出本章的可检验目标，涵盖：为什么很多 serving 系统要兼容 OpenAI API；/v1/chat/completions 和 /v1/completions 的核心差异；chat messages 如何转成 prompt 和 token ids；SSE streaming 协议如何组织增量输出；非流式和流式接口的状态管理差异。

### 57.2 为什么要兼容 OpenAI API

OpenAI-compatible API 已经成为事实标准之一。

### 57.3 常见 endpoint

它接收 messages，返回 assistant message。

### 57.4 Chat Completions 和 Completions

对 engine 来说，两者最终都会变成 token ids。

### 57.5 Chat template

API 层要把 messages 渲染成模型期望的 prompt。

### 57.6 请求字段校验

不要让明显非法请求进入 tokenizer、router 或 GPU engine。

### 57.7 从 API request 到 EngineRequest

API request 不应该直接作为 engine 内部对象。

### 57.8 非流式响应

API server 把请求交给 engine，然后等待完整输出。

### 57.9 流式响应

流式接口会在生成过程中逐步返回 token delta。

### 57.10 SSE 的几个坑

本节串联 SSE 的事件终止符、代理缓存、客户端断连和 delta 语义，说明协议边界如何影响增量解析、及时传输与取消传播。

#### 57.10.1 每个事件要以空行结束

本节解释 SSE 以空行划分事件的协议边界，并说明缺少事件终止符时客户端会继续等待、无法及时解析增量。

#### 57.10.2 不要缓存响应

如果经过 nginx 或网关，还要避免 proxy buffering。

#### 57.10.3 处理 client disconnect

断开后必须 cancel engine request。

#### 57.10.4 delta 不是完整文本

stream chunk 里的 `delta.content` 是增量文本。

### 57.11 finish_reason

`finish_reason` 告诉用户生成为什么结束。

### 57.12 Usage 统计

prompt_tokens 应该来自 tokenizer 后的长度。

### 57.13 错误响应格式

本节约定 OpenAI-compatible 错误对象中 message、type 和 param 字段的用途，保证客户端能解析错误原因并避免暴露内部细节。
### 57.14 错误码分层

本节按请求校验、身份认证、权限、上下文长度和限流等失败原因划分 HTTP 错误码，要求客户端能据此区分可重试与不可重试问题。

#### 57.14.1 400 Bad Request

本节将字段缺失、类型错误和取值越界归为请求校验错误，明确 400 与身份认证失败、权限不足的处理边界。

#### 57.14.2 401 Unauthorized

本节说明缺失或无效凭证属于认证失败，需与认证成功但无模型/租户权限的 403 区分。

#### 57.14.3 403 Forbidden

本节说明凭证有效但用户无模型或 tenant 权限时返回授权失败，并将鉴权与请求字段校验分开处理。

#### 57.14.4 413 Context Length Exceeded

prompt tokens + max_tokens 超过模型或服务限制。

#### 57.14.5 429 Rate Limit

租户或用户超过 QPS、并发、token rate 或配额限制。

#### 57.14.6 503 Service Unavailable

服务过载、没有健康 worker、GPU 不可用、模型未加载。

### 57.15 流式错误怎么处理

本节区分 stream 建立前可返回的 HTTP 错误与响应开始后的流内错误事件，说明两种阶段的错误表达和客户端处理边界。

#### 57.15.1 stream 开始前错误

如果还没发送任何 SSE event，可以直接返回普通 JSON 错误和对应 HTTP status。

#### 57.15.2 stream 开始后错误

如果已经发送了部分 token，HTTP status 已经是 200。

### 57.16 鉴权

日志里最多记录 api_key_id 或 hash 后的标识。

### 57.17 权限模型

但 context length 这种检查必须等 tokenization 后才能准确判断。

### 57.18 限流维度

例如用户每分钟只发 2 个请求，但每个 prompt 100k tokens。

### 57.19 token-based rate limit

可以用 token bucket 做 tokens per minute 限制。

### 57.20 concurrency limit

本节说明并发 slot 如何保护 engine 运行资源，并要求正常完成、生成错误和客户端断连等终止路径都释放占用。
### 57.21 admission control 和 rate limit 的区别

admission control 是系统容量维度的限制。

### 57.22 request_id、trace_id 和 idempotency_key

本节区分 request_id、trace_id 与 idempotency_key 的作用：分别关联单次请求、跨服务追踪和重复提交控制。

#### 57.22.1 request_id

本节说明 request_id 用于关联一次请求的日志、取消、路由映射和用户报障，并区分它与跨服务 trace_id 的作用范围。

#### 57.22.2 trace_id

本节说明 trace_id 如何贯穿 gateway、API server、tokenizer、router、worker 和输出流，支撑跨服务链路定位。

#### 57.22.3 idempotency_key

如果它带着同一个 idempotency key 再发一次，服务端可以避免重复执行。

### 57.23 日志和隐私

本节为 LLM API 日志设定数据最小化和访问边界，优先记录 token 数、模型、租户、延迟和结束原因，调试 prompt 需受控。
### 57.24 API 层指标

本节用 API 拒绝率、鉴权/校验错误和 router/engine 过载指标区分请求问题与服务端容量问题。
### 57.25 OpenAI-compatible 不等于完全相同

比如用户传了 `response_format={"type":"json_object"}`，以为服务一定输出 JSON。

### 57.26 最小请求处理流程

本节按低成本校验、鉴权与限流、tokenization、admission、engine 执行和流式返回组织请求处理顺序，并说明昂贵步骤何时发生。
### 57.27 常见错误

错误六：并发 slot 没有 finally release。

### 57.28 面试高频问题

回答要点：OpenAI API 是事实标准之一，兼容后可以复用 SDK、agent framework、评测工具和业务接入代码。但兼容要明确支持、忽略和不支持的字段，不能看起来兼容实际语义不一致。

### 57.29 标准回答模板

本节梳理“你会怎么把 LLM engine 包装成 OpenAI-compatible API”的回答范围，聚焦定义教学版 OpenAI-compatible API 的稳定边界，覆盖请求字段、流式事件、错误码、取消、usage、限流与鉴权，说明协议兼容要验证语义与状态生命周期而非只检查 HTTP 状态码。

### 57.30 小练习

本节围绕“OpenAI-compatible API、流式协议、错误码和限流鉴权”安排教学实现、负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 57.31 本章总结

chat completions 的核心是把 messages 按模型 chat template 渲染成 prompt，再 tokenize 后交给 engine。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
