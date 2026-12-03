# 第 14 章 实现最小 HTTP API 服务

## 中心思想与范围

本章实现最小 HTTP API 层，定义请求/响应契约与参数校验，说明 API server 如何向 engine 提交任务并读取结果，再处理非流式响应、SSE 事件、错误和客户端断连的责任边界。

## 结构与知识范围

### 14.0 本讲范围与资料

本节界定本章的学习范围与责任边界：实现最小 HTTP API 层，定义请求/响应契约与参数校验，说明 API server 如何向 engine 提交任务并读取结果，再处理非流式响应、SSE 事件、错误和客户端断连的责任边界。

### 14.1 HTTP API 在架构中的位置

API Server 不应该直接调用模型 forward。它应该把请求交给 engine，然后从 stream queue 或结果对象中读取输出。

### 14.2 最小 HTTP 接口契约

请求体包含 prompt、max_new_tokens、sampling 参数和 stream 选项。服务应在入队前校验类型、范围、请求体大小与上下文限制；队列达到配置容量时拒绝新请求，并返回可识别的过载错误。

### 14.3 API 层应该校验什么

不要把所有错误都留给 engine。越早拒绝非法请求，越少浪费 GPU 资源。

### 14.4 FastAPI 最小骨架

本节用 FastAPI 表达教学版 API server 的请求模型、字段校验和 engine 调用边界，说明 handler 负责协议而不直接执行模型 forward。

### 14.5 engine 后台循环

API 层把请求放入 queue 后，必须有后台循环持续调用 `engine.step()`。

### 14.6 等待非流式结果

非流式模式下，HTTP handler 可以等待请求完成。

### 14.7 SSE 流式响应

本节用 SSE 把生成增量映射为事件流，说明 content、结束、错误与 usage 事件的组织，以及客户端断连如何传递为请求取消。

### 14.8 请求取消如何传回 engine

engine 的 scheduler 或 decode loop 应该检查 `request_state.aborted`，停止继续生成并释放资源。

### 14.9 API 层和 sampling params

第 8 章我们实现了 sampling params。HTTP 请求里的参数应该传入 RequestState。

### 14.10 API 层的并发风险

生产版通常会让 engine 单线程消费队列，API 层通过线程安全或异步队列提交请求。

### 14.11 队列满了怎么办

如果 waiting queue 已经太长，还继续接收请求，会导致所有请求 TTFT 变差。

### 14.12 OpenAI-compatible API 的差异

本章先用 `/generate` 是为了专注 engine 和 API 的连接。

### 14.13 最小服务文件结构

不要一开始把所有代码写进一个 `server.py`。拆分不是为了复杂，而是为了让每个模块职责清楚。

### 14.14 常见误区

误区一：HTTP API 直接调用 `model.generate()` 就是 serving engine。

### 14.15 面试追问

本节集中追问“HTTP API 层和 serving engine 层应该如何解耦”、“非流式 /generate 的执行流程是什么”、“流式 SSE 接口如何从 engine 获取 token delta”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 14.16 小练习

本节围绕“实现最小 HTTP API 服务”安排教学实现等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 14.17 本章小结

HTTP API 层负责接收 JSON 请求、校验参数、创建 RequestState、提交到 engine，并把非流式结果或流式事件返回给客户端。engine 层继续负责队列、调度、prefill、decode 和 streaming。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
