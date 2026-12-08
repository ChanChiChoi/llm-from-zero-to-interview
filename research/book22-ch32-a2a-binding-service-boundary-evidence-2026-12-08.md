# 第二十二册第 32 章：A2A Binding 与服务实现边界研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节目标：沿一个供应商资质审核请求，说明 A2A 共同的数据模型和操作如何由标准 binding 传输，以及服务团队需要自行决定的应用实现合同。
- 规范基线：A2A v1.0.1 文档修订版；该规范定义的线协议版本为 `1.0`。资料不能用滚动版 `/latest/` 代替固定版本事实。
- 研究问题：三种标准 binding 如何表达相同操作；服务需满足哪些功能等价和错误映射条件；AgentCard 如何声明与选择接口及版本；协议合同与 SDK 内部架构的边界；如何拆分符合性、互操作与业务质量检查。

## 已核实事实

### 1. 数据对象、抽象操作和 binding 分层

A2A v1.0.1 把共同的数据对象、抽象操作和具体 binding 分层说明；规范将版本化的 `specification/a2a.proto` 作为数据对象与请求/响应消息的规范定义。三个标准 binding 是 JSON-RPC、gRPC 和 HTTP+JSON/REST。多 binding 服务必须提供同一组操作和能力、对相同请求返回语义等价结果、以各自原生方式一致映射错误，并支持 AgentCard 声明的相同认证方案。

来源：[A2A v1.0.1 Specification，第 1、5 章](https://a2a-protocol.org/v1.0.1/specification/)、[固定版 `a2a.proto`](https://github.com/a2aproject/A2A/blob/v1.0.1/specification/a2a.proto)。

### 2. 标准 binding 的调用和错误外壳

- JSON-RPC 以 JSON-RPC 2.0 `method` / `params` 组织操作；流式操作用 SSE。
- gRPC 调用 `A2AService` 定义的 RPC，使用 v1.0.1 Protobuf 消息并通过 HTTP/2 传输；服务参数通过 gRPC metadata 携带；流式操作使用服务端流。
- HTTP+JSON/REST 通过 HTTP 方法和资源路径组织操作，例如 `POST /message:send` 和 `GET /tasks/{id}`；`application/a2a+json` 是规范建议的请求和响应媒体类型；流式操作用 SSE。
- 规范第 5.4 节示例将 `TaskNotFoundError` 映射为 JSON-RPC `-32001`、gRPC `NOT_FOUND` 与 HTTP `404 Not Found`。错误外层不同不改变 A2A 错误语义；JSON-RPC `error.data`、gRPC `Status.details` 和 REST `error.details` 可携带 ProtoJSON `Any` / `google.rpc.ErrorInfo`，以 `reason` 保留如 `TASK_NOT_FOUND` 的类型信息。
- 规范要求流事件按生成顺序送达；这不等于断线后会补发全部历史事件，也不自动给应用提供 exactly-once 副作用保证。

来源：[Specification，第 5、9–11 章](https://a2a-protocol.org/v1.0.1/specification/)。REST 方法与路径见第 5.3、11.3 节；gRPC 传输约束见第 10.1 节；错误格式见第 5.4、9.5、10.6、11.6 节；事件顺序见第 3.5.2 节。

### 3. AgentCard 接口选择与版本

`AgentCard.supportedInterfaces` 按偏好顺序列出接口；接口对象至少包括地址、`protocolBinding` 和 `protocolVersion`。A2A 线协议使用 `Major.Minor` 版本；规范补丁号不参加客户端/服务端协商，因此按 v1.0.1 规范实现时协议版本值为 `1.0`。不支持请求版本的服务需要返回 `VersionNotSupportedError`。客户端如需要新版本能力，不能静默回退并假定语义不变。

来源：[Specification，第 3.6、4.4.6、8.3 节](https://a2a-protocol.org/v1.0.1/specification/)。

### 4. 协议任务与 SDK 服务结构不是一回事

官方 Python 教程使用 `AgentExecutor` 处理请求并向事件队列发送 `Message`、`Task` 或更新事件；启动服务教程组合路由、`DefaultRequestHandler` 与 `InMemoryTaskStore`。这些是该 SDK 的实现示例，不是所有 A2A 服务都要暴露或采用的规范对象。内存存储示例不能作为进程重启后任务持久可恢复的证据。应用团队仍须决定业务作业 ID 与协议 `taskId` 的关联、状态持久化、租户隔离、授权、并发更新、重复副作用与取消语义。

来源：[Python Agent Executor 教程](https://a2a-protocol.org/v1.0.1/tutorials/python/4-agent-executor/)、[Python Start Server 教程](https://a2a-protocol.org/v1.0.1/tutorials/python/5-start-server/)、[Python `TaskStore` API](https://a2a-protocol.org/v1.0.1/sdk/python/api/a2a.server.tasks.task_store.html)。

### 5. 符合性、互操作与业务质量检查

官方 `a2a-itk` 仓库将 SDK 测试拆为两类：ACTS 检查单个 SDK 是否符合规范；ITK 在多个 SDK 间检查双向互操作。仓库说明其测试覆盖 JSON-RPC、gRPC 与 HTTP+JSON，并在互操作侧包括 streaming、push notification 和 resubscription。该工具可用来理解测试分层与设计样例；它不是本次章节交付中实际运行过的测试，也不能替代部署方对网关、认证、数据持久化、业务判定和生产故障的验证。

来源：[官方 A2A Integration Testing Kit README](https://github.com/a2aproject/a2a-itk)。

## 证据边界与正文处理

- 本章的标准事实均锁定 A2A v1.0.1；当前滚动页面和未来版本不用于推断旧版本约束。
- JSON-RPC、REST 与 gRPC 的性能没有被规范声明为等价。本章不做吞吐或延迟优劣结论，提示读者按部署环境测量。
- SDK 教程只证明官方 Python 示例采用了对应类和内存任务存储，不证明生产 SDK 均采用此分层，也不证明内存数据具备持久性。
- A2A binding 等价是协议接口要求，不替代业务验收；任务报告质量、授权系统、数据库事务和外部副作用由应用团队另行设计和测量。
- 自定义 binding 的字段映射、服务参数、错误、认证、流顺序/中断和互操作文档要求依据固定版[自定义 Binding 指南](https://a2a-protocol.org/v1.0.1/topics/custom-protocol-bindings/)核对。
