# 第 32 章 A2A 协议 Binding 与服务实现边界

假设采购系统要调用“供应商资质审核 Agent”，提交一份供应商资料，请它检查营业资质并返回审核报告。调用方可以通过 JSON-RPC、gRPC 或 HTTP+JSON/REST 访问这个服务；传输形式变了，双方仍需要对同一个请求、同一个任务状态和同一份结果达成一致。本章沿这次调用拆开三层：A2A 规定的对象和操作、把它们送上网络的 binding，以及服务内部把请求交给业务逻辑的实现。

## 32.1 规范数据模型与协议操作层

A2A 的中心不是某一种 HTTP 路径或 RPC 函数，而是共同理解的一组对象和操作。以本次资质审核为例，客户端先用 `Message` 表达“请检查这个供应商”以及资料内容；如果服务需要持续处理，就以 `Task` 表达这项有状态的工作，`TaskStatus` 表示当前进度，最终结果可以作为 `Artifact` 返回。`Part` 承载消息或产物中的文本、文件等内容；`AgentCard` 则告诉客户端服务公开了哪些能力、接口与认证方式。对象细节见[第 28 章](28-A2AMessagePart与Artifact数据模型.md)，任务状态与多轮关系见[第 27 章](27-A2ATask生命周期与多轮交互.md)，能力发现见[第 26 章](26-A2AAgentCard能力描述与发现.md)。

A2A 将规范数据模型、抽象操作和传输 binding 分开。协议 v1.0.1 指定 Protocol Buffers 定义为数据对象及请求/响应消息的规范依据；每种 binding 都要给这些对象提供功能等价的表示。操作层规定客户端可以做什么，例如 `SendMessage`、`GetTask`、`CancelTask`、`SendStreamingMessage` 和 `SubscribeToTask`；binding 层再规定这些操作具体如何编码和传输。这样，换一种 binding 不会自动换掉 `Task` 的含义或任务操作规则。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)的第 1、4、5 章明确了这套分层及功能等价要求；规范实现应以固定版本的 [a2a.proto](https://github.com/a2aproject/A2A/blob/v1.0.1/specification/a2a.proto) 为准。

| 层 | 双方共享什么 | 资质审核中的例子 |
| --- | --- | --- |
| 数据模型 | 对象类型、字段含义及对象关系 | 一条审核请求是 `Message`；可持续追踪的处理是 `Task`；报告是 `Artifact` |
| 抽象操作 | 请求的作用、响应种类和任务语义 | 提交消息、查询任务、取消任务、订阅任务更新 |
| Binding | 网络上的调用格式、参数位置、流和错误表示 | JSON-RPC 的 method/params、gRPC 的 RPC、REST 的 HTTP 路径 |
| 服务实现 | 如何做审核、如何存状态、如何调用业务系统 | 队列、工作流、数据库和供应商登记系统 |

最后一层不属于 A2A 的规范数据模型。服务可以用队列调度审核、在数据库中保存进度，也可以由一个进程直接完成工作；这些做法只要将结果映射回协议对象，就不会改变外部看到的 A2A 操作合同。反过来，某个 SDK 内部有 `AgentExecutor` 或 `TaskStore`，也不表示这些名称是 A2A 网络协议必须暴露的对象。

## 32.2 JSON-RPC、gRPC 与 HTTP+JSON/REST Binding

三种标准 binding 用不同的外层格式承载同一类 A2A 请求。假设三位客户端都提交同一份规范 `Message`，并要求服务检查营业执照、税务登记与供应商名单。变化的是消息怎么发到服务器、流怎么读、错误怎么装进响应；服务收到后仍应按同一组 A2A 操作和数据模型处理。

| 方面 | JSON-RPC | gRPC | HTTP+JSON/REST |
| --- | --- | --- | --- |
| 普通请求 | JSON-RPC 2.0 over HTTP(S)，内容类型为 `application/json`；method 写 `SendMessage`，params 放 A2A 请求对象 | 通过 HTTP/2 调用 `A2AService.SendMessage`，请求体使用 Protocol Buffers 3 消息；生产部署必须使用 TLS | `POST /message:send`，JSON 请求体放 A2A 请求对象；建议使用 `application/a2a+json` 内容类型 |
| 参数与协议元数据 | 请求对象放在 JSON-RPC params；`A2A-Version` 等服务参数放 HTTP 请求头 | 业务字段在 Protobuf 请求消息中；`A2A-Version` 等服务参数通过 gRPC metadata 携带 | 业务字段在 JSON 请求体、资源标识在路径或查询参数；服务参数放 HTTP 请求头 |
| 流式更新 | 使用 Server-Sent Events（SSE） | 使用服务端流式 RPC | 使用 SSE |
| 错误外壳 | JSON-RPC error 对象含数值 code、可读 message 和结构化 data | gRPC 状态码及 `google.rpc.Status` 的 details | HTTP 状态码及 `google.rpc.Status` JSON；A2A 错误类型放在 `ErrorInfo` 等 details 中 |

例如同一项提交操作分别表现为 JSON-RPC 的 `SendMessage` 方法、gRPC 的 `SendMessage` RPC，以及 REST 的 `POST /message:send`。JSON-RPC 和 HTTP+JSON 都走 HTTP，但它们仍是不同 binding：前者按 JSON-RPC 2.0 组织 method、id、params 和 result/error；后者按资源路径、HTTP 动词及 JSON 请求体组织操作。gRPC 则使用 `A2AService` 与 Protobuf 请求类型。REST 的请求和响应建议采用 `application/a2a+json` 内容类型。

流式操作更能看出“同一语义、不同线格式”。三个 binding 都承载 A2A 的流更新对象，但 JSON-RPC 与 REST 用 SSE，gRPC 用服务端流式 RPC。客户端需要读取自己选定 binding 的流格式，再还原其中的 `Task`、状态更新或产物更新；不能把某一种 binding 的事件外壳当作 A2A 的通用数据模型。

错误也要分两层理解。服务端可能都在表达“找不到任务”，但 JSON-RPC 以 `error.code` 等字段编码，gRPC 映射到 gRPC 状态及结构化 details，REST 则映射到 HTTP 状态及错误 JSON。客户端不应只看 HTTP 400 或 gRPC FAILED_PRECONDITION 就推断具体原因，而要从 A2A 错误类型及其细节恢复语义。规范要求多 binding 实现对同一请求返回语义等价结果、以各自原生格式一致映射错误，并支持卡片中声明的认证方案；这并不承诺各 binding 的延迟、吞吐或部署成本完全相同。[规范第 5、9–11 章](https://a2a-protocol.org/v1.0.1/specification/)和 [Agentic AI Foundation 的 v1.0 builder guide](https://aaif.io/blog/a2a-v1-0-a-builder-s-guide-part-2-migration-security-and-production)都用同一操作的跨 binding 映射展示了这种差别。

如果实现者另加 WebSocket 等自定义 binding，必须支持核心操作并保持数据和语义等价，同时写明对象编码、服务参数传递、错误映射和认证方式。若服务不支持流式操作，应在 AgentCard 中声明这一限制，让客户端改用轮询等受支持的更新方式；若支持流式操作，binding 还须说明事件顺序、断线后的恢复和流结束信号。自定义 binding 在 AgentCard 的 `supportedInterfaces` 中应以 URI 标识，破坏兼容的 binding 版本须使用新 URI。这样客户端才能判断一次取消、断线或版本错误在该 binding 下代表什么。完整要求可对照[A2A 官方 Custom Protocol Bindings 指南](https://a2a-protocol.org/v1.0.1/topics/custom-protocol-bindings/)。

## 32.3 AgentCard 的接口声明与协议兼容

客户端在发送请求前要知道服务在哪个 URL 接受哪种 binding、理解哪个 A2A 协议版本。`AgentCard.supportedInterfaces` 按优先顺序列出这些接口；每项包含 URL、`protocolBinding` 与 `protocolVersion`。例如供应商审核 Agent 可以把 JSON-RPC 列为首选，再列 HTTP+JSON。客户端从前向后选择自身同时支持的 binding 和协议版本，并使用被选中条目的 URL；“排在第一”代表服务偏好，不意味着所有客户端都能调用它。

这里有两个容易混淆的版本字段：`AgentCard.version` 是 Agent 本身的版本，`AgentInterface.protocolVersion` 才是该接口采用的 A2A 版本。客户端还要在每个请求中用所选 binding 支持的服务参数机制声明协议版本：HTTP binding 通过 `A2A-Version` 请求头，gRPC 通过 metadata。A2A 版本按 `Major.Minor` 协商。因此，依据 v1.0.1 规范实现时，请求值应为 `1.0`；`1.0.1` 是规范文档的补丁版本号，不能作为接口的协议协商值。若接口不支持请求的版本，服务必须返回 `VersionNotSupportedError`。如果调用方依赖新版本功能，也不应让客户端静默退回到旧协议版本。

接口声明、Agent 自身版本与协议版本解决的是不同问题。服务发布新 Agent 能力时可以更新 Agent 版本；只要 A2A wire contract 仍兼容，协议版本无需随之改变。协议语义发生不兼容变化时，服务需要明确公布可用的协议版本接口并制订迁移策略，而不是用 `latest` 猜测客户端与服务端会如何解释请求。A2A v1.0.1 规范第 3.6、8.3 节分别规定版本协商和接口选择；`AgentCard.version` 与 `AgentInterface.protocolVersion` 的字段含义也分别列在数据模型中。

## 32.4 服务侧任务处理与应用状态映射

协议服务的工作，是把传输请求解析成规范请求对象，再把执行结果转换成符合协议的数据或事件。用 Python SDK 的一种实现来观察：路由把 JSON-RPC 或 REST 请求交给 `DefaultRequestHandler`；handler 持有一个 `AgentExecutor` 和 `TaskStore`；`AgentExecutor.execute` 接收请求上下文与事件队列，调用资质校验业务，再通过事件队列发出 `Task`、`TaskStatusUpdateEvent` 或 `TaskArtifactUpdateEvent`；handler 管理协议任务，binding 层最后把响应编码回客户端。

这是一条 SDK 教程里的实现路径，不是 A2A 规定所有服务必须采用的类和调用顺序。A2A 官方 Python 教程使用路由工厂把 AgentCard、协议路由和 Starlette/FastAPI 组合起来，并以 `InMemoryTaskStore` 演示任务存取；SDK 的 `TaskStore` 本身是存取 `Task` 的抽象接口。换成其他语言、服务框架或存储产品时，仍可以实现同样的协议合同。[Python Agent Executor 教程](https://a2a-protocol.org/v1.0.1/tutorials/python/4-agent-executor/)、[Start Server 教程](https://a2a-protocol.org/v1.0.1/tutorials/python/5-start-server/)和 [TaskStore API](https://a2a-protocol.org/v1.0.1/sdk/python/api/a2a.server.tasks.task_store.html)展示了 SDK 如何划分这些职责。

真正需要应用团队决定的是本地业务对象怎样映射到协议对象，以及这些映射如何跨进程和重启维持一致。例如：

- 服务何时创建 A2A `Task`，怎样把本地工作流标识与服务生成的 `taskId` 关联起来，后续查询如何从任务 ID 找回本地作业。
- 本地等待、执行、等待人工审核、完成或失败，分别在什么时点映射为协议中的任务状态；什么结果应作为消息返回，什么结果应作为 `Artifact` 发布。
- 任务记录由内存、关系数据库还是其他存储维护；进程重启、多个副本并行更新或重复请求时，如何防止客户端看到过期状态或业务副作用重复执行。
- 用户身份、租户与本地访问控制如何关联；只有通过授权的客户端，才能读取对应的任务、历史或产物。

这些是实现和部署边界。一个使用内存存储的教程可以展示请求怎样流经处理器，却不能据此推断生产服务重启后仍能恢复任务。协议要求服务在 wire 上正确表示任务和结果，但不替应用选择事务、队列、数据库模式或身份系统。有关 A2A 的身份与授权边界见[第 30 章](30-A2A身份授权与信任边界.md)。

## 32.5 Binding 互操作与兼容性验证

同一服务同时声明多个 binding 时，需要验证客户端换用不同 binding 后仍能理解同一份协议合同。最简单的做法是准备一组固定的资质审核请求和预期语义结果，让 JSON-RPC、gRPC、REST 客户端分别执行；比较对象和行为是否等价，而不要求不同请求生成相同的 `taskId` 或时间戳。下面的矩阵可作为一次互操作检查的起点：

| 检查项 | 怎么验证 | 通过的观察点 |
| --- | --- | --- |
| AgentCard 与版本选择 | 读取 `supportedInterfaces`；用客户端支持的 binding/版本选择 URL，并分别发送匹配和不匹配的协议版本 | 所用接口确实声明该 binding 和版本；版本不支持时返回可识别的 A2A 版本错误 |
| 请求与任务结果 | 用三种 binding 发送相同逻辑 `Message`，再查询新建或更新的 Task | 各响应中的对象关系、任务状态和审核报告含义一致，只有封装和动态标识不同 |
| 流式更新 | 在声明支持 streaming 的接口上提交请求或订阅任务 | 客户端用 SSE 或 gRPC 流正确解析事件，事件含义与顺序一致，终态处理一致 |
| 操作错误 | 对三种接口提交同类无效请求或查询不存在的任务 | 各 binding 的原生错误码/外壳不同，但客户端还原出的 A2A 错误类型和可操作信息一致 |
| 能力与认证 | 检查 AgentCard 声明的能力和认证方案，再分别使用各接口调用 | 每个接口的实际能力、认证与卡片声明相符，不出现换 binding 后绕过鉴权的情况 |
| 断线、重试与取消 | 先明确服务承诺的去重、重连和取消行为，再跨 binding 触发超时、断连和重复提交 | 实际表现符合该服务公开的额外合同；协议没有承诺的行为不被错误标成标准保证 |

测试时要把“同一逻辑请求的等价性”与“字段值逐字相同”分开。每次创建的新任务可以有不同的 ID，生成时间也自然不同；真正需要核对的是状态的含义、消息与产物的对应关系、事件顺序，以及错误指向的规范问题。对于传输恢复、重复提交或外部副作用，更不能只看三种客户端是否返回了 HTTP、JSON-RPC 或 gRPC 响应：应先确认服务实际提供的合同。A2A 的互操作要求不自动补出 exactly-once 执行、所有断线事件重放或业务数据库事务保证；这些实现能力必须单独设计和说明。第 31 章进一步讨论异步更新、重连与失败恢复。

最后，协议兼容性测试与 Agent 的业务质量评估目标不同。前者回答“另一个客户端能否按声明的接口发送请求、理解任务结果和解释错误”；后者才回答“审核报告是否准确、证据是否充分、处理时间是否可接受”。一个服务可以完全通过 binding 互操作检查，却仍给出错误的审核结论。

## 32.6 与跨 Agent 协作平台设计的边界

单个 A2A 服务负责发布自己的 AgentCard、接受规范操作、维护对外可见的 Task 状态，并通过选定的 binding 返回消息、状态或产物。服务内部可以调用模型、人工审核和供应商数据库，但客户端只需要理解协议对象与已声明的能力。

跨 Agent 协作平台还要决定调用哪个 Agent、怎样把大任务拆成子任务、如何把权限传到下游、怎样合并多个 Agent 的证据，以及由谁裁定冲突。这些是平台的路由、工作流、授权和治理逻辑；A2A 提供 Agent 之间交换任务与结果的协议边界，并不替平台给出唯一的调度算法或审核规则。单个协议服务的实现问题到此为止，多个服务如何协同见[第 50 章](50-跨Agent协作平台系统设计.md)。
