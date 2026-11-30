# 第 18 章 MCP 角色、消息与无会话生命周期

本章建立 MCP 交互中的角色、JSON-RPC 消息、能力发现和请求生命周期，使读者能够把规范对象对应到真实边界。以 `2026-07-28` 为现行 core 参照，并把旧 `initialize` 握手与协议 session 仅作版本化兼容背景。

## 18.1 Host、Client 与 Server 的职责

本节区分启动或管理连接并控制用户体验的 Host、嵌入 Host 内负责协议交互的 Client，以及暴露能力/上下文服务的 Server。一个应用进程中可能包含多种角色，但概念职责不同；数据选择和用户交互由 Host 决定，协议请求由 Client/Server 传递，Server 提供自己声明的能力。

## 18.2 JSON-RPC 消息与请求关联

本节说明 MCP 消息采用 JSON-RPC 2.0 的 request/response/notification 结构，ID 用于对应响应，协议错误与成功 result 的业务内容属于不同层次。当前规范约束消息方向，不支持 Server 在处理请求时自行发起独立 JSON-RPC 请求；需要额外输入时走 MRTR，相关机制应按扩展/版本规则理解。

## 18.3 `server/discover`、逐请求元数据与能力

本节聚焦当前版本怎样发现协议版本、服务器能力和身份，以及请求如何携带协议版本、Client 能力和可选身份元数据。`server/discover` 是现行发现入口但不是每种操作的强制前置；每请求声明能力与旧版一次初始化协商的生命周期不同。

## 18.4 无协议 session 与应用状态

本节解释 stateless self-contained requests 与业务无状态并非同义：协议不再要求客户端保持 MCP session，但购物车 ID、任务句柄或应用会话仍可作为显式应用数据跨请求传递。当前核心避免绑定 sticky protocol session，不能把 SDK 内部 `ClientSession` 对象等同于线上协议 session。

## 18.5 通用能力与可选扩展

本节定位取消、进度、订阅、分页、缓存和错误处理等通用设施，并区分 Tasks、Skills over MCP、MCP Apps 等需双方显式支持的 opt-in extension。客户端支持与服务器宣告需满足协商条件；扩展存在于规范目录不等于所有部署默认启用。
