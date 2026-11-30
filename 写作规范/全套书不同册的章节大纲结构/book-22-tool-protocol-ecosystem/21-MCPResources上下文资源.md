# 第 21 章 MCP Resources：可发现的上下文资源

本章聚焦 MCP Resources 如何以 URI 标识并向 Client 暴露可读取的数据，强调它由应用/Host 决定如何选择和注入上下文。资源读取可与 RAG 或文件接口组合，但 MCP 不定义检索质量、模型注意力机制或来源可信推理；这些内容分别回指其他相关书册和第四十三章。

## 21.1 Resource、ResourceTemplate 与 URI

本节区分可直接读取的 Resource 和参数化 URI 的 ResourceTemplate，说明 `name/title/description/mimeType` 等元数据怎样帮助客户端识别资源。URI schema 与实际数据访问权限、文件路径安全和远端服务验证并非同一层，具体实现仍需按资源 server 设计。

## 21.2 List、Read 与内容块

本节围绕 `resources/list`、`resources/templates/list` 与 `resources/read` 描述发现和读取的关系，覆盖文本、二进制/多模态内容块、多个 contents 与 MIME 类型。Resource 是可取回的数据接口，不等同于 Tool 的模型控制动作，也不是天然已放入模型上下文的内容。

## 21.3 Host 驱动的资源选择

本节说明 Host 可通过用户显式选择、搜索/过滤或自动策略决定资源何时进入对话上下文，协议本身不强制特定 UI 或全自动选择。资源列表可依据请求授权而变化，故“可见资源”需与当前主体上下文、实际读取权限分开理解。

## 21.4 更新通知、订阅与缓存

本节说明 list-change、资源级订阅、分页和缓存 TTL/cacheScope 等机制如何影响客户端观察到的可用资源和内容新鲜度。通知只表示列表或被订阅资源发生变化，不自动保证数据一致性、缓存立即失效或下游模型已收到更新。

## 21.5 资源与检索、来源信任的分工

本节区分协议暴露上下文的方式与上层 RAG 检索、相关性排序和来源验证；Server 返回内容仍可能包含不可信指令或过期事实。提示注入和内容信任在第四十二/四十三章主讲，本节只限定 Resource 在协议链中的角色。
