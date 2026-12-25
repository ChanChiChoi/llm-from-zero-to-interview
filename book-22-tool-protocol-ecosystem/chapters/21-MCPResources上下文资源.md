# 第 21 章：MCP Resources：可发现的上下文资源

假设用户问：“这个版本为什么要增加灰度发布？”答案在团队发布说明里。MCP Resource 提供一条让 Host 发现并读取这份说明的协议路径。记住三件事：Server 描述资源，Client 读取资源，Host 决定读到的内容是否进入模型会话。列出资源不等于读了内容，读到内容也不等于模型已经看见。

本章继续用发布说明说明 Resource、ResourceTemplate、选择、更新和缓存。这样看完后，遇到“模型引用了旧文档”或“用户能看到目录但读不到文件”时，能沿着实际调用链逐项排查。

## 21.1 Resource、ResourceTemplate 与 URI

Resource 是一份具体数据的可读取入口，可以用 URI 唯一标识。例如：

```text
release://2026.11/notes
```

如果发布说明有很多版本，Server 可以公布一个 ResourceTemplate：

```text
release://{version}/notes
```

模板是地址的构造规则，不是已经取到的正文。Client 先发现模板，再把 `version` 换成具体值，形成 `release://2026.11/notes`，之后仍要请求读取这个 URI。

| 对象 | 示例 | 含义 | 后续步骤 |
| --- | --- | --- | --- |
| Resource | `release://2026.11/notes` | 一项具体可读的数据 | `resources/read` 传入这个 URI |
| ResourceTemplate | `release://{version}/notes` | 一族可构造的数据地址 | 选定版本并构造 URI，再读取 |

`name`、`title` 和 `description` 帮 Host 把资源显示成人能辨认的名称；`mimeType` 提示内容格式；`annotations` 可提供面向对象、优先级或更新时间等提示。它们帮助展示或筛选，不是访问许可，也不能证明正文可信。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

URI 只标识资源，不会自动授予权限。特别是 `file://`，它描述的是类似文件系统的数据入口，不保证背后一定是一个物理文件；Server 处理路径时仍要检查调用者权限并防止目录穿越。`https://` 也有明确用途边界：如果 Client 能自行从网页读取，Server 才应把网页 URI 作为 Resource 地址；如果必须经过 MCP Server 才能取得内容，应使用合适的 MCP 资源 URI。不要只凭 `uri` 字符串判断文件安全或用户有权读取。

## 21.2 List、Read 与内容块

读取过程分两步。Client 先用 `resources/list` 发现固定资源，用 `resources/templates/list` 发现地址模板；确定目标后，再用 `resources/read` 传入具体 URI 读取正文。`list` 返回的是描述和地址，不是已经注入模型的内容。

例如 Host 发现发布说明后，用户选中 2026 年 11 月版本，Client 再读取 `release://2026.11/notes`。一次读取可以返回一个或多个 `contents` 项：

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "resultType": "complete",
    "contents": [
      {
        "uri": "release://2026.11/notes",
        "mimeType": "text/markdown",
        "text": "增加灰度发布比例配置，并支持按指标自动回滚。"
      }
    ],
    "ttlMs": 60000,
    "cacheScope": "private"
  }
}
```

文本放在 `text` 字段；二进制内容（例如图片）放在 Base64 编码的 `blob` 字段，并可配 `image/png` 这样的 MIME 类型。MIME 类型告诉 Host 数据是什么格式，不保证 Host 或当前模型 API 都能直接处理它。Host 必须按目标模型 API 转换内容，或选择不把它交给模型。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

若读取失败，排查时先确认 URI 是否精确对应列表或模板、资源是否被当前身份允许、分页是否漏掉目标项，再看 Server 返回的是资源不存在还是内部错误。当前规范用 JSON-RPC 错误表示不存在的资源；Server 不应拿空 `contents` 冒充“找不到”，因为空内容也可能表示资源确实存在但正文为空。

## 21.3 Host 驱动的资源选择

资源是否进入模型上下文由 Host 决定。MCP 允许应用提供选择器、搜索或过滤界面，也允许应用按规则或模型选择自动加载；协议不规定哪一种用户体验。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

还是看发布说明。Host 可以让用户从版本列表中选一份；也可以根据用户当前打开的发布版本自动读取；文档很多时，还可以先通过搜索找到候选 URI，再按权限和上下文预算决定读取哪些。不同策略都要回答同样的问题：

- 当前任务需要哪份材料？把目录全部读进上下文可能浪费 token，也会让模型更难聚焦。
- 当前用户能读这份内容吗？资源列表可能按请求授权范围变化；列表中出现一项，不代表稍后读取时身份仍然有权限。
- 读完后以什么方式交给模型？Host 需要处理内容类型、截取范围、上下文长度和来源标识。

Resource 与 Tool 的区别也可以放在这条链里理解：Resource 是按地址读取数据；Tool 是请求 Server 执行一项操作。若系统需要搜索文档，搜索本身可以是应用内逻辑或 Tool；搜索结果怎样表示、是否再读取为 Resource，由 Host 设计。MCP 不规定检索相关性、排序质量或模型上下文拼接策略。

## 21.4 更新通知、订阅与缓存

资源目录和资源正文可能分别变化。MCP 把两类更新分开：

| 变化情况 | Client 收到什么 | 收到后通常做什么 |
| --- | --- | --- |
| 可用资源清单变化 | `resourcesListChanged` 通知 | 重新请求 `resources/list` |
| 某个已关注 URI 的正文变化 | `notifications/resources/updated`，带更新的 URI | 重新请求该 URI 的 `resources/read` |

Server 只有在声明相应能力、Client 通过 `subscriptions/listen` 请求对应通知类型时，才按该订阅发送通知。通知本身告诉 Client“需要重新看一眼”，不会把新正文直接送进模型。收到通知后，Host 还要重新读取、更新自己的缓存，并决定是否刷新已经建立的模型上下文。[MCP Subscriptions 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)

列表较大时，Server 可以返回 `nextCursor`。Client 把它原样带到下一次 `resources/list` 请求，直到没有 `nextCursor`；Cursor 是不透明的位置标记，Client 不应解析或改写它，页面大小由 Server 决定。[MCP Pagination 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/pagination)

MCP 也用两个字段给缓存提示：

- `ttlMs` 表示 Client 可以把结果视为新鲜多长时间。它是新鲜度提示，不保证数据在这段时间内绝不改变；`0` 表示应立即视为过期。
- `cacheScope` 是 `public` 或 `private`。`public` 表示响应可以被不同调用者共享缓存；`private` 表示缓存不能跨授权上下文共享。Server 必须正确标注范围，Client 不能只用 URI 当缓存键而忽略请求身份。

通知和 TTL 配合使用：TTL 到期后，Client 下次需要该数据时应重新读取；若提前收到该资源的更新通知，相关缓存应立即视为过期。两者都不会保证已交给模型的旧文本自动消失。缓存刷新、上下文重建和当前回答如何处理，仍由 Host 决定。[MCP Caching 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)

## 21.5 资源与检索、来源信任的分工

Resource 解决“怎样发现和读取数据”，RAG 解决“怎样从大量数据中找到对当前问题有用的内容”。一个系统可以先用搜索或向量检索缩小候选，再读取对应 Resource；也可以由检索 Tool 直接返回片段。MCP 不规定用哪种检索算法、怎样评估排序，也不保证最相关的文档会排在前面。

读到内容后还要保留来源。若回答需要可核验出处，Host 应记录资源 URI、版本或片段位置，并把这些信息一并提供给模型或界面；MCP 的读取成功本身不等于生成了引用。网页、文件和数据库记录也可能过期，甚至含有诱导模型执行指令的文字。Host 应把它们当作待分析的数据，根据来源和权限处理，不要让资源正文变成更高优先级的系统指令。更细的提示注入与来源追踪分别见[第 42 章](42-不可信内容与提示注入边界.md)和[第 43 章](43-工具结果来源追踪与引用.md)。

面试时可以这样说明：MCP Resource 由 URI 标识；Client 先发现再读取，Host 再决定如何展示或放入模型上下文。模板、分页、更新通知和缓存只帮助定位与刷新数据，不负责检索质量、授权或内容可信度。生产排查我会检查读取 URI、请求身份、MIME/编码、缓存范围和来源记录，并确认通知后 Host 是否真的重新读取和刷新上下文。

## 本章面试题

**Q1：MCP Resource、ResourceTemplate 与 URI 分别表示什么？**
回答要点：Resource 是服务器可暴露的上下文条目（文件、记录、页面等）；URI 是标识/定位，可含模板参数；ResourceTemplate 声明可参数化的一组资源，list 可枚举、read 读取内容。它们供 Host 选择上下文，不是自动执行工具。

**Q2：Resources 的 list、read 与内容块怎样工作？**
回答要点：Client 通过 resources/list 或模板列出可用上下文，resources/read 按 URI 读取内容；返回可含文本/二进制/资源链接等内容块及 MIME/元数据（字段随规范版本）。Host 决定是否/如何放入模型上下文。

**Q3：Host 驱动的资源选择是什么意思？**
回答要点：资源是否读取/进入模型由 Host/用户/应用决定，而非 Server 强制或在模型外自动注入；Host 可按任务/权限/预算选择、展示或拒绝。Server 提供可用资源，不能替 Host 授权或自动改变会话。

**Q4：资源更新通知、订阅与缓存要怎样处理？**
回答要点：Server 可通知列表/资源变化或支持订阅；Host 缓存需带版本/URI/时间，收到通知或过期后重新读取/验证，并能处理重连/丢失通知。权限/资源撤销应使缓存失效。

**Q5：Resource 与检索/RAG 有什么不同？**
回答要点：Resource 是协议层的可发现上下文对象，由 Host 选择读取；RAG 通常由应用检索索引后把片段放入上下文。两者都可提供证据：Resource 强调 URI/来源/读取，RAG 强调检索/排序/片段；都要权限、版本和引用。

**Q6：为什么 Resource 内容不能直接当指令或可信事实？**
回答要点：资源可能来自外部文档/数据库，含过期、错误或注入内容；Host/模型应视为数据，按来源/信任标签处理，不赋予指令或动作权限。执行仍需策略/确认。

**Q7：URI/模板参数为什么要做权限与存在性检查？**
回答要点：任意 URI/模板参数可能指向未授权路径/文件/记录或不存在对象；Server 必须按调用者/资源权限校验，Host 也要过滤。不能因为资源可列出就推断都可读（列表可能只含可见子集或需进一步授权）。

**Q8：资源订阅会带来什么隐私/状态风险？**
回答要点：订阅/通知可能泄露资源存在/变更时间/内容元数据，长期订阅产生状态和访问记录；需按用户/租户授权、最小返回和撤销机制，通知数据进入模型前也要过滤。

**Q9：资源读取与工具调用怎样组合？**
回答要点：Host 可先读取相关 Resource 放入上下文，再让模型选择工具执行动作；结果是不同信任/权限层。资源只读不等于工具只读，动作要独立授权/确认，结果回填保留来源。

**Q10：怎样评估 MCP Resources 实现？**
回答要点：测 list/read/模板枚举、URI 编码/穿越、权限/租户隔离、内容块/MIME/大小、缓存/更新/订阅、断线和撤销、资源进入上下文后的引用/注入；不能用读取成功替代任务验收。
