# 第 19 章：MCP 服务端合同与最小实现

假设团队维护一份大模型术语表，客服助手、IDE 插件和内部知识助手都想使用它。有的用户想查一个词，有的产品想挑选一段资料放进上下文，还有的用户希望套用统一的解释方式。把现有函数包成 MCP Server，关键不是多写几层协议代码，而是把这几种用途说清楚，让不同 Client 都能发现并按约定调用。

本章用一份很小的术语表走完“选择能力 → 注册接口 → 收到请求 → 返回结果 → 检查互操作”的过程。协议参照 MCP `2026-07-28`；代码参照官方 TypeScript SDK `2.4.0`。SDK 的语言和注册 API 是一种实现方式，不是 MCP 对其他语言的要求。[MCP TypeScript SDK v2.4.0 发布记录](https://github.com/modelcontextprotocol/typescript-sdk/releases)

## 19.1 把领域操作映射为 MCP 能力

先从使用者要完成的事出发，不要照搬内部函数名。术语表可以把同一批资料提供为三种不同能力：

| 能力 | 用户要做什么 | MCP 怎么表达 | 谁决定何时使用 |
| --- | --- | --- | --- |
| Tool | 查一个词或执行一次计算 | `tools/list` 发现，`tools/call` 调用 | 模型可以提出调用；Host 负责产品策略、授权和必要的用户确认 |
| Resource | 浏览词条目录，或把选中的资料放进上下文 | `resources/list` 发现，`resources/read` 读取 | Host/应用决定读哪项资源、是否交给模型 |
| Prompt | 选择一套固定的提问或解释方式 | `prompts/list` 发现，`prompts/get` 取得填好参数的消息 | 通常由用户在菜单、命令面板等界面选择 |

可以把差异记成一句话：Tool 是“请服务替我做一次事”，Resource 是“请给我一份可读资料”，Prompt 是“请给我一段可复用的对话模板”。一个内部查询函数可以同时供 Tool 和 Resource 回调使用，但对外要分别设计输入、输出和控制边界。MCP 不会因为某个函数被注册，就替团队决定谁有权调用、结果是否可信或副作用是否安全。[MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)；[MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)；[MCP Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)

## 19.2 声明能力与处理 list/call/read/get

Client 接入 Server 时，可以用 `server/discover` 了解协议版本和 Server 声明的能力。发现结果回答“这个 Server 提供哪些能力类型”，具体有哪些词条、工具或模板，仍由相应的 list 方法返回。拿到列表也不等于已经执行操作：查词要 `tools/call`，取目录要 `resources/read`，得到模板要 `prompts/get`。[MCP Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)

| 调用目的 | 发现方法 | 实际操作 | Client 收到什么 |
| --- | --- | --- | --- |
| 查一个词 | `tools/list` | `tools/call` | Tool 的 `content` 内容块，供 Host/模型继续处理 |
| 浏览资料 | `resources/list` | `resources/read` | 与 URI 对应的文本或二进制内容 |
| 使用解释模板 | `prompts/list` | `prompts/get` | 按参数填好的消息序列 |

列表和资源读取都要考虑权限与数据变化。现代 MCP 的结果可以带分页游标；Client 应把游标当作不透明值原样传回，不能自己拆解。同一个 Server 可以根据每条请求携带的授权信息返回不同工具集合；列表里的权限过滤是帮助 Client 发现能力，真正 `call`、`read` 或 `get` 时仍要重新执行权限检查。`2026-07-28` 版还要求可缓存的完整列表、资源读取和 discover 结果带 `ttlMs` 与 `cacheScope`：前者是 Client 可以把结果视为新鲜多久的提示，不保证数据在这段时间内不变；后者说明缓存能否跨授权上下文共享。Client 是否真的缓存由 Client 或中间层决定，Server 不会因为返回提示就自动得到一套缓存。TypeScript SDK v2 对未设置的提示使用保守默认值 `ttlMs: 0`、`cacheScope: "private"`。如果列表会随用户权限变化，就不要宣告为可跨用户共享的 `public` 结果。[MCP Tools：按请求授权过滤](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)；[MCP Pagination](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/pagination)；[MCP Caching](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)；[TypeScript SDK v2：2026-07-28 支持说明](https://ts.sdk.modelcontextprotocol.io/v2/migration/support-2026-07-28)

列表缓存提示和变更通知解决不同问题：提示让 Client 知道可以多长时间不重新拉取；若 Client 还希望在列表变更时收到通知，它需要主动打开 `subscriptions/listen` 并订阅相应的变更类型。最后，实际调用仍需重新检查权限；“列表里看得到”不代表“当前用户此刻获准执行”。[MCP Subscriptions](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)

现在把术语表写成一个最小 Server。运行环境是 Node.js 20 或更新版本，TypeScript 通过 `tsx` 直接执行；示例固定使用 SDK v2.4.0，并使用 Zod 4 描述参数。[官方 TypeScript Server 教程](https://ts.sdk.modelcontextprotocol.io/v2/get-started/first-server)

```sh
mkdir glossary-mcp && cd glossary-mcp
npm init -y
npm pkg set type=module
npm install @modelcontextprotocol/server@2.4.0 zod@4 tsx
mkdir -p src
```

将下面代码保存为 `src/index.ts`：

```ts
import { McpServer } from '@modelcontextprotocol/server';
import { serveStdio } from '@modelcontextprotocol/server/stdio';
import * as z from 'zod/v4';

type Entry = { title: string; summary: string };

const entries: Record<string, Entry> = {
  mcp: {
    title: 'Model Context Protocol',
    summary: 'A protocol for connecting AI applications with tools and data services.'
  },
  attention: {
    title: 'Attention',
    summary: 'A mechanism that computes context-dependent weights over input representations.'
  }
};

function findEntry(term: string): Entry | undefined {
  const key = term.trim().toLowerCase();
  return Object.hasOwn(entries, key) ? entries[key] : undefined;
}

function createServer(): McpServer {
  const server = new McpServer({ name: 'glossary', version: '1.0.0' });

  server.registerTool(
    'lookup-entry',
    {
      description: 'Look up one term in the local glossary.',
      inputSchema: z.object({ term: z.string().min(1).describe('The term to look up.') })
    },
    async ({ term }) => {
      const entry = findEntry(term);
      if (!entry) {
        return {
          content: [{
            type: 'text',
            text: `No glossary entry for "${term}". Known terms: ${Object.keys(entries).join(', ')}`
          }],
          isError: true
        };
      }
      return { content: [{ type: 'text', text: `${entry.title}\n${entry.summary}` }] };
    }
  );

  server.registerResource(
    'glossary-index',
    'book://glossary/index',
    { title: 'Glossary index', description: 'All entries in the example glossary.', mimeType: 'text/markdown' },
    async uri => ({
      contents: [{
        uri: uri.href,
        mimeType: 'text/markdown',
        text: Object.values(entries).map(entry => `## ${entry.title}\n\n${entry.summary}`).join('\n\n')
      }]
    })
  );

  server.registerPrompt(
    'explain-term',
    {
      description: 'Prepare a beginner-friendly explanation request using the glossary entry.',
      argsSchema: z.object({ term: z.string().min(1).describe('The term to explain.') })
    },
    ({ term }) => {
      const entry = findEntry(term);
      const reference = entry
        ? `${entry.title}\n${entry.summary}`
        : `No glossary entry exists for "${term}".`;
      return {
        messages: [{
          role: 'user' as const,
          content: {
            type: 'text' as const,
            text: `Explain "${term}" to a beginner using this glossary information. If the entry is missing, say so instead of inventing a definition.\n\n${reference}`
          }
        }]
      };
    }
  );

  return server;
}

void serveStdio(createServer);
console.error('glossary MCP server is ready on stdio');
```

`findEntry` 先标准化输入，再确认键确实来自词条表。这样 `constructor` 这类 JavaScript 对象继承属性不会被误认成词条；这是 JavaScript 自有属性检查提供的能力，不是 MCP 的功能。[ECMAScript：`Object.hasOwn`](https://tc39.es/ecma262/2026/multipage/fundamental-objects.html#sec-object.hasown) Tool 负责一次查询；Resource 返回整份可读目录；Prompt 则把词条和“面向初学者解释、不要编造”的要求一起放进消息模板。三个接口复用同一份业务数据，但把调用方式和使用目的分开。

要在本地启动，可运行 `npx tsx src/index.ts`。开发时也可让 MCP Inspector 启动此命令，分别查看工具、资源和 Prompt 列表，并执行一次调用、读取和获取。注意运行条件是两套：示例 Server 本身可在 Node.js 20+ 启动；截至 2026-12-07，Inspector 文档列出的环境为 Node.js 22.23.4+、24.22.1+ 或 26.12.1+，需按当前文档选择。[MCP Inspector 与环境要求](https://modelcontextprotocol.io/docs/2026-07-28/tools/inspector) 代码状态：**静态审阅，未运行**。示例固定到 Node.js 20+、ESM、`@modelcontextprotocol/server` 2.4.0、Zod 4 和 `tsx`；它使用合成词条，不包含真实用户数据、认证、业务授权或外部 API。上述命令和预期现象是给读者的操作步骤，不代表本轮已执行或已验证。

## 19.3 Tool 输入、结果内容与协议错误

`inputSchema` 是对外输入合同。TypeScript SDK 从 Zod schema 生成 Client 可见的 JSON Schema，并在运行 handler 前验证参数形状；例如 `term` 必须是至少 1 个字符的字符串。验证只能回答“参数长得对不对”，不能回答“当前用户有没有权限”“这个数据在业务上是否存在”或“执行写操作是否安全”。后几项必须在业务服务或运行时检查，不能寄托在模型看过一段工具描述上。[TypeScript SDK v2：Schema libraries](https://ts.sdk.modelcontextprotocol.io/v2/advanced/schema-libraries)

结果也要按调用者能采取的动作来设计。对 Tool 来说，查不到词条是模型可能据此换词或停止的业务结果；当前 SDK 可以用 `isError: true` 返回一个可恢复、不过度泄露内部信息的说明。成功时返回 `content`；如果 Client 需要稳定字段而不只是文本，也可进一步声明输出 schema 并返回结构化内容。Resource 回调返回 URI 对应的 `contents`，Prompt 回调返回填好的 `messages`，它们不是同一种结果对象。[MCP Tools：Tool Results](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

实现时要区分三种常见失败，具体封装要注明 SDK 与版本：

| 失败 | 这份 SDK 实现中的处理方式 | 调用方该做什么 |
| --- | --- | --- |
| Tool 参数 schema 不通过，或 Tool handler 返回/抛出可处理的错误 | TypeScript SDK v2 把工具失败作为正常 JSON-RPC `result` 返回，并用 `isError: true` 让模型看到 | 给出足够修正输入或停止重试的信息；不要把堆栈、令牌或内部地址直接回传 |
| MCP 方法不存在、消息结构或协议版本不支持 | 通过 JSON-RPC `error` 或传输层规定的错误响应报告；工具 handler 不应伪装成成功业务结果 | 由 Client/Host 处理方法、版本或连接问题，不要要求模型猜协议怎么修 |
| Resource 或 Prompt 的回调无法完成请求 | 对应请求返回协议错误；这些接口的错误由请求它们的 Host/Client 处理 | 让应用按错误码或状态决定重试、提示用户或记录故障 |

这里特意说明 SDK 行为：TypeScript SDK v2 会把工具参数校验失败和 handler 异常转成模型可见的 `isError` 结果；Prompt 参数验证失败则走 JSON-RPC `Invalid params`。不要把这个具体映射说成所有语言 SDK 都完全相同。[TypeScript SDK v2：Errors](https://ts.sdk.modelcontextprotocol.io/v2/servers/errors)；[TypeScript SDK v2：Prompts](https://ts.sdk.modelcontextprotocol.io/v2/servers/prompts)

## 19.4 MRTR 与需要额外输入的操作

一些调用要在处理中向用户问一个问题，例如：“发送这条回复前，确认要发给客户吗？”现代 MCP 用多轮往返请求（Multi Round-Trip Requests，MRTR）把补充输入放回原操作，不让 Server 在调用中途另起一个独立 JSON-RPC 请求。

以确认一次发送操作为例，链路如下：

1. Client 用 JSON-RPC ID `1` 发送 `tools/call`。
2. Server 返回 `resultType: "input_required"`，并在 `inputRequests` 中描述需要的确认；如果下一轮还需要处理上下文，可以附带 `requestState`。
3. Client 展示确认界面，收集用户选择；用户拒绝时应按产品规则停止。
4. 用户确认后，Client 用新的 ID（例如 `2`）重发原来的 `tools/call`，将回答放入 `inputResponses`，并原样带回可选的 `requestState`。
5. Server 重新执行处理逻辑，验证回答、当前身份与业务权限，再决定是否执行发送并返回结果。

因为重试是一条新的独立请求，Server 不能依赖上轮函数栈里的临时变量。`requestState` 对 Client 是不透明字符串，但 Server 收回它时必须视为不可信输入；如果它影响权限、资源访问或业务判断，就要保护其完整性、验证后再用。若重复发送会造成重复副作用，应在业务/API 一侧用幂等键或操作记录控制，不能依赖 JSON-RPC ID 提供“只执行一次”的保证。MRTR 支持 `tools/call`、`prompts/get` 和 `resources/read`；它解决的是一次调用补充输入，不是长时间任务的状态机。[MCP Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)

## 19.5 传输绑定和互操作检查

前面的注册代码描述能力合同；传输决定这些 JSON-RPC 消息怎么从 Client 到达 Server、响应怎样回来、取消和关闭怎样表示。使用相同 Tool/Resource/Prompt 合同，不代表两种传输的进程和网络处理方式相同。

| 传输 | 请求怎样到达 | 响应与停止方式 | 服务端要留意什么 |
| --- | --- | --- | --- |
| stdio | Client 启动 Server 子进程；每条 JSON-RPC 消息单独占一行，经 stdin/stdout 双向传递 | Client 通过 `notifications/cancelled` 表达取消；关闭输入流是正常结束子进程的重要信号 | stdout 只能输出 MCP 消息；普通日志写 stderr。代码中的 `serveStdio(createServer)` 负责这层 framing |
| Streamable HTTP | Client 将每条请求作为独立 POST 发到 MCP endpoint | Server 对该请求返回一个 JSON 对象或它自己的 SSE 响应流；若响应是 SSE，现代版可通过关闭对应响应流取消请求 | 每个请求携带匹配的 `MCP-Protocol-Version` 请求头；现代版不再有旧式 GET 订阅 endpoint 和协议 session |

线上互操作至少按目标协议版本逐项看：Client 能否 discover 并识别声明的能力；`tools/list` 能否看到 `lookup-entry`；`tools/call` 能否得到预期词条和清楚的未命中结果；`resources/read` 的 URI 与内容是否匹配；`prompts/get` 是否返回带词条的消息。最后检查无效参数、取消和传输断开时调用方能观察到什么。Inspector 的一次成功只能证明 Inspector 与这个 Server 的一次交互可用，不是对所有 Host 的兼容认证。

stdio 规范要求以换行分隔 JSON-RPC 消息，且 Server 不得向 stdout 写调试文本。Streamable HTTP 的 `2026-07-28` 绑定则要求每条请求 POST，并允许 JSON 或请求级 SSE 响应；在该传输上，关闭 SSE 响应流是取消信号。HTTP Server 还需按规范验证 `Origin`，并为连接实现适当认证。具体部署和授权设计留给相应章节展开。[MCP stdio Transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)；[MCP Streamable HTTP Transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)

## 本章面试题

**Q1：怎样把领域操作映射为 MCP 能力？**
回答要点：先列领域对象/动作/参数/结果和权限，再把可被模型请求的操作设计成 Tool（名称/描述/inputSchema/输出）、可供读取的上下文为 Resource、可复用模板为 Prompt；拆分粒度和命名要对应真实任务，权限在服务端检查。

**Q2：MCP Server 声明能力与处理 list/call/read/get 分别是什么？**
回答要点：服务器在能力声明中说明支持 tools/resources/prompts（及扩展）；tools/list 返回工具定义、tools/call 执行工具；resources/list/read 发现和读取资源；prompts/list/get 返回模板和消息。各方法参数/结果随规范版本。

**Q3：MCP Tool 的输入、结果内容与协议错误应怎样设计？**
回答要点：输入用 JSON Schema 约束并做服务端校验；结果按内容块（文本/图像/资源等）返回，业务失败/工具错误要清楚标识；协议层错误走 JSON-RPC 错误。不要只返回任意字符串或把错误藏在成功文本。

**Q4：MRTR 与需要额外输入的操作是什么？**
回答要点：MCP 的 MRTR（模型/请求触发的多轮/额外输入，按 2026-07-28 参考）允许工具/操作在需要用户确认或补充参数时请求额外输入/交互，而非一次返回；Server/Client 需关联请求/状态并维持范围/授权。具体流程以规范版本为准。

**Q5：传输绑定和互操作检查要做什么？**
回答要点：根据标准传输（如 stdio、Streamable HTTP）实现端点、消息 framing、认证/会话/关闭、超时与重连；检查方法/字段/错误符合目标规范版本，并用不同客户端/服务器互测，避免自定义扩展破坏兼容。

**Q6：Server 端工具执行怎样做权限和业务校验？**
回答要点：认证/令牌、主体/租户、资源归属、参数范围/业务规则、确认/授权在 Server 端或应用执行层检查；工具不能只信 Host 传来的参数。Server 返回错误/最小数据并审计，不能把权限交给模型。

**Q7：为什么 Server 应限制每个工具的数据和动作范围？**
回答要点：工具是外部系统入口，过宽会放大误用/注入/越权。按任务/资源/动作设计细粒度工具和最小 scope，对批量/写操作额外约束；只读/写入/不可逆分开暴露和确认。

**Q8：Server 如何处理大结果与资源引用？**
回答要点：大文本/二进制结果用 Resource/URI/分块/摘要与定位返回，避免塞满响应；保留资源版本、范围和权限。对多媒体/文件使用内容块/链接并标注 MIME/来源，递归展开要有限制。

**Q9：MCP Server 的最小实现应有哪些错误与状态处理？**
回答要点：请求校验/未知方法、参数错误、未知工具/资源、权限拒绝、执行失败/超时、取消/关闭、部分成功/后续状态；返回结构化错误并记录调用 ID/版本。不要返回统一成功或泄露堆栈/密钥。

**Q10：怎样评估一个 MCP Server 是否可上线？**
回答要点：规范互操作、Schema/结果类型、权限/租户隔离、输入注入/资源访问、错误/取消/超时、并发/无状态、大结果/媒体、可观测/审计、资源清理和端到端任务；结合安全审查，代码示例需标静态/未运行。
