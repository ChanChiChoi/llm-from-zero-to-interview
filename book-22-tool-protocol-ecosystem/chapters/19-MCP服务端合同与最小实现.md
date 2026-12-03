# 第 19 章 MCP 服务端合同与最小实现

上一章把 Host、Client、Server 和请求消息放进同一条连接路径。本章进一步回答：领域里的数据和操作，怎样变成一个 Client 能发现、按约定读取或调用的 MCP Server？下文以 MCP `2026-07-28` 规范和官方 TypeScript SDK v2 为参照。协议规定线上消息合同；TypeScript、Zod 和 SDK 注册函数是这一实现的选择，不是其他语言 Server 的必选形式。[第 18 章](18-MCP角色消息与无会话生命周期.md)；[MCP TypeScript SDK v2](https://ts.sdk.modelcontextprotocol.io/v2/)

## 19.1 把领域操作映射为 MCP 能力

设计 Server 时，先从读者或调用者要完成的事出发，再选合适的原语。一个知识库服务可以提供“按关键词查词条”的 Tool、“可读取的词条目录”Resource，以及“请按指定风格解释一个术语”的 Prompt。三者可能引用同一批领域数据，但对 Client 的用途不同。

| MCP 原语 | 适合暴露的领域对象 | 典型操作 | 控制归属 |
| --- | --- | --- | --- |
| Tool | 需要执行的查询、计算或动作 | `tools/list` 发现能力，`tools/call` 传入参数并取得结果 | 模型可提出调用；Host 决定是否呈现、批准或发送 |
| Resource | 可按 URI 定位并读取的数据或文档 | `resources/list` 发现 URI，`resources/read` 读取内容 | 应用决定怎样呈现或加入上下文 |
| Prompt | 需要带参数生成的一组可复用消息 | `prompts/list` 发现模板，`prompts/get` 取得填充后的消息 | 通常由用户选择何时使用 |

这种划分描述交互用途，不是把内部代码函数一对一挂牌。比如，一个内部查询函数可以支撑 Tool，也可以供 Resource 的读取回调使用；它是否应该被暴露，取决于外部调用者需要的输入、输出、授权和副作用边界。Tool 的名称和描述应让调用者知道它做什么、输入是什么、结果代表什么；如果操作会写入或触发外部副作用，也应在描述和 Host 的交互中保持清楚。不要仅因内部方法叫 `db.query_v2`，就把这个实现名直接当成稳定的领域合同。[MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)；[MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)；[MCP Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)

## 19.2 声明能力与处理 list/call/read/get

现代 Server 通过 `server/discover` 说明自己支持哪些协议版本和能力族。`2026-07-28` 规范要求 Server 实现发现方法；Client 可以先查询，也可以直接发起操作并处理版本不支持的错误。能力声明表示 Server 承诺哪些操作合同，不表示某个具体条目此刻一定可用。[MCP Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)

能力声明之后，Client 按原语调用不同方法。SDK 会把注册项映射为协议操作；Server 作者仍要保证注册回调能兑现领域语义。

| 能力 | 声明后对应的发现与执行/读取方法 | 成功结果的主要内容 |
| --- | --- | --- |
| Tools | `tools/list` → `tools/call` | 工具返回的 `content` 内容块；可选结构化结果 |
| Resources | `resources/list` → `resources/read`；URI 模板另由 `resources/templates/list` 发现 | 一个或多个 URI 对应的文本或二进制内容 |
| Prompts | `prompts/list` → `prompts/get` | 根据参数填好的消息序列 |

`list` 回答“本次请求方能发现什么”，不等于执行。列表可分页、随时间变化，也可以按每个请求上的授权信息筛出不同集合。对 `2026-07-28` 的可缓存结果，Server 会提供 `ttlMs` 和 `cacheScope`：前者是 Client 可把结果视为新鲜的时长提示，不保证内容在这段时间里绝不变化；后者说明结果能否跨授权上下文复用。`cacheScope: "private"` 时只能在相同授权上下文内复用；只有结果不含用户专属内容时，才适合标为 `"public"`。这两个字段不授予访问权限，Client 缓存了列表后，Server 仍须在实际 `call`、`read` 或 `get` 时验证操作和权限。[SEP-2549：TTL for List Results](https://github.com/modelcontextprotocol/modelcontextprotocol/pull/2549)；[MCP Python SDK：Caching hints](https://py.sdk.modelcontextprotocol.io/client/caching/)

缓存提示与变更通知可以同时使用。若 Server 声明支持 `listChanged`，Client 还可以主动打开 `subscriptions/listen` 并选择接收的变更类型；列表发生变化时，Server 在该订阅流上发送通知。这样 Client 既可用 `ttlMs` 判断旧列表何时需要重新获取，也可在订阅期间及时获知变化。[MCP `2026-07-28` 发布说明](https://blog.modelcontextprotocol.io/posts/2026-07-28/)；[SEP-2549：TTL for List Results](https://github.com/modelcontextprotocol/modelcontextprotocol/pull/2549)

下面用一个本地术语表把三类注册放在同一 Server 中。Tool 按词条查询；Resource 返回可读目录；Prompt 将用户提供的术语放进一条解释请求。实际工作仍由各自 callback 完成，MCP 不会替代码决定词条的含义。

先创建 ESM 项目并安装 Node.js 20 或更新版本所需依赖：

```sh
mkdir glossary-mcp && cd glossary-mcp
npm init -y
npm pkg set type=module
npm install @modelcontextprotocol/server zod tsx
mkdir -p src
```

将以下代码保存为 `src/index.ts`：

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

function createServer(): McpServer {
  const server = new McpServer({ name: 'glossary', version: '1.0.0' });

  server.registerTool(
    'lookup-entry',
    {
      description: 'Look up one term in the local glossary.',
      inputSchema: z.object({ term: z.string().min(1).describe('The term to look up.') })
    },
    async ({ term }) => {
      const key = term.toLowerCase();
      const entry = Object.hasOwn(entries, key) ? entries[key] : undefined;
      if (!entry) {
        return { content: [{ type: 'text', text: `No glossary entry for "${term}".` }], isError: true };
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
      description: 'Create a request to explain a glossary term to a beginner.',
      argsSchema: z.object({ term: z.string().describe('The term to explain.') })
    },
    ({ term }) => ({
      messages: [{
        role: 'user' as const,
        content: { type: 'text' as const, text: `Explain the term "${term}" to a beginner.` }
      }]
    })
  );

  return server;
}

void serveStdio(createServer);
console.error('glossary MCP server is ready on stdio');
```

查询先将术语转换成小写，再只接受词条表自身列出的键；这样 `constructor` 等继承属性不会被误认成词条。命中时返回标题和摘要，未命中时则返回带 `isError` 的工具结果。[ECMAScript `Object.hasOwn`](https://tc39.es/ecma262/2026/multipage/fundamental-objects.html#sec-object.hasown)

此实现沿用官方 SDK v2 的 `registerTool`、`registerResource`、`registerPrompt` 和 `serveStdio` API。运行命令是 `npx tsx src/index.ts`。通过 Inspector 或兼容 Client 检查时，预期能发现 `lookup-entry`、`book://glossary/index` 和 `explain-term`；对 `mcp` 调用 Tool 会返回标题与摘要，读取 Resource 会返回完整目录，获取 Prompt 会得到带术语参数的 user message。SDK 的 Zod schema 会生成并校验工具输入；SDK 的注册函数与 callback 返回形状见[官方首个 Server 教程](https://ts.sdk.modelcontextprotocol.io/v2/get-started/first-server.html)、[Resources 教程](https://ts.sdk.modelcontextprotocol.io/v2/servers/resources)和[Prompts 教程](https://ts.sdk.modelcontextprotocol.io/v2/servers/prompts)。

代码状态：**待验证**。安装命令和 Server 启动流程已在 Node.js 20.20.2 环境执行；Tool、Resource 与 Prompt 的发现及调用/读取结果尚未完成逐项核验。示例依赖 Node.js 20+、ESM、`@modelcontextprotocol/server`、`zod` 与 `tsx`；stdout 专供协议消息，普通日志写入 stderr。该例只有本地合成数据，展示 API 形态，不包含远端 API、身份认证或真实业务授权。

## 19.3 Tool 输入、结果内容与协议错误

Tool 的 `inputSchema` 是 Client 发现工具时看到的输入合同；在 MCP wire 上它是 JSON Schema。上述 SDK 接受 Zod schema，由 SDK 生成线上 schema，并在调用 handler 前校验参数结构。这能挡住缺字段、类型不符等输入，但不能证明参数在业务上有效，也不能代替当前用户的访问检查。比如 `term` 是字符串并且非空，仍不表示该用户一定有权查询任意词条；执行写操作时也仍要在业务服务里校验权限和副作用条件。[MCP Tools：Tool Definition](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)；[SDK v2：Build your first server](https://ts.sdk.modelcontextprotocol.io/v2/get-started/first-server.html)

成功的 Tool 调用返回 `CallToolResult`。最小结果可以是一组 `content` 块，如样例中的文本；如果 Client 与工具需要结构化数据，还可声明 `outputSchema` 并返回 `structuredContent`。返回内容应告诉调用者结果代表什么，而不只是把内部对象原样倾倒出去。Resources 返回的是 URI 关联的 `contents`，Prompts 返回的是消息列表；它们分别遵循自己的结果结构，不要把三种返回值硬套成同一个“工具结果”。

还需要分清协议调用失败与工具执行失败。找不到工具、请求结构不符合 MCP 合同等问题使用 JSON-RPC `error`；一个已识别的 `tools/call` 若在业务执行时遇到 API 错误、业务限制或可修正的输入条件，可以在正常 JSON-RPC `result` 中返回说明，并标记 `isError: true`。前者说明这条 RPC 没能按协议处理；后者说明请求已到达工具，但工具没有完成业务操作。样例中“术语不存在”属于后一种情况。MCP 规范给出了这两种错误通道；SDK 如何把具体校验失败映射到 wire，需要按所用 SDK 与协议版本核对，不能把某个 SDK 的异常包装说成全协议统一格式。[MCP Tools：Error Handling](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

## 19.4 MRTR 与需要额外输入的操作

`2026-07-28` 的多轮往返请求（Multi Round-Trip Requests，MRTR）让一次 `tools/call`、`resources/read` 或 `prompts/get` 在处理过程中请求 Client 补充输入。它延续原操作的参数和结果合同，不是在响应之外另开一个由 Server 任意发起的 JSON-RPC 请求通道。[MCP Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)

以“删除临时数据前需要确认”为例，一次交互可以按下面顺序走：

1. Client 用 JSON-RPC ID `1` 发送 `tools/call`。
2. Server 发现缺少确认，返回 `resultType: "input_required"`，并在 `inputRequests` 中附上确认请求；若后续处理还需要上下文，可以附上 `requestState`。
3. Client 按自己的产品交互收集用户答复，将其放进 `inputResponses`，再重试原来的 `tools/call`。这是一个新的 JSON-RPC 请求，必须使用新的 ID，例如 `2`。
4. Server 根据本次请求中的原参数、答复和可选状态重新处理；信息足够时返回最终工具结果，否则可以再次请求缺少的输入。

重试会重新进入处理逻辑，不能依赖原函数栈或同一进程中的临时变量保存上轮上下文。`requestState` 对 Client 是 opaque 字符串：Client 必须原样回传，不得查看或改写；Server 则须把收到的值视为不可信输入。如果它会影响授权、资源访问或业务逻辑，Server 必须验证其完整性并拒绝无效状态。`inputResponses` 也需要按预期类型和业务条件验证。MRTR 提供一次操作补充输入的往返，不自动定义长任务状态机、动作幂等规则或应用如何保存业务数据。[MCP MRTR 规范：Workflow 与 State](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)；[SDK v2：Input Required](https://ts.sdk.modelcontextprotocol.io/v2/servers/input-required)

## 19.5 传输绑定和互操作检查

传输决定 MCP 消息怎样抵达 Server、响应如何回到 Client，以及如何取消或结束连接。它不改变 Tool、Resource 或 Prompt 的名称、参数和领域含义。当前两种常见绑定在进程与消息承载上不同：

| 绑定 | 启动与消息承载 | 日志、响应和取消的要点 |
| --- | --- | --- |
| stdio | Client 启动 Server 子进程；JSON-RPC 消息逐行经 stdin/stdout 双向传送 | stdout 只能写协议消息，普通日志写 stderr；Client 用 `notifications/cancelled` 取消处理中请求，关闭输入流可结束子进程 |
| Streamable HTTP | Server 暴露一个接收 POST 的 MCP endpoint；每条请求使用独立 POST，响应是一个 JSON 对象或该请求自己的 SSE 流 | 每个请求按 HTTP 携带版本等元数据；请求正在 SSE 流响应时，关闭该流可取消工作。`2026-07-28` 移除了旧式 GET stream endpoint 和协议级 session |

因此，同一个能力合同要在目标传输上逐项确认。stdio 检查时确认 Client 能启动子进程、stdout 没有调试文本、discover/list 与调用往返正常；HTTP 检查时确认 endpoint、请求头与版本一致，JSON/SSE 响应都能被目标 Client 处理，并确认流关闭时的取消行为符合当前 revision。stdio 与 Streamable HTTP 的准确 framing、元数据和取消规则见[stdio 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)及[Streamable HTTP 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)。

开发期可用官方 [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector) 连接本地或远端 Server，先查看能力列表，再分别对 Tool 执行、Resource 读取和 Prompt 获取发出请求。还要在目标 Client 与目标协议版本上核对同一组操作，因为 Inspector 的成功只说明它与当前服务的一次交互可用，不是对所有 Host 的兼容认证，也不代替业务授权或结果正确性检查。本章示例已完成进程启动检查，但尚未完成上述协议操作的逐项核验。
