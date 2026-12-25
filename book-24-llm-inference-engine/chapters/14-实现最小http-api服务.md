# 第 14 章：实现最小 HTTP API 服务

前面几章把推理链路放在进程内部：程序创建 `RequestState`，交给 MiniEngine，模型逐步生成 token。HTTP 服务要解决的是另一件事：把网络上的 JSON 请求安全地接进这条链路，再把结果送回客户端。

先把一次请求从头到尾记住：

```text
客户端发 POST
  -> API 解析并校验请求
  -> API 把请求交给 engine 所有者线程
  -> engine 排队、调度并生成
  -> API 等完整结果，或把文本增量编码成 SSE
  -> 完成、失败、超时或断连都进入请求清理路径
```

本章用 `/generate` 讲清这条边界。读完后，你应能沿着一个 request ID 讲出请求在哪个队列里、哪个线程可以改它、客户端断开后如何通知 engine，以及过载时为什么要尽早拒绝。

## 14.0 本讲范围与资料

本章接第十二章的 `RequestState`、`MiniEngine.submit()` 和 `MiniEngine.step()`，也接第十三章的 `StreamingEvent`、每请求输出队列和 `cancel_requested`。HTTP 层只适配这些对象，不替代它们。

本章会搭出一个单进程教学服务的结构，覆盖请求字段校验、上下文检查、有限准入、engine 后台循环、非流式等待、SSE 输出、取消和错误处理。它不包含鉴权、租户计费、多机调度、TLS、模型加载器或完整 OpenAI-compatible 协议。

资料核对口径：

1. FastAPI 使用 Pydantic 模型声明 JSON request body，并据此解析、校验和生成 OpenAPI schema。
2. Starlette 的 `StreamingResponse` 能从同步或异步迭代器逐段发送响应；`Request.is_disconnected()` 可用于需要主动检查连接状态的请求处理。
3. Python 的 `queue.Queue` 可在线程之间同步传递任务；`asyncio.Queue` 只适合事件循环内使用，不能直接当作跨线程队列。
4. HTTP 状态码的选择要表达具体问题：临时服务过载可用 503；429 更适合表达请求方触发速率限制。
5. OpenAI Responses API 的流式事件有各自的语义类型。这是具体产品接口的契约，不是 SSE 标准规定的 LLM 事件格式。

参考资料：

- [FastAPI Request Body](https://fastapi.tiangolo.com/tutorial/body/)
- [FastAPI Body Fields](https://fastapi.tiangolo.com/tutorial/body-fields/)
- [Starlette Responses：StreamingResponse](https://www.starlette.io/responses/#streamingresponse)
- [Starlette Requests：检查客户端断连](https://www.starlette.io/requests/)
- [Python `queue`](https://docs.python.org/3/library/queue.html) 与 [Python `asyncio.Queue`](https://docs.python.org/3/library/asyncio-queue.html)
- [RFC 9110：503 Service Unavailable](https://www.rfc-editor.org/rfc/rfc9110.html#name-503-service-unavailable)；[RFC 6585：429 Too Many Requests](https://www.rfc-editor.org/rfc/rfc6585.html#section-4)
- [OpenAI Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)

本章代码是教学接口骨架，按章节接口做静态编写，没有连接 FastAPI、模型或代理实际运行。框架和 tokenizer 的具体版本仍需在目标项目中核对。

## 14.1 HTTP API 在架构中的位置

把接口按职责拆开看：

```text
Client
  -> FastAPI handler：解析、校验、准入、组织响应
  -> EngineBridge：把 Submission 放进线程安全入口
  -> engine owner thread：MiniEngine.submit / step
  -> ModelWrapper 与 RequestState
  -> completion Future 或每请求 StreamingEvent 队列
  -> FastAPI handler：JSON response 或 SSE response
```

API handler 不应直接调用 `model.forward()`，也不应自己循环调用 `engine.step()`。如果每个客户端请求都直接推进一次 engine，两个请求可能同时操作模型、调度器或 KV cache，engine 就失去了唯一的状态所有者。

教学服务采用一个简单约定：只有后台 engine 线程能调用 `MiniEngine.submit()`、`MiniEngine.step()`，也只有它能推进生成状态和清理 cache。API 可以创建请求初始对象、发送取消信号，并读取线程安全的 Future 或事件队列。API 线程不直接改 `finished`、decode group 或 cache 行。

这条边界也解释了为什么同一套 engine 可以接不同入口：HTTP handler、内部 RPC 或命令行适配器可以不同，但都应把请求交给同一个受控的 engine 接口。

## 14.2 最小 HTTP 接口契约

先约定一个教学接口：

```text
POST /generate
Content-Type: application/json
```

请求示例：

```json
{
  "prompt": "解释一次 HTTP 请求如何进入推理服务",
  "max_new_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "stream": false
}
```

非流式响应可以返回：

```json
{
  "request_id": "req-7f2a",
  "text": "请求先经过 API 校验……",
  "finish_reason": "length",
  "usage": {
    "prompt_tokens": 18,
    "completion_tokens": 128
  }
}
```

`usage` 应由服务实际数过的 token 得出，不能用字符数估算后冒充 token 数。流式模式复用同一个 `/generate`，但响应体改为 SSE 事件；事件名、字段名、序号和终止方式都属于本服务的 API 契约。

请求在不同阶段失败，客户端应能区分：

| 情况 | 常见处理方式 | 说明 |
| --- | --- | --- |
| JSON、字段或上下文不合法 | 4xx，例如 FastAPI 默认的 422 | 请求在进入 engine 前被拒绝 |
| 请求体超过入口限制 | 413 | 通常由网关或请求体限制中间件拦截 |
| 当前服务暂时没有准入容量 | 503 | 可在确实知道预计等待时间时附 `Retry-After` |
| 用户或租户触发速率配额 | 429 | 表达 rate limit，不等同于全局 engine 故障 |
| engine 处理期间超出 API 等待期限 | 504 或业务定义的超时错误 | API 发取消信号；超时响应本身不会中断 GPU kernel |
| 流已经开始后 engine 报错 | SSE `error` 事件后结束 | 响应头已发出，不能再换成 JSON 500 |

RFC 9110 将 503 用于临时过载或维护；RFC 6585 将 429 定义为请求方在一段时间内发出过多请求。具体服务仍要把状态码和重试策略写进自己的契约。

## 14.3 API 层应该校验什么

把校验放在提交 engine 之前，是为了让明显无效的请求不要占用排队和 GPU 资源。最小服务至少检查下面四类。

**第一类：JSON 和字段。** `prompt` 必须是非空字符串；`max_new_tokens`、`temperature`、`top_p` 和 `top_k` 必须是 API 支持的类型和值。Pydantic 的字段约束可以承担一部分工作。

**第二类：请求体字节数。** 字段的 `max_length` 限制的是字段值，不等于限制整个 HTTP body 的字节数。请求通常先被框架读入并解析，再交给 Pydantic 校验；大 body 限制应放在网关、ASGI 中间件或其他能在读取阶段生效的位置。

**第三类：token 和上下文。** 对 `prompt` 使用当前模型对应的 tokenizer 得到 `prompt_ids`，再检查 prompt 上限和模型上下文限制。上下文规则通常要把输入 token 与允许生成的 token 一起算；模型的特殊 token、chat template 和位置编码配置也会影响真实口径。

**第四类：服务是否还接收新请求。** engine 不健康或服务已经停止接收时，应在入队前拒绝。不要让请求先进队列，等到 handler 等超时后才发现后台线程早已退出。

不要只靠 `RequestState` 构造函数做这些检查。请求对象构造成功不代表 HTTP 契约、请求体大小和当前服务容量都满足要求。

## 14.4 FastAPI 最小骨架

先声明 HTTP 接受的字段。数值边界是本服务的配置选择，代码中的上限不是行业标准；实际值要根据模型上下文、业务策略和 engine 能力配置。

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=128, ge=0, le=4096)
    temperature: float = Field(default=0.7, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)
    stream: bool = False


class GenerateResponse(BaseModel):
    request_id: str
    text: str
    finish_reason: str
    usage: dict[str, int]
```

FastAPI 会把 Pydantic 模型参数识别为 request body，并进行 JSON 解析和字段校验。它不知道模型的真实上下文长度、采样实现支持哪些组合，也不会替你限制整个网络 body 的字节数；这些仍由服务自己的校验和入口配置负责。

处理请求时，API 大致按这个顺序做事：

1. 框架解析 JSON 并完成字段校验。
2. 检查服务是否健康、body 字节限制是否已经在入口执行。
3. 用 tokenizer 把 prompt 转成 `prompt_ids`，检查模型上下文和 token 上限。
4. 创建 `RequestState`，设置逐请求的 `SamplingParams` 和取消信号。
5. 通过 EngineBridge 做有限准入；成功后才返回 JSON 等待结果或开始 SSE 响应。

这个顺序让协议错误和容量不足尽量在生成开始前返回，API handler 自身不执行模型推理。

## 14.5 engine 后台循环

第十二章的 `MiniEngine` 是同步对象：调用者反复执行 `step()`。HTTP handler 不应该各自调用它，所以教学服务加一个 engine 所有者线程，并用线程安全队列接收提交。

```python
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Queue
from threading import BoundedSemaphore, Lock


@dataclass
class Submission:
    request: object
    completion: Future


class Overloaded(Exception):
    pass


class EngineUnavailable(Exception):
    pass


class EngineBridge:
    def __init__(self, max_admitted_requests):
        # 一个名额从 API 接受请求开始，直到 engine 完成或失败才释放。
        self.admission = BoundedSemaphore(max_admitted_requests)
        self.inbox = Queue()
        self.ready = True
        self.lock = Lock()

    def submit(self, request):
        with self.lock:
            if not self.ready:
                raise EngineUnavailable()
            if not self.admission.acquire(blocking=False):
                raise Overloaded()

            completion = Future()
            completion.add_done_callback(lambda _: self.admission.release())
            try:
                self.inbox.put_nowait(Submission(request, completion))
            except Exception:
                completion.set_exception(Overloaded("submission failed"))
                raise
            return completion

    def fail_queued(self):
        # 与 submit 共用锁，避免 worker 出错时新请求刚好留在 drain 之后。
        with self.lock:
            self.ready = False
            while True:
                try:
                    pending = self.inbox.get_nowait()
                except Empty:
                    return
                if not pending.completion.done():
                    pending.completion.set_exception(EngineUnavailable())
```

这里用 admission semaphore 计算“已经接收但还没有终态”的请求数，而不是只看 inbox 的长度。后台线程很快把 inbox 内容移到 engine waiting queue 时，单看 inbox 可能已经空了，但 GPU 前面仍然排着许多请求。名额一直保留到 Future 完成，才能限制整个服务里未完成的工作量。

后台线程的流程如下。省略了优雅停机、健康检查锁和日志；运行时错误会让这个教学 worker 进入不健康状态，不能静默吞掉后继续收请求。

```python
from queue import Empty


def engine_loop(engine, bridge):
    completions = {}

    def accept(submission):
        request = submission.request
        future = submission.completion
        try:
            engine.submit(request)
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
            return
        completions[request.request_id] = future

    def drain_inbox():
        while True:
            try:
                submission = bridge.inbox.get_nowait()
            except Empty:
                return
            accept(submission)

    while bridge.ready:
        # 没有活动请求时阻塞等新任务，避免空闲时不断空转。
        if not engine.inflight and not engine.pending_completed:
            try:
                accept(bridge.inbox.get(timeout=0.1))
            except Empty:
                continue

        # 活跃请求生成期间仍要接收新任务，但 MiniEngine 只有本线程访问。
        drain_inbox()

        try:
            finished_requests = engine.step()
        except Exception as exc:
            for future in completions.values():
                if not future.done():
                    future.set_exception(exc)
            bridge.fail_queued()
            return

        for request in finished_requests:
            future = completions.pop(request.request_id)
            snapshot = {
                "request_id": request.request_id,
                "prompt_token_count": len(request.prompt_ids),
                "output_ids": tuple(request.output_ids),
                "finish_reason": request.finish_reason,
            }
            if not future.done():
                future.set_result(snapshot)
```

后台循环里只有 engine owner 调用 `engine.submit()` 和 `engine.step()`。完成时把需要给 API 的值复制成结果快照，再完成 Future；API 拿到 Future 后读取快照，不再跟着修改中的 `RequestState` 读字段。

这个循环只负责 engine 的请求提交和完成通知，不负责创造文本 delta。流式请求的增量仍由第十三章定义的路径产生：prefill 首 token 和每轮 decode 都在追加 token 后调用 `TextStreamer.push_tokens()`；请求终止时按第十三章的顺序调用 `finish()`。Future 表示整个请求已经结束，内部事件队列则承载生成期间的文本；两者都要有，API 才能处理慢队列或终止事件未能入队的情况。

这仍是单进程的教学结构。生产服务还要处理线程退出、GPU worker 恢复、关闭时的未完成请求，以及 engine 故障后如何让 readiness 变为失败。若 `step()` 发生异常，不能只让 HTTP handler 永远等着；服务要完成或失败所有关联 Future，并停止接收新任务。

## 14.6 等待非流式结果

API 创建请求时，先对 prompt 做 tokenization，再构造第十二章定义的 `RequestState`。下面的 helper 省略了模型配置读取，说明对象如何接上 bridge：

```python
import asyncio
import uuid
from threading import Event


async def prepare_request(req, tokenizer, bridge, context_limit):
    # tokenizer.encode 的实际参数按项目包装器调整。
    prompt_ids = await asyncio.to_thread(tokenizer.encode, req.prompt)
    if not prompt_ids:
        raise ValueError("prompt 编码后不能为空")
    if len(prompt_ids) + req.max_new_tokens > context_limit:
        raise ValueError("prompt 与 max_new_tokens 超过模型上下文限制")

    params = SamplingParams(
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
    )
    state = RequestState(
        request_id=str(uuid.uuid4()),
        prompt_ids=prompt_ids,
        max_new_tokens=req.max_new_tokens,
        sampling_params=params,
    )
    if req.stream:
        attach_stream(state)  # 第十三章的辅助函数：创建有界 stream_queue 与取消 Event
    else:
        state.cancel_requested = Event()
    completion = bridge.submit(state)
    return state, completion
```

这里的 tokenization 在 event loop 之外执行，避免普通同步函数长时间占住处理网络事件的线程。具体 tokenizer 是否允许多个线程并发调用要单独确认；若不允许，应给 tokenizer 串行化访问或配置独立实例。第十三章的 streamer 也会使用 tokenizer 做增量解码，不能未经核对就假定共享实例可并发。

非流式 handler 可以等待 Future，但不能直接在 `async def` 里调用 `future.result()`，那会阻塞 event loop。通过 `asyncio.wrap_future()` 把线程侧 Future 接到 asyncio；`shield()` 确保 HTTP 等待超时不会把底层 Future 取消掉：

```python
from asyncio import TimeoutError as AsyncTimeoutError
from fastapi import HTTPException


async def wait_for_json_result(state, completion, tokenizer):
    try:
        result = await asyncio.wait_for(
            asyncio.shield(asyncio.wrap_future(completion)),
            timeout=60,
        )
    except AsyncTimeoutError:
        state.cancel_requested.set()
        raise HTTPException(status_code=504, detail="generation timed out")
    except Exception:
        # 记录 request_id 和服务端异常；不要把内部堆栈直接返回客户端。
        raise HTTPException(status_code=500, detail="generation failed")

    output_ids = list(result["output_ids"])
    text = await asyncio.to_thread(
        tokenizer.decode,
        output_ids,
        skip_special_tokens=True,
    )
    return GenerateResponse(
        request_id=result["request_id"],
        text=text,
        finish_reason=result["finish_reason"],
        usage={
            "prompt_tokens": result["prompt_token_count"],
            "completion_tokens": len(output_ids),
        },
    )
```

HTTP 等待超时后，handler 只设置 `cancel_requested`，engine 在自己的调度边界处理取消。当前已经提交到 GPU 的一次 forward 通常不能由这个 Python 事件撤销；因此 504 已经返回时，engine 可能还需要一小段时间才停下并清理资源。admission 名额要等 Future 真正完成后才释放。

若流式和非流式共用同一路由，应在 handler 中先完成相同的校验与准入，再根据 `req.stream` 返回 JSON 或 `StreamingResponse`。为了让两种模式都容易跟踪，二者最好复用相同的 request ID、错误字段和 finish reason 语义。

## 14.7 SSE 流式响应

SSE 是 HTTP 响应体的一种文本格式。每个事件可以有 `event:` 和 `data:` 行，空行表示一个事件结束；SSE 定义传输格式，不替服务决定 delta、finish 或 usage 的业务含义。

```python
import json


def sse_format(event_name, data):
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event_name}\ndata: {payload}\n\n"
```

用异步生成器从第十三章的 `Queue` 中取事件。`get_nowait()` 不会卡住 event loop；队列暂时没有事件时，让出控制权，后续继续查看事件或完成 Future。

```python
import asyncio
from queue import Empty


async def stream_events(state, completion):
    terminal_sent = False
    try:
        while True:
            try:
                event = state.stream_queue.get_nowait()
            except Empty:
                if completion.done():
                    try:
                        result = completion.result()
                    except Exception:
                        terminal_sent = True
                        yield sse_format("error", {
                            "request_id": state.request_id,
                            "code": "engine_error",
                            "message": "generation failed",
                        })
                    else:
                        # 队列已满或终止事件未入队时，用 Future 结果收敛终态。
                        terminal_sent = True
                        yield sse_format("finish", {
                            "request_id": result["request_id"],
                            "finish_reason": result["finish_reason"],
                        })
                    return

                await asyncio.sleep(0.02)
                continue

            if event.event_type == "delta":
                yield sse_format("delta", {
                    "request_id": event.request_id,
                    "sequence": event.sequence,
                    "delta": event.text,
                })
            elif event.event_type == "finish":
                terminal_sent = True
                yield sse_format("finish", {
                    "request_id": event.request_id,
                    "finish_reason": event.finish_reason,
                })
                return
            elif event.event_type == "error":
                terminal_sent = True
                yield sse_format("error", {
                    "request_id": event.request_id,
                    "code": "engine_error",
                    "message": "generation failed",
                })
                return
    finally:
        if not terminal_sent and not completion.done():
            # 连接关闭或响应迭代被取消：只通知 engine，不直接改它拥有的状态。
            state.cancel_requested.set()
```

`StreamingResponse` 负责把生成器产出的文本逐段写入 HTTP response：

```python
from fastapi.responses import StreamingResponse


@app.post("/generate")
async def generate(req: GenerateRequest):
    try:
        state, completion = await prepare_request(
            req, tokenizer, bridge, context_limit=MODEL_CONTEXT_LIMIT
        )
    except Overloaded:
        raise HTTPException(status_code=503, detail="engine is busy")
    except EngineUnavailable:
        raise HTTPException(status_code=503, detail="engine is unavailable")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if not req.stream:
        return await wait_for_json_result(state, completion, tokenizer)

    return StreamingResponse(
        stream_events(state, completion),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
```

这个精简示例假设响应生成器被框架在客户端断连时关闭或取消；`finally` 因而可以发送取消信号。ASGI 服务器和 Starlette 版本会影响断连被观察到的具体时点，部署时要用目标组合验证。若应用自己监听 `Request.is_disconnected()`，还要避免和框架内部对同一个 ASGI `receive` 通道的监听互相竞争。

流式响应一旦开始，HTTP 状态码和响应头就已经发给客户端。后续 engine 错误要通过 SSE `error` 事件表达，不能再改成 JSON 500。若队列满导致 finish event 没能入队，代码从 Future 结果补发终止事件；这也说明 API 不能假设每个内部事件都一定成功写入有界队列。

SSE 只是服务端到客户端的响应格式。浏览器原生 `EventSource` 主要用于 GET；如果生成接口使用 POST JSON，客户端通常需要使用支持读取流式响应体的 fetch 客户端，或另行设计适合 EventSource 的接口入口。

## 14.8 请求取消如何传回 engine

沿着断连路径看一次：

```text
客户端断开
  -> HTTP 框架关闭或取消流式响应迭代器
  -> stream_events 的 finally 设置 cancel_requested
  -> engine 在自己的调度边界看到取消信号
  -> engine 停止后续采样、更新请求状态并清理可释放资源
  -> completion Future 完成，准入名额释放
```

API 只发信号，不直接从 `RequestQueue` 或 `DecodeGroup` 删除一行，也不直接释放 KV cache。第十三章解释了为什么固定 cache group 中的行号、mask 和 cache 映射必须由 engine 一起维护。

engine 需要把取消做成幂等操作：同一个请求可能同时收到客户端断连和 API timeout；重复设置取消信号不应造成重复释放。等待队列中的请求要从等待状态收敛到终态；正在执行的请求则在安全的调度边界停止后续生成。当前已经开始的 GPU forward 可能会先结束，然后 engine 才能处理取消。

这条路径依赖第十三章的取消检查和清理逻辑。若只有 API `finally` 而 engine 从不检查 `cancel_requested`，服务只是关掉了网络响应，模型仍继续生成并占用资源。

## 14.9 API 层和 sampling params

HTTP 字段是协议输入，`SamplingParams` 是 engine 要使用的逐请求配置。API 完成范围校验后，把值放入当前 `RequestState`：

```python
params = SamplingParams(
    temperature=req.temperature,
    top_p=req.top_p,
    top_k=req.top_k,
)

state = RequestState(
    request_id=request_id,
    prompt_ids=prompt_ids,
    max_new_tokens=req.max_new_tokens,
    sampling_params=params,
)
```

不要为每个请求修改一个所有请求共用的 sampler 配置对象。假设请求 A 的温度是 0.2，请求 B 的温度是 1.0；如果 handler 改写共享配置但 engine 还没采样 A，A 就可能意外使用 B 的参数。

API 还要拒绝 engine 不支持或实现语义不同的字段。字段名看起来相同，不代表 top-k 的边界、stop 条件、seed 或默认值在不同服务里完全相同。对外契约应说明哪些字段被接受、如何校验，以及未支持字段是报错还是忽略。

## 14.10 API 层的并发风险

本章把对象所有权说清楚，比在每个地方加锁更重要：

| 对象或状态 | 建议的唯一写入者 | API 可做的事 |
| --- | --- | --- |
| `MiniEngine`、waiting queue、decode group、KV cache | engine owner thread | 通过 bridge 提交请求 |
| `RequestState` 的生成状态和输出 token | engine owner thread | 初始化后不直接改；只设置线程安全的取消 Event |
| `StreamingEvent` 队列 | engine 写、API 读 | 通过 `queue.Queue` 交换事件 |
| 请求 completion Future | engine 完成；API 等待 | 等待或查询是否完成 |
| HTTP response 和 SSE 编码 | API handler | 依据不可变结果和事件形成响应 |

`queue.Queue` 用于跨线程传递提交和事件。Python 的 `asyncio.Queue` 面向同一个事件循环，不能直接拿来让 engine 线程 `put()`、API 协程 `get()`。如果改用 asyncio 队列，需要从 engine 线程通过事件循环提供的线程安全调度方式把写入送回 loop。

也不要在 `async def` 中调用可能阻塞的普通 `Queue.get()` 或 `Future.result()`。它们会卡住 event loop 上其他请求。这里的异步生成器使用 `get_nowait()` 后短暂 `await`；非流式等待用 `asyncio.wrap_future()`。

单进程 bridge 还有一个部署边界：进程内的队列和 Future 不会自动跨进程共享。若 Web 服务启动多个 worker process，每个进程各自的内存状态都不同；若每个 worker 都初始化模型，也可能在同一设备上重复占用资源。生产部署要明确 worker 数、模型实例和 engine 进程之间是一对一还是通过外部消息层连接，不能以为进程内的 `Queue` 能把请求送到另一个 worker。

## 14.11 队列满了怎么办

接收请求后，客户端通常会等待首 token。若 waiting queue 不断增长，新请求会先等更久；继续接受并不会让模型处理得更快，只会让更多用户一起变慢。

EngineBridge 的 admission semaphore 给所有未完成请求设置总量上限。若没有名额，服务应在建立长时间等待或 SSE 响应之前拒绝请求。对全局临时容量不足可以返回 503；若是某个用户超出自己的速率配额，则用 429 更容易让客户端理解。队列容量没有统一行业数字，应结合 prompt 长度、输出上限、cache 空间和延迟目标做配置。

单看“队列里有几条请求”也不够。一个 100-token prompt 和一个很长的 prompt 给 prefill 与 cache 带来的工作不同；运维还应观察等待时间、请求 token 数、活跃请求、拒绝率、首 token 延迟分布和取消后的清理时间。若业务需要，可以再增加 token budget、租户配额或按优先级的准入。

并发实现不要用下面这种先查后放的写法：

```python
if waiting_queue.qsize() < MAX_QUEUE_SIZE:
    waiting_queue.put(request)
```

另一个 handler 可能在两行之间也看到“还有空位”，于是两边都放行。应该使用带容量的原子准入方式，例如本章的 semaphore，或在同一把锁内完成检查和入队。真正容量边界应覆盖 inbox、engine waiting、running 以及尚未结束的请求。

## 14.12 OpenAI-compatible API 的差异

本章的 `/generate` 只接受一段 prompt 和少数采样参数。兼容某个 OpenAI API，需要实现那个 API 的完整请求和响应契约，不是把路由改成 `/v1` 或把字段名改成 `messages` 就结束。

常见差异包括：

- 输入可能是带角色的 `messages`，服务还要应用指定的 chat template。
- Responses 和 Chat Completions 的响应结构与流式事件结构不同。
- 工具调用、JSON 输出、拒绝标记、多个 choice、logprobs、seed 和 stop 参数需要各自的语义。
- usage、finish reason、错误 body、模型别名、版本兼容和取消行为都是客户端可观察的契约。

OpenAI 当前 Responses 文档使用类型化的语义事件，例如文本增量和 response 完成；Chat Completions 则采用 chunk/delta 形式。它们都可以通过流式传输交付，但客户端不能只因为底层用了 SSE 就共用同一套解析器。

工程上通常将 API schema 与 engine request 分开：协议适配器负责把指定版本的 HTTP 字段转换成内部请求，再把内部事件映射回协议响应。这样能减少 engine 被某个对外 API 字段污染，也能按接口版本单独维护兼容行为。

## 14.13 最小服务文件结构

练习仓库可以先把代码放在少量文件里，但职责要能分清：

```text
mini_engine/
  request.py       RequestState、SamplingParams、StreamingEvent
  engine.py        MiniEngine、Scheduler、RequestQueue
  bridge.py        有界准入、Submission、Future
  runner.py        engine 所有者线程与失败收敛
  api_schema.py    HTTP 请求和响应模型
  api.py           FastAPI handler、JSON 与 SSE 编码
  tokenizer.py     TokenizerWrapper
```

拆文件的目的，是让人能回答“谁拥有这个状态、谁可以修改它、跨线程怎样传递”，不是为了文件数量多。小练习完全可以先用一个 `server.py`，但要把 HTTP、bridge 和 engine 三种责任分成清楚的函数或类。

## 14.14 常见误区

**误区一：handler 里直接调用模型，就已经是 serving engine。** 这只能说明 Web 接口能触发一次生成，还没有说明请求排队、调度、并发所有权、准入和取消如何工作。

**误区二：用 `time.sleep()` 等结果。** 在同步线程里 sleep 会占住该线程；在 `async def` 里调用它还会阻塞 event loop。等待要使用对应运行环境的异步等待机制。

**误区三：HTTP 超时就把 `request.finished = True`。** 这会让 API 和 engine 同时改状态，甚至在 cache 仍被使用时提前宣称请求结束。正确路径是发取消信号，由 engine 在安全边界更新状态和释放资源。

**误区四：断开 HTTP 连接就等于停止推理。** 网络连接和 GPU 工作是两套状态；必须确认取消已经到达 engine 并被处理。

**误区五：有界输出队列一定能阻止慢客户端占内存。** 还要保证生产者不会阻塞 engine 调度，队列满时有明确策略，并且终态不依赖一个已经塞满的队列才能被观察到。

**误区六：只检查 waiting queue 的长度就完成过载保护。** 请求可能已经离开 API inbox，却仍在 engine waiting 或 running。准入要覆盖尚未完成的工作，并考虑 token 和 cache 成本。

**误区七：多开几个 Web worker 就自然提高吞吐。** 进程内状态不共享；如果每个进程初始化一份模型，设备资源可能被重复占用。要先决定 API worker 与 engine 实例的部署关系。

**误区八：SSE 格式相同就代表 API 兼容。** SSE 只规定事件流如何编码，事件名、JSON 字段、usage 和终止语义仍由具体 API 定义。

## 14.15 面试追问

**问：HTTP API 和 serving engine 怎样解耦？**

答题顺序：API 解析与校验协议字段；bridge 做有限准入并交付 `RequestState`；engine owner 独占调度和模型状态；API 通过 Future 等完成结果，或从事件队列读增量。再补充这个边界怎样支持不同协议适配器。

**问：非流式 `/generate` 从请求到响应经过哪些步骤？**

答题顺序：body 解析、字段和大小校验、tokenize 与上下文校验、创建逐请求采样参数、admission、后台 engine 调度、完成 Future、解码输出和返回 usage。最后说清楚等待超时会请求取消，但不一定能中断正在执行的 GPU forward。

**问：流式接口如何把 token delta 返回客户端？**

答题顺序：engine 生成 token；第十三章 streamer 把新形成的文本放入每请求有界队列；API 将内部事件编码成 SSE；框架逐段写 response。再说明 SSE 只定义传输格式，`delta`、`finish` 和 `error` 是本服务的应用契约。

**问：客户端断开后谁释放 KV cache？**

答题顺序：HTTP/响应迭代观察到取消；API 设置线程安全的取消事件；engine 在调度边界处理等待或运行请求；由 engine 更新终态并释放自己拥有的 cache。补充正在进行的 GPU forward 可能要先返回。

**问：怎么避免过载时 TTFT 越来越差？**

答题顺序：在进入长队列前做准入；限制所有未完成请求而不只看 inbox；结合 token、cache 和延迟目标配置容量；监控排队时间与拒绝率；客户端能识别并按策略重试。

**问：为什么不能把 engine 直接放进每个 FastAPI worker？**

答题顺序：进程之间不共享 Python 对象；多个进程会有各自的队列和状态；若都加载模型还会争抢设备资源。说明会采用单 engine owner、进程间通信或明确的一对一部署映射。

## 14.16 小练习

1. 给 `/generate` 增加 `max_prompt_tokens` 校验。说明这个限制和 HTTP body 字节数限制分别在哪一层执行。
2. 给 EngineBridge 画出一个 admission 名额从 acquire 到 release 的状态路径，并标出队列满、请求完成、engine 异常和客户端超时四种情况。
3. 为非流式 handler 写出 Future 等待和超时处理。超时后只能发送取消信号；指出 engine 在什么时候执行清理。
4. 将一个 `StreamingEvent` 转成 SSE 文本，再写出客户端侧怎样区分 delta、finish 和 error。
5. 假设 API 的 SSE 队列满了，说明如何保证 engine 不因慢客户端停住，以及 API 怎样在事件队列无法写入终止事件时结束响应。
6. 画出一个断连请求的状态变化：waiting、running、cancel requested、终态和资源清理。指出 API 与 engine 各自可以修改哪些内容。
7. 假设服务返回 503 而不是 429，解释这是全局临时容量不足还是用户级速率限制，并说明客户端应如何决定是否重试。

## 14.17 本章小结

HTTP API 的工作是把外部请求校验后交给 engine，再把最终结果或事件流交还给客户端。单进程教学实现中，FastAPI handler 通过 bridge 入队；engine owner 线程独占调用 `submit()` 和 `step()`；非流式用 Future 等结果，流式用每请求事件队列传递增量。

这条边界让超时、断连和过载都能走明确路径：API 发出信号或拒绝请求，engine 负责状态变化与资源清理。它也提醒我们不要把进程内 demo 直接当成可部署系统；body 限制、并发模型、worker 数、故障恢复和协议兼容都要结合目标环境验证。

下一章会从请求到达和模型执行两侧测量推理服务，分析 TTFT、TPOT、吞吐和资源瓶颈。HTTP 层的排队时间、断连和拒绝也应纳入观察，不能只看模型 forward 的耗时。

## 本章面试题

**Q1：最小 HTTP API 服务需要哪些接口/对象？**
回答要点：健康/readiness、模型列表/信息、completions/chat/generate、请求 schema/验证/鉴权、流式/非流式、usage/错误/request ID、超时/取消/并发；HTTP 路由/序列化/tokenizer/模板→engine 请求/响应/流；文档/错误码/幂等/日志。

**Q2：请求 schema/校验/错误返回怎样设计？**
回答要点：校验 role/messages/model/max_tokens/temperature/top_p/stop/stream/tools/上下文长度/参数范围/必填/未知字段；明确 400/404/413/422/429/500/503/超时/取消错误格式/信息/request ID；错误不泄露密钥/内部栈；校验在昂贵执行前。

**Q3：HTTP 服务与推理引擎之间怎样解耦/映射？**
回答要点：API 层处理协议/鉴权/参数/模板/tokenize/流式/Schema，engine 处理队列/调度/KV/模型/采样；统一 EngineRequest/Response/事件/取消/错误/用量/模型/租户；超时/deadline/优先级/队列；背压/限流/并发/连接池；避免 API 线程阻塞生成。

**Q4：鉴权/租户/配额/限流在最小服务中怎么入门？**
回答要点：API key/身份/租户/模型权限/配额/并发/速率/请求长度/token 限制/额度；401/403/429/队列/拒绝；key/Secret 不入日志/响应；审计/request ID；教学最小可先简单 token，但接口/错误/边界清晰。

**Q5：最小服务如何处理取消/客户端断连/超时？**
回答要点：HTTP 连接/请求上下文取消传播到队列/engine/KV/生成/流/工具；超时/deadline/剩余预算；已生成/未生成/副作用/计费记录；释放连接/资源；后台任务不翼而飞；关闭服务优雅排空；测试慢/断/取消。

**Q6：最小服务如何支持非流式和流式响应？**
回答要点：非流式收集全部 token/文本/usage/结束原因返回 JSON；流式提前 flush 事件/增量/delta/心跳/结束，不能缓存全部；同一参数/校验/模型/停止/用量/错误；客户端可分别处理；HTTP 头/Content-Type/cache/代理。

**Q7：请求/响应/usage 与 OpenAI-compatible 的边界是什么？**
回答要点：兼容 OpenAI 常需 messages/模型/choices/usage/流式 delta/SSE/错误码/工具/结构化字段/header，但不同版本/模型/功能/字段/语义；最小服务可先定义自己契约，再映射/说明不支持/差异/兼容测试；不能只路径同名就当兼容。

**Q8：最小 HTTP 服务的并发/连接/队列怎么处理？**
回答要点：并发请求/线程/协程/连接池/队列/worker/背压；CPU tokenize/JSON/网络与 GPU 生成分离；批量调度；最大连接/队列/请求大小/超时；防止慢客户端/积压/内存；监控 QPS/并发/队列/延迟/错误。

**Q9：怎样测最小 HTTP API 服务？**
回答要点：单元/契约 schema/校验/错误/鉴权/限流/健康；流式/非流式/取消/断连/超时/慢客户端/并发/队列/资源；性能 TTFT/TPOT/端到端/QPS/错误/显存/成本；固定模型/版本/配置/负载；日志/trace 无敏感；失败/恢复。

**Q10：从最小服务到生产推理服务还缺什么？**
回答要点：调度/连续批/KV 管理/前缀缓存/多模型/多副本/路由/扩缩/高可用/容错/限流/配额/鉴权/审计/可观测/发布/灰度/回滚/部署/容量/成本/SLO/安全/测试/运维；最小 API 是入口，不代表生产级引擎/平台。
