# 第 13 章：实现 token streaming

在第十二章的 engine 里，请求生成期间，`RequestState.output_ids` 会逐步增长。但如果 API 只在请求全部结束后才读取它，用户看到的仍然是“先等一段时间，再一次拿到整段答案”。Streaming 要把模型已经生成的内容逐步送到输出层，同时保证文本、请求状态和结束原因没有错位。

沿一条请求看完整路径：模型采出 token ID，engine 先更新请求状态，文本解码器决定现在有哪些字符可以安全显示，再把文本增量放入该请求的事件队列。第十四章的 HTTP handler 从队列取事件，编码成 SSE 或普通响应并写给客户端。客户端断开时，取消信号则沿相反方向回到 engine。

## 13.0 本讲范围与资料

本章实现 engine 内的最小 streaming 事件接口，覆盖 token 到可显示文本的边界、每请求事件队列、结束事件、停止字符串、取消反馈、慢客户端处理和指标计时。HTTP 路由、请求体校验、完整 SSE response 生命周期留给下一章；本章先把 API 层可以消费的数据契约讲清楚。

第十二章在 prefill 采样首 token、decode 采样后续 token，并写入 `RequestState.output_ids`。本章在状态更新后连接 streamer；不改变模型 forward，也不把一次 HTTP event 强行规定为一个 token。教学代码只做静态审阅，未运行；具体 tokenizer 的增量解码行为、队列并发语义和目标 API 框架都要按实际版本复核。

资料核对了 Hugging Face Transformers 当前 Streamer 文档、WHATWG 的 SSE 标准、Python `queue` 文档和 OpenAI 当前 streaming 文档。Hugging Face 的 `TextIteratorStreamer` 将可打印文本放入队列供下游迭代；SSE 标准规定文本事件流的格式；OpenAI Responses API 则展示了带类型的语义事件。这些来源分别支持框架实例、传输格式和 API 契约示例，不代表所有系统必须使用同一种接口。[Transformers Streamer 文档](https://huggingface.co/docs/transformers/main/internal/generation_utils#streamers)；[WHATWG Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html)；[Python `queue` 文档](https://docs.python.org/3/library/queue.html)；[OpenAI Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)

## 13.1 为什么需要 streaming

非流式请求会先运行完整个生成过程，再返回整段结果。Streaming 则在首段可显示文本准备好后就开始发送，后续内容生成多少、发送多少。用户可以更早知道系统已开始响应，也可以边读边决定是否继续等待。

Streaming 改变的是内容交付时间，不会自动让模型每秒生成更多 token，也不保证缩短整条请求的完成时间。它可能让用户更早看到首段内容；若 API 层缓冲、代理不 flush、客户端不读取，实际体验仍可能像非流式。生成完成时间、首段到达时间和用户感知需要分别测量。

以聊天为例，用户提交问题后，prefill 产生第一个输出 token。Engine 更新请求状态并交给 streamer；只要有可显示文本，API 就能开始返回。之后每轮 decode 继续产生 token 和文本增量。收到最后一个增量后，客户端再收到明确的结束状态。

## 13.2 Streaming 事件间隔与队列积压

有三个容易混淆的时刻：模型采出 token 的时刻、streamer 形成文本事件的时刻、API 把事件写到连接的时刻。它们之间可能有解码、排队、序列化、调度和网络等待。一个 token 有时还不会形成可显示字符；反过来，一个文本事件也可能合并多个 token。

只有每个 event 恰好承载一个输出 token，而且事件生成后立即发送时，event 间隔才近似 token 间隔。如果 tokenizer 为了凑成完整单词或有效字符而缓存了 token，或者 API 合并了多个增量，事件间隔就不能直接当作 TPOT。

设请求 $i$ 被客户端收到的首个非空文本事件时间为 $s_{i,1}$，请求进入服务的时间为 $a_i$。客户端可见首事件延迟是：

```math
T_{\mathrm{first\ event},i} = s_{i,1} - a_i
```

两个相邻事件到达客户端的间隔是：

```math
\Delta_{i,j} = s_{i,j} - s_{i,j-1}, \qquad j \ge 2
```

如果生产者累计放入队列 $E_t^{produced}$ 个事件，消费者累计取走 $E_t^{consumed}$ 个事件，队列中的事件数可用下面的差值估算：

```math
Q_t = E_t^{\mathrm{produced}} - E_t^{\mathrm{consumed}}
```

这个数只表示事件条数，不表示实际内存大小；一个事件可能只有几个字节，也可能包含很长的文本。线上最好同时看队列字节数或最老事件等待时间。指标必须说明测量点：engine token 时间、事件入队时间、服务端写出时间与客户端收到时间不是同一个时间戳。

## 13.3 streaming 在 engine 中的位置

事件发送发生在请求状态更新之后、请求结束之前。完整数据路径可以画成：

```text
prefill 首 token / decode 新 token
       -> RequestState.append_token
       -> 增量 detokenizer
       -> stop-string 缓冲（如启用）
       -> 每请求 event queue
       -> API 输出循环
       -> SSE/HTTP 写出并 flush
       -> 客户端
            │
            └─断连/取消信号 -> API -> engine 下一调度边界
```

顺序很重要：先把新 token 记入 `RequestState`，再让 streamer 根据完整输出决定新增文本。prefill 产生的首 token 也必须经过这条路径；否则 API 层要等下一轮 decode 才看见内容，测得的首事件延迟就不再代表真实首 token 路径。

一个 stream event 表示“现在可以交付的一段内容或状态”，不要求与模型的一个 token 一一对应。Engine 产生 token；streamer 负责形成文本增量和终止事件；API 负责把事件编码成协议。让每层只处理自己拥有的状态，后面才容易区分是模型生成慢、文本没有形成增量，还是网络输出慢。

## 13.4 最小 Streamer 接口

先约定 API 层要消费的事件。文本增量、正常完成、取消和错误都需要带请求 ID；有序号可以帮助检查丢失、重复或乱序。

```python
class StreamingEvent:
    def __init__(
        self,
        request_id,
        sequence,
        event_type,
        text="",
        finish_reason=None,
        error=None,
    ):
        self.request_id = request_id
        self.sequence = sequence
        self.event_type = event_type
        self.text = text
        self.finish_reason = finish_reason
        self.error = error
```

Streamer 的最小职责是 `push_tokens(request)` 与 `finish(request, reason)`。前者检查当前完整输出并发出新形成的文本；后者在请求进入终态时发出结束原因。HTTP、WebSocket、SSE 或终端 demo 都可以消费同一种内部事件对象，再按各自协议序列化。

## 13.5 为什么不能简单 decode 单个 token

Token ID 是模型词表中的编号，不是一个必然对应完整字符的字符串。多个 token 可能共同构成一个单词；token 也可能包含前导空格、标点片段或特殊标记。对某些 tokenizer，单独解码一个 token 得到的文本与它放入上下文后的解码结果不完全相同。

因此下面这种写法不能作为通用 streamer：

```python
text = tokenizer.decode([token_id])
write_to_client(text)
```

它可能输出奇怪空格、内部 special token，或者一个尚未完整的字符片段。Hugging Face 的 `TextIteratorStreamer` 把“可打印文本”放入下游队列，而不是承诺每次模型 token 都对应一个独立的完整词或字符；其 streamer API 仍以当前 Transformers 文档和版本为准。[Transformers Streamer 文档](https://huggingface.co/docs/transformers/main/internal/generation_utils#streamers)

真实系统应使用目标 tokenizer 或框架提供的增量 detokenizer，并按它的规则处理 special tokens、字节回退和文本清理。下面的“完整输出差分”只用于建立教学基线，不替代针对 tokenizer 的验证。

## 13.6 基于完整输出的增量差分

初学者可以先采用容易核对的办法：每次用 tokenizer 解码请求当前全部输出，再与上次已经发出的文本比较，只发新增后缀。假设前一轮稳定文本是 `"The answer is"`，这一轮完整文本变为 `"The answer is 42"`，差分就是 `" 42"`。

> 代码状态：静态审阅，未运行；假设当前 tokenizer 的完整解码结果保留已提交文本前缀。

```python
class FullDecodeDiffer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.emitted_text = {}

    def push(self, request):
        current = self.tokenizer.decode(
            request.output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        previous = self.emitted_text.get(request.request_id, "")

        if not current.startswith(previous):
            raise ValueError(
                "当前 tokenizer 会改写已输出前缀；请使用其增量解码器"
            )

        delta = current[len(previous) :]
        self.emitted_text[request.request_id] = current
        return delta
```

这个实现每轮都重新解码全部历史输出。若输出长度为 $T$，累计处理的历史 token 数会随轮数增加，最坏情况下接近 $T^2$ 量级；输出越长，重复工作越明显。真实引擎通常维护 tokenizer-specific 增量状态，避免每步从头解码整段内容。

代码还检查新文本是否保留旧文本前缀。若 tokenizer 会重写已经提交的空格或标点，直接按字符串长度切片会重复发送或漏字。此时不能靠 `full_text[len(old_text):]` 硬拼，应该用该 tokenizer 的增量接口，或者缓存尚未提交、允许重新解释的尾部。

## 13.7 StreamingEvent

事件是 engine 与输出层之间的应用层契约，不是传输协议。一个 `delta` 可以包含多个 token 的文字；`finish` 说明请求为什么结束；`error` 表示生成失败。可选的 `sequence` 按每个请求递增，方便 API 层发现重复或缺失。

事件示例：

```text
StreamingEvent(request_id="r-17", sequence=1, event_type="delta", text="Hello")
StreamingEvent(request_id="r-17", sequence=2, event_type="delta", text=" world")
StreamingEvent(request_id="r-17", sequence=3, event_type="finish", finish_reason="length")
```

不要把每个 token 都包装成事件当作默认要求。如果 tokenizer 尚未形成可显示文本，就不必发空 `delta`；把几个 token 合并后一起发也可以，只要产品延迟和协议语义允许。事件粒度会影响调用开销、网络包数量和客户端更新频率。

真实 API 的事件集合通常比教学接口丰富。OpenAI Responses API 使用带类型的语义事件，例如文本增量和 response 完成；Chat Completions streaming 则在 chunk 的 `delta` 字段传增量。它们是具体 API 契约，客户端应按目标接口文档解析，不能只凭“都是 SSE”就认为事件结构相同。[OpenAI Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)

## 13.8 每个请求一个输出队列

Engine 与 API 输出循环运行在不同任务或线程时，可以给每个请求配一个 event queue。Engine 写入增量，API handler 持续取出并发送；一个客户端慢下来，不应直接卡住其他请求的 GPU 调度。

```python
from queue import Queue
from threading import Event


def attach_stream(request, max_events=64):
    if max_events <= 0:
        raise ValueError("max_events 必须大于 0，避免创建无界队列")
    request.stream_queue = Queue(maxsize=max_events)
    request.cancel_requested = Event()
    request.stream_sequence = 0
    request.stream_error = None
    request.stream_terminal_reason = None
    request.emitted_text = ""
```

`max_events` 必须大于零。Python 的 `Queue(maxsize)` 在满时会让普通 `put()` 等待；若设置为无界队列，则生产速度长期超过消费速度时，内存可能持续增长。[Python `queue` 文档](https://docs.python.org/3/library/queue.html)

实际 producer 可以用 `put_nowait()`，捕获 `queue.Full` 后执行明确策略：标记慢消费者、通知 API 结束连接并让 engine 在下一调度边界停止该请求。不要先调用 `full()` 再调用 `put()` 作为并发安全判断，队列状态可能在两步之间改变。事件队列按条数限制也不等于按字节限制，生产系统通常还需要限制每条事件和每个连接累计的缓冲字节数。

## 13.9 在 prefill 中推送首 token

第十二章 `run_prefill` 已经把首 token 追加到每个请求。把 streamer 接进来时，要在追加之后调用 `push_tokens`；如果首 token 立即触发 EOS 或长度上限，则在处理完这次文本增量后发送 finish。

```python
def publish_prefill_token(request, token_id, eos_token_id, streamer):
    request.append_token(token_id, eos_token_id)
    streamer.push_tokens(request)

    if request.finished:
        streamer.finish(request, request.finish_reason)
```

首 token 可能是 special token，或还没形成可显示文本，所以 `push_tokens` 不一定立刻产生非空 delta。即使如此，engine 内的首 token 时间仍已发生；客户端首文本时间要等到非空文本真正进入并通过输出通道。

## 13.10 在 decode 中推送增量

decode 每轮对活跃请求采样一个新 token。顺序仍是“更新请求状态、生成文本增量、再处理结束条件”：这样最后一个普通文本 token 不会因为请求马上结束而被漏发。

```python
def publish_decode_token(request, token_id, eos_token_id, streamer):
    request.append_token(token_id, eos_token_id)
    streamer.push_tokens(request)

    if request.finished:
        streamer.finish(request, request.finish_reason)
```

如果 `push_tokens` 发现队列已满，它会请求取消。若取消信号在模型 forward 期间到达，当前 kernel 不一定能立刻中断；engine 应在 forward 返回后、采样下一个 token 前再检查取消状态。若 token 已经采出但客户端刚断开，这个 token 可能不会送达；服务应将请求标记为已取消并停止后续计算，而不是继续为无人接收的输出消耗资源。

## 13.11 finish event

完成事件是流协议的终止信号，至少要说明 request ID 和 finish reason。常见原因有正常停止、EOS、达到输出长度上限、用户取消和生成错误。调用方需要区分“模型按长度上限正常完成”和“连接断开、服务失败”。

发送顺序要稳定：先发送所有确定安全的文本增量，随后发送 finish。若 stop sequence 需要缓冲，finish 前应丢弃停止字符串并按策略刷新其前面的安全文本。取消或客户端断开时，不一定还能向同一条网络连接发送 finish；API 层仍要结束响应并在服务端记录终止原因。

不同产品协议的结束表示不同。有的使用有类型的完成事件，有的以最后一个 chunk 的字段结束，还有的定义自己的终止标记。内部 `finish` 事件可以统一 engine 与 API 的交界，但 API 层必须翻译成它承诺的格式，不能把本章对象直接冒充 OpenAI-compatible 响应。

## 13.12 stop sequence 和 streaming

Stop sequence 可能由多个 token 构成，也可能跨越两个文本增量。假设停止字符串是 `"</answer>"`：如果已经把 `"</ans"` 发给客户端，下一轮才发现它是停止标记，就无法撤回已显示的文本。解决办法是在输出端暂留一小段后缀，只发送确定不可能成为停止字符串开头的部分。

下面的缓冲器接收已安全解码出的文本增量。若发现停止字符串，就只返回它前面的可见文本，并丢弃 stop 本身；若尚未命中，则暂留当前缓冲区中可能是 stop 前缀的最长后缀。

> 代码状态：静态审阅，未运行；按 Python 字符串精确匹配停止文本。

```python
class StopSequenceBuffer:
    def __init__(self, stop_strings):
        self.stop_strings = [value for value in stop_strings if value]
        self.pending = ""
        self.stopped = False

    def push(self, delta):
        if self.stopped:
            return "", True

        self.pending += delta
        matches = [
            self.pending.find(stop)
            for stop in self.stop_strings
            if self.pending.find(stop) >= 0
        ]
        if matches:
            first_match = min(matches)
            visible = self.pending[:first_match]
            self.pending = ""
            self.stopped = True
            return visible, True

        hold = 0
        for stop in self.stop_strings:
            limit = min(len(self.pending), len(stop) - 1)
            for size in range(limit, 0, -1):
                if self.pending.endswith(stop[:size]):
                    hold = max(hold, size)
                    break

        if hold:
            visible = self.pending[:-hold]
            self.pending = self.pending[-hold:]
        else:
            visible = self.pending
            self.pending = ""
        return visible, False

    def finish_without_stop(self):
        visible = self.pending
        self.pending = ""
        return visible
```

`push` 返回的 `visible` 才能送入 event queue。若它报告命中 stop，engine 按对应停止原因结束请求；若请求因长度上限结束且没命中 stop，则 `finish_without_stop()` 可以刷新保留的安全文本。停止字符串大小写、Unicode 规范化、tokenizer 清理和多个 stop 的优先级都必须与 API 契约一致；本例只按 Python 字符串精确匹配。

## 13.13 客户端取消

客户端断开后，API 层能观察到写入失败或连接取消；它应向 engine 发送一个取消信号。API handler 不应直接修改模型 cache 或从 decode group 中删行，因为 cache、队列和 request 状态由 engine 拥有。

```python
def request_cancel(request):
    # API 层只发信号；engine 在自己的调度线程处理状态和资源。
    request.cancel_requested.set()
```

Engine 在下一调度边界检查这个信号。waiting 请求要从队列中移除；running 请求要停止后续采样并进入 `CANCELLED` 终态。如果它位于第十二章的固定 DecodeGroup 中，取消行仍可能以无效占位保留到整组完成；不能只把 `RequestState` 从 Python 列表删除而让 cache 行号保持不变。生产引擎可以用 cache 行选择或 block 管理更早释放资源，但必须同步 request 映射、mask 和 cache。

一个最小状态更新函数可以这样写：

```python
import time


def apply_cancel_if_requested(request):
    if not request.cancel_requested.is_set() or request.finished:
        return False

    request.finished = True
    request.status = "CANCELLED"
    request.finish_reason = "client_cancelled"
    request.finished_at = time.monotonic()
    return True
```

第十二章的 `RequestQueue` 还需要加一个“过滤已取消等待请求”的操作；把下面的方法加入原队列类，保留未取消请求的先后顺序：

```python
from collections import deque


def remove_cancelled(self):
    kept = deque()
    removed = []
    while self._items:
        request = self._items.popleft()
        if request.cancel_requested.is_set():
            removed.append(request)
        else:
            kept.append(request)
    self._items = kept
    return removed
```

Engine 在调用 `schedule()` 前检查 `inflight` 中的取消信号，把对应请求标记为终态并清理完成状态。对于已经进入 GPU forward 的请求，取消通常不能撤销正在执行的 kernel；应在 forward 返回后、采样新 token 前再检查一次：

```python
for row in active_rows:
    request = group.requests[row]
    if request.cancel_requested.is_set():
        apply_cancel_if_requested(request)
        continue
    next_token = sample_for_request(logits[row : row + 1], request)
    publish_decode_token(request, next_token[0, 0].item(), eos_token_id, streamer)
```

Engine 随后按 cache group 规则释放可回收资源。第十四章会把 HTTP disconnect 接到这条信号路径。

一个可查的工程实现例子是 vLLM v0.18.1：它把 EngineCore 输出放入每请求的异步 stream；调用方迭代输出时若因客户端断开而取消 async generator，代码会调用 `abort`。同一版本的 API 工具还会并行监听 `http.disconnect` 并取消 handler task。这说明断连要跨过 HTTP task 与 engine request 两层；它是该版本的实现，不代表其他 server 自动具备同样传播路径。[vLLM v0.18.1 AsyncLLM](https://docs.vllm.ai/en/v0.18.1/api/vllm/v1/engine/async_llm/)；[vLLM v0.21.0 disconnect cancellation helper](https://docs.vllm.ai/en/v0.21.0/api/vllm/entrypoints/utils/)

## 13.14 backpressure

Backpressure 指生产者比消费者快，积压持续增长。这里 producer 是 engine 生成并推入事件的速度，consumer 是 API 和客户端把事件取走、写出并处理的速度。

有界队列满时，普通阻塞 `put()` 会停住调用它的线程。如果 engine 主循环直接在 GPU 调度线程里做阻塞写，单个慢客户端就可能让其他请求也等不到下一轮调度。无界队列则把问题改成内存随积压增长。两者都不能不加设计地当成默认方案。

常见选择包括：

| 策略 | 好处 | 代价 |
| --- | --- | --- |
| 独立 API writer + 有界队列 | 网络等待不直接阻塞模型循环，缓冲有上限 | 需要定义满队列处理和终止通知 |
| 队列满时取消慢客户端请求 | 限制内存和 GPU 的无效工作 | 用户会收到被终止的响应，需记录原因 |
| 合并尚未发送的文本增量 | 降低事件数量且保留文本顺序 | event 间隔不再代表 token 间隔，交互粒度变粗 |
| 允许短时间阻塞 | 实现简单，可承受短暂网络抖动 | 必须设置时间上限，不能把阻塞放进共享 GPU 调度循环 |

不要悄悄丢弃任意 delta：文本可能缺字，sequence 也会出现缺口。若策略选择合并，要保序并保留结束/错误控制事件；若队列已满而无法放入 finish，则用独立终止状态通知 API writer，或关闭连接并记录原因。每请求限制之外还要有全局连接数与缓冲字节上限。

## 13.15 SSE 的直觉

SSE 是一种用 HTTP response 持续发送 UTF-8 文本事件的格式。API 层读取 `StreamingEvent` 后，可以编码为：

```text
event: delta
data: {"request_id":"r-17","sequence":1,"text":"Hello"}

event: delta
data: {"request_id":"r-17","sequence":2,"text":" world"}

event: finish
data: {"request_id":"r-17","finish_reason":"stop"}

```

空行结束一个 SSE event；`event:` 名称和 `data:` 内容是传输格式中的字段，delta、finish 等业务含义由应用约定。响应应使用 `text/event-stream` 内容类型，并及时 flush。反向代理、压缩层或 web framework 若缓冲数据，可能让服务端已写入但客户端迟迟收不到；排查时要沿 handler、代理和客户端分别看首事件时间。[WHATWG SSE 标准](https://html.spec.whatwg.org/multipage/server-sent-events.html)

一个公开的 serving 工程复盘记录了约 200 条并发 SSE 流中，部分慢请求接近一分钟时被代理 idle timeout 关闭；推理仍在运行，因为断连没有传播到 engine。团队报告的处理包括定期 keepalive、按真实生成时长调整代理读超时，以及断连后取消底层请求。这是该系统的事故案例，不是所有代理的默认行为；它说明只看 engine 日志不够，还要经过与生产相同的代理链检查客户端到达时间，并确认取消会释放无人消费的生成工作。[Fireworks：Streaming Responses at Scale](https://gofireworks.org/blog/streaming-responses-at-scale-sse-production)

SSE 只定义服务器到客户端的事件流格式，不替代 engine 内部调度，也不自动提供生成取消、重试幂等或错误恢复策略。第十四章会实现最小 HTTP 接口，并说明客户端断开如何回到取消信号。

## 13.16 Streaming 和指标

排查 streaming 卡顿时，把 token 采样、文本形成、队列入队、HTTP 写出和客户端收到分开打时间戳。首个模型 token 很早生成，不代表首个可见字符也已经发出；队列有积压，也不一定是模型 decode 慢。

至少区分以下指标：

- **engine token 间隔**：连续 token 的采样完成时间差，近似模型 decode 路径。
- **首个非空文本 delta 时间**：增量解码第一次产出可见文本的时间。
- **客户端首事件延迟**：客户端收到第一个非空 delta 的时间减请求进入服务的时间。
- **event 间隔**：客户端收到相邻事件的时间差；一次事件包含多个 token 时不能当作 TPOT。
- **队列积压**：每请求及全局的事件数量、字节数、最老事件年龄和队列满次数。
- **终止情况**：正常结束、长度限制、取消、慢客户端和生成异常的分布。

若要比较 engine 和客户端时间，记录发送侧和接收侧时间戳时还要考虑两台机器的时钟偏差。服务内部的阶段耗时适合用单调时钟；端到端测量可由压测客户端记录，但必须固定并发、请求长度和接收方式。

## 13.17 最小代码骨架

下面把事件、差分解码和非阻塞入队连起来。它假设第十二章已经把新 token 追加到 `request.output_ids`，以及请求通过 `attach_stream` 获得 bounded queue 和 cancellation event。队列满时采取“标记慢消费者并请求取消”的教学策略；API writer 必须观察终态并关闭或报告流，不能期待已满队列一定还能接收 finish event。

> 代码状态：静态审阅，未运行；依赖本章的事件类、队列初始化和第十二章的 RequestState。

```python
from queue import Full


class TextStreamer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def push_tokens(self, request):
        current = self.tokenizer.decode(
            request.output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        previous = getattr(request, "emitted_text", "")
        if not current.startswith(previous):
            raise ValueError("tokenizer 改写了已提交的文本前缀")

        delta = current[len(previous) :]
        request.emitted_text = current
        if not delta:
            return True

        request.stream_sequence += 1
        event = StreamingEvent(
            request_id=request.request_id,
            sequence=request.stream_sequence,
            event_type="delta",
            text=delta,
        )
        try:
            request.stream_queue.put_nowait(event)
            return True
        except Full:
            request.stream_error = "slow_consumer"
            request.cancel_requested.set()
            return False

    def finish(self, request, reason):
        request.stream_sequence += 1
        event = StreamingEvent(
            request_id=request.request_id,
            sequence=request.stream_sequence,
            event_type="finish",
            finish_reason=reason,
        )
        try:
            request.stream_queue.put_nowait(event)
        except Full:
            # API writer 从终态字段获知结束，避免阻塞 engine 写入队列。
            request.stream_terminal_reason = reason
```

使用位置是第十二章 `append_token` 之后：prefill 产生首 token 时调用一次；每次 decode 采样后再调用一次；请求正常结束时调用 `finish`。若启用 stop sequence，必须先经过 13.12 的缓冲器，再向队列写安全文本。此代码不处理线程唤醒、HTTP 写出、错误传播或连接清理，是 engine-to-API 的接口骨架，不是可直接部署的 server。

## 13.18 常见误区

1. **每个 token 都是一个可见字符。** Token ID 与字符边界不同；需要 tokenizer-aware 增量解码。
2. **Streaming 会缩短总生成时间。** 它主要改变首段内容的交付时机；吞吐和完成耗时仍要单独测量。
3. **`decode([token_id])` 是通用做法。** 单 token 可能没有稳定文本或包含特殊标记；解码要保留上下文。
4. **event 间隔就是 TPOT。** 只有事件和 token 一一对应且及时发送时才近似成立。
5. **客户端断开只影响 socket。** 若取消信号不回传，engine 仍可能继续 decode 并占用 cache。
6. **队列越大越稳。** 无界或过大的队列会将慢消费变成持续内存积压；有限队列需要满队列策略。
7. **先发再判断 stop sequence。** stop 可能跨 token/event；已经发到客户端的文本无法撤回。
8. **SSE 事件结构是统一的。** SSE 是传输格式，delta、usage、finish 的 schema 由具体 API 定义。

## 13.19 面试追问

**问：Token streaming 在 decode loop 的哪里发生？**

答：模型采样得到 token 后先更新请求输出状态，再做增量解码并把可见文本作为事件入队。API 输出循环随后读取并写到客户端。Prefill 产生首 token 也要进入同一条事件路径。

**问：为什么 streaming 不能每次只 decode 一个 token？**

答：token ID 是模型词表单元，不保证对应一个完整字符或可显示片段。增量 detokenizer 要保存上下文，识别哪些文本已经稳定；否则可能漏空格、暴露 special token 或破坏 Unicode 边界。

**问：Streaming 能提高模型吞吐吗？**

答：不能从 streaming 这个接口行为推出吞吐提高。它能让首段内容更早到用户手中；生成速度、排队和网络仍各有瓶颈。若事件太细、序列化或网络写阻塞，也可能增加开销。

**问：客户端取消后怎样释放资源？**

答：API 检测 disconnect 后设置 request 的取消信号；engine 在自己的调度边界处理状态，从 waiting queue 移除，停止后续采样，并按 cache group 的行映射清理 cache。API 不直接编辑 GPU cache；固定 group 中取消行可能要等同组其他请求完成才整体释放。

**问：event 间隔为什么不总是 TPOT？**

答：tokenizer 可能要缓存片段直到文字可显示，API 也可能把多个 token 合为一个 event。应分别记录 token 采样时间和客户端事件时间，再对齐测量点。

**问：慢客户端会怎样影响其他请求？**

答：如果 engine 在共享调度线程里对满队列做阻塞写，其他请求会等不到模型迭代；如果队列无界，内存会随积压增长。常见做法是隔离 API writer、设置有界缓冲、限制字节量，并在过载时按明确策略合并或取消。

## 13.20 小练习

1. 给第十二章的 `RequestState` 增加 `stream_queue`、`cancel_requested` 和 `stream_sequence`。标出这些字段由 API、engine 还是 streamer 读取和修改。
2. 设三个 token ID 经 tokenizer 后先后产生空文本、`"Good"`、`" morning"`。手工追踪 `output_ids`、完整解码文本、差分文本和入队事件，说明为什么 token 数与事件数不同。
3. 让一个请求的 stop string `"</answer>"` 跨两个 delta 到达。走查 `StopSequenceBuffer` 每一步的 `pending`、可见输出和停止结果，确认 stop 内容没有发给客户端。
4. 假设 API writer 每秒消费 4 个事件、engine 每秒产生 10 个事件，queue 容量为 20。说明不设满队列策略时积压如何变化；分别设计阻塞、合并和取消策略，并指出它们对 engine 和用户的代价。
5. 在日志里同时记录 `token_sampled_at`、`delta_enqueued_at`、`event_written_at`。给出一个能区分 decode 慢、事件队列积压和 HTTP 写出慢的排查顺序。
6. 设计客户端断连时的取消流程：分别处理请求仍在 waiting、已进入 decode group、正在 GPU forward 三种状态，并说明哪个组件拥有 cache 清理权限。

## 13.21 本章小结

Streaming 把请求生成过程中的可见文本和终止状态逐步传给输出层。它不是“对每个 token 调一次 print”：需要 token-aware 增量解码、稳定的 event 契约、有界队列、明确的 stop sequence 处理，以及从 API 断连回传到 engine 的取消信号。

读者应能沿同一请求说明：首 token 从 prefill 出来后如何变成文本增量，decode 继续产生的内容如何排队并写出，慢客户端为何可能形成 backpressure，停止或断连后 engine 怎样停止工作和清理状态。下一章会把这些内部事件接到 HTTP/SSE handler，并补上请求校验、响应契约与 API 层责任。

## 本章面试题

**Q1：Token streaming 的最小实现链路是什么？**
回答要点：生成 loop decode token→增量文本（UTF-8/特殊 token/stop 过滤）→按请求流/队列/回调/生成器→HTTP/SSE/WebSocket 等协议事件→flush/结束/错误事件；取消/断开传播停止生成并释放 KV/资源；不缓存整段延迟首 token。

**Q2：为什么流式输出要处理 UTF-8 多字节/增量解码？**
回答要点：token 是子词/字节片段，可能一个字符跨多 token或一个 token 含多字节；逐 token decode 可能输出不完整/乱码/替换符，需增量解码缓冲/flush 到完整字符/不乱序；特殊/控制 token 不输出；结束/截断 flush 余下。

**Q3：SSE/流式协议的格式与边界要注意什么？**
回答要点：SSE 事件以空行分隔/data 行/事件类型/ID/注释心跳、HTTP chunk/Content-Type/cache/代理缓冲、连接关闭/超时/重连/事件顺序/重复、取消/abc、错误在流前/流中；客户端要按事件/增量/delta 拼接且不把 delta 当完整文本。

**Q4：流式输出中停止/完成/错误怎样表示？**
回答要点：stop/eos/max tokens/stop string/取消/超时/内容过滤/引擎错误/资源拒绝；协议给 finish_reason/usage/最后事件/错误码，区分流开始前 HTTP 错误与流内错误/SSE；不能只关闭连接；客户端/用量/计费/审计记录，错误可能部分输出。

**Q5：流式能改善 TTFT 吗，为什么不一定改善吞吐？**
回答要点：更早返回首个 token 降低感知等待/可取消，但 prefill/decode/总计算/GPU/带宽相同；分块/刷新/网络/协议/反压/缓冲/小包增加开销；吞吐由计算/批/资源，不会因流式自动变高；测 TTFT/TPOT/吞吐/成本分开。

**Q6：客户端慢/断连/取消怎样影响服务资源？**
回答要点：慢消费者导致缓冲/队列/背压/生成堆积/内存/连接/KV；断开要检测/取消/停止生成/释放 KV/块/并发/工具/计费；半闭/代理/重试/重复请求/幂等；避免后台继续生成/泄漏/重复副作用；限流/缓冲上限/超时。

**Q7：流式与 batching/抢占/取消的交互有哪些坑？**
回答要点：批中每请求独立流/停止/采样；流式生成在批步间输出需缓冲/事件顺序；抢占需保存已输出/未输出/停止/KV 重算/重启/idempotent；取消一个请求不应影响批中其他；回压/慢流可能阻塞引擎/批/GPU；调度隔离/异步输出。

**Q8：怎样实现一个最小 HTTP 流式 API？**
回答要点：HTTP 路由/输入校验/模型/鉴权/参数/队列→engine generate 回调/迭代→SSE/流式响应头/no-cache/事件/delta/finish/usage/错误→结束时关闭/清理；async/线程/队列/背压/取消/连接池/超时/日志/request ID；协议测试/取消/断连/慢客户端。

**Q9：流式输出怎样做指标/trace/隐私?**
回答要点：首 token/TTFT/每 token/TPOT/输出长度/中断/取消/错误/慢客户端/缓冲/背压/落盘/用户感知；trace 关联请求→prefill→decode→stream/flush→完成；日志/输出含敏感/内容需脱敏/权限/采样/保留；用户可见 token 与内部 token 不完全一致。

**Q10：怎样测试流式正确性/取消/断连/慢客户端？**
回答要点：固定模型/种子/输入/参数，比流式拼接全文 vs 非流式；覆盖特殊 token/多字节/停止/长度/错误/断开/重试/超时/慢读/取消；检查顺序/不重复/不丢/结束状态/资源释放/KV/并发/内存；自动化/压力/版本/边界。
