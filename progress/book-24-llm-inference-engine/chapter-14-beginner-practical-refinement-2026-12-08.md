# 第十四章面向小白的实战精修

## 目标与范围

- 依据用户设定的本轮核心 goal：从第六册起继续逐册检查和精修；讲解优先让小白读者能顺着实际执行路径理解，并能与企业资深项目工程师讨论实现、故障边界和取舍；避免公式先行和偏学术的组织方式。
- 直接替换 `book-24-llm-inference-engine/chapters/14-实现最小http-api服务.md`，没有新建精修稿目录。
- 保持现行 02a 第十四章中心思想与 14.0—14.17 标题顺序：用最小 HTTP API 说明请求/响应契约、校验、engine 提交、JSON/SSE、错误、断连取消和准入边界。
- 完整读取本章原文和现行 02a 大纲；参考第十二章 `RequestState`/`MiniEngine` 与第十三章 stream queue、Future 终态回退和 cancel event 接口。未用旧 progress 记录决定章节处理范围。

## 正文处理

- 用一次 `POST /generate` 请求作为贯穿路径：解析与校验、tokenize/上下文检查、有限准入、engine owner thread、完成 Future 或 SSE 事件队列、错误/超时/断连收敛。
- 解释对象所有权：engine owner 独占 `MiniEngine.submit()`、`step()`、请求生成状态和 cache；API 只提交、读取 thread-safe 结果/事件并发送取消信号。
- 用 Pydantic 字段、`queue.Queue`、`BoundedSemaphore`、`concurrent.futures.Future` 和异步响应生成器说明 HTTP/engine 接口。显式区分 body 字节数限制、prompt token/context 限制与服务 admission。
- 修正旧稿中 handler 阻塞等待、后台循环无异常通知、超时直接改 engine 请求状态、单看 waiting queue 长度、SSE 流已经开始后仍试图返回 HTTP 错误等易误导点。
- 将 503 临时服务容量不足与 429 用户/租户速率限制分开；注明 SSE 的应用事件契约不等于通用 SSE 格式，也不自动等于 OpenAI-compatible 协议。
- 研究来源、版本范围与边界记录在 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“HTTP API、engine bridge、SSE 响应与过载语义”节。

## 校验与遗留项

- 静态检查通过：正文 18 个小节标题与现行 02a 逐项一致；34 个代码围栏标记配对；`/generate` 路由只定义一次；`git diff --check` 无空白错误。正文没有相对路径 Markdown 链接。
- 代码状态：静态教学骨架，未运行；未启动 FastAPI/ASGI 服务、模型、代理或客户端，未做测试、benchmark、GPU 或 PDF 构建。
- 当前章节没有新增或改写公式；公式专项渲染门禁不适用。
- 仍需在目标依赖与部署环境验证 Starlette/ASGI disconnect 对生成器的关闭行为、代理缓冲与 SSE flush、tokenizer 并发安全、请求体字节限制、GPU 故障恢复和多进程 engine 拓扑。章节代码不声称可直接部署。
- 下一步继续第十五章，按本轮 goal 不在本章后停止。
