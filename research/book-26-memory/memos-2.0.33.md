# MemTensor MemOS：服务端写入入口

2026-12-24，面向比较消息记忆服务的工程读者。按 `MemTensor/MemOS`、`APIADDRequest`、`async_mode`、`handle_add_memories` 定位[上游仓库](https://github.com/MemTensor/MemOS)与 [PyPI 版本元数据](https://pypi.org/pypi/MemoryOS/2.0.33/json)。证据为 [MemTensor 发布包](../../projects-26-message-driven-memory-system/external/memos/SOURCE.md)静态源码；以下路径相对 `memos/`。

- `api/routers/server_router.py:112,128`：路由相对路径为 `/search` 和 `/add`；后者调用 `add_handler.handle_add_memories`。不能据此推断网关前缀或云端地址。
- `api/product_models.py:642,768`：`APIADDRequest.async_mode` 默认 `async`，异步且指定 `mode` 时校验逻辑记录警告并清空 `mode`。字段说明描述后台入队意图，不证明实际部署的持久性。
- `api/handlers/add_handler.py:80–116`：反馈分支从最后一条用户消息取反馈内容，之前的消息作历史；调用成功直接返回，捕获异常后可继续执行普通添加。普通路径将视图的返回值装入响应。
- `api/handlers/add_handler.py:118–157`：解析写入目标并构造单或多 Cube 视图。范围选择本身不是授权证明。尚未验证队列消费、跨 Cube 一致性及检索可见性。
