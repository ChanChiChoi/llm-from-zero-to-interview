# MemTensor MemOS：服务端写入入口

2026-12-25，固定 wheel：`memos/mem_reader/utils.py:38–77` 对无对象起点及部分修复失败返回空字典；`memos/mem_reader/multi_modal_struct.py:502–519,695–770` 的异常回退与空字典分支不同。[五组受控响应](../../projects-26-message-driven-memory-system/external/memos/check_parser.py)不覆盖全部格式和真实模型。

2026-12-25，固定 wheel：`memos/api/config.py:679,1074,1233–1236` 的 Reader、版本开关和图配置回退值分别为 multimodal_struct、off、neo4j-community；`memos/mem_reader/factory.py` 映射类。`memos/mem_reader/multi_modal_struct.py:1085–1171,1301–1314` 直接取四个 future 的结果，正常空输出包装成嵌套空列表。未核验具体部署环境。

2026-12-25，固定 wheel：`memos/mem_reader/simple_struct.py:749–782` 按 future 捕获异常，跳过 None；`multi_modal_struct.py:1301` 则调用多模态批处理。`memos/memories/textual/tree.py:402–410,621–650` 分别逐项删除或共用更新字段。`memos/memories/textual/tree_text_memory/retrieve/recall.py:331,342` 的键和标签过滤要求 activated。[串联实验](../../projects-26-message-driven-memory-system/external/memos/write-lifecycle.md)止于图调用，不证明实际索引状态。

2026-12-25，固定 wheel 源码补证：`memos/mem_scheduler/task_schedule_modules/handlers/mem_read_handler.py:135–184,401–435` 逐条跳过读取异常，但清理从原始 `mem_ids` 开始；`memos/mem_scheduler/base_mixins/queue_ops.py:34–160` 禁用检查早于优先级和队列分派。[方法对照](../../projects-26-message-driven-memory-system/external/memos/write-lifecycle.md)仅确认调用参数，不能证明真实存储结果。

## 单 Cube 与消费端（2026-12-24，固定 wheel 源码）

以下相对 `memos/`，版本与校验值见[样本说明](../../projects-26-message-driven-memory-system/external/memos/SOURCE.md)。

- `multi_mem_cube/single_cube.py:662–806`：先抽取、写入，再调度；`:502–561` 两种模式的异常边界不同。[受控方法实验](../../projects-26-message-driven-memory-system/external/memos/write-lifecycle.md)只验证提交调用。`:190–222` 部分搜索异常可返回空列表。
- `mem_scheduler/base_mixins/queue_ops.py:34–95`：可选状态登记早于禁用处理器检查，后者可直接跳过；剩余消息按优先级分即时和排队两类。登记不证明入队。
- `mem_scheduler/task_schedule_modules/registry.py:53` 与同目录 `handlers/mem_read_handler.py:180–255,397–435`：转换异常返回、增强写入、组织提交和清理分支。无增强结果时清理代码仍可达；未证明后端实际删除范围或搜索可见性。

2026-12-24，面向比较消息记忆服务的工程读者。按 `MemTensor/MemOS`、`APIADDRequest`、`async_mode`、`handle_add_memories` 定位[上游仓库](https://github.com/MemTensor/MemOS)与 [PyPI 版本元数据](https://pypi.org/pypi/MemoryOS/2.0.33/json)。证据为 [MemTensor 发布包](../../projects-26-message-driven-memory-system/external/memos/SOURCE.md)静态源码；以下路径相对 `memos/`。

- `api/routers/server_router.py:112,128`：路由相对路径为 `/search` 和 `/add`；后者调用 `add_handler.handle_add_memories`。不能据此推断网关前缀或云端地址。
- `api/product_models.py:642,768`：`APIADDRequest.async_mode` 默认 `async`，异步且指定 `mode` 时校验逻辑记录警告并清空 `mode`。字段说明描述后台入队意图，不证明实际部署的持久性。
- `api/handlers/add_handler.py:80–116`：反馈分支从最后一条用户消息取反馈内容，之前的消息作历史；调用成功直接返回，捕获异常后可继续执行普通添加。普通路径将视图的返回值装入响应。
- `api/handlers/add_handler.py:118–157`：解析写入目标并构造单或多 Cube 视图。范围选择本身不是授权证明。尚未验证队列消费、跨 Cube 一致性及检索可见性。
