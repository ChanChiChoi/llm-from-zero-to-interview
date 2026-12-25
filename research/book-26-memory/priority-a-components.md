# 第 26 册：候选、事件与会话组件证据

2026-12-25，来源为 PyPI 固定发行物；版本、哈希和许可见各样本页。源码证据只约束所列分支，组件结果不等于在线服务行为。

- [Hindsight 1.4.1](../../projects-26-message-driven-memory-system/external/hindsight/SOURCE.md)：`engine/search/fusion.py:49` 逐路按名次累加；`engine/retain/fact_storage.py:191` 的全替换路径包含派生观察清理。未验证真实索引和重建。
- [EverOS 1.8.0](../../projects-26-message-driven-memory-system/external/everos/SOURCE.md)：`memory/extract/ingest/id_gen.py:36` 请求内计数；`boundary/messages.py:52` 按 ID 合并。未测持久队列。
- [Cognee 1.6.19](../../projects-26-message-driven-memory-system/external/cognee/SOURCE.md)：`api/v1/remember/remember.py:637,708` 会话转换；`recall/recall.py:878` 自动范围选择。未验证公开入口是否接受该输入形态。
- [MemOS 2.0.33](../../projects-26-message-driven-memory-system/external/memos/SOURCE.md)：`memories/textual/tree.py:353` 图返回空时抛错，返回行时构造对象；图后端是否返回软删行需独立核验。
