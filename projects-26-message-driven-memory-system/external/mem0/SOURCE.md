# Mem0 样本来源

2026-12-24 核对 [PyPI 发布页](https://pypi.org/project/mem0ai/2.2.1/)及[发行元数据](https://pypi.org/pypi/mem0ai/2.2.1/json)。Mem0 的 Python wheel 于 2026-09-25 上传，包内 METADATA 声明 Apache-2.0。以发布物固定版本，不假定对应某个 Git commit。不随仓库分发上游代码。

- [mem0ai-2.2.1-py3-none-any.whl](https://files.pythonhosted.org/packages/aa/48/7051dd9009232802c11a4c4d9e58ea32968c8e076ea79e2e8a6d243e49b3/mem0ai-2.2.1-py3-none-any.whl)
- SHA-256：`fe91bb91ac8926231993a4aa58df00a60c6c74c709e6a338fe399500776eef4d`
- [论文与证据边界](../../../research/book-26-memory/mem0-2.2.1.md)

以下行号相对 wheel 内的 `mem0/`，仅追踪同步 `Memory` 文本路径。

| 文件与行号 | 复核问题 |
|---|---|
| `memory/main.py:760–881` | 普通消息、程序性记忆在哪分流？ |
| `memory/main.py:881–991`，`configs/prompts.py:468–513` | 哪条路径跳过推断？实际选择哪个提示词？ |
| `memory/main.py:1007–1207` | 去重集合多大？先写向量、历史还是实体？ |
| `memory/main.py:1393–1522,1642–1730`，`utils/scoring.py:60–146` | 谁决定候选资格、排序与重排？ |
| `memory/main.py:2052–2141`，`memory/storage.py:150–193,227–325` | 显式修改、删除、最近消息与变更历史如何区分？ |
