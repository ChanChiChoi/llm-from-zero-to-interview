# 第 26 册：消息驱动的长期记忆系统配套工程

从仓库根目录执行以下命令，使用本册独立的 Python 3.13 环境：

```bash
cd projects-26-message-driven-memory-system
uv sync
```

后续在该目录使用 `uv run`。Git 不跟踪 `.venv/`。同步 Python 依赖不会启动 PostgreSQL 服务，也不会在数据库中启用 `vector` 扩展。

- [external/](external/README.md)：研究现有框架，保存版本记录、源码分析和可复现实验。
- [memory-system/](memory-system/README.md)：存放未来自研的独立 Memory 框架、测试与部署示例。

[第 26 册研究入口](../ideas/26-message-driven-memory-system/README.md)保留立项、问题清单与跨系统综述。单个框架的实验从这里进入，写书时引用对应版本和实验条件。
