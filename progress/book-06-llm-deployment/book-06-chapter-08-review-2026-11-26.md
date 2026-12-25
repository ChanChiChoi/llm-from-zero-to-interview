# 第六册第八章精修记录

- 日期：2026-11-26
- 章节：`book-06-llm-deployment/chapters/08-并行推理与多gpu服务.md`
- 方向：按最新写作要求检查小白读者的理解路径和工程面试可迁移能力；逐章检查正文，不用旧进度记录决定跳章。

## 审阅结论

本章以 8 张 80 GiB GPU 部署 70B 模型的服务场景展开，逐步解释 TP、PP、EP、副本、路由、KV 状态和故障恢复。权重与 KV 账本、矩阵切分、pipeline 状态轨迹、token 路由、传输预算、容量估算和 go/no-go 门槛形成了可追踪的工程主线。主要机制已经先用场景和执行过程解释，公式用于核算；没有发现需要整章推倒重写的讲解问题。

## 本次修改

- 在长 Python demo 前增加阅读路线：先沿 `PLANS`、`estimate` 与容量选择查看布局账本，再沿请求负载与路由函数跟踪调度；用“单卡为何失败、TP4 双副本为何可行”把代码输出与前文部署决策对应起来。
- 复核 NCCL、vLLM 并行与 EP 文档、vLLM P/D 文档、SGLang P/D 文档和 DeepEP 项目页后，刷新相应访问日期；保留未于本次查阅的 Berkeley 课程讲义日期。
- 技术事实及动态文档边界另记于 `research/book-06-llm-deployment/book06-parallel-inference-current-evidence-2026-11-26.md`。

## 验收与交接

- 未改动公式语义和 Python demo 逻辑；demo 标记为静态审阅、未运行。
- 静态检查通过：`git diff --check` 无输出；与 HEAD 相比标题未变（40 个），代码围栏 6 个且成对，本地 Markdown 链接 30 个无缺失。
- 下一章从 `book-06-llm-deployment/chapters/09-rag与agent部署.md` 开始全文审阅；不因本章结构完整而结束第六册精修。
