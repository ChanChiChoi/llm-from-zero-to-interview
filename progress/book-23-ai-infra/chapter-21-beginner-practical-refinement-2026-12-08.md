# 第 23 册第 21 章精修记录（2026-12-08）

## 本轮目标

直接改写原章节，让初学者从一次 checkpoint 正在上传时遇到抢占的场景理解保存、提交、保留和恢复。重点解释“文件存在、staging 完成、上传完成、平台已提交”是不同状态，并让读者能就恢复目标、故障证据、框架格式与运维取舍和资深工程师讨论。

继续从第 20 章推进到第 21 章；正文直接替换原章节，没有创建精修稿目录。未使用旧 progress 记录来决定章节范围。

## 规范与研究

- 对照恢复入口、写作规范模块 02 教学锚点、模块 02a 第 21 章契约、模块 03 正文研究要求，以及 checkpoint 相关技术呈现/验收要求。
- 保持 21.0–21.14 锚点，沿保存目标、触发、同步/异步、完整提交、格式兼容、保留、抢占和恢复演练展开。
- 重新查证 PyTorch DCP/异步保存、DeepSpeed checkpoint/Universal Checkpointing、Kubernetes 抢占与容器终止、Amazon S3 生命周期官方文档。研究来源和未验证边界追加到 `research/book-23-ai-infra/book23-checkpoint-strategy-2026-12-02.md`。

## 正文调整

- 以 step 10,000 的已提交版本、step 11,000 的待上传版本和抢占请求贯穿全章，用实际状态解释 checkpoint 频率不等于真实可恢复点。
- 区分训练 resume、评估权重、发布/导出和分析回滚用途；补充 activation checkpointing 只是训练期内存优化，不是持久化恢复。
- 先用一致快照、staging、upload、校验、commit 五个阶段解释同步与异步保存，再说明 PyTorch DCP 2.15 的两种完成 future、D2H staging 开销及并发限制。
- 将多 rank 分片完整性与平台 manifest/commit 可见性连接起来，不把目录存在或部分 rank 完成视为可恢复。
- 区分 DCP 支持的重分片、DCP 跨版本兼容边界和 DeepSpeed Universal Checkpointing 的具体转换条件，不泛化为任意格式都能跨拓扑恢复。
- 用 S3 版本化 bucket 例子说明当前对象 expiration 与非当前版本删除不同，并提到未完成 multipart upload 的独立清理规则。
- 说明 Kubernetes preemption grace period 和 `PreStop` 是有限终止窗口；hook 可能重复调用，周期提交仍是基线。
- 补充按用途的保留对象、恢复演练、运行监控、事故排查、面试回答和练习。

## 验收与边界

- 原文件已直接替换：`book-23-ai-infra/chapters/21-checkpoint策略-频率-保留-异步保存和断点恢复.md`。
- 静态验收已完成：正文 21.0–21.14 与章节契约标题一致；无代码围栏；行内反引号成对；链接与行尾空白检查通过；`git diff --check` 通过。
- 未运行训练、异步 checkpoint、存储写入/恢复、跨拓扑转换、抢占或终止演练；未运行测试或构建。
- 未规定全平台统一的 checkpoint 频率、RPO/RTO 公式、保留数量或存储阈值；文中 example 值只作教学说明。

## 后续

本记录只标记第 21 章完成本轮改写，不表示本册或从第 6 册开始的书系目标已经结束。继续审视和精修后续章节，不根据既有记录跳过章节。
