# 第 23 册第 13 章精修记录（2026-12-08）

## 本次目标

面向零基础读者，沿一个高优训练任务遇到共享 GPU 集群资源冲突的场景，讲清任务契约、队列准入、quota、公平、gang、抢占、checkpoint、backfill 和拓扑之间的关系；帮助读者能说明调度策略怎样改变任务状态，并指出对应的验证证据。

## 修改文件

- 正文：`book-23-ai-infra/chapters/13-训练任务调度-队列-优先级-抢占-公平性和配额.md`
- 研究证据：`research/book-23-ai-infra/book23-training-scheduling-2026-12-02.md`，追加 2026-12-08 官方资料复核。

## 教学调整

- 用“两节点、每节点八卡，低优任务占用部分设备，高优多 worker 任务需要整组资源”作为贯穿示例。
- 先解释任务处于提交、准入、放置、运行、ready、checkpoint 和资源释放的不同状态，再引入队列与算法名词。
- 用租户 GPU/CPU 份额的小例子解释 DRF；区分 DRF 模型与 Kueue 自己的 admission/fair sharing 机制。
- 将抢占拆成授权、选择受害者、保存、退出、确认释放、启动新任务和恢复旧任务；把 backfill 和资源形状/拓扑放在同一时间计划中。
- 保留 02a 的 13.0–13.18 锚点，并直接替换原章节正文。

## 研究依据与边界

2026-12-08 复核 Kubernetes Pod Priority/Preemption、Kueue Admission/Fair Sharing/Preemption、Volcano Queue 与 scheduler actions、Slurm backfill 配置、DRF 原始论文。正文区分上游 API、队列系统实现和训练应用的 checkpoint 协议；没有运行调度器实验或 checkpoint 恢复实验，示意集群只用于解释资源形状与策略。

## 静态检查

- `git diff --check` 对正文和研究记录通过；未跟踪进度记录也单独检查了尾随空格和冲突标记。
- 正文 13.0–13.18 H2 与 02a 对应标题逐项一致；代码围栏成对，本地研究链接存在。
- 未运行测试套件、PDF 构建或调度器实验。

## 后续

第 23 册后续章节仍待逐章审阅。本章完成不表示本册或书系精修完成。
