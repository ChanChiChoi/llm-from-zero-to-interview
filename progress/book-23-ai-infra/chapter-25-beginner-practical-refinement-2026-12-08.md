# 第 23 册第 25 章精修记录（2026-12-08）

## 本轮目标

直接替换原章节，把系统设计面试从组件罗列改为面向小白的实际任务推演。读者能沿着一次固定规模训练解释需求、状态、资源、启动、故障恢复、证据和成本，并能回答资深工程师对实现边界的追问。

## 原稿理解断点

原稿覆盖工作负载、Run/Attempt、状态机、队列、launcher、checkpoint、幂等、观测和选型等重要主题，但五步框架、状态图、公式、模块清单和评审表分散出现。初学者需要自己把用户提交、准入、Pod 放置、worker 启动和恢复拼成端到端过程；准入与调度的职责也容易混淆。

此次保留章节中心及 25.0–25.20 结构，改用 alpha 的 job-508 教学场景（固定 4 节点、每节点 8 张 GPU，假设一张卡一个进程）贯穿设计。示例数字明确是讲解假设，不作为通用 SLO 或平台默认规模。

## 正文决定与研究

- 先从面试官提出设计题的对话和需求澄清开始，再解释工作负载画像和服务目标，没有用公式起讲。
- 将 TrainingJob、Run、Attempt 解释为用户意图、逻辑运行和实际执行；用状态表明确 API、准入服务和训练控制器的责任。
- 把提交幂等、队列准入、资源可行性、Pod 放置、launcher 和 checkpoint 恢复串成同一条流程；特别说明队列准入不等于 Pod 已完成放置，固定 worker group 需要合适的 gang/co-scheduling 语义。
- 以 step 2,800 的完整 checkpoint 和 step 3,000 的节点故障说明 worker group 重启、Attempt 重试、旧 Attempt 输出隔离及确定性错误不盲目重试。
- 以表格说明队列/模块接口、checkpoint 输入、跨服务证据、系统选型和评审问题；保留有效批量的具体算例并说明适用假设，删除代码和公式围栏。
- 本轮重新核对 Kubernetes Job、Kueue Admission 与 Workload-Aware Scheduling、Kubeflow Trainer Runtime、PyTorch torchrun 和 OpenTelemetry Context Propagation 官方文档。新事实、版本边界和平台设计推论已记入 `research/book-23-ai-infra/book23-training-platform-system-design-2026-12-02.md`。

## 验收状态

- 正文直接替换 `book-23-ai-infra/chapters/25-训练平台系统设计面试题.md`；未创建精修稿目录。
- 25.0–25.20 及五道题共 26 个正文标题与章节契约标题和层级一致。
- 正文无代码或公式围栏；行内反引号成对；包含 13 个 Markdown 链接；第二十四章相对链接存在；正文、研究记录和本记录无行尾空白；针对正文和研究记录的 `git diff --check` 通过。
- 未运行 Kubernetes、Kueue、Kubeflow Trainer、torchrun 或训练恢复演练；未运行测试或 PDF 构建。

## 后续

本记录只覆盖第 25 章，不表示第 23 册或第六册起的书系目标结束。继续审阅后续章节与书册，不依据旧 progress 状态跳过正文。
