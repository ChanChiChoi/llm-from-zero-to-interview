# 第 17 章主题思想不变重写记录（2026-12-08）

## 范围与诊断

- 直接重写 book-23-ai-infra/chapters/17-训练任务提交系统-配置-镜像-代码-数据和启动命令.md 全章，未新建精修稿目录；按现行 02a 保留 17.0–17.16 标题、顺序与范围。
- 诊断：原稿覆盖了身份、TrainingJob、镜像、代码/数据、配置、命令、资源、准入和幂等，但主要按概念分区罗列；用户从一个 CLI 请求看到的原始引用、服务端解析、权限/队列决定和实际 worker 输入之间的路径还不够具体。
- 重写主线：以一次微调 CLI 提交贯穿本章；并列展示用户原始引用、服务端解析快照、权威校验、队列准入和运行事实。
- 加强理解点：区分客户端 lint、服务端结构/业务校验、准入和启动期检查；将 mutable 镜像 tag、Git branch、数据别名和模板默认值映射到解析后内容；解释 Schema default annotation 不自动改写请求；区分结构化 argv、Kubernetes command/args 与显式 shell；将镜像 digest 限定为容器镜像身份；以 same-key same-payload 与 same-key different-payload 讲清幂等冲突。
- 练习及排障问题均围绕输入冻结、权限、资源 handoff、状态事件与请求重发；没有添加未经验证的生产 manifest、审计阈值或执行输出。

## 研究依据

- 本轮联网复核 Kubernetes Images、Kubernetes command/args、Kueue Admission、JSON Schema annotations/type 和 Git branch 文档。
- 新知识与来源边界记在 research/book-23-ai-infra/book23-training-job-submission-2026-12-02.md 的 2026-12-08 补充节。Kubernetes/Kueue/JSON Schema/Git 来源分别支持对应项目语义；TrainingJob 字段、快照和幂等冲突属于平台设计。
- 正文在 tag/digest、Schema default、Git branch、Kueue admission 和 command/args 处提供对应来源；不把提交校验通过说成资源已可用，也不声称 digest 固定宿主机环境。
- 所有示例均为概念级教学输入，未声称在特定 API、集群或训练任务上运行。

## 验收

- 对照 02a 检查 17.0–17.16 标题、层级和知识范围。
- 静态复核状态路径、用户请求/平台解析/运行事实表格、Markdown 链接与 git diff --check。
- 本章未新增数学公式或可执行操作/代码；没有运行构建、测试或集群提交。实际 API/schema 与队列行为仍需按目标部署版本核对。
