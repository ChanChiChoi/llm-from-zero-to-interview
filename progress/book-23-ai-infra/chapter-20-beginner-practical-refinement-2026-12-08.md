# 第 23 册第 20 章精修记录（2026-12-08）

## 本轮目标

直接改写原章节，让入门读者能够从“任务仍显示运行但 step 变慢”这样的现场出发，学会把平台状态、worker/rank 日志、指标、生命周期事件、trace、profile 和实验结果关联起来；说明诊断证据、状态边界、基数成本和留存责任。使用平铺直叙的实战讲解，不以术语清单或虚构指标门槛作为入口。

继续从第 19 章推进到第 20 章；正文直接替换在原文件，没有创建精修稿目录。范围选择不依赖既有 progress 记录。

## 规范与研究

- 对照恢复入口、写作规范模块 02 教学锚点、模块 02a 第 20 章契约和模块 03 正文研究要求。
- 保持 20.0–20.14 标题锚点和“关联键—信号边界—生命周期—诊断—治理”的范围。
- 重新核对 OpenTelemetry signals/logs/metrics/context propagation、Prometheus metric types、Kubernetes Job、PyTorch Profiler 和 MLflow Tracking 官方资料。来源及证据边界追加于 `research/book-23-ai-infra/book23-training-observability-2026-12-02.md`。

## 正文调整

- 以两节点训练任务 step 变慢为线索贯穿全章，先问平台页面需要回答的问题。
- 解释 job、attempt、worker group、rank、step、run、trace ID 的不同生命周期，避免用一个 ID 代替全部身份。
- 用对照表说明 logs、metrics、平台生命周期事件、trace、profile 和实验追踪各适合回答什么问题，并明确 OpenTelemetry event 与平台领域事件的语义边界。
- 以失败 rank、首个错误和稳定日志 schema 讲 rank 级诊断；补充日志敏感字段处理。
- 用训练场景解释 Counter、Gauge、Histogram、Summary，并说明 step/rank/用户字段对指标基数的影响；没有规定通用数值阈值。
- 用事件字段和 checkpoint 成功发布过程说明事件模型、去重和发生时间/观察时间；区分平台任务、attempt、worker group 和 Kubernetes Job/Pod 状态。
- 说明 Trace 适合生命周期阶段、Profiler 适合算子热点，并解释区间重叠时不能机械相加子阶段耗时。
- 补充 dashboard、告警处置、实验 run 关联、留存权限成本，以及 step 变慢的排查流程和面试回答。

## 验收与边界

- 原文件已直接替换：`book-23-ai-infra/chapters/20-日志-指标-事件和训练状态追踪.md`。
- 正文 20.0–20.14 标题与章节契约逐项比对一致；`git diff --check` 通过；行内反引号成对，外链数与本章参考资料相符。
- 未运行训练、遥测后端、profiler、基数压测、测试或构建。
- 没有设定通用告警阈值、日志覆盖率、状态迁移合法率、span 覆盖率或固定留存期限。

## 后续

此记录只标记第 20 章本轮正文改写，不能作为整册“无需再改”的评估，也不表示从第 6 册开始的书系目标已经完成。继续处理后续章节。
