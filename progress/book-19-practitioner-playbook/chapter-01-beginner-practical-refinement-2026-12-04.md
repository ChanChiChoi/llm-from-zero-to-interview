# 第十九册第一章《实战排障的证据链》读者路径精修记录

日期：2026-12-04

## 读者断点与重写方向

- 已完整重读章节正文及本册目录。采购制度助手贯穿现象、任务契约、影响范围、时间线、假设、复现、反事实、trace、根因、回归与交接，结构能支撑工程面试所需的证据表达。
- 初学者可能把“现象、故障、触发变化、放大条件、根因”当作五个名词背诵。本轮将它们直接映射到同一个过期制度引用事故，强调发布时间关联只产生假设，必须通过固定条件对照才能形成根因解释；这是“术语定义 + 具体轨迹”组合锚点。
- OpenAI Agent tracing/评估和 Evals 平台状态、OpenTelemetry 内容采集语义及 NIST AI RMF 修订状态会变化，逐项复核后更新正文和证据入口。

## 本轮修改与交付

- 在 1.1 增加采购制度助手中现象、故障、触发变化、放大条件和受控因果验证的逐项对应。
- 在 1.10 和 1.17 区分仍可查看的 Agent trace 与已于 2026-11-30 关闭的 Evals dashboard trace grading 工作流，并更新当前重复评估迁移说明。
- 补明 OpenTelemetry 生产环境可将内容放在独立受控存储、span 保留引用的建议，并保留 SDK 与本地治理需验证的边界。
- 将 NIST AI RMF 状态核对日期更新为 2026-12-04，说明 1.0 正在修订且框架用于自愿风险管理。
- 研究来源与适用边界见 [`book19-ch01-troubleshooting-evidence-current-sources-2026-12-04.md`](../../research/book-19-practitioner-playbook/book19-ch01-troubleshooting-evidence-current-sources-2026-12-04.md)。

## 静态验收与未完成项

- `git diff --check` 通过。
- 本章 26 个 Markdown 链接中 10 个本地链接均可定位；代码围栏 6 行、成对；无美元公式定界符。
- 未执行测试、PDF 构建或运行时验证。OpenTelemetry SDK 实际采集行为未在应用中运行验证。
