# 第十五章《Risk-Calibrated Access》小白实战精修（2026-11-30）

## 本轮目标

按当前写作规范 02 检查读者能否从一个具体授权请求走到可执行的服务端决定、执行前复核、真实状态变化和回滚；重点面向零基础读者及企业资深工程师面试讨论，不用旧 progress 记录决定是否跳过章节。

## 评估与修改

- 全章以代码 Agent 发布为主案例，贯穿主体、资源、动作、风险、证据、revision、审批、撤销、PEP/executor、策略故障、指标和发布 canary。多数公式前均有具体请求或手算，已经符合实战讲解方向。
- 在 AuthZEN 与 OWASP ACS 的接口说明中，增加“代码 Agent 请求生产发布”的组合路径：ACS hook/Guardian 可拦截动作，Guardian 可选择用 AuthZEN 询问 PDP，executor 仍需复核 commit、审批和参数；明确这是可组合设计，不是两个标准的强制绑定。
- 标明 15.3.2 的 JSON 是应用内决定记录，不是 AuthZEN API 的 response schema，避免读者把本地的 `allow_sandbox` 字段误认为规范字段。
- 删除 15.14.2 重复的分母解释。
- 按 2026-11-30 的一手页面更新 AuthZEN 草案状态，并记录 OWASP ACS 页面版本表述冲突：release/CHANGELOG 记载 0.1.5 沿用 `v0.1.0` schema namespace，文档首页却称其实现 spec v0.1.5。正文要求实现方 pin tag/commit 并核对 `$id`，也保留 profile 是自我声明的边界。

## 研究核验

- 核对 OpenID Foundation 的 Authorization API Final Specification、AuthZEN 工作组规格状态、ARAP Draft 1、COAZ-MCP Draft 1。
- 核对 OWASP ACS docs 首页、FAQ、conformance 页面、GitHub 0.1.5 release 和 CHANGELOG；不同官方页面的版本文本不一致，按 release/changelog/schema namespace 分开记载。
- 一手来源和差异说明记入 `research/跨册专题/智能体与工具/agent-authorization-interoperability-standards-2026-11-03.md`。

## 验收范围

- 没有改代码示例、公式语义或章节结构；代码示例保持“静态审阅、未运行”。
- `git diff --check` 通过，代码围栏计数 52（成对），本章两个相邻章节链接均存在。
- 未运行代码 demo、测试套件或 PDF 构建。
