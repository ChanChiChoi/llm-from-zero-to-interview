# 第十六章：Fallback Routing 与安全降级

## 本轮范围和依据

- 完整阅读了 `book-08-ai-safety-alignment/chapters/16-fallback-routing与安全降级.md`，直接修改原文件；未改标题层级和本章中心思想。
- 仓库未找到第八册本章单独的 02a 大纲文件。本轮按本册[简介](../../book-08-ai-safety-alignment/简介.md)和[目录](../../book-08-ai-safety-alignment/目录.md)所述范围处理：按失败状态恢复，并在能力下降时维持安全不变量。
- 核心读者结果：初学者能从一次超时/状态未知的实际请求走到正确恢复动作；进一步能讨论重试预算、状态查询、幂等、授权边界、fallback 观测字段及代价。

## 理解断点和正文修改

- 原章已有清楚的外部动作状态和恢复主线，但若干公式先于具体轨迹或可跟算输入。调整了路由输入、权限收窄、错误到路由决策、有限重试预算、嵌套重试上界、证据完整性状态、安全保持率、重复副作用率和效用取舍等段落：先给付款/客服/文档截断/合成回放样本，再用公式归纳。
- 在重试预算处加入 Google SRE 的具体实践：每请求最多三次尝试、客户端重试比例低于 10%，并由紧邻过载依赖的一层负责重试；说明这是特定服务实践，不是默认配置。
- 澄清两种“拒绝”：业务权限、租户、审批拒绝不能通过应用任意切换模型绕过；供应商安全分类器的 refusal 仅能按预先定义、按类别授权的安全 fallback 路径处理，不能当作 provider 网络故障。
- 将 Fable 5.1 案例更新为当前 Fable 5.2 / Mythos 5.2 公开案例；区分产品发布页所述路径和 API server-side fallback 合同，加入 beta 状态、类别拒绝、实际 served model 追踪字段，并更新本章的模型资料来源和汇总表。
- 压缩 Opus 5.5 小节中过度堆叠的 benchmark 数字，改为教读者核对评测时的 safeguards、fallback、实际模型和请求分母；未把发布方结果外推成本地或企业线上安全率。

## 研究证据

- 2026-11-27 复核 [Google SRE Handling Overload](https://sre.google/sre-book/handling-overload/)、[RFC 9110 §9.2.2](https://www.rfc-editor.org/rfc/rfc9110#section-9.2.2)、[OpenAI Agents SDK Models](https://openai.github.io/openai-agents-python/models/)、[LangGraph Fault Tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)、[Anthropic Fable 5.2 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-2)及 [Refusals and fallback API 文档](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)。知识事实和证据边界补入 `research/跨册专题/智能体与工具/agent-harness-failure-diagnostics-evidence-2026-11-18.md` 的 `2026-11-27 官方文档复核`。
- 框架文档支持各自运行合同，Google SRE 数值只代表其服务案例，RFC 只定义 HTTP 方法语义。Anthropic 的产品路由与 beta API server-side fallback 不可混为同一合同；这些来源都不证明本地 fallback 已安全。

## 静态验收与限制

- scoped `git diff --check` 通过；本章 32 个 Markdown 围栏标记成对；4 个相对 Markdown 链接均存在。
- 复核公式前的场景锚点、样例算术和符号口径；未运行书中代码。
- 本轮公式源码与含义已编辑，但尚未在 PDF/GitHub 等目标平台逐式视觉验收；不可标记公式渲染门禁完成。
- 本记录仅覆盖第十六章本轮教学方式与动态事实修订，不代表第八册或全书精修完成。下一步继续第十七章，再继续后续各册。
