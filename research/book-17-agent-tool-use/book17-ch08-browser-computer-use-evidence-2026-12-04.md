# 第十七册第八章：Browser 与 Computer Use Agent 研究证据

## 研究问题与范围

核对解释 UI Agent 网页/桌面执行边界、页面定位、提示注入防护、任务级验证所需的事实，以及当前可引用的 Browser/Computer Use benchmark 和工具文档版本。

检索日期：2026-12-04。检索入口包括官方 OpenAI、Anthropic、Playwright、OWASP 文档，ICLR/原始论文页面及 OSWorld-V2 官方仓库。使用的关键词包括 “computer use tool safety”, “browser use toolset”, “Playwright locator actionability”, “prompt injection webpage”, “WebArena benchmark”, “OSWorld 2.0” 和 “osworld-v2.1 release”。

## 工具接口与执行责任

### OpenAI：Computer Use 与 Browser Use

- [Computer use | OpenAI API](https://developers.openai.com/api/docs/guides/tools-computer-use)，2026-12-04 查阅。文档把 ComputerToolset（截图、鼠标/键盘操作）与 BrowserToolset（读取网页文字、使用网页控件）作为不同路径说明。应用提供读取环境或执行允许动作的 driver，并负责会话、权限和清理；收到动作请求后由应用执行，再把新截图/状态返回。文档要求检查实际应用结果后再报告完成。
- 同一文档的安全建议包括：在隔离浏览器或 VM 中运行、限制站点与动作、把屏幕文字当不可信输入、对购买/数据传输/破坏性变更等后果明显的动作保留确认、限制步骤/时间/成本并验证结果。它支持宿主层约束和任务后验证的工程建议，不证明模型在任意页面可靠。
- [Agents API computer use](https://developers.openai.com/api/docs/guides/agents-api/tools/computer-use)，2026-12-04 查阅。它描述托管环境路径以及会话动作和截图回传方式；此接口的具体契约需按部署时版本核对，不与 SDK ComputerToolset 混称。

### Anthropic：客户端 Computer Use 工具集

- [Computer use tool | Claude Platform Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool)，2026-12-04 查阅。当前公开文档示例的工具集标识为 **computer_toolset_20260801**，包含 screenshot、click、type、zoom 等成员；模型发出 tool-use 后由应用在其控制的运行环境执行。网页任务有更窄的 Browser Use 工具路径。
- 文档建议使用最小权限的专用 VM/容器，避免向模型暴露敏感数据，限制互联网域名，并在人身或业务后果明显的操作前请求人工确认；文档同时提示网页或图像中指令可能影响模型行为。该页面是工具行为和安全建议来源，不代表对任意应用的安全保证。

## 页面定位与动作前检查

- [Playwright Locators](https://playwright.dev/docs/locators)，2026-12-04 查阅。官方指南优先推荐面向用户的角色、标签和可访问名称等 locator；可按角色及名称限定目标，并在动作时重新定位页面元素。此建议支持语义定位相较固定坐标更容易解释的工程做法，但不保证网页标签正确。
- [Playwright Auto-waiting / Actionability](https://playwright.dev/docs/actionability)，2026-12-04 查阅。对 locator click，Playwright 会检查唯一元素、可见、稳定、可接收事件、启用等条件，并在超时后失败。这是具体框架的实现行为；这些检查不等于业务权限检查，也不能证明点击后的业务状态已达成。

## 不可信页面内容与提示注入

- [OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)，2026-12-04 查阅。定义覆盖网页、工具输出、图片等不可信输入，并说明 Agent 工具权限会放大输入注入的外部影响；建议以系统架构、最小权限、凭据留在受信任应用代码和动作执行时的确定性策略来限制后果。该来源支持将网页内容视为数据、不能授予新权限，以及仅靠提示词不足以构成防护的表述。

## Benchmark 与版本边界

- [MiniWoB++ 原始论文](https://arxiv.org/abs/1802.08802)，2018。受控网页交互训练/任务环境来源；适合作为低层交互 benchmark 入口，不等于复杂企业工作流。
- [WebArena, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4410c0711e9154a7a2d26f9b3816d1ef-Abstract-Conference.html)，2024。论文给出可复现的多类网站环境与功能完成任务；结果范围受其特定站点、任务、agent 和评测设置约束。
- [OSWorld 2.0 论文](https://arxiv.org/abs/2606.29537)，2026-06。论文定义 108 项长流程 computer-use 工作流，覆盖日常与专业任务。论文结果不能自动等同于后续 release 的运行结果。
- [OSWorld-V2 官方仓库与 osworld-v2.1 release](https://github.com/xlang-ai/OSWorld-V2/releases/tag/osworld-v2.1)，2026-12-04 查询。仓库将 osworld-v2.1 标为推荐 release，并要求复现实验固定匹配的代码、任务、资产、模拟站点和 provider image。论文定义的 OSWorld 2.0 工作负载与 v2.1 环境版本是不同的证据身份，论文分数不能标成 v2.1 结果。

## 证据边界

上述工具文档和 benchmark 只支持其发布时公开的接口、评测环境与建议。它们不能证明企业页面上的 locator、身份隔离、确认流程、sandbox、提示注入拦截或业务结果 verifier 已足够可靠。账单月份、状态、记录数和 CSV 文件等示例值是合成教学数据，不来自这些来源，也不是本地实测结果。质量、延迟、成本和安全效果需在目标站点、模型/工具版本、账号权限和故障条件下独立测量。
