# 第六册第18章：GPT-6.2 Astra API 证据

记录日期：2026-11-26

## 研究问题与范围

核验第六册第18章引用的 GPT-6.2 Astra 受管 API 合同：上下文和输出预算、reasoning 配置、提示缓存和 token 费率、工具与会话状态、异步执行、后台响应、压缩及安全监控。目标读者是需要部署企业文档助手的初学者；证据用于说明当前公开接口边界，不用于推断模型内部结构，也不用于声称服务质量或生产性能。

检索平台为 OpenAI Docs 官方文档，访问日期为 2026-11-26；初始检索词：`GPT-6.2 Astra model context token limits`、`GPT-6.2 Astra API pricing long context`。随后沿模型页和指南交叉打开提示缓存、Reasoning、Conversation state、tool search、async tool calling、steering、background、compaction、misalignment monitoring 等官方页面核对具体行为。由于这些页面会更新，正文保留访问日期并要求部署前复核。

## 核对到的公开事实

- **模型额度与模态**：[GPT-6.2 Astra 模型页](https://developers.openai.com/api/docs/models/gpt-6.2-astra)列出总上下文 1,050,000 tokens、最大输入 922,000、最大输出 128,000；拒绝 `reasoning.effort="none"`；文本和图片输入、文本输出，不支持音频和视频。Reasoning tokens 会占输出额度并计入输出费；指南建议初始试验至少为 reasoning 和 output 合计预留 25,000 tokens。
- **推理配置**：[Reasoning 指南](https://developers.openai.com/api/docs/guides/reasoning)区分 `reasoning.mode`（`standard` / `pro`）与 `reasoning.effort`，二者独立。`pro` 会执行更多模型工作并增加 token 用量和费用，适用于评测证明收益值得成本和延迟的情况。具体 effort 支持范围按模型页判断。
- **价格与长输入门槛**：[API Pricing](https://developers.openai.com/api/docs/pricing)与[模型页](https://developers.openai.com/api/docs/models/gpt-6.2-astra)列出 Standard 短上下文每百万 token：输入 $8、缓存读 $0.40、30 分钟缓存写 $10、12 小时缓存写 $20、输出 $40。输入超过 272K 时，整次请求输入/缓存费率翻倍，输出费率乘 1.5；不是只给超额部分加价。模型页还列出 Batch 为 Standard 的一半、Fast 为两倍；Ultrafast 在 2027-03-01（太平洋时间）前后倍率不同。符合资格的 2 小时和 8 小时后台完成窗口分别低于 Standard 30% 和 40%。
- **提示缓存**：[Prompt caching 指南](https://developers.openai.com/api/docs/guides/prompt-caching)说明缓存复用依赖完全匹配的渲染前缀；GPT-5.6 及后续模型的最小可缓存前缀是 1,024 个可见输入 token，隐藏的系统内容不计入该下限。缓存命中并非仅凭请求“很长”即可保证，应从 usage 中检查缓存读写类别。
- **会话与状态更新**：[Conversation state](https://developers.openai.com/api/docs/guides/conversation-state)要求手工串接响应时保留完整、可回放的输出项（包括 reasoning 项）及原顺序。Reasoning 指南说明，受支持的 GPT-6+ 模型可在 Responses API 的 standard 单代理模式中用 `configuration_update` 更新后续 effort 或输出格式；更新须放在下一条用户消息之前。
- **工具搜索和异步工具**：[Tool search](https://developers.openai.com/api/docs/guides/tools-tool-search)说明可将部分函数标为 `defer_loading`，通过 tool search 按需加载；加载出的 schema 是可调用接口信息，不构成应用授权。 [Async tool calling](https://developers.openai.com/api/docs/guides/async-tool-calling)只适用于 GPT-6 Astra 及后续模型的应用自执行 function/custom tools，不适用于托管内置工具；`task_handle` 在同一对话内需唯一，完成的 handle 也不能重用，结果通过原始 `call_id` 返回。
- **steering 与后台响应**：[Mid-turn steering](https://developers.openai.com/api/docs/guides/steering)仅通过 GPT-6 系列 Responses WebSocket 支持。`response.steer.accepted` 只表示输入已排队，不代表模型已响应；steering 不会重写已发出的内容或撤销已启动工具。[Background mode](https://developers.openai.com/api/docs/guides/background)用于后台完成整个 Responses 请求，与应用自建工具的异步任务不同；后台处理期间会临时加密保存响应数据，即使 `store=false` 或启用 ZDR 也如此。
- **压缩路径**：[Compaction 指南](https://developers.openai.com/api/docs/guides/compaction)区分 Responses 内的 `compaction_trigger`、自动 `context_management` 压缩和独立 `/responses/compact`。显式 trigger 返回的 compaction item 不携带此前 `additional_tools`，已有设置要通过新的配置更新恢复；独立 compact 对含 `configuration_update` 的历史要先另存设置并移除更新项，工具定义也要在后续请求重新提供；其返回窗口按规范应完整传给下一次 Responses 请求。
- **误校准监控**：[Misalignment monitoring 指南](https://developers.openai.com/api/docs/guides/safety-checks/misalignment-monitoring)说明：持久化 reasoning、WebSocket 或 OpenAI compaction 的 Responses 请求可以阻断后续执行；其他 Responses 请求可经配置 webhook 告警但不会自动停止；Chat Completions 不在该机制覆盖范围。流式请求可能在已有输出后再报错；停止请求不会撤销先前操作，也没有通用的会话恢复接口。当前指南未在 GPT-6.2 Astra 模型页逐项列出监控覆盖状态，因此正文提示上线前确认目标模型和项目是否适用。
- **技能说明**：[Rethinking skills and prompts for GPT-6 Astra](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra)把 skills、`AGENTS.md` 和任务提示说明为影响模型工作方式的指令形式。正文将“说明文件本身不授予应用数据或生产操作权限”作为通用应用架构原则，未把它当作 Astra API 权限机制的文档承诺。

## 适用边界

模型页、价格页和接口指南支持的是访问日期对应的公开合同；它们不保证账号资格、区域可用性、服务等级、未披露模型实现或生产性能。本章的合同审阅输入 token、$3 job 上限、不同 effort 的通过数与费用、质量门槛和工具账本均为教学假设；它们不是 OpenAI 性能评测或真实账单。估算代码只算模型 Standard token 费，没有执行 API 调用，也没有纳入工具、应用基础设施、人工成本或合同折扣。
