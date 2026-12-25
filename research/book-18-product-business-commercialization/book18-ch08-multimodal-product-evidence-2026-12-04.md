# 第十八册第八章：多模态产品资料复核（2026-12-04）

## 研究问题

为票据、文档、语音及其他媒体产品核对当前公开接口与风险边界，并确认章节中的 OpenAI Evals 生命周期信息、C2PA 版本引用和供应商限制。研究用于精修已有的任务契约—媒体处理—证据—验收主线，不据此更换章节范围或建立通用架构。

## 来源与证据边界

| 来源 | 2026-12-04 核对内容 | 能支持什么 | 不能支持什么 |
| --- | --- | --- | --- |
| [OpenAI Images and vision](https://developers.openai.com/api/docs/guides/images-vision) | 当前图像指南列出小字、旋转、精确空间定位、计数等限制，并指出图像处理可能涉及缩放。 | OpenAI 当前图像接口公开的处理说明和已知限制，可支撑“上传图像不等于每处细节都会被正确读取”。 | 其他 provider 行为、票据识别准确率或本地业务指标。 |
| [OpenAI Audio and voice](https://developers.openai.com/api/docs/guides/audio) | 新建会话式语音产品的文档入口先介绍 GPT-Live；Realtime API 仍作为可选会话/工具模型；文件转写、实时字幕、翻译和语音生成分别有独立工作流。 | OpenAI 当前接口家族的选择入口及其适用工作流。 | 所有语音产品都应采用 GPT-Live 或 Realtime。 |
| [OpenAI Realtime conversations](https://developers.openai.com/api/docs/guides/realtime-conversations) | WebRTC/SIP 由服务端管理输出音频缓冲并自动截断未播放部分；WebSocket 客户端需停止播放并发送截断事件。 | 指定 Realtime API 连接方式的打断与截断状态职责。 | 其他 provider 或不同客户端的实际体验表现。 |
| [OpenAI GPT-Live sessions](https://developers.openai.com/api/docs/guides/live-conversations) 与 [prompting](https://developers.openai.com/api/docs/guides/live-prompting) | GPT-Live 会话需要分别跟踪打断、会话关闭和播放交付；提示指令不能精确控制立即停止，模型可能短暂继续说话。 | 当前 GPT-Live 文档中的状态和交互行为提示。 | 用户自己的播放器、网络和设备已经正确处理中断。 |
| [OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 官方建议任务化定义目标、构建数据集与评估指标、结合人工判断校准自动评估，并持续增加真实分布中的案例。 | 一种产品评估实践建议，可支撑按任务目标、用户/合成样本、规则与人工验收形成回归集。 | 本章合成阈值对真实产品普遍适用。 |
| [OpenAI Evals migration guide](https://developers.openai.com/api/docs/guides/evals) 与 [Deprecations](https://developers.openai.com/api/docs/deprecations) | 官方文档确认 Evals API/dashboard 于 2026-11-30 关闭；迁移页介绍把既有样本、提示、grader 迁移到其他评估流程。 | 指定 OpenAI 托管 Evals 产品的当前生命周期状态；评估方法与平台应区分。 | 评估工作本身已停止或所有团队必须采用单一替代工具。 |
| [OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) | 2026 风险资料覆盖直接和间接注入，也涵盖图像、音频、视频等载荷，并强调外部内容、工具权限与副作用的组合风险。 | 多模态内容可成为不可信输入；降低后果需限制动作权限、要求高影响动作确认等架构措施。 | 任何一种检测器可以彻底消除提示注入。 |
| [NIST AI RMF Generative AI Profile (AI 600-1)](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence) | NIST 当前出版页仍列 2024-07-26 发布、2026-04-08 更新；说明该跨行业 profile 供自愿采用。 | 风险管理框架的出版身份、用途和自愿属性。 | 特定法域的法律结论、强制合规或产品认证。 |
| [C2PA Content Credentials 2.5](https://spec.c2pa.org/specifications/specifications/2.5/specs/ContentCredentials.html) | 当前规范入口为 2.5，定义通过签名关联的声明、manifest 与媒体资产处理/验证机制。 | 技术来源凭证的结构和验证范围。 | 内容事实真实、签署者拥有使用权，或没有版权争议。 |
| [Amazon Textract confidence-score best practice](https://docs.aws.amazon.com/textract/latest/dg/insights-confidence-score-best-practice.html) | AWS 文档将部分字段置信分作为人工复核路由信号，强调其为估计而非保证；建议在代表性样本上用人工标注比较候选阈值下的误收和复核量，并按字段风险校准。 | 一个供应商记录级/字段级文档抽取的具体实践实例：置信度与页面位置可辅助复核，阈值需要本地样本和代价来定。 | 其他文档解析服务的置信度含义、通用阈值或票据系统实测效果。 |

## 纳入正文的决定

- 更新过时的 Evals 关闭时间说明，保留自建样本、明确验收和持续评估的通用方法。
- 将“高字段准确率不代表任务成功”落到已给出的票据样本，通过任务分母、关键字段分布、人工复核和下一轮验证策略形成面试推理。
- 更新多模态风险引用到 OWASP 2026；语音供应商说明加入 GPT-Live 与 Realtime 的当前区分；图像和文档示例明确置信度只用于路由，不当作正确性保证。
- 本轮只做资料复核和静态正文修订，不运行多模态服务、API、benchmark 或模型评估。
