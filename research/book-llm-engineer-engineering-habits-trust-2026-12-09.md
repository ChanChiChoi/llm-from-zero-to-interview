# 补充篇第 66 章正文研究记录

## 范围与日期

- 检索日期：2026-12-09。
- 主题：代码评审变更范围、LLM 应用评测、日志与 trace、敏感信息保护、事故复盘。
- 读者：在团队中开发或维护大模型应用的工程师；用于说明可执行工程习惯，不建立特定公司的流程规范。

## 核验发现

1. Google Engineering Practices 将合适的代码评审变更描述为一个自洽改动，并建议随逻辑变更提供相关测试；文档同时说明没有一刀切的行数标准。正文引用该实践支持“让变更易理解和验证”，未推广其具体行数或组织政策。
2. OpenTelemetry 将 traces、metrics、logs 作为观察系统活动的不同信号；trace 可表示请求经过应用的路径。正文借此解释三类信号的用途，不规定具体字段或后端。
3. OWASP Logging Cheat Sheet 指出应用日志可服务于调试、性能和安全场景，也可能包含个人、商业或技术敏感信息，因此需要限制访问、脱敏并保护传输与存储。正文据此强调诊断需要与数据保护同时考虑。
4. OpenAI Evaluation Best Practices 将 LLM 应用评测描述为任务化、持续迭代的过程，建议从目标、数据、指标、比较到持续评测，并关注模型交互和工具使用中的不同不确定性。正文作为一种厂商指南引用其一般实践思路，不要求使用特定供应商工具。
5. Google SRE 的 postmortem 资料将事故复盘目标放在记录事件、理解促成原因和安排减少复发风险的行动，并强调避免把复盘变成指责。正文采用“时间线、系统因素、负责人和完成信号”的实践组织方式。

## 来源与边界

| 来源 | 核验内容 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [Google Engineering Practices: Small CLs](https://github.com/google/eng-practices/blob/master/review/developer/small-cls.md) | 自洽改动、相关测试、评审理解成本 | 提交说明和评审可读性实践 | Google 的开发流程，具体提交大小按团队判断 |
| [OpenTelemetry Signals](https://opentelemetry.io/docs/concepts/signals/) | traces、metrics、logs 的概念和用途 | 可观测信号的基础区分 | 不规定项目的 schema、保留策略或供应商后端 |
| [OWASP Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) | 日志使用和敏感信息保护 | 日志最小化、脱敏、权限及保护原则 | 需结合适用法律、数据分级和组织政策落实 |
| [OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 任务评测、持续评测、工具与模型不确定性 | LLM 应用评测的实务建议 | 厂商指南，非唯一实现或标准 |
| [Google SRE: Postmortem Culture](https://sre.google/sre-book/postmortem-culture/) | 记录事故、理解原因、推动预防行动和避免指责 | 事故复盘的工程实践 | Google SRE 经验，不代表每类组织的同一流程 |

## 未验证边界

- 未对任一代码评审、可观测性、评测或事故复盘流程做本地实施验证。
- 未指定适用于所有项目的日志字段、采样比例、保留周期、评测规模或复盘触发门槛。
- 示例中的工具、流程和判定方式应以读者的团队规范、数据政策和风险级别为准。
