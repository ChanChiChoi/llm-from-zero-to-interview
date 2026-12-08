# 第 19 册第 12 章：安全与合规证据边界

查阅日期：2026-12-04。以下只记录官方来源支持的版本和范围，不据此判断任何具体系统或组织的法律状态。

## 法规与治理框架

- [EUR-Lex：Regulation (EU) 2016/679 官方文本](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng/)。官方文本包含处理原则与依据、数据主体权利、删除条件及例外、向接收方通知更正/删除/限制处理、处理者责任、记录和第三国传输条款。仅凭工程事件日志不能判断特定组织是否受该法规约束，或某种处理依据、例外和传输机制是否适用。
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)。NIST 将 AI RMF 定位为自愿使用的风险管理框架；页面说明 AI RMF 1.0 正在修订。该框架不是法规，也不能证明某个部署或单次输出安全。
- [NIST AI 600-1：Generative Artificial Intelligence Profile](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)。官方页面列出该生成式 AI 配套资料及其 2024 年发布信息；它用于风险管理参考，不是特定系统的评估结论。
- [ISO/IEC 42001:2023](https://www.iso.org/standard/42001)。ISO 官方页面说明该标准要求组织建立、实施、维护和持续改进人工智能管理体系；页面列明第一版于 2023 年 12 月发布。采用或认证管理体系不自动证明一个具体模型输出或工具动作安全，此处属于适用范围边界。

## 内容来源凭证

- [C2PA Specifications 2.5](https://spec.c2pa.org/specifications/specifications/2.5/index.html) 与 [C2PA Technical Specification 2.5](https://spec.c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html)。当前规格页列出 2.5；技术规范将其定义为基于信任模型评估的、可加密验证的来源信息存储与访问机制。规范说明其验证凭证与底层资产的关联、格式和防篡改情况，不对来源断言作“好/坏”的价值判断。它不自行证明版权许可、隐私合规或来源陈述真实。
