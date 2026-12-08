# 第十八册第五章：企业安全资料状态复核（2026-12-04）

## 本轮核对

本章以企业客服 Copilot 为例，讲身份授权、数据版本、动作权限、审计和上线责任。本轮确认引用的 NIST 与 OWASP 风险资料在当前日期的状态。

| 来源 | 核实结果 | 适用范围 |
| --- | --- | --- |
| [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) | NIST 页面当前说明 AI RMF 1.0 正在修订，并关联生成式 AI 风险画像。 | 自愿性风险管理框架入口；不证明产品合规、安全或通过验收。 |
| [NIST SP 800-207：Zero Trust Architecture](https://csrc.nist.gov/pubs/sp/800/207/final) | 官方出版页面列出 2020 年 8 月最终版及其不基于网络位置默认信任的架构描述。 | 支持“身份验证与授权针对企业资源执行”的架构背景；不是 LLM 专用配置指南。 |
| [OWASP GenAI LLM Top 10 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/) | OWASP GenAI 项目页提供 2026 年 LLM 应用风险指南。 | 社区风险发现与讨论入口，不是安全认证，也不替代企业自身威胁建模。 |

## 本轮结论边界

- NIST 修订状态和 OWASP 年版已在正文更新为 2026-12-04 快照。
- 客服 Copilot 的授权、审计、延迟和离线测试数字均为明确标注的教学构造，不是生产安全证明。
- 本轮没有对任何企业系统进行渗透测试、IAM 配置检查或合规评估。
