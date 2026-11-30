# 第 23 章 MCP 授权、安全与信任边界

本章按现行 MCP 规范区分协议授权范围、Host 用户同意、Server 下游凭证和本地/远端部署风险，避免把 MCP OAuth 描述成完整企业授权系统。核心来源为 MCP `2026-07-28` Authorization 规范与 Security Best Practices；规范强制项、维护者安全建议和应用级控制必须分开标记。

## 23.1 Host、Client、Server 与用户同意

本节说明 MCP 允许连接到数据访问和代码执行能力，Host 需要让用户理解其暴露的数据和操作，并在高影响场景保留拒绝/确认控制。协议设计的 Tools user interaction 建议不强制唯一 UI，具体同意和审批机制由产品/组织落实。

## 23.2 HTTP Authorization 与 OAuth 资源边界

本节梳理适用 HTTP transport 的 MCP Authorization 流程、resource server 身份、令牌受众/资源范围与作用域最小化。stdio 和所有本地 server 不自动落入同一 OAuth 流程；认证令牌有效也不等于目标业务对象和动作已授权。

## 23.3 Token Passthrough 与 Confused Deputy

本节聚焦 MCP proxy 接入第三方 API 时错误 audience、转发上游 token、共用 client identity 和 consent 混淆所导致的权限/审计问题。官方指导将 token passthrough 定为反模式，并按当前版本更新 DCR 相关边界；具体风险需写清发生条件，不能泛称每个代理都必然脆弱。

## 23.4 远端和本地部署的攻击面

本节区分 Streamable HTTP 的 URL、认证、SSRF/redirect/header 路由风险，与 stdio 启动本地进程时的命令、环境变量、文件权限和 Host 进程权限风险。认证端点和 transport 的风险来自具体部署方式；安全指南中的攻击场景需对应版本与适用条件。

## 23.5 协议边界之外的控制

本节把业务授权、凭证生命周期、资源级策略、工具风险分级、提示注入抵御、审计和人工审批分配给 Host、MCP Server owner、Runtime 与组织平台。MCP authorization、User consent、模型输出约束三者不能互相替代，跨层安全责任在第十二/十三/四十二章进一步分工。
