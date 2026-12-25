# 第24章交接：训练平台权限、安全和审计

- 日期：2026-12-02
- 章节：book-23-ai-infra/chapters/24-训练平台权限-安全和审计.md
- 状态：正文及配套章节契约、研究记录已修订；静态 Markdown、链接、代码围栏与 git diff --check 核对通过。
- 本册顺序：第1–24章已推进；下一项是第25章“训练平台系统设计面试题”。第23册共有63章，本记录不表示整册完成。

## 本章处理

- 将原先安全模块清单重组为从威胁模型、身份与授权，到数据、资源、供应链、运行时、凭据、网络、日志、artifact、审计和响应的完整任务生命周期。
- 移除无来源的安全覆盖率公式、过度授权比例阈值、固定审计留存天数和大段玩具安全审计器。
- 校正 artifact 分类传播：由组织策略和风险评估决定，降级/发布应可追踪；不声称所有模型权重必然等同原始数据等级。
- 说明创建 Kubernetes workload 的间接权限、Secret 静态加密需显式配置、Pod Security 不等于 sandbox、NetworkPolicy 的 CNI 和 L7 边界、API audit 的服务覆盖边界。
- 区分镜像 digest、签名/attestation、provenance 与漏洞扫描的证据用途。
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/24-训练平台权限-安全和审计.md
- 研究记录：research/book-23-ai-infra/book23-training-platform-security-2026-12-02.md

## 来源

- Kubernetes RBAC、ServiceAccount、Secrets、静态加密、Pod Security、NetworkPolicy、Audit、Images 官方文档。
- SLSA Build Provenance 1.2 规范。
- 技术结论与未验证边界见本章研究记录。

## 校验

- 章节已重写；静态 Markdown/链接/代码围栏检查与 git diff --check 均通过。
- 未运行示例或测试；未读取或构建 PDF。
