# 第 23 册第 14 章精修记录（2026-12-08）

## 本次目标

面向零基础读者，以“团队在共享 GPU 集群上使用受限数据训练模型”为贯穿场景，解释如何从身份与 API 权限一路建立到 GPU、网络、数据、密钥、模型产物和日志的隔离边界，并用执行证据验证规则是否生效。

## 修改文件

- 正文：`book-23-ai-infra/chapters/14-多租户隔离-资源隔离-权限隔离和数据隔离.md`
- 研究证据：`research/book-23-ai-infra/book23-multi-tenant-isolation-2026-12-02.md`，追加 2026-12-08 官方资料复核。

## 教学调整

- 将威胁模型、隔离架构、RBAC、admission、资源、网络、运行时、GPU、数据、Secret、产物、镜像和审计串成一次训练任务的执行路径。
- 用 Namespace、quota、NetworkPolicy、Secret 静态加密等单项控制说明其覆盖范围和剩余边界。
- 增加 workload 创建权限可能间接使用同 Namespace Secret/ServiceAccount 的排查路径。
- 将策略配置与数据面执行分开，明确每个边界可查的证据类型。
- 保留 02a 的 14.0–14.19 锚点，并直接替换原章节正文。

## 研究依据与边界

2026-12-08 复核 Kubernetes 多租户架构、RBAC、NetworkPolicy、Pod Security、ResourceQuota、Secret 与 at-rest encryption 文档，以及 NIST AI RMF Generative AI Profile。没有在目标集群配置或测试 RBAC、CNI、CSI、准入、沙箱、Secret provider 或跨租户日志隔离；组织的数据分类、合同和法定义务仍需按具体环境确定。

## 静态检查

- `git diff --check` 对正文和研究记录通过；未跟踪进度记录也单独检查了尾随空格和冲突标记。
- 正文 14.0–14.19 H2 与 02a 对应标题逐项一致；代码围栏成对，本地研究链接存在。
- 未运行测试套件、PDF 构建或集群安全测试。

## 后续

第 23 册后续章节仍待逐章审阅。本章完成不表示本册或书系精修完成。
