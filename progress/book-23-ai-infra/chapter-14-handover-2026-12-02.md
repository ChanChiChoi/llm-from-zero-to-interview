
# 第 14 章交接记录（2026-12-02）

- 章节：第 14 章《多租户隔离：资源隔离、权限隔离和数据隔离》
- 状态：正文与章节大纲已重写；本轮静态核对通过。
- 正文：`book-23-ai-infra/chapters/14-多租户隔离-资源隔离-权限隔离和数据隔离.md`
- 章节大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/14-多租户隔离-资源隔离-权限隔离和数据隔离.md`
- 研究记录：`research/book-23-ai-infra/book23-multi-tenant-isolation-2026-12-02.md`

## 本轮处理

- 从固定层级清单改为威胁模型驱动的隔离选型，覆盖共享 Namespace、工作负载 Namespace、虚拟控制面、专用集群和资源池。
- 区分 RBAC、工作负载准入、资源配额、NetworkPolicy、Pod Security、数据授权、Secret、镜像和审计的职责及数据面执行条件。
- 修正 Secret 默认存储边界；说明 Base64 编码与静态加密的区别、etcd 加密、API 授权和 Pod 间接访问路径。
- 修正“模型自动继承训练数据最高等级”的绝对表述，改为基于来源、用途、许可和隐私风险评估管理产物。
- 删除自造覆盖率/准入公式、固定阈值、1 个完整样本加 16 个坏样本的审计脚本和模拟输出。
- 依据 Kubernetes 官方多租户、安全、RBAC、NetworkPolicy、Pod Security、Secret 文档及 NIST AI RMF GenAI Profile 记录证据。
- 未运行正文代码示例或构建 PDF。

## 核对与下一步

- 静态 Markdown 检查和 `git diff --check` 通过；正文链接均为可访问的官方来源链接。
- 章节标题与目录既有标题一致，无需修改目录。
- 下一步按顺序处理第 15 章，继续只处理第 23 册。
