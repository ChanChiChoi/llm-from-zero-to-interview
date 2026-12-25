# 第49章交接：资源利用率优化

## 状态

第49章正文、章节契约和研究证据记录已完成。按用户要求，没有读取既有 progress，也没有检查或构建 PDF。

## 文件

- 正文：`book-23-ai-infra/chapters/49-资源利用率优化-混部-抢占-弹性训练和低优先级队列.md`
- 契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/49-资源利用率优化-混部-抢占-弹性训练和低优先级队列.md`
- 研究记录：`research/book-23-ai-infra/book23-resource-utilization-scheduling-2026-12-02.md`

## 修订要点

- 区分分配率、GPU 活跃度、吞吐、有效产出与用户 SLO，不再用统一“有效利用率”门槛概括。
- 分开说明 Kubernetes Pod 抢占、Kueue Workload/queue 借用与 Fair Sharing。
- 明确抢占不自动做 checkpoint；写明 PyTorch TorchElastic worker group 重启、rank/world size 变化与恢复要求。
- 按 NVIDIA device plugin 说明 time-slicing 缺少显存隔离，指出 MPS 支持受版本/设备边界限制。
- 删除资源治理一票否决公式和大型合成 Python 审计 demo。

## 校验

- 正文与契约的 24 个二级标题完全一致。
- 正文无代码围栏；11 个外链均为 HTTPS；显示公式定界符成对。
- `git diff --check` 通过。
- 未运行测试、服务、模型或基准；未处理 PDF。

## 下一步

按书册顺序继续第50章“安全治理：密钥、权限、数据合规、供应链和模型访问控制”。第23册正文及6篇指南完成前不开始第24册。
