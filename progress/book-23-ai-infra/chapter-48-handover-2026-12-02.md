# 第48章交接：AI Infra 成本治理

## 状态

第48章正文、章节契约和研究证据记录已完成。按用户要求，没有读取既有 progress，也没有检查或构建 PDF。

## 文件

- 正文：`book-23-ai-infra/chapters/48-成本治理-gpu成本-存储成本-网络成本和推理成本.md`
- 契约：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/48-成本治理-gpu成本-存储成本-网络成本和推理成本.md`
- 研究记录：`research/book-23-ai-infra/book23-ai-infra-cost-governance-2026-12-02.md`

## 修订要点

- 区分账单、usage、费率、workload attribution、idle/shared/overhead 分摊和单位成本。
- 结合 FinOps 与 OpenCost 说明 showback、chargeback、GPU/集群成本模型的实现边界。
- 将 AI token 用量与 cost/successful task、质量条件和多步骤 workflow 成本关联。
- 覆盖训练、推理、存储、网络、预算、异常告警、对账和优化验证。
- 删除成本治理一票否决公式和大型合成 Python 审计 demo；不写当前价格或虚构节省比例。

## 校验

- 正文与契约的 22 个二级标题完全一致。
- 正文无代码围栏；10 个外链均为 HTTPS；显示公式定界符成对。
- `git diff --check` 通过。
- 未运行测试、服务、模型或基准；未处理 PDF。

## 下一步

按书册顺序继续第49章“资源利用率优化：混部、抢占、弹性训练和低优先级队列”。第23册所有正文及6篇指南完成前，不开始第24册。
