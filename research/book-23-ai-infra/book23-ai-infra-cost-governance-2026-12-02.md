# AI Infra 成本分摊与单位经济依据

检索日期：2026-12-02

## 发现

### FinOps 成本归因、共享成本与 showback/chargeback

FinOps Framework 将 allocation 定义为用账号、标签、层级及其他元数据把成本与用量映射到组织目标，并要求制定 allocation strategy、tagging strategy 和 shared-cost strategy。更细归因可结合 CMDB、observability 和 usage 数据。showback/chargeback 是不同组织可选择的成本展示/财务处理方式；FinOps 明确 chargeback 并非所有组织都需要，且受财务、会计政策影响。

来源：[FinOps Allocation](https://framework.finops.org/framework/capabilities/allocation/)，[Invoicing & Chargeback](https://www.finops.org/framework/capabilities/invoicing-chargeback/)

### Kubernetes 工作负载成本与 idle/overhead

OpenCost Specification 将集群成本分为资源分配成本、按用量计费成本和集群开销；workload costs 加上 idle costs 对应相关资产成本。idle 与共享成本可以单独呈现或按均摊、消耗比例、自定义指标分配。其资源计量及闲置定义属于 OpenCost 的规范模型，具体部署/云厂商 pricing source 会改变数值，不是通用财务计费标准。

来源：[OpenCost Specification](https://opencost.io/docs/specification/)，[OpenCost API](https://opencost.io/docs/integrations/api/)

### Unit economics 与技术成本和业务价值

FinOps Unit Economics 区分 resource-efficiency 单位指标（如每请求、每 workload、每 token）与 business-unit 指标（如每客户、每交易、每成功案件）；强调将成本与业务收益关联，不同 scope 的单位与目标需要文档化、定期校准，不应强行比较不同服务。其框架当前还把 AI 纳入技术类别，并把 token 单位与 workload/value metrics（如每个完成任务的成本）并列。

来源：[FinOps Unit Economics](https://www.finops.org/framework/capabilities/unit-economics/)，[FinOps for AI](https://www.finops.org/framework/technology-categories/ai/)

### 生成式 AI 成本核算

FinOps Foundation 当前 AI 相关资料指出，token 是有用的用量/计费单位，但需要与 workload、模型调用、结果和业务价值关联；对多步骤流程可以关注成功结果单位成本，并计入失败和丢弃运行已经产生的费用。AI 成本应按实际渠道区分 direct provider API、self-hosted infrastructure 及其相关成本，不把 token price 当作完整服务成本。

来源：[Managing AI Token Costs from Direct Model Provider APIs](https://www.finops.org/wg/token-economics-saas/)，[AI FinOps](https://www.finops.org/topic/ai-finops/)

## 证据边界

- FinOps Framework 是实践框架，不是财务会计准则；收费、成本中心、摊销、资本化和 chargeback 需服从组织财务政策。
- OpenCost 是 Kubernetes 成本测量和分配规范示例。其 GPU/CPU 资源成本、requests/usage 处理、idle/shared cost 算法不可直接视为云服务商账单或所有裸金属集群的计费真相。
- 生成模型提供商价格、GPU 价格、区域网络单价、折扣与合同条款会变化，本章不提供具体价格或节省比例。
- cost/request、cost/token、cost/successful task 有不同分子和分母；成功质量门槛、失败重试、闲置容量与平台开销是否分摊必须写清。
- 成本下降不自动证明业务价值提升；单位成本趋势应与同一 FinOps scope、质量、SLO、负载和价值指标一起解读。
