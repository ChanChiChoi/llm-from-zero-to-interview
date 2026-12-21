# 第六册第 1 章：部署总览研究证据（2026-12-09）

## 研究问题

本章把模型服务部署讲成从请求约定、输入格式、请求执行到压测和验收的一条工程路径。研究重点是核对服务目标、聊天输入格式、输入/输出负载估算、prefill/decode 分工和分离部署的证据边界。

## 核心证据

1. **服务目标要对应可测量的用户体验。** Google SRE 将 SLO 定义为由服务指标衡量的目标值或范围；用户面向服务常关注可用性、延迟和吞吐，也指出系统应关注正确性，但正确性不一定由基础设施团队单独负责。该来源支持正文把延迟/可用性和任务答案质量分开验收，不支持为所有服务指定统一阈值。  
   来源：[Google SRE, Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)

2. **聊天消息格式由具体模板和 tokenizer 决定。** Hugging Face Transformers 文档说明，聊天模板将带有 role/content 的消息转换为 token ID，并可能加入生成标记；工具或文档参数是否有效还取决于所用模板是否支持。该说明只代表该文档所描述的 Transformers 接口，实际模型应检查随模型提供的 tokenizer/processor 配置。  
   来源：[Hugging Face Transformers, Chat templates](https://huggingface.co/docs/transformers/en/chat_templating)

3. **服务基准测试必须绑定请求数据与运行条件。** vLLM 提供面向在线 serving 的 benchmark CLI，并允许指定请求数据集和负载参数。工具入口本身不证明某组吞吐数字可迁移到另一模型、设备、版本或请求分布。  
   来源：[vLLM, Serving benchmark](https://docs.vllm.ai/en/stable/cli/bench/serve/)

4. **prefill/decode 分离涉及 KV 状态传递，功能成熟度与实现版本有关。** vLLM 当前官方文档描述以不同实例处理 prefill 和 decode，并通过 connector 传递 KV Cache；文档将该功能标注为 experimental。它支持“分离会引入状态传输与协调成本、需按版本验证”的工程边界，不支持“分离部署必然改善延迟或吞吐”的普遍结论。  
   来源：[vLLM, Disaggregated Prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)

5. **KV Cache 管理和 prefill/decode 资源拆分是不同研究问题。** PagedAttention 论文讨论 KV 状态的分页管理；DistServe 论文研究按 prefill/decode 划分资源池及其在论文负载下的系统目标。两者的实验结果均受具体模型、硬件、负载和实现限制。  
   来源：[PagedAttention](https://arxiv.org/abs/2309.06180)；[DistServe](https://arxiv.org/abs/2401.09670)

## 未验证边界

- 章内 workload 数值仅为手算教学设定，不是生产流量或 benchmark 结果。
- 未在目标 GPU、推理引擎、软件版本或真实请求轨迹上测量吞吐、延迟、显存、成本或 GPU 数。
- 官方在线文档会更新；涉及配置和功能成熟度时，应按实际部署版本重新核验。
- 未对任何真实数据、日志、服务策略、工具权限或发布流程进行本地实施检查。

