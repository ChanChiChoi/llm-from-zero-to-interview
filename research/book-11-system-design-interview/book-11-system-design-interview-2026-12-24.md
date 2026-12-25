# 第十一册大模型系统设计面试：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第十一册本轮精修核对 2026 年推理服务集群、缓存/路由、调度观测与 Agent/视频系统设计资料。来源按官方/项目文档、论文、工程文章和厂商教程分层；项目自报基准与厂商教程不当作目标系统保证。

## 1. 集群级前缀缓存、路由与 P/D（SGLang/llm-d 官方文档）

- 2026-12-24 访问 SGLang 文档《llm-d》：单实例 SGLang 的 RadixAttention 最大化副本内前缀复用，但多副本在轮询负载均衡下会把相关请求分散、降低缓存局部性；llm-d 作为 Kubernetes 原生分布式推理框架提供前缀感知路由、全局 KV 索引与分层卸载（CPU/SSD）、prefill/decode 分离、按队列/真实推理需求的自动扩缩容、多租户公平/优先级调度和统一控制平面。文档称该项目由 Red Hat、Google Cloud、IBM Research、CoreWeave、NVIDIA 等发起，部分能力是 SGLang 资源池的“完善路径”，多节点广域专家并行目前仅 vLLM 支持（以页面当前状态为准）。
- 同一页面报告：在“Prism”生产规模基准的一个 Llama 3.1 70B 配置中，前缀感知路由相对轮询负载均衡约 3 倍输出吞吐和 2 倍更快 TTFT。这是项目文档自报的特定模型/硬件/负载结果，不能外推为通用收益；正文第 13 章 13.11.3 与 13.14 已按此边界引用。来源：https://docs.sglang.com.cn/docs/advanced_features/llm-d （访问于 2026-12-24）。
- SGLang 文档《Hyperparameter Tuning》：给出吞吐/队列/KV 观察入口，包括 #queue-req、token usage（KV pool 利用率）、decode batch 请求/token 数，以及 --schedule-conservativeness、--mem-fraction-static、--enable-dp-attention 等调度/KV 预留参数；文档称 token usage>0.9 是良好利用、队列长期为 0 可能是提交过慢、KV pool full 会撤回请求，并提醒 DP attention 下 schedule_conservativeness 在启动时被乘 0.3 等实现细节。页面默认值/参数名/行为随版本变化；正文第 4 章 4.18 与 4.24 按版本化调参入口引用，不把它写成通用最优值或性能保证。来源：https://docs.sglang.com.cn/docs/advanced_features/hyperparameter_tuning （访问于 2026-12-24）。

## 2. 系统设计相关检索线索（未作为正文事实）

- 2026 年视频生成部署教程（百度云开发者文章）描述长耗时/高显存/大产物场景的异步任务队列、GPU 实例与模型分实例隔离、对象存储 + 生命周期清理、并发/队列上限/超时重试/幂等、分难度测试集与“资源-日志-模型能力”三层排查。作为第 9 章已有设计逻辑的工程对照；厂商教程与产品导向，未独立复现其配置/效果，不写入正文数字。
- 2026 年 Agent 工具调用安全沙箱文章（火山引擎开发者社区）讨论 indirect prompt injection、confused deputy、OBO 最小权限、服务端上下文注入、Pydantic/SSRF/路径/SQL 校验、gVisor/Firecracker microVM 沙箱、HITL 审批与预算熔断。第 6/12 章正文已覆盖同类原则；该文是工程文章，仅作检索线索，不当作标准/独立评估，也未把其代码片段写入正文。
- 既有章节引用的 DistServe（arXiv:2401.09670）、Mooncake（arXiv:2407.00079）、Sarathi-Serve（arXiv:2403.02310）、Orca、PagedAttention、vLLM/SGLang 文档、RFC 9110/9111、OpenTelemetry 等继续作为各自机制/协议证据；论文与官方文档均绑定版本、硬件、负载与实现，不证明其他系统的容量/质量/成本。

## 3. 使用边界

- 第 4/13 章新增的 llm-d/SGLang 文档内容属于项目/引擎文档与自报基准；正文明确标注“特定配置/版本、不能当通用保证”。目标集群需按自己的模型、硬件、长度分布、租户隔离、缓存策略与压测验证。
- 第十一册的教学案例（澜沧、白鹭、澄明、星河、砚桥等）及其中的 QPS、延迟、成本、命中率、质量数字均为教学假设，不是生产测量；章节代码/公式/流程未在本轮运行或做目标平台渲染。
- 缓存/路由、Agent 权限、视频生成、评估/标注平台的设计判断依赖具体政策、合同、数据许可和安全风险，本册只给架构与证据方法，不构成法律/合规意见。
