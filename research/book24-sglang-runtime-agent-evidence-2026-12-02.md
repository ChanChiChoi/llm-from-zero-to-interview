# 第二十四册：SGLang Runtime、Agent serving 与架构比较证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 26–34 章；用于说明 SGLang 的公开定位、Runtime、RadixAttention、scheduler、structured generation、speculative decoding、Agent/tool 请求、与 vLLM 的比较和 mini-SGLang 教学边界。
- 来源分层：当前项目文档支撑当前公开接口；论文只支撑论文发表时的系统设计和实验；教学项目 README 只支撑该仓库快照的学习范围。

## 可支持的正文判断

1. SGLang 原论文将结构化程序执行、frontend/runtime、RadixAttention 和压缩状态机作为主要研究内容；论文结果是特定版本和 benchmark 的实验，不代表当前 SGLang 的完整实现或相对其他框架的普遍优势。
2. 当前 SGLang 是持续演进的模型 serving runtime，具备语言/多模态相关路径和多种 speculative decoding 入口。具体算法别名、参数和适配模型应固定到检索日期或 release。
3. RadixAttention/prefix sharing 的核心教学对象是共享前缀的 KV 复用及其 cache-tree 生命周期；命中可节省重复 prefix prefill，但会增加 cache 元数据、淘汰和并发资源管理问题。
4. Structured generation 的 grammar/schema 状态可能参与 token mask、采样和请求状态更新；具体 backend、性能开销和支持语法依赖版本及请求格式。
5. Tool use/Agent serving 需要把模型生成、协议解析、权限检查、外部工具执行和结果回灌分层；模型提出 tool call 不等于授权执行。Agent 多轮请求的 KV/session 复用、安全和幂等需要由具体 runtime 与宿主应用验证。

## 来源与用途

| 来源 | 版本/机构 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) | Zheng et al., 2023/2024 paper | 论文时点的 frontend/runtime、RadixAttention 和 structured generation | 不代表当前主分支全部实现或性能 |
| [SGLang documentation](https://docs.sglang.io/) | SGLang 当前在线文档 | 当前项目定位和功能入口 | 在线内容随主分支更新 |
| [SGLang repository](https://github.com/sgl-project/sglang) | 官方仓库 main | 当前开发源码和文档入口 | main 不是可复现 release |
| [SGLang adaptive speculative decoding docs](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) | 官方仓库 main，检索于 2026-12-02 | 当前 adaptive steps 的支持条件实例 | 条件可能改变；不能写成固定产品承诺 |
| [mini-SGLang](https://github.com/sgl-project/mini-sglang) | 官方教学仓库 | 轻量 runtime 的学习范围与简化 | 不代表完整 SGLang 的覆盖或性能 |
| [OpenAI-compatible server docs](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) | vLLM latest 文档 | 某个兼容 server 的公开参数边界 | “兼容”不等于所有端点/字段完全一致 |

## 未验证事项

- 本轮没有运行 SGLang，也没有比较同机、同模型、同请求分布下的吞吐或延迟。
- tool parser、grammar backend、prefix cache 和 speculative 参数要对照选定 release；不可仅凭论文或 README 推断所有组合都受支持。
- 本章可提出安全和幂等要求作为系统设计原则，但不能据此声称某个框架自动提供租户授权或外部工具安全。
