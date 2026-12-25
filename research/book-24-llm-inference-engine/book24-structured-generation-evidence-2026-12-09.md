# Structured Generation 与 Constrained Decoding：研究证据与版本边界

检索日期：2026-12-09  
目标章节：`book-24-llm-inference-engine/chapters/30-structured-generation与constrained-decoding.md`  
范围：SGLang 当前结构化输出入口、grammar backend、token mask、frontend choices、提示词与性能边界。

## 核心结论

1. SGLang 当前 Structured Outputs 文档公开 JSON Schema、regex、EBNF 等约束，并列出 XGrammar、Outlines、llguidance 后端。各 backend 支持范围不同；XGrammar 的 EBNF 路径有其 grammar 方言和版本边界。
2. 当前 low-level `/generate` Sampling Parameters 文档列出 `json_schema`、`regex`、`ebnf` 和 `structural_tag`。OpenAI 兼容文档展示 `response_format` 下的 JSON Schema/structural tag；frontend programming API 另有 `select(..., choices=...)`。因此不能把 `choices` 一概写成同一组 `/generate` grammar fields。
3. Constrained decoding 的通用流程是每个生成步依据约束状态产生 token mask，阻止选择会违反约束的 token；但 token 与字符边界不对齐，实际处理依赖 tokenizer 与 grammar backend。
4. SGLang 官方文档建议 prompt 也明确说明目标格式。结构或类型合法并不能推导出字段事实正确、业务规则成立或工具调用获授权；这由约束含义和应用验证共同决定。
5. Grammar 编译和逐步 mask 可能带来成本，XGrammar 通过编译、mask 缓存等方法降低开销，并在特定论文实验中报告低开销/高加速。不能把某一论文结论推广成所有 schema、backend、模型和硬件零开销。
6. 不同 backend 和实现可采用不同的 logits 处理顺序。资料支持“非法 token 不进入最终可选集合”，但章节不指定所有 penalty、temperature、top-k/top-p 与 grammar mask 的固定先后顺序。

## 来源与证据

| 来源 | 证据等级 | 支持内容 | 限制 |
|---|---|---|---|
| [SGLang Structured Outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs.md) | A：项目官方滚动文档 | 当前支持 JSON Schema、regex、EBNF；列出 XGrammar/Outlines/llguidance 能力差异；说明 structural tag；建议 prompt 同时说明输出结构 | 文档可能更新；支持类型和 API 路径按目标版本核对 |
| [SGLang Sampling Parameters](https://docs.sglang.io/docs/basic_usage/sampling_params.md) | A：项目官方滚动文档 | `/generate` 是 low-level endpoint；列出 `json_schema`、`regex`、`ebnf`、`structural_tag` 字段；当前文档称单个请求只使用一个约束参数 | 当前正文未把 `choices` 列作同一组 grammar fields；不要跨 API 推断字段完全相同 |
| [SGLang Frontend Language 教程](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md)与[官方 `api.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/lang/api.py) | A：项目官方文档/主分支源码 | frontend `select` 接受候选 choices；frontend 的抽象选择与 `/generate` structured-grammar 参数需区分 | 主分支接口会变化；不是所有入口都有同名 API |
| [SGLang OpenAI-compatible API 文档](https://docs.sglang.io/docs/basic_usage/openai_api.md) | A：项目官方滚动文档 | 作为兼容入口的总导航；结构化输出示例见其 Structured Outputs 页面 | API 兼容范围及字段支持以相应接口与部署版本文档为准 |
| [XGrammar Constrained Decoding 文档](https://github.com/mlc-ai/xgrammar/blob/main/docs/start/constrained_decoding.md) | A：后端官方文档 | 每个生成步提供 token mask；mask 限定 grammar 合法 token；grammar matcher 接受已生成 token 并更新状态 | 说明 XGrammar 的机制，不代表所有 backend 内部都完全相同 |
| [XGrammar 论文](https://arxiv.org/abs/2411.15100) | B：同行评审论文/研究记录 | 解释 token mask、字节级语法状态、tokenizer 边界错位与编译/缓存优化；报告限定实验中的性能结果 | 实验环境和 backend 特定，不能作为其他实现的 SLA |
| [SGLang `sampler.py` 当前主分支](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/sampler.py) | A：项目官方主分支源码 | 采样存在不同 backend/路径与配置分支 | 代码持续变动；章节不把某一路径的 logits 操作顺序写成通用 API 规则 |

## 章节修订约束

- 用退换货信息抽取贯穿示例，先解释下游程序为什么需要可靠字段，再讲 grammar 状态和合法 token。
- 将 `choices` 作为有限候选任务解释，区分 frontend `select`、regex/EBNF 和 low-level `/generate` 参数。
- 避免把 grammar mask 与 penalty、temperature、top-k/top-p 的所有处理步骤写成固定排序；只说明在最终 token 选择时不能放行违反约束的 token。
- 将性能写成实现和负载相关：可以观察 request-level TTFT、TPOT、E2E latency、CPU/GPU 利用率与错误率；若需 compile/mask 分解，应先确认当前后端是否暴露相应诊断数据。
- 将 schema/grammar 的作用限定为可描述的输出结构；事实检查、业务校验、权限与工具安全由应用负责。
- 将 streaming 中间片段可能不完整作为客户端协议设计问题；不要让下游把每个增量 chunk 当成完整 JSON 对象。
