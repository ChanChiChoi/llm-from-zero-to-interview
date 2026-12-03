# 第二十四册：MTP、推测解码与模型协议适配证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 61–66 章；区分 MTP 训练目标、draft/verify serving、EAGLE/EAGLE3、NEXTN、DSpark/DFlash、acceptance length 和 tokenizer/protocol fit。
- 本轮核对 vLLM、SGLang、DeepSeek 的官方文档/仓库及论文。没有下载权重、运行目标硬件或复现厂商性能结果。

## 可支持的正文判断

1. MTP 是一种训练/模型结构路线，可为 serving 提供未来 token 候选；它本身不等于完整推测解码 runtime。候选构造、target 验证、接受/拒绝采样、状态提交与回滚属于服务算法。
2. Speculative decoding 的收益依 target 与 draft 的调用成本、接受长度分布、批量形状、硬件、采样配置和 workload。平均接受长度不能单独推出端到端 speedup；低 QPS 的 memory-bound decode 也不能代表高 QPS 情形。
3. vLLM 当前文档覆盖多种算法路径，包含 EAGLE、MTP、DFlash/DSpark 等版本化接口；参数、checkpoint layout、sampling mode 和 model support 必须按选定 release 核对。文档列出配置不证明目标 checkpoint 已在目标环境端到端验收。
4. EAGLE/EAGLE-3 使用额外候选结构；论文结果和模型适配范围属于相应实验。公开训练/评估代码或权重存在，不等于所有 serving framework 都支持所有 checkpoint。
5. DeepSeek DeepInfer 的 `DEEPINFER_USE_NEXTN_DECODE`、`DEEPINFER_ENABLE_MTP_VARLEN` 等变量是该仓库/实现的专用控制面；不能视为跨框架 NEXTN 标准。仓库文档中自报的 benchmark 只适用于其公开环境与测量流程。
6. DSpark 是附加/候选生成模块的具体实现路线，公开模型卡和代码可支撑其接入方式与证据层级；厂商自报 speedup 不可外推为所有模型、硬件、请求分布或 serving framework 的承诺。
7. Model/protocol fit 至少要核验 tokenizer 与 revision、chat template、特殊 token、tool-call 编码、stream event 和 cache/session 状态契约。API 可连通不等于 token 语义、工具调用或质量等价。

## 来源与用途

| 来源 | 机构/版本 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [vLLM speculative decoding docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/) | vLLM latest，检索于 2026-12-02 | 当前方法和配置入口、MTP/DFlash/DSpark 的实现实例 | latest 会变；需锁定 release 与 checkpoint |
| [vLLM MTP guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/) | vLLM latest | native MTP 路径的使用示例 | 支持模型受具体 release 限制 |
| [SGLang speculative decoding docs](https://github.com/sgl-project/sglang/tree/main/docs/docs/advanced_features) | SGLang official main | 当前 speculative/adaptive docs 入口 | 主分支文档非固定 release |
| [SGLang adaptive speculative decoding](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/adaptive_speculative_decoding.mdx) | SGLang main | 当前适配算法、top-k 和回退条件 | 只描述当前文档支持范围 |
| [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2306.08007) | Li et al., 2023 paper | EAGLE 方法动机与论文实验 | 实验限论文中的模型和 workload |
| [EAGLE-3 paper](https://arxiv.org/abs/2503.01840) | Li et al., 2025 preprint | EAGLE-3 方法与论文实验 | 指标只限论文 workload/configuration |
| [DeepSpec official repository](https://github.com/deepseek-ai/DeepSpec) | DeepSeek official repo | 训练/评测代码与公开 checkpoint 的证据入口 | 不证明目标 runtime/硬件已通过 |
| [DeepInfer repository](https://github.com/deepseek-ai/DeepInfer) | DeepSeek official repo main | DeepSeek serving implementation 与环境变量 | 产品/仓库专用，不是通用 NEXTN 标准 |
| [DeepInfer environment definitions](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/environ.py) | DeepInfer main，检索于 2026-12-02 | `NEXTN` 默认值、禁用值和 MTP variable-length flag | 随 main 变化；不可外推到 vLLM/SGLang |
| [DeepInfer benchmark examples](https://github.com/deepseek-ai/DeepInfer/blob/main/examples/README.md) | DeepInfer main，检索于 2026-12-02 | 厂商提供的 benchmark/profile 流程及其警告 | 自报结果和 trace 有明确边界，非独立复现 |
| [DSpark paper](https://arxiv.org/abs/2607.05147) | DeepSeek authors, 2026 preprint | confidence-scheduled speculative generation 的论文描述 | 论文报告不代表其他 workload |
| [DeepSeek-V4-Flash-DSpark model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark) | DeepSeek/Hugging Face model card | 附加 speculative module 的模型使用说明 | 卡片中的速度数据是厂商环境结果 |
| [Transformers chat templates](https://huggingface.co/docs/transformers/main/chat_templating) | Hugging Face main docs | tokenizer/template 对消息编码的公开接口 | 具体模型模板须固定 revision |
| [Transformers tokenizer docs](https://huggingface.co/docs/transformers/main_classes/tokenizer) | Hugging Face main docs | tokenizer 与 token ID 接口 | 不保证跨 tokenizer 的协议兼容 |

## 未验证或不可外推

- 没有复现 EAGLE-3、DSpark 或任何推测算法 benchmark。
- 没有验证 checkpoint compatibility、cache rollback、sampling distribution、grammar/tool-call 组合或线上质量。
- Acceptance length 是目标模型、候选模型、采样参数和数据分布共同作用的统计量，不是可跨模型排名的能力分数。
- `NEXTN`、`MTP`、`EAGLE` 等名称在不同 runtime/模型中可能指不同接口或实现；正文必须说明当前语境。
