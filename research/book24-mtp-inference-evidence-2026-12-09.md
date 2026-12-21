# 第二十四册第 61 章：MTP 与推测解码研究记录

## 研究范围与检索

- 检索日期：2026-12-09。
- 问题范围：解释 MTP 训练目标与模型结构、serving 时的候选验证、greedy 与随机采样正确性、状态提交、接受长度和端到端调优；目标读者是刚接触推理框架、需要能分析服务取舍的工程读者。
- 检索词：`multi-token prediction MTP training heads inference`、`DeepSeek-V3 MTP modules`、`speculative decoding rejection sampling target distribution`、`vLLM native MTP speculative decoding acceptance metrics`、`MTP speculative decoding engineering tuning`。
- 复用入口：[第二十四册 MTP/推测解码与协议适配证据](book24-speculation-and-protocol-evidence-2026-12-02.md)，其中包含 EAGLE、NEXTN、DSpark/DFlash 等相邻章节的版本边界。本轮重新核对 MTP 主题和当前实现，不把此前记录当成当前接口证据。

## 可支持的判断

1. **MTP 不是唯一的头结构。** Gloeckle 等人的 ICML 2024 工作采用共享主干和多个独立预测头；DeepSeek-V3 技术报告描述串联的 MTP 模块。二者都把监督扩展到未来 token，但参数连接、训练路径和服务端用法不能互相代替。
2. **训练目标不等于在线解码协议。** 额外预测目标能提供未来位置的训练信号；serving 是否能用这些参数提出候选、一次核验多少候选、使用何种采样校正规则，取决于 checkpoint 和 runtime 的具体实现。
3. **一次 speculative verification 只提交确认过的最长前缀。** 标准推测采样在随机生成场景中可通过接受/拒绝校正保持 target 分布；若拒绝时任意替换或直接用 argmax 续写，不能据此声称分布不变。该结论适用于标准校正算法，不自动覆盖放宽验证或 grammar 等组合路径。
4. **候选全部被拒绝通常仍可正常前进。** 标准算法会在第一个拒绝位置使用 target 的校正分布产生后续 token；拒绝本身不是 runtime 故障。无法加载候选器、兼容检查失败、显存不足或临时状态损坏才需要错误处理或 target-only 回退。
5. **接受长度是诊断指标，不是速度承诺。** vLLM 当前接受度文档把常见 mean acceptance length 定义为每次 verification 的已接受 draft token 数加一个 bonus token，并说明 per-request schema 是 experimental。均值、逐位置接受情况、draft/verify 成本、批处理和端到端时延要结合解释。
6. **调参必须按目标工作负载测量。** vLLM 2026-08-23 工程博客报告其测试中最佳候选窗口随模型和任务变化，扩大窗口可能收益趋平或回退；实验使用 AMD MI300X/MI355X 和对应 ROCm/vLLM 配置，只能作为测量方法与条件化结论的样本，不能外推为其他硬件的性能数字。
7. **实现能力按 release 和 checkpoint 核验。** vLLM MTP 文档明确只覆盖受支持模型家族，并提供 `method="mtp"`、小候选深度起步的用法。`latest` 文档随时间变化；正文命令是接口示例，不证明任意模型、量化、并行策略或本地环境已经通过。

## 来源、阅读位置与用途

| 来源 | 版本/位置 | 本章用途 | 证据边界 |
| --- | --- | --- | --- |
| [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) | Gloeckle et al., ICML 2024；摘要、Figure 1、§2 Method、§3.2 Faster inference、§3.7 Natural language | 支持共享 trunk + 独立 heads 的 MTP 训练结构，以及额外 heads 可被某些 self-speculative 解码路线使用 | 论文训练与推理设置的实验结果不代表任意模型、任务或 runtime 的收益；论文也区分只用 next-token head 的常规生成和可选的推测解码 |
| [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | DeepSeek-AI, 2024；§2.2 MTP Modules 及对应训练目标 | 支持串联 MTP 模块的另一种具体实现，并说明其训练目标 | 这是 DeepSeek-V3 的实现描述，不是所有名为 MTP 的模型结构或部署协议 |
| [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) | Leviathan et al., ICML 2023；摘要及论文 speculative sampling 接受/拒绝规则 | 支持候选并行核验，以及用拒绝采样保持 target 输出分布的机制 | 只支持标准算法语义；具体 runtime 的损失型、近似或约束解码组合须单独核验 |
| [vLLM MTP guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/) | vLLM `latest` 文档；2026-12-09 检索 | 支持当前 MTP 配置入口、模型家族支持边界、较小深度作为起始配置的官方建议 | `latest` 持续更新；不证明正文示例在任意本地 release、模型或硬件可用 |
| [vLLM speculative decoding guide](https://docs.vllm.ai/en/stable/features/speculative_decoding/) | vLLM stable 文档；页面标示 2026-11-22 | 支持特定负载下的使用动机和官方可复现实验入口 | 官方定性选型表不是对所有请求分布的 benchmark 结论 |
| [Per-Request Acceptance Metrics](https://docs.vllm.ai/en/latest/features/speculative_decoding/acceptance_metrics/) | vLLM `latest` 文档；2026-12-09 检索 | 支持 accepted draft count、bonus token、直方图和 per-request 指标的定义 | 文档明确标为 experimental；字段形状会改变，需固定版本。指标不等同于端到端收益 |
| [Exploring Speculative Decoding in vLLM on AMD GPUs](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus) | vLLM 工程博客，2026-08-23；Native MTP、Tuning considerations、实验总结 | 作为从 baseline 开始、验证正确性、扫候选窗口、同时看接受统计与端到端吞吐的实操解释样本 | 公开测量限于文章所述模型、工作负载、AMD MI300X/MI355X、ROCm 和 vLLM 配置；不复用其加速比作普遍主张 |

## 讲解选择与未验证项

- 正文采用“普通 decode 的串行等待 → 一个服务请求上的候选/验证轨迹 → MTP 训练结构对照 → 采样与状态提交 → benchmark 调优”的组合支架；流程总览和逐步轨迹承担不同解释任务。
- 用 `A/B/C` 作为教学用 token 标识，明确显示片段只是便于阅读的映射，不表示 tokenizer 一定按汉字或词语切分；接受/拒绝概率使用标为 toy 的两 token 分布。
- 保留训练目标的抽象损失关系与接受长度计算，但都放在具体例子之后；不把它们替代 serving 执行过程，也不从式子推出 speedup。
- 未下载模型权重、启动 vLLM/SGLang、验证 MTP checkpoint、跑 benchmark，或检查生产环境的 KV/grammar rollback。文中的命令是依据当前官方文档的示意配置，不是本地执行记录。
- 未发现需要改变已确认的 61.0–61.13 章节锚点或迁移本章范围的证据。
