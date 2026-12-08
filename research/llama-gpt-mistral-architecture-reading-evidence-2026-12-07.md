# LLaMA、GPT 与 Mistral 架构读取：实战讲解证据

**检索日期：** 2026-12-07
**用途：** 支持第 17 章按具体版本读取 block、Q/KV heads、窗口、上下文字段与未公开信息的讲解。
**证据范围：** 以模型原论文、官方技术报告、官方模型卡和固定 revision 配置为一手来源。所有结论绑定具体发布对象，不按家族名外推。

## 研究发现

| 主题 | 一手来源与版本 | 来源支持的内容 | 证据等级与边界 |
| --- | --- | --- | --- |
| GPT-3 175B | Brown et al., *Language Models are Few-Shot Learners*, arXiv:2005.14165v4，https://arxiv.org/abs/2005.14165 | GPT-3 沿用 GPT-2 架构，例外为层间交替 dense 与 locally banded sparse attention；175B 配置为 96 层、96 heads、2048 token context。 | **高：** 原始研究论文。结构字段只适用于 175B GPT-3 论文报告版本。 |
| GPT-4 2023 技术报告 | OpenAI, *GPT-4 Technical Report*, https://cdn.openai.com/papers/gpt-4.pdf | 报告称 GPT-4 是 Transformer-based、以预测文档下一个 token 预训练，可接收 image/text；报告明确没有进一步公开架构（含模型规模）、训练计算和数据构造等细节。 | **高：** 官方技术报告。结论应限定为该报告披露范围，不从产品名、能力或 GPT-3 配置推断内部细节。 |
| gpt-oss-20b | OpenAI, *gpt-oss-120b & gpt-oss-20b Model Card*, https://deploymentsafety.openai.com/gpt-oss/architecture | 官方卡称其为 24 层 MoE Transformer，20.9B 总参数、3.61B active parameters；64 query heads、8 KV heads；banded-window 与 dense attention 交替，局部带宽 128，dense layer context 131,072。 | **高：** 当前官方模型卡。只说明 gpt-oss 系列发布模型，不代表 GPT API 或 GPT-4。 |
| Llama 3 8B | Dubey et al., *The Llama 3 Herd of Models*, arXiv:2407.21783，https://arxiv.org/abs/2407.21783 | 8B 表列 32 层、32 attention heads、8 KV heads、SwiGLU、RoPE θ=500,000。 | **高：** Meta 原始技术报告。属于 Llama 3 论文表；与 Llama 3.1 模型卡上的 context-length 声明区分。 |
| Llama 3.1 context 与 GQA | Meta 官方 Llama 3.1 模型卡，https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md | 列出 8B/70B/405B 的 128K context length，并说明家族使用 GQA。 | **高：** 官方模型卡。context field 不是任意长输入的质量保证，具体 runtime 与评测仍需验证。 |
| Mistral 7B v0.1 的窗口与 context_len | Jiang et al., *Mistral 7B*, arXiv:2310.06825v1，https://arxiv.org/abs/2310.06825 | 论文架构表列 32 层、32 Q heads、8 KV heads、window_size=4096 和 context_len=8192；按其层间传播分析给出约 131K 的理论 attention span。 | **高：** 原始研究论文。理论传播范围不等于预训练/验证上下文或任意远距离精确回忆。 |
| Mistral 7B v0.1 固定配置 | `mistralai/Mistral-7B-v0.1` revision `93bc63fc98d90b891e2ab513e1ebb7480424cec3` 的 `config.json`，https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/93bc63fc98d90b891e2ab513e1ebb7480424cec3/config.json | 配置包含 `num_hidden_layers=32`、`num_attention_heads=32`、`num_key_value_heads=8`、`sliding_window=4096`、`max_position_embeddings=32768`、`rope_theta=10000`、`hidden_act=silu`。 | **高：** 固定 revision 的原始模型配置。字段的 serving 含义需结合模型实现解释；`max_position_embeddings` 不能直接等同于高质量上下文长度。 |
| GQA 共享方式及论文结论 | Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, arXiv:2305.13245v3，https://arxiv.org/abs/2305.13245 | GQA 使用介于 MHA 和 MQA 之间的 KV head 数；论文在指定 uptraining 设置中报告质量接近 MHA、推理速度接近 MQA。 | **高：** 原始论文。该速度/质量结果只适用于论文实验模型、训练方法和测量设置；不构成跨 runtime 性能保证。 |

## 对正文表述的约束

1. 明确写出版本、revision、来源类型；同一个家族的不同版本不能共用一组结构描述。
2. 将“报告中确认”与“未披露”分开。GPT-4 2023 技术报告没有架构细节时，不从 GPT-3 或 gpt-oss 推测。
3. `num_attention_heads`、`num_key_value_heads`、`sliding_window`、`context_len` 和 `max_position_embeddings` 是不同字段；不能合并成一个“有效上下文长度”。
4. 理论信息传播范围不是已训练、已测试或可靠检索范围；需要对目标位置和任务做长上下文评测。
5. GQA、窗口和 MoE 能提出显存、历史读取或计算成本假设；实际质量、吞吐、尾延迟和设备占用要在目标 runtime/硬件/负载上测量。
