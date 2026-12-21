# 第六册第 4 章：解码策略与生成控制研究证据（2026-12-09）

## 研究问题

核对常见 token 截断参数的定义、局部典型采样的候选选择方式，以及不同 runtime 的采样参数边界；为章节中简化后的 logits 演示确认各步骤仍明确绑定教学顺序，而不暗示所有引擎执行顺序相同。

## 核心证据

1. **top-p 和 min-p 使用不同门槛。** Hugging Face 当前 Generation 文档将 top-p 定义为按概率排序、保留累计质量达到阈值的最小候选前缀；min-p 则按最大候选概率的比例设置门槛。当前文档还列出 top-h、typical-p 和 eta/epsilon cutoff 等参数。各参数取值和组合语义应按固定 Transformers release 核对。  
   来源：[Transformers Generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)

2. **vLLM SamplingParams 是 runtime 的参数合同。** 当前稳定版文档列出 temperature、top-k/top-p/min-p、penalty、stop、max token、seed 等字段；文档中的接受范围和默认值会随版本变化。相同字段名不证明另一引擎执行相同 processor 顺序或边界处理。  
   来源：[vLLM SamplingParams](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)

3. **locally typical sampling 按 token 惊讶度与当前条件熵的接近程度筛选。** 原论文在摘要与故事生成任务上报告与 nucleus/top-k 竞争的质量，并在其设置中减少退化重复；该结果不是对所有模型、工具参数或结构化输出的泛化保证。  
   来源：[Locally Typical Sampling 原论文](https://aclanthology.org/2023.tacl-1.7/)

## 未验证边界

- 本章 demo 使用人工 logits 和固定词表，只演示控制流程；代码和随机输出均未运行，也不是任何模型的输出或推荐参数。
- penalty、过滤器、grammar mask 和停止条件的真实顺序属于 runtime 实现合同；示例顺序不等同于 vLLM、Transformers 或 provider API 的固定执行路径。
- 线上调参结果须在指定模型 revision、tokenizer、runtime、请求集和并发条件下测量；文档定义本身不能给出质量、吞吐或延迟收益。
