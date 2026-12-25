# MHA、MQA、GQA、MLA 的入门讲法与推理工程证据

检索日期：2026-12-07。本文只记录支持章节事实、讲解组织和工程边界的外部证据；正文修改状态见对应 progress/ 记录。

## MQA：共享 K/V 的动机与边界

- **主来源**：[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)，Noam Shazeer，2019。核对摘要与 §2–4。
- **支持事实**：增量解码每步都要读取历史 Key 和 Value；论文据此提出多个 Query heads 共享一组 K/V，以减小历史状态和内存带宽需求。论文报告其测试中的解码速度提升与较小质量变化。
- **边界**：速度与质量结果属于论文中的模型、任务和 TPU 评测设置，不能作为现代 GPU serving 的固定收益或任意任务的质量保证。
- **讲解组织参考**：先从生成步反复读取历史缓存的问题出发，再展示“多个 Query、共享 K/V”的关系，有助于先理解机制，再介绍正式名称和比例公式。

## GQA：共享程度、转换训练与实测条件

- **主来源**：[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/)，Ainslie 等，EMNLP 2023。核对 ACL Anthology 摘要和全文 §§2–5。
- **支持事实**：GQA 在 MQA 与 MHA 之间设 K/V 组数；组内多个 Query heads 仍保留自己的 Query。原论文的 MHA checkpoint 转换先对一组 Key/Value 投影作平均池化，再进行 uptraining。作者报告其 T5 实验使用约 5% 的原始预训练计算量，并得到质量接近 MHA、解码速度接近 MQA 的结果。
- **边界**：论文作者明确指出评估只涵盖 encoder-decoder 模型；训练成本与质量/速度取决于 T5 checkpoint、数据、recipe、任务、硬件和推理设置。不能把 5% 或“质量接近”推广为所有 decoder-only 转换的承诺。
- **讲解组织参考**：先用固定 32 个 Query heads、8 个 K/V heads 的分组表展示“每四个 Query 共用一组”，再计算缓存，避免公式先行。

## MLA：latent 缓存、RoPE 分离与推理实现

- **主来源**：[DeepSeek-V2](https://arxiv.org/html/2405.04434v5)，DeepSeek-AI，arXiv v5（2024-06-19）。核对 §§2.1.2–2.1.4、Appendix C 与 Appendix D。
- **支持事实**：MLA 先将每个 token 的隐藏表示下投影到 K/V latent；K、V 上投影可按论文所述吸收到 Query 与输出投影计算中，从而避免推理时显式恢复全部 K/V。RoPE 对位置敏感，论文把内容 K/V 部分与位置相关的 RoPE Query/Key 部分分开；每 token、每层缓存由 K/V latent 与位置 Key 组成，元素数为 $d_c+d_h^R$。DeepSeek-V2 设 $d_c=4d_h$、$d_h^R=d_h/2$，对应每头宽度约 4.5 倍的 cache 元素数。
- **消融边界**：Appendix D.1 中 7B dense 模型在四个 hard benchmarks 上 MHA 得分高于 GQA-8/MQA；模型使用 1.33T tokens，并调整层数以匹配参数量。Appendix D.2 报告两组 MoE 消融中 MLA cache 约为 MHA 的 14% 和 4%，但两组激活参数量并不完全匹配。以上是特定模型、训练与任务结果，不能据此建立通用排序。
- **讲解组织参考**：用“输入隐藏状态→压缩 latent→注意力读取→缓存 latent；另存位置 Key”作为执行轨迹，再给公式；RoPE 的兼容问题放在流程已建立之后解释。

## GQA kernel：缓存变小不等于延迟同比变小

- **来源**：[INT4 Decoding GQA CUDA Optimizations for LLM Inference](https://pytorch.org/blog/int4-decoding/)，PyTorch 官方工程博客，2024-06-06，后续更新至 2024-11-13。核对引言、GQA 数据布局和 A100/H100 结果。
- **支持事实**：作者报告其初始 INT4 GQA 路径虽读取约四分之一的数据，却没有观测到 latency 改善；后续针对 CUDA kernel 的优化，作者在其测量中报告最高约 1.8× A100、1.9× H100 加速。
- **边界**：绑定作者的 INT4 GQA kernel、Llama 2 推理设置、A100/H100 和测试配置；不是不同数据类型、模型或服务框架的通用延迟系数。
- **工程讲解用途**：用该案例说明结构/cache 容量、内存流量、kernel 利用率和端到端延迟是不同指标，必须在目标实现上分别测量。

## 入门教学结构参考

- **来源**：[Hugging Face: Optimizing LLMs for Speed and Memory](https://huggingface.co/docs/transformers/en/llm_tutorial_optimization)，访问日期 2026-12-07。
- **支持的呈现方式**：文档将 MQA/GQA 放入自回归解码和 cache 增长问题中，并从 tensor 视角讲 decode 的输入、形状与内存。
- **边界**：该页面是可变版本官方教程；用于借鉴讲解入口，不将其概述当作受控学习效果证据。具体配置/API 仍应按模型和所用 Transformers 版本确认。
