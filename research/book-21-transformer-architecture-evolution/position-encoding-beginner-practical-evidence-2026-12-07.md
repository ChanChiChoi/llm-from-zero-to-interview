# 位置表示：正文教学证据

> 本文件整理讲解机制和实验主张所依据的新核对来源；不记录章节修改状态。

## 主要来源

| 来源 | 类型 | 能支撑的内容 | 证据边界 |
| --- | --- | --- | --- |
| [Attention Is All You Need，v7，第 3.5 节](https://arxiv.org/html/1706.03762v7) | Transformer 原始论文 | 原模型在输入 embedding 处加入位置编码；说明 sinusoidal 的频率构造与固定偏移线性变换动机；报告与 learned positional embedding 在其 WMT 配置下结果接近 | “可帮助外推”是作者选择设计时的动机，不能当作训练长度外的普遍能力保证 |
| [Self-Attention with Relative Position Representations](https://aclanthology.org/N18-2074/) | NAACL 2018 论文 | Shaw 相对位置向量进入 key 交互和 value 加权读取；报告特定 WMT 英德/英法设置中的结果 | 结果绑定论文的模型、翻译数据和对照基线 |
| [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/html/1910.10683v4) | T5 论文 | 相对位置偏置将偏移映射为 bucket 的标量并加入 attention logit；指定实验使用 32 个 bucket，并将 128 以外的偏移合并到最远 bucket | 该 bucket 数与边界是论文配置；不能推作其他相对偏置实现的标准。论文还说明多层可组合局部关系，因此“单层 bucket 饱和”不表示全网完全失去更远关系 |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/html/2104.09864v4) | RoPE 原论文 | 位置旋转施加于 Q/K；通过正交旋转乘积，QK 点积中出现位置差关系 | 单次点积的代数性质不能推出整个网络仅依赖相对距离，也不能证明上下文外推质量 |
| [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/html/2108.12409v2) | ICLR 2022 论文 | ALiBi 按距离对 query-key score 施加线性惩罚；作者报告的 1.3B、1,024 训练/2,048 测试结果 | 该数值是论文模型、训练语料和评估条件下的结果，不是任意模型的有效上下文承诺 |
| [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595) | 2023 论文 | 在 RoPE checkpoint 上用 Position Interpolation 适配长上下文，报告特定 LLaMA 7B–65B 实验扩到 32K | 不把报告的上下文长度等同于所有任务上的可靠能力 |
| [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) | 2023 论文 | 以特定 RoPE 扩展与适配实验研究长上下文，论文报告并提供其设置下的 128K 版本 | 结果限定于所述模型、适配、评估和版本；不要把配置/权重版本外推到同系列的所有 checkpoint |
| [Transformer Language Models without Positional Encodings Still Learn Positional Information](https://aclanthology.org/2022.findings-emnlp.99/) | Findings of EMNLP 2022 论文 | 特定 causal LM 实验中没有显式位置编码的模型仍可获得位置感知；作者提出因果 mask 可暴露可见前缀长度 | 不是所有架构都可删去显式位置模块的证明；应按目标任务和训练条件验证 |

## 用作教学的推理与例子

- “先扣款，再退款”与“先退款，再扣款”是帮助读者看出顺序影响意思的句子。实际 tokenizer 切分边界随模型而异；例子不声称某个汉字或词固定对应一个 token。
- 无位置线索时，Self-Attention 的置换等变性来自矩阵运算与行置换对称性。为直观讲解先展示输入行重排，再给出 $F(PX)=PF(X)$；残差加法和逐位置 FFN也保持这一性质。
- RoPE 的二维向量例子 $[1,0]^\top$ 是演示旋转与点积相对角度的玩具数值，不是模型实际某个 head 的观测数据。
- “查模型最大 position ID、prefill/decode 位置约定及缓存 key 是否已旋转”是由 RoPE 的位置变换机制推出的实现检查，属于工程建议，不声称论文测量了特定 serving bug。
- 上下文验收分开检查模型配置、服务端限制和目标任务有效长度。一个检索式测试通过，不能自动代表摘要、跨文档推理或代码审阅也达到同等效果。
