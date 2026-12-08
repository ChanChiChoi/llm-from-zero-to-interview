# 多头注意力、head 解释与剪枝：教学路径和证据边界

检索日期：2026-12-07。

## 本章教学路径

本章沿用日期解析排障单，把“一个位置要利用多个线索”作为多头读取的入口。先用两条虚构读取路线说明并行 head 的直觉，再追踪每个 head 如何从同一个完整输入产生自己的 Q/K/V 投影、读取结果如何拼接并回到模型宽度，随后用 QK/OV 区分读取与写入，最后以 pattern 观察、干预测试、真实结构剪枝和目标硬件测量形成工程验证路径。

二维坐标和“head A 查配置、head B 查参数”均为教学构造，不是实际模型的内部可视化。教学顺序参考 Stanford CS224N 课程多头结构图中“单一路径限制—多组低维投影—并行 Attention—拼接—输出线性层”的展开，以及 Harvard NLP Annotated Transformer 的公式/代码并列方式：

- [Stanford CS224N 2019 Lecture 13: Contextual Representations](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1194/slides/cs224n-2019-lecture13-contextual-representations.pdf)，多头注意力图与张量映射页。
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)，Multi-Head Attention 定义和实现步骤。

## 多头投影、拼接与输出投影

- 来源：[Attention Is All You Need](https://arxiv.org/html/1706.03762v7)，Vaswani 等，arXiv v7；阅读 §§3.2.2、§4.2。
- 支持事实：每个 head 使用独立的可学习 Query、Key、Value 投影；投影后的各 head 分别计算 attention，输出拼接后经过输出投影；原论文将其设计动机表述为联合利用不同表示子空间和不同位置的信息。
- 证据等级：原始论文中的结构定义、作者设计动机与固定机器翻译配置的消融。
- 边界：结构定义不证明各投影正交、输入维度被静态切片或 head 对应固定语义角色；论文配置不是现代模型 head 数的通用处方。

## 注意力 pattern 观察

- 来源：[What Does BERT Look at? An Analysis of BERT’s Attention](https://aclanthology.org/W19-4828/)，Clark 等，BlackboxNLP 2019。
- 支持事实：作者在 BERT 的 attention map 中报告对分隔符、固定位置、全局位置及部分句法/共指关系的 pattern。
- 证据等级：特定预训练 BERT 模型上的注意力 pattern 分析。
- 边界：观察到与语言关系相符的 attention pattern 不证明 head 有唯一功能、对模型任务是因果必需，或可复现到其他模型。

## 屏蔽与剪枝实验

- 来源：[Are Sixteen Heads Really Better than One?](https://proceedings.neurips.cc/paper_files/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html)，Michel、Levy 与 Neubig，NeurIPS 2019；正文与实验表见[论文 PDF](https://proceedings.neurips.cc/paper_files/paper/2019/file/2c601ad9d2ff9bc8b282670cdd54f69f-Paper.pdf)。
- 支持事实：论文在指定机器翻译与 BERT 自然语言推理模型中报告，很多 head 可在测试时移除而不显著影响其测试指标；机器翻译模型中的不同 attention 类型对多头结构的依赖不同。论文另测实际 pruning 的吞吐变化，并报告速度收益随 batch size 和 GTX 1080 Ti 实验设置而变化。
- 证据等级：指定架构、任务、干预协议和硬件下的消融/吞吐实测。
- 边界：屏蔽一个 head、联合移除多个 head、重新微调及物理缩小计算图不是同一实验；结果不代表目标生产模型必然获得同等质量或速度收益。

## 现代 LLM 上的 head 交互

- 来源：[Causal Head Gating: A Framework for Interpreting Roles of Attention Heads in Transformers](https://papers.nips.cc/paper_files/paper/2025/hash/a7f530e11fa19e9551b7a51dbd0f336f-Abstract-Conference.html)，Nam 等，NeurIPS 2025。
- 支持事实：作者在 Llama 3 系列模型及句法、常识和数学任务上学习 head gates，并用消融和 mediation 分析验证任务关联；摘要报告 head 作用会依赖其他 head，且不同任务可依赖不同子电路。
- 证据等级：已发表论文在指定模型家族、任务和因果干预方法上的结果。
- 边界：gate 反映论文评测任务下的贡献，不是所有上下文都通用的语义标签，也不揭示 head 完整的内部计算规则。

## KV 缓存宽度估算

- 来源：标准多头注意力的 Q/K/V 形状见 [Attention Is All You Need](https://arxiv.org/html/1706.03762v7) §3.2.2；KV cache 的工程上下文见本册第 11 章相关章节。
- 推导：每层、每个已缓存 token 存放 K/V 共两份张量；常规 MHA 每个 K/V head 宽度为 $d_h$，K/V head 数为 $H_{\mathrm{kv}}$。因此，仅估算 K/V 数据时，容量近似随并发 $B$、层数 $L$、token 数 $T$、$H_{\mathrm{kv}}d_h$ 和每元素字节数 $b$ 线性增加。
- 边界：该计数不包括分页元数据、临时张量、内存碎片或模型权重；不同并行切分、压缩格式和架构需按实际布局重算。固定模型宽度并调整标准 MHA 的 head 数时，$H d_h$ 可保持不变；MQA/GQA 等改变 K/V head 数的变体另在第四章讨论。

