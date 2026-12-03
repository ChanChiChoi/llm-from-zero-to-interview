# 第十五册第十章：统一多模态模型的实战讲解证据

检索日期：2026-12-03

## 可用于正文的新增证据

### Dynin-Omni：共享离散空间上的掩码扩散路线

- 来源：[Dynin-Omni: Omnimodal Unified Large Diffusion Language Model](https://arxiv.org/abs/2604.00007)，arXiv 预印本。
- 作者报告：文本、图像和语音的理解/生成，以及视频理解，在一个共享的 masked-diffusion 架构中建模；通过反复填补被遮住的离散 token 生成，而不是所有媒体都按左到右顺序逐 token 生成。作者还报告多阶段扩模态训练和 19 项基准评估。
- 正文可用范围：作为 2024 年全离散 autoregressive 与文本 AR + 图像 diffusion 之外的一条研究路线，用来说明“共享主干”并不要求统一采用 next-token 解码，也带来采样步数、质量与推理成本的取舍。
- 边界：以上是该预印本的作者报告，不能据此断言生产级延迟、独立复现结果，或“所有模态都由同一模型完整生成”；报告也明确列出具体任务覆盖范围，视频是理解任务。

### Unison：理解与生成要在同一任务里联合验收

- 来源：[Unison: Benchmarking Unified Multimodal Models via Synergistic Understanding and Generation](https://arxiv.org/abs/2606.26984)，arXiv 预印本；页面标注 ICML。
- 作者报告：基准包含 2,169 个统一任务样本，覆盖内部一致性、理解引导生成、生成引导理解和相互增强；同时设置统一与解耦评估轨道，分别观察端到端联合能力和能力专用路径。
- 正文可用范围：支撑“分别跑理解和生成榜单，不足以证明同一请求里二者能互相配合”；可用“读懂修改要求后生成编辑图，再检查编辑结果是否仍符合要求”解释联合评估。
- 边界：论文的数据构造和评估器含模型生成与人工复核，评分依赖其图像任务、提示、judge 和基准版本；该工作不能代替语音/视频全链路评估，也不能证明架构因果。

### Transformers 多模态 chat template：接口统一和模型统一是两件事

- 来源：[Hugging Face Transformers multimodal chat templates](https://huggingface.co/docs/transformers/main/chat_templating_multimodal)，官方文档，检索时页面可变。
- 文档说明：多模态消息的 `content` 可以由文本、图像、音频或视频块组成；`Processor` 负责媒体预处理、tokenization 与 chat template；视频可以按帧数或采样率选择帧，模型可见的最大帧数和资源约束与具体 checkpoint 有关。
- 正文可用范围：作为工程接口例子，说明一个消息格式能容纳多种媒体，但处理后可能同时产生 `input_ids` 和 `pixel_values` 等不同输入；仅从统一 API 或消息 schema 不能推断共享参数、融合方式或统一 decoder。
- 边界：Transformers 文档描述其库及其支持的模型/版本，不代表所有厂商 API 或未公开商业系统的内部实现。

### Qwen3.5-397B-A17B 模型卡：训练描述与组件描述要并读

- 来源：[Qwen3.5-397B-A17B 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)，检索日期：2026-12-03；模型卡可变。
- 页面当前 Highlights 称其为 unified vision-language foundation，并提到 multimodal tokens 的 early-fusion training；Model Overview 列出的类型是 “Causal Language Model with Vision Encoder”。
- 正文可用范围：解释“训练时 early fusion”与“模型仍列有 vision encoder”是不同层级的信息；应继续查真实数据流和输出 decoder，不由术语推断 encoder-free。
- 边界：这是发布方对模型的声明及可变模型卡；它不能独立证明完整实现、部署路径或宣传中的性能主张。

## 对正文的影响

用合同条款版本核对作为贯穿任务：语音提出问题，两版扫描页提供证据，系统比较数字和触发条件，并用页码/区域回答。把公式放在请求过程和直观判断之后；增加全离散 AR、混合生成、masked diffusion 等路线的实用区别；增加联合理解—生成的评估例子，同时保留文档和模型声明的证据边界。未据此改变目录或章节中心。
