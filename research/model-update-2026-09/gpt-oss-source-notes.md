# GPT-OSS 架构、Harmony 与可变推理来源记录

检索日期：2026-11-25

## 研究问题与范围

核对 `gpt-oss-120b` 和 `gpt-oss-20b` 的公开 Transformer/MoE 结构、局部与全局注意力组合、MXFP4 权重口径、Harmony 响应格式和 `low/medium/high` 推理档位。研究对象是 OpenAI 的两个开放权重模型，不将 GPT-OSS 字段推广到 GPT-4、GPT-5 或 GPT-6 API 模型。检索词包括 `gpt-oss model card architecture active parameters MXFP4`、`gpt-oss alternating sliding full attention GQA YaRN`、`OpenAI Harmony format role channel end return call` 和 `gpt-oss low medium high reasoning effort`。本章只把架构及模型级协议纳入第二十一册；provider 兼容测试、Responses/Chat Completions 字段、raw CoT 回放、安全治理与运行时评测不作为架构证据。

## 来源与支持范围

1. [gpt-oss-120b 与 gpt-oss-20b 官方模型卡 PDF](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)，OpenAI，2025-08。第 2 节给出两种规模的参数明细、36/24 层、128/32 experts 与每 token top-4、残差维度 2880、Pre-LN/RMSNorm、SwiGLU、交替的 128-token banded attention 与 dense attention、64 个 query heads/8 个 KV heads、RoPE/YaRN、learned attention bias；第 2.1 节说明仅 MoE 权重使用 post-trained MXFP4、每参数 4.25 bits、MoE 权重超过总参数 90%，并报告 checkpoint size 60.8/12.8 GiB 与 80/16 GB 部署目标。表注说明 active 参数统计计入 unembedding 而不计 embedding。它支持发布方披露的结构和设置，不支持独立的硬件 profile、实际并发容量、跨后端吞吐或某个组件的因果质量收益。
2. [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/)，OpenAI，2025-08-05。介绍两个开放权重模型、128K 上下文、RoPE、MoE、GQA 和在 system message 中以 `low`、`medium`、`high` 控制 reasoning effort。博客提供发布方概览与 rounded parameter figures，不定义可跨 runtime 使用的固定 token/GPU-time 预算，也不把 effort 档位映射成公开的具体内部算法。
3. [Harmony `docs/format.md` 固定版本](https://github.com/openai/harmony/blob/e0ce87d1c3b9f59dec2e27de4770c769f03ebbd3/docs/format.md)，OpenAI Harmony 仓库，commit `e0ce87d1c3b9f59dec2e27de4770c769f03ebbd3`（文件历史列出的最新修订，2025-11-05）。定义该模型使用的 message/header/body 结构、`<|start|>`/`<|channel|>`/`<|message|>` 消息标记、角色优先级、`analysis`/`commentary`/`final` channel、recipient 和 `constrain` content metadata，以及 `<|end|>`、`<|return|>`、`<|call|>` 的区别。文档明确这些字段值与特殊 token 的边界；`return` 结束本次采样，`call` 触发停止并请求工具处理。仅支持该固定 Harmony 版本及其文档描述的协议；不意味着所有模型或 provider 都采用同一序列化形式。
4. [OpenAI gpt-oss 发布页](https://openai.com/index/introducing-gpt-oss/)及[模型卡 HTML](https://deploymentsafety.openai.com/gpt-oss/architecture)，提供发布方关于权重开放、数据/训练概览、评测与安全信息。评测数字是模型卡特定任务和配置下的报告；不能把整模型结果归因于 MoE、MXFP4、attention pattern 或某一后训练步骤。
5. [Verifying gpt-oss implementations](https://developers.openai.com/cookbook/articles/gpt-oss/verifying-implementations)，OpenAI Cookbook，2025-08-11。说明 inference provider 如何映射 Harmony、处理跨工具调用的 CoT 状态，并将 API-shape smoke test 与质量评测分开。它属于 provider/runtime 验收证据，不纳入第二十一册本章正文；作为跨册边界线索，不支持模型架构主张。
6. [GPT-OSS from the Ground Up](https://cameronrwolfe.substack.com/p/gpt-oss)，Cameron R. Wolfe，2025-08-18。阅读 Model Architecture 中的 Transformer Structure、Attention Implementation、Mixture-of-Experts 及相关图示；其从 block、GQA、稀疏 attention 到 MoE 的讲解顺序适合组织机制解释。它是作者的教学综述，不作为模型规格、效果或工程性能的独立依据；本文相关数值以 OpenAI 模型卡复核。
7. [GPT-OSS 120B Architecture](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-120b/)，Sebastian Raschka，页面标注 2025-08-04。提供 decoder 层级图和参数、attention、layer mix 的紧凑视图，适合核对图表应如何把层数与部件放在同一模型案例中。精确规格回查模型卡；该页面的 Artificial Analysis 指数不是本章架构证据。
8. [gpt-oss-20B: the attention pattern and the MoE, reimplemented](https://alijanati.com/articles/gpt-oss-20b/)，Ali Janati，2026-08。作者以手工 attention 和普通 PyTorch 重实现局部 mask 与 top-4 专家层，并标明实现未覆盖哪些发布配置。它帮助观察一个 token 路由和 mask 的执行落点，但不是 OpenAI 的完整模型、参考 runtime 或生产 profile；实现字段不单独作为模型事实来源。

## 机制综合与证据边界

- `gpt-oss-120b` 与 `gpt-oss-20b` 的发布简称分别对应 116.83B/20.91B total 和 5.13B/3.61B active 参数。checkpoint size 为模型卡口径下的文件体积，不等于推理期总显存；active 参数不等于参数驻留、KV、通信或端到端延迟。
- 模型卡称 MoE 权重被 post-trained 到 MXFP4，精度为每个此类参数 4.25 bits；该数字不能套到整个模型所有权重，也不代表量化误差、具体 kernel 或不同设备吞吐已经由本项目独立验证。
- attention 交替使用 128-token banded pattern 与 fully dense pattern。模型卡给出 dense attention 的 YaRN 位置范围 131,072；OpenAI 发布博客将模型上下文概览写作 128K。两者都不是任务级可靠检索质量或部署速度保证。
- 每头 learned denominator bias 的模型卡解释是让 attention 可以对任何 token 都不分配注意力。公开说明不等于完整披露其实现细节，因此不从它外推特定 attention-sink 论文或 kernel。
- Harmony 是 GPT-OSS 的训练/推理响应协议，不是模型内部 attention 或 MoE 结构。角色、channel、recipient 和结束/交接 token 必须按该协议解释；工具权限、执行、副作用和状态回放由宿主负责。
- OpenAI 说明 `low/medium/high` 通过 system message 设置；模型卡 Figure 3 对 AIME 2025 与 GPQA Diamond 展示准确率和平均 CoT+answer length 的关系，并报告在所测设置下的 test-time scaling。它不提供每档固定 token 数、GPU 时间、跨 runtime 等价语义或跨任务收益保证。
- 官方单卡/小内存部署目标绑定 MXFP4 模型、所述硬件与参考实现条件。它不构成所有后端可达到相同性能或满足特定并发 SLO 的独立证据。

## 未核实事项

未复现量化误差，未测量两种模型的 GPU 显存/延迟/吞吐，也未对 attention pattern、MoE top-k、MXFP4 或 reasoning effort 做因果消融。provider API 兼容、Harmony renderer 实现、raw CoT 生命周期、tool safety 与模型卡评测的独立复现均不作为本章的架构结论；GPT-OSS 特定示例在第 5、6、16、17、20、24 册的实际覆盖仍需另做跨册审阅，不能假设已迁移。
