# 第十五册第十四章：Native Multimodal 请求预算证据

核对日期：2026-12-03

## 研究问题

核对多模态输入在 processor 侧如何序列化与抽帧；长上下文声明和任务级有效能力如何区分；音频表示率、时间覆盖与流式首包延迟是否属于同一预算；托管 context cache 的命中和上下文合同如何限定；章节引用的具体模型数值能否归属于固定版本和配置。

检索词包括 `Transformers multimodal chat template num_frames video sampling`, `Qwen3 Omni 12.5 Hz first packet latency concurrency`, `Qwen3.5 Omni 400 seconds 720P 1 FPS context length`, `Qwen3 VL context 256K video timestamps`, `Qwen3.7 Plus 2026 context limits region scope`, `Alibaba context cache 1024 tokens hit not guaranteed`, `long audio video benchmark temporal localization`。

## processor 与任务评估

- [Hugging Face Transformers v5.22.1 多模态 chat templates](https://huggingface.co/docs/transformers/v5.22.1/en/chat_templating_multimodal)：固定版本的 `Processor` 同时处理多模态预处理、tokenization 和 chat template；视频示例支持固定帧数、fps 或帧列表。`num_frames` 均匀抽帧；超过具体 checkpoint 训练帧数可能降低质量。文档说明接口，不证明所有模型用同样序列或实际理解全部媒体。
- [LVOmniBench v1](https://arxiv.org/abs/2603.19217v1)：包含 10—90 分钟视频和长时记忆、时间定位、细粒度理解、多模态感知等问题。支持将长视频有效能力按任务评估，不支持仅凭文件能够输入就宣称模型已可靠利用全部长上下文。

## 固定模型报告中的机制与测量口径

- [Qwen3-VL Technical Report v2](https://arxiv.org/abs/2511.21631v2)：报告其图文交错上下文上限、Interleaved-MRoPE、DeepStack 和显式视频时间戳设计。报告的 256K 上下文属于该模型系列与训练/评估设置；不替代目标托管接口合同，也不证明任意长视频的事件覆盖或引用质量。
- [Qwen3-Omni Technical Report v1](https://arxiv.org/abs/2509.17765v1)：AuT 音频 encoder token rate 为 12.5 Hz；Talker 的一个 codec 时间步对应约 80 ms 音频。论文表格报告单并发音频/视频首包延迟 234/547 ms，4 并发 728/1,517 ms，6 并发 1,172/2,284 ms。实验采用报告所述 vLLM、`torch.compile` 和 CUDA Graph 设置。codec 时间率、理论首包 latency 和客户端可播放延迟是不同量，数字只适用于该 variant 与实验配置。
- [Qwen3.5-Omni Technical Report v2](https://arxiv.org/abs/2604.15804v2)：报告该模型最高 256K context、超过 10 小时音频理解、以及 720P/1 FPS、超过 400 秒的视频设置。它是另一版本和另一任务口径，不能与 Qwen3-Omni 的 codec/latency 数字拼成一个配置。

## 当前托管文档与缓存边界

- [Alibaba Cloud Qwen3.7 Plus Model Studio 文档](https://www.alibabacloud.com/help/en/model-studio/qwen3-7-plus)：页面标注最后更新 2026-11-20，当前 alias 对应 `qwen3.7-plus-2026-05-26` snapshot。该 snapshot 表列出 context window 1,000,000、max input 991,808、max output 131,072；thinking mode 另列 max input 983,616、max output 131,072 和 max chain-of-thought length 262,144。能力表按 region/scope 区分，Context Window、输入上限、输出上限和内部推理长度是不同合同字段，不能机械相加；字段不证明达到上限时证据仍被完整保留。
- [Alibaba Cloud Context Cache 文档](https://www.alibabacloud.com/help/en/model-studio/context-cache)：页面标注最后更新 2026-12-02。文档分别说明 explicit 与 implicit cache；两者均列 1,024 token 最低条件，但达到该长度只满足技术条件，不能保证 implicit hit。provider cache 描述可降低重复计算/计费，不能缩短逻辑请求中的上下文，也不能替代应用层租户、权限和版本隔离。

## 教学算例的边界

- 四张发票、20 分钟会议视频、32 帧选择、10 秒音频片段、token 账本、图像 patch 网格、预算分配权重、质量/延迟/成本候选及短事件命中概率均为教学构造或理想化估算，不是模型、processor、缓存或服务端实测。
- patch 数只表示几何网格；真实 processor 可能 resize、crop、加入媒体边界或使用多尺度/合并策略。目标计数应以固定 processor revision 输出和服务用量核对。
- 帧数只说明处理了多少离散帧，不说明时间覆盖；候选窗口外的事件不能因精采样而被判定为不存在。必须保存 coverage report 并用目标事件集测召回和时间误差。
- attention/KV 公式是局部成本代理，不含后端稀疏实现、batch、并发、权重、临时激活和运行时分配器；不能直接当作端到端延迟或实际显存计费。
- 质量与成本选择应在固定模型、processor、媒体、采样、硬件、并发和评分口径上测量；若没有同时满足证据、延迟和成本门槛的配置，应降级、转人工或拒绝自动完成。
