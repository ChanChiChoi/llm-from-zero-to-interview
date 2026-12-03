# 多模态、扩散与视频论文证据（2026-12-01）

本记录只汇总本次核对的论文事实、来源和适用边界。

| 来源 | 核对事实 | 证据边界 |
| --- | --- | --- |
| [CLIP](https://arxiv.org/abs/2103.00020) | 论文通过图文配对预训练视觉和文本表示，并研究自然语言类别描述下的 zero-shot 迁移。 | 论文的结果依赖其数据、模型和评测集；图文匹配不等同于精确 OCR、定位或关系推理。 |
| [Flamingo](https://arxiv.org/abs/2204.14198) | 论文连接预训练视觉和语言模型，研究交错图文输入及 few-shot 视觉任务。 | 其公开实验不能说明任意 VLM 的细节保留和 grounding 表现。 |
| [BLIP-2](https://arxiv.org/abs/2301.12597) | 论文使用冻结图像编码器、冻结语言模型和轻量 Querying Transformer 连接两类模型。 | 论文结构与模型质量结果依具体版本、训练数据和任务；不能从轻量连接器推断部署总成本同比下降。 |
| [LLaVA](https://arxiv.org/abs/2304.08485) | 论文研究视觉编码器与 LLM 的连接以及视觉 instruction tuning。 | 论文早期实验使用合成多模态指令数据；项目内的视觉事实使用仍需单独验证。 |
| [Latent Diffusion](https://arxiv.org/abs/2112.10752) | 论文把扩散过程放到预训练 autoencoder 的 latent 空间，并用 cross-attention 支持条件输入。 | 计算节省受 latent 压缩、解码器、分辨率和采样设置影响；不意味着全部端到端指标同比改善。 |
| [ControlNet](https://arxiv.org/abs/2302.05543) | 论文为预训练文本到图像扩散模型增加边缘、深度、分割、姿态等空间条件控制。 | 条件控制结果依论文数据、模型和控制任务；视觉质量、条件遵循和多样性仍需分别测量。 |
| [Whisper](https://arxiv.org/abs/2212.04356) | 论文研究大规模互联网转录弱监督下的多语言、多任务语音识别，并报告其基准结果。 | 不能外推到每种语言、口音、领域词和目标录音条件；WER 规范化与评测切片必须明确。 |
| [Video Diffusion Models](https://arxiv.org/abs/2204.03458) | 论文扩展图像扩散路线到视频，并研究时序一致生成。 | 论文的任务、时长和生成质量不代表所有视频生成场景。 |
| [Lumiere](https://arxiv.org/abs/2401.12945) | 论文提出 Space-Time U-Net，在单次模型处理路径中生成整段视频时长。 | 论文方法和公开结果绑定其架构和生成设置，不能推出任意时长下都保持全局一致。 |
| [VideoPoet](https://arxiv.org/abs/2312.14125) | 论文用 decoder-only Transformer 建模图像、视频、文本和音频等多模态输入。 | 其生成质量和 zero-shot 结果绑定论文数据与配置；codec、token 顺序和计算成本仍是具体设计变量。 |
| [Sora 2024 技术说明](https://openai.com/index/video-generation-models-as-world-simulators/) | 公开说明描述压缩后的时空 patches 表示，并明确未给出完整模型与实现细节。 | 只支持已公开的方法方向和展示观察；不支持对未披露架构、数据和训练规模的推断。 |
| [MME-Unify](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d8308c2c45cf95bfebb736be377f0982-Abstract-Conference.html) | ICLR 2026 论文评估多模态理解、生成和混合模态任务，并使用多个来源数据集。 | 其指标与模型集合是特定 benchmark 协议；不能与其他任务基准合并排名。 |
| [WorldSense](https://proceedings.iclr.cc/paper_files/paper/2026/hash/55dc32df563a35bf406717fb52c118d5-Abstract-Conference.html) | ICLR 2026 论文评估同步视频、音频和文本输入下的多模态理解。 | 其样本、问答和准确率限于该 benchmark 的领域和评分协议。 |
| [WBench](https://arxiv.org/abs/2605.25874) | 2026 年预印本评估多轮视频交互，并把视频质量、场景遵循、交互遵循、一致性和物理合规拆分。 | 研究结果受其测试案例、自动指标和人工验证方式限制；不代表真实物理世界闭环安全。 |

本次仅保留正文教学所需的机制与评估结论。章节中的计数、错误率和对照结果均明确标为教学构造；没有把论文数据改写为项目实测。

