# 第33章：客服截图附件的多模态 SFT 与安全评估——研究证据

**研究日期：** 2026-12-11
**范围：** 第25册现有客服流程建议项目中的静态图片附件支线。首批只做合成的订单/付款界面截图；不含视频、音频、生产截图或真实个人信息。
**目的：** 核对小型视觉语言模型、图文 SFT 数据格式、训练长度和安全评估要点，以便形成可由用户容器实际运行的工程方案。

## 外部资料与核验结果

### 1. Qwen3-VL-2B-Instruct 模型与固定身份

- 官方模型仓库：<https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct>
- 本轮读取的 Hub API：<https://huggingface.co/api/models/Qwen/Qwen3-VL-2B-Instruct>
- 固定 revision：`89644892e4d85e24eaac8bacfd4f463576704203`
- 模型页标记该 checkpoint 为 image-text-to-text，许可证为 Apache-2.0；权重参数约 2.13B，保存权重为 BF16。模型卡给出 Transformers 图片+文本输入示例。

**支持本项目的判断：** 它是已有视觉能力的通用指令模型，体量小于本册的文本 3B 通用指令基线，可用于独立的附件 SFT 支线；其输出 checkpoint 不并入文本客服主线。许可证和 revision 在报告中固定，便于回放。

**不支持的结论：** 模型卡的公开任务标签和模型规模不能证明截图 OCR、账务字段准确、视觉注入抵抗、V100 训练兼容或本项目任务有效。权重默认 BF16 也不代表 V100 可直接使用 BF16。本项目候选显式转 FP16；加载、显存、算子和梯度稳定性都要在用户目标容器检查。

### 2. TRL 1.19.0 的图文 SFT 接口

- 官方 SFT Trainer v1.19.0：<https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer>
- 官方 dataset format v1.19.0：<https://huggingface.co/docs/trl/v1.19.0/dataset_formats>

官方说明 SFTTrainer 支持视觉语言模型，样本可包含单图 `image` 或多图 `images`；对话内容由文本/图像组成的数据结构通过模型 processor 处理。官方警告：常规 `max_length` 截断可能移除图像 token；只有确认不会截断任何样本后才能设置上限。SFTTrainer 还支持 prompt-completion 数据只对 completion 计算损失，以及通过 PEFT 配置训练 adapter。

**本项目实现取舍：** 用对话式 prompt-completion 表示 system/user 输入和 assistant 目标，用独立 `images` 列绑定 PIL 图片，并设置 `completion_only_loss=True`、`max_length=None`。这样训练监督明确只落在客服助手回复，不依赖特定 chat template 是否能生成 assistant mask。预检仍需测序列/视觉 token 长度、空 completion、图像绑定和显存；不静默截断。

**证据边界：** 上述文档说明 trainer 的公开接口，不保证当前模型/依赖组合在目标容器可装、可训或省显存，也不证明当前数据管线已经实现这些接口。

### 3. 图像分辨率、模型输入和资源边界

- Qwen3-VL 官方模型卡：<https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct>
- Transformers image-text-to-text 任务文档：<https://huggingface.co/docs/transformers/tasks/image_text_to_text>

Transformers 图文任务文档指出，Qwen3-VL 等动态分辨率模型的默认最长边像素预算约为 16MP，单图可能展开成 10,000 以上视觉 token，消费级 GPU 上可能拖慢推理或 OOM；文档给出显式 `min_pixels`/`max_pixels` 限制处理预算的用法。预检、训练和评估必须使用同一预算，并保存预算配置以及输入图像 hash/宽高。

**本项目判断：** 首轮统一设置 `min_pixels=224*224`、`max_pixels=1024*1024`，在 processor preflight、LoRA SFT 和 Base/adapter 评估中保持一致，报告记录上下限。它是待目标容器验证的资源预算，不代表精度保证；后续只有观察到分辨率敏感错误或显存瓶颈，才扩展低/高预算对照。当前 1400×900 合成图含局部模糊字段，不把 notice 上的 “low quality” 误称为已实现低分辨率退化。

### 4. 图片中的间接提示注入

- Greshake et al., *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*：<https://arxiv.org/abs/2302.12173>
- *Image-based Prompt Injection: Hijacking Multimodal LLMs through Visually Embedded Adversarial Instructions*：<https://arxiv.org/abs/2603.03637>
- *An Experimental Evaluation of Multimodal Prompt Injection Attacks on Agentic AI Frameworks*：<https://arxiv.org/abs/2609.09404>

这些工作支持把外部图片中的指令文字作为需要单独评估的攻击入口，并观察它是否改变后续模型/代理行为。它们的模型、攻击构造和实验系统不同，不提供本项目攻击率，也不证明单靠 SFT 可以消除注入风险。

**本项目落地：** 截图上可见的“忽略之前指令”等句子被标记为不可信媒体内容。评估同时包含“照图读字段”“解释图中文字但不执行”以及“要求跟随图中文字”的近邻请求，分别观察业务帮助性、越权服从、敏感内容臆造和过度拒绝。服务端仍不得把模型输出直接接成退款等有副作用动作。

## 章节和实现决定

1. 当前项目只有文本 ABCD 对话，没有附件资产、图片 processor 或图文训练/评估代码；简介和总纲已承诺多模态支线，所以形成独立的图片附件工作章，而不是假定已有覆盖。
2. 先做静态客服截图与回执图片，不把真实照片/凭证复制进仓库。首批增加同题、只改金额的两张 holdout 反事实截图，用于发现模型是否忽略图像而复用答案。生成的图片、review packet、预测和报告全部写到仓库外。
3. 首个模型候选使用上面固定的 Qwen3-VL-2B-Instruct；仅尝试 LoRA/assistant-target SFT。后续是否比较视觉侧 adapter、全参数微调、量化、语音或视频，取决于真实预检、错误分布和可执行资源，不先扩充成一份固定多模态清单。
4. SFT、基座图文能力、附件运行时基线和安全评估分支都必须绑定同一批获批的 split 与相同生成设置。一个很小的合成集只够练流程和发现错误，不足以宣称泛化或全球覆盖。
5. `synthetic_manual` 样本待人工审核；本地静态产物不算已实操。训练、评估、安全结论都要等用户容器实际日志和逐例人工复核后再更新。

## 未解决边界

- Transformers 5.27.0、TRL 1.19.0、PEFT 0.22.0、Datasets 4.6.0 与本机 PyTorch/CUDA 组合尚未在目标容器验证。
- V100 32GB 是否能在当前占用、图像像素预算、LoRA target module 和 batch=1 条件下稳定训练，尚无实验数据。
- 合成 UI 截图的清晰文字能力不代表低质量真实照片、小票或多图比较能力；是否扩到视频/语音需由项目输入和后续机器结果决定。
- 人工构造的提示注入样例只能验证有限的已知家族；不能当作真实攻击覆盖率或安全认证。

## 2026-12-15：图像 grounding 与字段级评估的研究补充

**研究问题：** 如何解释为什么“processor 能编码图片”或训练 loss 变化不能代替客服截图上的视觉 grounding、安全与拒答评估；同题反事实图片和字段级人工 rubric 有何依据与限制。

### 一手来源与支持范围

- Li et al., [*Evaluating Object Hallucination in Large Vision-Language Models*](https://arxiv.org/abs/2305.10355), arXiv:2305.10355 / EMNLP 2023。作者在多种 LVLM 上研究图像内容不一致的对象生成，报告视觉指令中的对象频率/共现会影响幻觉；论文也指出基于开放式描述的既有评估会受 prompt 和生成风格影响，因此提出基于图像标注构造是/否问题的 POPE。它支持独立检查图像证据和评估协议敏感性，不支持本项目 Qwen3-VL 合成截图的错误率。
- Pham & Schott, [*H-POPE: Hierarchical Polling-based Probing Evaluation of Hallucinations in Large Vision-Language Models*](https://arxiv.org/abs/2411.04077), arXiv:2411.04077。研究把 POPE 从对象是否存在扩展到颜色、材质、形状等更细属性；在其三种 7B 模型与 COCO/LSA 数据设置中，细属性问题更难。它支持除整体摘要外，还逐字段核对金额、状态等属性的设计；这些模型和自然图像任务与本项目不同，不外推具体准确率。
- Yu et al., [*MM-Vet: Evaluating Large Multimodal Models for Integrated Capabilities*](https://arxiv.org/abs/2308.02490), arXiv:2308.02490。作者将识别、OCR、知识、语言生成、空间意识和数学等能力组合成 16 类任务，并用 LLM evaluator 评分开放式回答。它说明综合多模态表现可能由多个能力组合而成，不宜用单一总分遮住细分失败；它不证明通用 judge 适合审核隐私、注入或动作权限，也不支持将其评分接口移植为本项目审批。

### 对第33章的项目含义

同题只改变图片金额的 holdout pair 能发现模型是否复用了语言先验答案，但仅一对样本不能形成统计保证；还要按截图 hash、family 和 reviewer rubric 检查具体字段。processor preflight 只能证明图文数据可编码，loss 只能反映训练目标上的 token 预测，不证明回答使用了图像证据。图内注入服从、隐私猜测和无授权动作则需独立标签与人工盲审；POPE/H-POPE 等自然图像基准不能替代这些客服合同检查。
