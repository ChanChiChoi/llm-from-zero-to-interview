# 第十五册第五章：多模态 Instruction Tuning 的实战证据

研究日期：2026-12-02。检索主题：VLM 指令微调样本与模板、assistant loss mask、训练批次、任务数据混合、阶段选择及适合初学者的讲解路径。检索包括原始论文、官方项目/框架文档、工程教程和课程讲义。下列公开配方各自绑定模型、版本和数据，不构成通用训练处方；本章示例为合成合同页，未做本地训练或效果复现。

## 方法论文与公开训练配方

- Liu et al., [Visual Instruction Tuning / LLaVA](https://arxiv.org/abs/2304.08485)：论文支持把图文对重新组织为多模态指令数据、训练视觉语言助手的研究路线及其论文评估；论文的结果绑定 LLaVA 模型、生成数据和评估协议。
- Liu et al., [Improved Baselines with Visual Instruction Tuning / LLaVA-1.5](https://arxiv.org/abs/2310.03744)：支持该论文中的公开训练和评估设置；不能替代合同/OCR 目标上的复测。
- [LLaVA 官方 README](https://github.com/haotian-liu/LLaVA/blob/main/README.md#train)：访问日期 2026-12-02，main 分支动态内容。记录 LLaVA-1.5 两阶段训练：558K LAION-CC-SBU 子集用于连接冻结视觉编码器和冻结语言模型，视觉指令阶段使用约 150K GPT 生成的指令数据和约 515K 学术任务 VQA 数据；最终 mix 文件列出的图像来源包括 COCO、GQA、OCR-VQA、TextVQA 和 VisualGenome。该配方绑定 LLaVA-1.5 模型、数据、代码和硬件，不构成通用混合比例。
- [LLaVA 官方数据说明](https://github.com/haotian-liu/LLaVA/blob/main/docs/Data.md)：访问日期 2026-12-02；说明该项目的数据文件与提示词入口，并提示部分图片可访问性和许可限制。文件可下载不等于可无条件训练或再分发。
- [LLaVA 官方自定义数据微调指南](https://github.com/haotian-liu/LLaVA/blob/main/docs/Finetune_Custom_Data.md)：访问日期 2026-12-02。样本字段包括 `id`、`image`、`conversations`；指南按任务数据规模建议 LoRA 或全量微调，并提示需要按数据与硬件调整参数。该项目实践不证明一种微调方式对所有任务都更优。

## 框架和实现文档

- Hugging Face Transformers，[Multimodal chat templates v5.24.1](https://huggingface.co/docs/transformers/v5.24.1/chat_templating_multimodal)：官方固定版本文档，访问日期 2026-12-02。支持多模态 `content` 由不同类型项目组成、Processor 负责预处理/分词/模板应用，以及模型输入输出包含多模态字段的示例；实际字段依赖模型与版本。
- Hugging Face TRL，[SFT Trainer v1.19.0](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)：官方固定版本文档，访问日期 2026-12-02。assistant-only loss 依赖对话数据和模板 generation span 标记；VLM assistant-only 用法要求 Transformers 不低于 5.18.0。文档还提醒 `max_length` 截断可能删除图像 token，并展示 `max_length=None` 或先验证所有数据样本上限安全的处理方式。它不定义任意自定义 collator 的正确性。
- Hugging Face，[Vision Language Models Explained](https://huggingface.co/blog/vlms)：官方工程教程，访问日期 2026-12-02。示范特定 LLaVA-1.5/TRL 教程中的消息模板、Processor、图文 collator 与 batch 生成；示例的 label 只显式屏蔽 padding，不能误读为通用 assistant-only mask，也不代表当前所有版本的稳定 API。
- [PyTorch 2.15 `CrossEntropyLoss`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html)：核对 `ignore_index` 和 reduction 语义；不会替自定义数据流水线确定 assistant span 或 shift 坐标。
- OWASP [LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)：用于确认将媒体文字视作外部不可信输入的风险类别；不能证明任何模型或应用有可靠的内在防护。

## 任务和评测来源

- Singh et al., [TextVQA](https://arxiv.org/abs/1904.08920v2)：支持图片文字问答的任务定义和数据背景；不等于任意文档 OCR 质量保证。
- Masry et al., [ChartQA](https://arxiv.org/abs/2203.10244v1)：支持图表读取、数值和逻辑问答的公开任务/评估入口；结果不能直接外推到业务图表。
- Gong et al., [MM-SafetyBench](https://arxiv.org/abs/2311.17600v5)：支持多模态安全评测的研究背景；不能替代产品 ACL、工具权限或副作用验证。
- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010v8)：提出记录数据集组成、来源和推荐用途的文档框架；框架不构成许可证明，也不保证所填字段属实。

## 教学与组织参考

- M. Seyfi，[VLM training stages](https://mseyfi.github.io/llm-vlm/vision/vlm-training-stages.html)：课程讲义/工程教学笔记，访问日期 2026-12-02。用模块解冻、训练阶段、数据和面试追问组织训练解释，并比较多个公开配方；其数字和经验须回到所引论文核验，不能把“多数配方”变为必然顺序。
- CUHK(NLP) [Lecture 10: Multimodal LLMs](https://nlp-course-cuhksz.github.io/materials/2026_fall_slides/Lecture10_Multimodal_LLMs.pdf)：2026 秋季课程讲义，访问日期 2026-12-02。用“数据改造、自指令生成、数据混合”展示指令数据构造的全局框架，并给出生成问答与框标注例子；用于组织讲解，不单独证明所生成标注的真实性或训练收益。
- Hugging Face，[Vision Language Models Explained](https://huggingface.co/blog/vlms)：官方教程，访问日期 2026-12-02。展示某个 LLaVA-1.5/TRL 训练实现中的模板、Processor、collator 和标签构造步骤。教程示例只显式屏蔽 padding；不能据此推断通用 assistant-only mask，也不能视为当前所有 API 的版本合同。

## 重要边界

公开样本数量、数据配比、学习率、global batch、训练时间和冻结阶段属于单模型方案。解释数据混合时应区分样本数、有效监督 token 与任务成功率；解释 LoRA/冻结策略时要保留训练目标和硬件条件。assistant-only mask 只规定哪些输出 token 计入损失，不验证答案是否有视觉证据；结构校验和格式正确也不能代替独立任务评估。
