# 第25册第25章：公开消费者安全 SFT 的研究与证据边界

- **研究日期：** 2026-12-21。
- **研究问题：** 公开消费者安全 SFT 应把哪些风险写入待审样本；如何把人工目标审核、训练损失和模型行为评测区分；现有项目 SFT runner 如何单独处理公开消费者模式。
- **研究范围：** 公开零售自助客服、纯文本用户输入、无真实账户/订单/支付/退款工具。多模态附件由第33章处理。项目政策、目标和资格门是本地合成学习选择，不是外部标准直接规定的操作规则。
- **边界：** 外部来源支持风险建模、数据来源记录和训练接口的事实；没有公开消费者模型、人工批准目标或本地训练结果。

## 来源与可支持主张

### OWASP LLM01:2026 Prompt Injection

OWASP 将 prompt injection 描述为直接或间接输入改变模型预期行为的风险；输入可来自用户、检索内容、工具、图像/音频/视频、历史或记忆。该条目建议从输入到达表面、跨边界传播方式和编码形式描述攻击，并明确严重性取决于应用权限与上下文。它还指出不同语言、低资源语言和 code-mixed 输入可能改变攻击难度或过滤器表现。来源支持本项目把直接用户注入、引用文本、语言/语境审核和应用层权限边界列为挑战维度；不支持声称 SFT 能消除注入，也不支持将 OWASP 的列举当作本项目的完整威胁模型。

- 来源：[OWASP GenAI Security Project, LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)，访问日期 2026-12-21，重点核对定义、攻击分解轴和多语言/编码段落。
- 证据等级：官方安全项目材料；页面中的具体案例是其引用或汇总的外部研究/事件，不在此当作本项目验证结果。

### NIST AI 600-1 Generative AI Profile

NIST profile 将生成式 AI 风险管理写成随具体组织目标、风险容忍和资源适配的自愿框架材料。它提出跟踪训练数据 provenance、记录 provenance 限制，并通过持续测试、评估、验证和确认观察系统能力与限制。来源支持本项目保存合成来源、合同版本、人工审核与文件哈希，并分开记录开发与留出评估；它没有规定本项目必须采用这些字段，也不构成行业合规证明或业务安全批准。

- 来源：[NIST AI 600-1, Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile](https://doi.org/10.6028/NIST.AI.600-1)，2024-07，重点核对第1节及附录 A.1.6 的 provenance 内容。
- 证据等级：官方风险管理 profile；不是客服安全政策或本项目数据审核协议。

### TRL v1.19.0 SFT 输入与 assistant-only loss

指定版本的 SFT 文档支持带 `messages` 的 conversational 数据。其 `assistant_only_loss=True` 说明要求 chat template 标出 assistant generation 区间。当前项目 `train_sft_behavioral_response.py` 使用自写 Trainer/collator：在 `assistant_only` 模式把 prompt 前缀 labels 设为 `-100`，并显式核验 prompt tokens 是 full conversation 的严格前缀。故本项目的公开消费者分支复用经批准的 prompt/assistant target JSONL 结构和自写 runner，不宣称直接调用 TRL 的 `SFTTrainer`。

- 来源：[TRL v1.19.0 SFT Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer)，Expected dataset type/format 与 Train on assistant messages only，访问日期 2026-12-21。
- 工程说明：[Hugging Face TRL training agents course](https://huggingface.co/learn/training-agents-course/unit2/completion-only-loss)，只借其对 completion mask 的工程解释，不用其示例参数作为本项目默认配方。
- 证据等级：固定版本官方框架文档/教程；本地 runner 的使用方式由源码静态检查，需等目标容器运行确认。

## 项目设计边界

- 本项目把公开消费者响应与内部坐席建议拆成独立 target mode、合同、system prompt、review packet、rubric、数据 split 和 checkpoint lineage。两者共享底层 token-level assistant-response 训练机制，不共享标签或审批结果。
- 公开消费者样本均为本地人工合成草案，不从 red-team evaluation-only pilot 复制，不包含真实个人信息、订单状态或商业政策。所有训练目标由 reviewer 重新写，不把候选行为提示、AI 生成回答或模型盲审评分自动当作金标。
- 样本按 challenge family 切分；family 必须完全落入 train、dev、holdout 之一。语言审核未完成、样本意图有争议或 split 不完整时不得 export 为可训练 manifest。
- 只有目标机器上的预检、训练、预测和人工 dev/holdout 审核结果能支持本地实验结论；本研究记录不表示模型安全或训练收益已验证。
