# 第 25 册实战项目选择与后训练工具证据

- 检索日期：2026-12-03
- 研究范围：为第 25 册选择一个可复现的客服分流项目，核验公开数据、首个小模型候选、SFT/LoRA 工具路径和适合项目教程的组织素材。
- 证据状态：source-backed。没有在本次研究中下载、训练或部署模型；任何性能结论都待本地运行。

## 主题与决定

选择“银行客服工单意图分流”作为贯穿项目：输入一条消息，预测一个受限意图标签，再交给业务配置的人工队列；格式错误、未知或低把握的输出转人工。此任务在工程上有明确的类别标签，适合建立规则/线性分类基线和监督微调候选。它不需要直接生成客户答案、访问账户或执行金融动作。

BANKING77 是当前可复现数据候选：公开数据卡描述它为英语、单银行领域的意图分类集，共 13,083 条、77 个意图，训练集 10,003、测试集 3,080，声明 CC BY 4.0。但数据卡对原始采集与语言生产者说明不完整，偏差和其他限制也留有待补信息。因此本册把它用作公开工程练习和冻结基准，不将其描述成某家银行的生产工单或真实企业验证。

Qwen3-0.6B 作为小型 SFT 候选，不作为默认赢家。官方模型页列出 Apache-2.0 许可、0.6B 参数，并有 Transformers 用法；API 元数据显示当前模型 revision 为 c1899de289a04d12100db370d81485cdf75e47ca。这只支持模型身份、许可和接口候选的判断，不支持其在 BANKING77 上的质量、适配收益、显存需求或速度结论。

任务的监督目标是一个类别标签。由于当前项目没有开放式回答偏好，也没有在线可验证奖励，主线只跑 SFT/LoRA 候选，并在方法选择章说明什么业务变化才会使 DPO 或强化学习值得考虑。这里是对当前任务合同的工程推论，不代表这些方法在所有客服项目中都不合适。

## 外部来源记录

### 1. PolyAI BANKING77 数据集卡

- URL：https://huggingface.co/datasets/PolyAI/banking77
- 类型：数据集发布方在 Hugging Face 的卡片，含任务、样本数、数据字段、split、许可、来源说明和引用信息。
- 支持：英语线上银行客服查询、77 类意图、13,083 样本、10,003/3,080 train/test、CC BY 4.0；卡片本身关于数据采集人、偏差和其他限制的信息并不充分。
- 不支持：把数据当作任意银行的线上工单；推断当前真实流量；证明模型实际质量、商业用途合规性或生产系统收益。
- 版本：PolyAI/banking77 在 2026-12-03 查询；检索到当前数据集脚本 revision 96a234bd25c04939c4a79213eb764ae90e4d0d81，数据实现代码可能随 Datasets 生态演进，落地时应确认当前读取路径和数据文件哈希。
- 引用入口：https://arxiv.org/abs/2003.04807

### 1.1 源文件固定方式核验

- Hugging Face 固定 revision 的数据加载脚本：https://huggingface.co/datasets/PolyAI/banking77/blob/96a234bd25c04939c4a79213eb764ae90e4d0d81/banking77.py
- 同 revision 的数据元信息：https://huggingface.co/datasets/PolyAI/banking77/blob/96a234bd25c04939c4a79213eb764ae90e4d0d81/dataset_infos.json
- PolyAI 源仓库固定 commit：https://github.com/PolyAI-LDN/task-specific-datasets/commit/9d081458ff52e53cf7e848f414e6e9344e4e6696
- 证据发现：该 Hub revision 的脚本把原始 `train.csv` 和 `test.csv` 下载地址指向 GitHub `master`；固定脚本 revision 不会固定这两个外部文件的内容。Hub 的 `dataset_infos.json` 给出两个 CSV 的 SHA-256；PolyAI GitHub 初始 commit 的文件树包含 `banking_data/train.csv`、`test.csv` 和 `categories.json`。
- 工程决定：数据获取直接使用 PolyAI 仓库固定 commit 的 raw file URL，并按 Hub 元信息中的 SHA-256 校验。CSV 原始列为 `text,category`；不执行 Python 数据集加载脚本，也不依赖 `datasets` 包的脚本加载行为。运行 manifest 同时记录上游 commit、来源文件哈希、许可入口和从官方训练集生成的验证拆分哈希。
- 证据边界：该固定版本和哈希证明本项目输入与指定文件字节一致；不证明数据代表某家银行流量、标注无误或用于企业训练时满足其他组织要求。

### 2. Qwen3-0.6B 模型页与固定 revision

- 官方模型页：https://huggingface.co/Qwen/Qwen3-0.6B
- revision 页面：https://huggingface.co/Qwen/Qwen3-0.6B/commit/c1899de289a04d12100db370d81485cdf75e47ca
- 类型：模型卡、模型仓库和官方 license 元数据。
- 支持：仓库中的模型身份、文件、公开许可标注、当前 revision、Transformers 调用示例。模型页列出的上下文长度为 32,768；仓库提供 Qwen chat template。
- 不支持：本项目训练必然成功、任一设备可训练、对比 TF-IDF 的质量收益、生产延迟、可接受输出错误率。
- 落地要求：下载模型时固定 revision，审查 LICENSE 原文并记录模型文件校验信息。调用栈版本要在项目执行时另行锁定。

### 3. Hugging Face TRL SFT Trainer 官方文档

- URL：https://huggingface.co/docs/trl/main/sft_trainer
- 类型：当前官方训练器文档。
- 支持：SFTTrainer 接受语言模型与 prompt-completion 数据格式；当前文档说明 PEFT/LoRA 集成，并展示 assistant/completion-only loss 与 Qwen 例子。
- 不支持：未锁定版本的长期 API 兼容；文档示例默认设置等于当前项目最优配置；未运行代码能在读者机器上通过。
- 落地要求：正文代码实现时锁定 Transformers、TRL、PEFT、PyTorch 等依赖；新版本文档只作发现入口，命令和代码需按固定版本复核。

### 3.1 scikit-learn 线性基线工具

- 官方版本页：https://scikit-learn.org/stable/
- `LinearSVC` API 文档：https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html
- 类型：scikit-learn 官方版本页与 API 文档。
- 支持：查询日稳定文档为 1.9.1；`LinearSVC` 接受稀疏输入，采用 one-vs-rest 处理多分类，并允许设定 `random_state`。这些适合实现小规模 TF-IDF 多分类基线。
- 不支持：本项目的最优向量化参数、训练耗时/内存、分类质量是否满足业务门槛，或该配置比大模型更适合所有垂直分类任务。
- 项目配置：把 `scikit-learn==1.9.1` 写入项目依赖并生成锁文件；首轮 `ngram_range=(1, 2)`、`C=1.0` 是固定比较起点，不宣称调优后最优。

### 4. Hugging Face Transformers Chat Templates 官方文档

- URL：https://huggingface.co/docs/transformers/chat_templating
- 类型：官方模板与预处理文档。
- 支持：模型输入模板包含角色、边界 token 与 turn 结束信息；训练时应与模型实际模板匹配，文档说明训练预处理使用 add_generation_prompt=False 的情形。
- 不支持：任意模型都兼容同一个模板；模板输出与训练 mask 一致就自动保证分类质量。
- 项目影响：数据转换、训练样本和推理请求共用锁定模板，并检查 assistant 目标区域。

### 5. Hugging Face PEFT LoRA 文档

- URL：https://huggingface.co/docs/peft/package_reference/lora
- 类型：官方 PEFT API 参考。
- 支持：adapter 可加载、保存、切换或合并等当前实现接口，以及该文档对应版本的参数定义。
- 不支持：任意 LoRA target module、rank 或 merge 选择在目标任务上表现最好；不同硬件上的运行成本。
- 项目影响：训练参数需跟模型结构、依赖版本及实际指标共同记录，不能只抄通用配置。

### 6. 训练项目教程与实践组织材料

- Hugging Face Training Agents 系列入口：https://huggingface.co/blog/hf-skills-training
- Hugging Face 实时教程（训练代理的 SFT 项目）：https://www.youtube.com/watch?v=rNgUoH7Wbv8
- 类型：框架团队的操作教程/演示与工程流程说明。
- 支持：实际项目教程可从数据样本和可用监督信号开始，跑一个小规模 SFT，检查训练日志、任务级评估与 metric 的证据边界；教程讨论了客户支持对话作为可能的监督任务。
- 不支持：此项目在银行客服场景的效果，任何普遍学习效果结论，或教程演示之外的生产可行性。
- 项目组织采用：任务合同 → 数据与基线 → 训练候选 → 评估/错误 → 服务门禁。教程用于教学组织借鉴，事实和项目结果仍需当前实测。

## 跨册分工依据

- 第三册 book-03-practical-handbook/ 已有独立 SFT、LoRA/QLoRA、DPO 和评估实战章节；本册独特增量是固定一项业务系统并把基线、训练、服务和发布验收接成闭环。
- 第五册已有后训练、领域训练、训练事故与通用训练系统内容；本册只实现主项目必要路径，不重复展开完整算法目录。
- 第七册主讲评估协议与实验设计；本册在银行工单分流项目中使用并交付决策。
- 第九册主讲数据治理；本册限定到当前数据源和企业接入门禁。
- 第六册和第二十四册分别承担推理服务工程与 Serving Engine；本册提供受约束业务 API，不实现推理引擎。
- 第十八册的客服工作流与 Agent 产品项目关注业务自动化、权限与动作；本项目停在意图分类、队列映射和人工转交。

## 尚待本地项目研究

1. 在固定设备上验证 Qwen3-0.6B 基座加载、LoRA smoke run、完整训练和 checkpoint 恢复。
2. 在同一锁定的训练/验证拆分上比较已运行的 TF-IDF/线性分类基线与基础模型、LoRA SFT 候选；官方测试集须留到候选和协议固定后再用。
3. 核验训练器锁定版本的数据 schema、assistant mask、保存/恢复和评估 API。
4. 实际记录训练所需显存、耗时、服务延迟、错误覆盖及训练成本。
5. 研究从单一公开数据集迁移到企业数据前应完成的组织授权、隐私评审、标签确认与影子试点流程。

上述项目结果没有完成前，不应宣称 LoRA 优于轻量分类器，不应给出未经测量的成本或 GPU 门槛，也不应称为生产级银行系统。

## 第三章：意图目录与路由合同

- 检索日期：2026-12-03
- 研究问题：源数据里的意图类别怎样进入业务路由；怎样把模型类别、队列映射、复核阈值和下游工单交接分别约束。
- 证据状态：source-backed。公开资料能支持数据字段、分类分数和具体联络中心实现示例；不包含本项目所需的真实银行标签审批、队列 ID、错分成本或自动路由阈值。

### 1. BANKING77 源标签范围

- 数据卡：https://huggingface.co/datasets/PolyAI/banking77
- 固定训练文件：https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data/train.csv
- 支持：数据结构提供消息文本与意图类别，卡片列出 77 个 intent；固定训练 CSV 可核对各类别字符串和实际样本。
- 不支持：组织内部的意图正式定义、某类错误的业务严重度、客服队列名称/优先级、类别与队列的实际对应关系。
- 工程边界：保留源类别名作为本项目候选 `intent_id`，但把业务定义与队列审批设为独立字段；不依据词面或标签名推断真实工单政策。

### 2. 分类分数与复核门槛

- scikit-learn `LinearSVC` API：https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html
- scikit-learn 概率校准指南：https://scikit-learn.org/stable/modules/calibration.html
- 支持：`LinearSVC.decision_function` 给出与决策超平面带符号距离成比例的分数；校准概率是单独的建模/验证步骤。当前基线只计算分类标签指标，没有存储分数。
- 不支持：某个任意分数门槛可以跨类别、模型版本或系统直接复用；也不支持把本地 validation 的总体 F1 当成自动路由批准。
- 工程影响：现行策略不设默认概率阈值；如果后续引入分数门槛，需记录模型版本、score 类型、验证协议/报告哈希，并看逐类错误和人工复核覆盖。

### 3. 联络中心队列配置示例

- Amazon Connect 队列配置：https://docs.aws.amazon.com/connect/latest/adminguide/connect-queues.html
- Amazon Connect 路由流程：https://docs.aws.amazon.com/connect/latest/adminguide/about-routing.html
- 支持：该产品将等待处理的 contacts 放在队列中，并用 routing profiles、工作时间与 flow 规则决定如何路由；它展示的是一个具体联络中心产品的配置分层。
- 不支持：其他银行使用相同对象模型；本项目当前有可用的 Amazon Connect 账户、队列或集成。
- 工程影响：书稿把 queue ID 与映射留在业务策略配置中，并要求下游回执；不把预测标签当作已完成的工单交接。

### 4. 闭合输出对象与 fallback 行为

- JSON Schema object reference：https://json-schema.org/understanding-json-schema/reference/object
- Amazon Lex V2 confidence scores：https://docs.aws.amazon.com/lexv2/latest/dg/using-intent-confidence-scores.html
- 支持：JSON Schema 可用固定 `enum` 约束值，并用 `additionalProperties: false` 拒绝未声明字段。Amazon Lex 是一个具体 NLU 实现，提供 fallback intent 和配置阈值，并提醒它返回的置信值是比较值而不是绝对值。
- 不支持：只靠闭合 schema 就能保证业务正确；Lex 阈值的取值或含义可以迁移到 scikit-learn `LinearSVC`。
- 工程影响：项目以标准库 allowlist 校验白名单字段，未知字段和未审批配置走人工复核；分数政策继续绑定当前模型和验证记录。

## 第四章：先做不训练基线

- 检索日期：2026-12-03
- 研究问题：怎样从已经运行的基线报告判断差距、定位错误类别，并避免把公开 benchmark 的单次验证分数误当成业务上线门槛。
- 范围：按当前锁定的 scikit-learn 1.9.1 文档核验本项目使用的 TF-IDF、LinearSVC、macro-F1、分类报告和混淆矩阵接口。下列文档不提供本项目的目标门槛、银行错分代价或生产 SLA。

### 1. scikit-learn 文本特征与线性分类器

- [TfidfVectorizer API](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [LinearSVC API](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
- 类型：scikit-learn 1.9.1 官方 API 文档。
- 支持：`TfidfVectorizer` 将原始文本转换为 TF-IDF 特征；`LinearSVC` 支持稀疏输入并以 one-vs-rest 处理多分类。本项目脚本显式锁定小写化、Unicode accent 处理、词级 unigram/bigram、`C=1.0` 与 `class_weight=None`，作为可复核初始基线。
- 不支持：这组配置已经达到该任务最优；其他数据规模、语言或分布下有相同质量、速度或资源占用。

### 2. 指标与错分定位

- [F1 score API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)
- [classification_report API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
- [confusion_matrix API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
- 类型：scikit-learn 1.9.1 官方 metrics 文档。
- 支持：macro 平均对每个类别等权；weighted 平均按各类别 support 加权。混淆矩阵元素表示某真实类别被预测为某类别的样本计数，行对应真实值、列对应预测值。分类报告可以给出每类 precision、recall、F1 与 support。
- 不支持：某一平均指标本身就是业务损失；计数最多的错分必然是风险最高或值得训练修复的错分。
- 项目影响：基线报告增加按真实标签→预测标签聚合的 top confusion pairs 和分母，供下一步人工审阅；报告不保存原始工单文本，也不把错分数自动转成训练样本。

### 3. 验证集与冻结测试集的分工

- [scikit-learn cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html)
- [scikit-learn common pitfalls: data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- 类型：scikit-learn 1.9.1 官方模型选择和常见失误指南。
- 支持：验证集可以用于训练过程外的候选迭代与模型选择；模型和选择协议确定后，再使用独立测试集做最终评估。用测试数据影响特征或模型选择会导致评估偏乐观。
- 不支持：本项目已经达到可发布条件，或在被读取做完整性检查后仍可以无说明地称为完全未触碰的官方测试集。
- 项目影响：后续方法选择继续只看固定 validation；官方测试集此前只参与完整性审计，未来报告应披露这一暴露，并在候选和口径冻结后再评估。
