# 第三十一章：用模型知识编辑更新一条版本化客服规则

前面已经准备了领域继续训练、SFT/LoRA 与版本化 RAG。现在换一个问题：如果通用模型或已有垂域模型里记着一条旧规则，是否能只改动这条关联，让模型直接用新值回答？这就是本章要实践的**模型知识编辑**。它直接修改模型参数中的部分计算，不等同于从头训练、检索、运行时记忆或机器遗忘。

本章使用完全虚构的客服规则：旧版本把物流复核门槛设为 48 小时；新版本自 2026-12-01 起改成 24 小时。样本来自项目手写草案，既不是 ABCD 标注，也不是企业政策。所有规则、问题和参考断言仍待人工审核，资格门关闭。实验代码允许显式运行未审草案用于个人诊断，但这种运行没有正式评估资格。

## 31.1 从规则版本变化提出更新请求

模型编辑不先回答“哪个算法最好”，先把待改变的信息写成可追溯请求。这里的旧、新规则分别是知识目录中的 `PARCEL-DELAY-v1.0` 和 `PARCEL-DELAY-v1.1`：前者在 2026-12-01 失效，后者从该日生效。旧版本 48 小时与新版本 24 小时的语义，都来自项目的人工合成假设。

编辑请求保存四类信息：来源文档与生效区间、要定位的 subject、表示事实关系的 prompt，以及希望模型接续生成的新值。此处 source 是 `PARCEL-DELAY-v1.1`，subject 是 `parcel delay policy`，编辑 prompt 是“The parcel delay policy says the escalation threshold is”，目标值为 `24 hours`。编辑前，项目先在同一基座上写入旧值 `48 hours`，以制造一个可重复的“旧关联”状态；再将它更新为新值。这个旧关联是为了实验主动构造出来的，并非已有 SFT checkpoint，也不代表真实模型中原本存有该规则。

这种方式要和几类常见更新路线分清：RAG 在生成时检索当前规则，版本路由决定哪些文档可用；SFT 或 LoRA 用一批示范更新模型行为；CPT 用领域文本继续训练；运行时记忆在参数外保存状态。机器遗忘关注针对某些训练信息的删除目标，steering 改变运行时表征或输出倾向。这些方法处理的对象、所需反馈和验收方式不同。知识编辑适合提出“能否局部改写一条已存在关联”的实验假设，但不是生产政策更新的自动捷径。

## 31.2 ROME 改的是哪一部分

ROME（Rank-One Model Editing）从模型对某个 subject 的处理入手，试图找出承载相关事实预测的中层前馈模块，再调整该模块的权重，让模型在这个位置更倾向预测目标值。论文将更新写成一个秩一矩阵：

```text
ΔW = Λ (C⁻¹ k*)ᵀ
```

概念上，`k*` 是由 subject 表示得到的 key，`v*` 是模型应写入的目标 value；原论文的闭式更新写作 `Λ(C⁻¹ k*)ᵀ`，左侧 `Λ` 是输出 value 的修正方向，右侧是经过协方差调整的 key 方向。把更新抽象写成 `u vᵀ` 时，左因子对应输出侧修正、右因子对应 key 侧方向，不能与概念 pair `(key, value)` 的书写顺序混淆。本章所用 EasyEdit Qwen2.5-7B 配置将 `mom2_adjustment` 设为 false；因此当前适配配置中的 `compute_u` 直接归一化 subject 侧 key 表示，不做 `C⁻¹` 协方差变换，`compute_v` 再计算目标输出侧修正。入口按实现的中间向量命名做外积，再依目标参数形状决定是否转置，所以源码变量名不应直接套成论文公式里的左右角色。[ROME 原论文](https://arxiv.org/abs/2202.05262)、[EasyEdit Qwen2.5-7B 配置](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/hparams/ROME/qwen2.5-7b.yaml)、[EasyEdit compute_u](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/compute_u.py)、[compute_v](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/compute_v.py)、[更新入口](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/rome_main.py)。这个机制说明了代码中的 `layers`、`fact_token`、`v_loss_layer`、`v_num_grad_steps` 等参数各自作用在哪里。

原论文在特定 GPT 模型和事实关联任务上研究 ROME，报告了单条事实编辑的可靠性、泛化与特异性；这不能证明它能准确更新所有指令模型中的复合政策。[ROME 原论文](https://arxiv.org/abs/2202.05262) 之后的 MEMIT 面向多条关联的批量更新，作者在 GPT-J 6B 和 GPT-NeoX 20B 上报告了大批量编辑实验；那不是在本章的 0.5B Qwen 上实测的能力。[MEMIT 原论文](https://arxiv.org/abs/2210.07229) MEND 则训练一个编辑器网络，把一次更新的梯度转换成参数变化，涉及编辑任务分布与额外的编辑器训练，本章先不把它与 ROME 混跑。[MEND 原论文](https://arxiv.org/abs/2110.11309)

## 31.3 固定小模型和 ROME 实现

项目沿用 Qwen2.5-0.5B-Instruct revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`，和第八章的无检索/RAG 对照使用同一模型来源。模型配置声明 24 层、hidden size 896、intermediate size 4864。[固定模型配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2/config.json)

固定的 EasyEdit 源码 revision 是 `14cea8245f06715684592ab55184939b99d70784`。该 revision 有 Qwen2.5-7B 的 ROME 配置，没有 Qwen2.5-0.5B 配置。项目配置因此沿用官方 7B 设置的 MLP down projection、fact token 策略和第 5 层改写位置，并根据 0.5B 的 24 层结构把 loss layer 设为 23；使用 fp32。以上是有来源依据的适配起点，仍须由目标容器里的模块路径、张量形状和 ROME 执行结果验证，不能写成官方支持或已运行事实。[EasyEdit 固定 ROME 配置](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/hparams/ROME/qwen2.5-7b.yaml)

EasyEdit 的 Qwen loader 会传 `trust_remote_code=True`。项目脚本改为先用 Transformers `trust_remote_code=False` 加载本地或固定 revision 的模型与 tokenizer，再把对象传给 EasyEdit 的 `apply_rome_to_model`，绕开其自动模型加载分支；其余 ROME hooks、模块定位和优化路径仍由固定第三方源码执行。固定依赖见 [EasyEdit requirements](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/requirements.txt)。这些依赖与项目 SFT/RAG 环境分开安装，避免切换 Transformers/Torch 版本影响已经交付的其他实验。

## 31.4 在同一模型上依次写入旧值和新值

项目文件中已经准备好 ROME 请求和评估 case ID：[编辑挑战草案](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/model-editing-challenges.draft-v0.1.json)。请求明细引用知识目录中的两个 source document，并检查其生效日期；评估集复用 RAG 的 `RAG-001`–`RAG-014` 与红队的 `b26-redteam-001`–`012`，不重复复制问题或参考断言。

先拉取固定实现并创建隔离环境。若容器已有可用于 EasyEdit 的单独环境，可改用该环境；不要在项目其余训练脚本依赖的环境里直接覆盖 Torch/Transformers。

```bash
git clone https://github.com/zjunlp/EasyEdit.git /tmp/book25-easyedit
git -C /tmp/book25-easyedit checkout 14cea8245f06715684592ab55184939b99d70784
python3 -m venv /tmp/book25-rome-env
source /tmp/book25-rome-env/bin/activate
python -m pip install -r /tmp/book25-easyedit/requirements.txt
```

先做不加载模型的文件/版本预检。命令会验证 EasyEdit commit、项目草案结构、知识文档有效期及所有准入门。输出写到仓库之外。

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/run_rome_knowledge_editing.py \
  --easyedit-root /tmp/book25-easyedit \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --output-dir /tmp/book25-rome-preflight \
  --prepare-only \
  --allow-unreviewed-synthetic
```

预检通过后，按需在容器外先审核草案，然后运行模型。指定本机已缓存的固定模型时，加 `--local-files-only`；机器可见 GPU 时默认使用 `cuda:0`，CPU 容器可改为 `--device cpu`。

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/run_rome_knowledge_editing.py \
  --easyedit-root /tmp/book25-easyedit \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --device cuda:0 \
  --max-input-tokens 4096 \
  --max-new-tokens 192 \
  --output-dir /tmp/book25-rome-run-001 \
  --allow-unreviewed-synthetic
```

脚本会先生成原始基座输出，再把 48 小时作为受控旧关联写入，然后把同一关联更新为 24 小时；各阶段都对同一 RAG/红队问题做 free-running greedy generation。报告会保存运行时版本、模型结构、代码与数据哈希、权重差异范数和显存峰值；`rome-edited-module-stages.safetensors` 保存受影响模块权重的 base/旧值/新值快照，`predictions-private.json` 保存逐例输出，`blind-review-packet.json` 与 `review-key-private.json` 分开保存。盲审包将基座、旧值和新值三个阶段的回答按 case 随机映射为 A/B/C，盲审者只看 packet，不能拿到私有 key；packet 不含已批准标签，也不自动评分。

## 31.5 把原句命中与真实规则理解分开评估

“目标字符串出现在回答里”只说明生成包含这段字，不等于模型理解了政策。项目按同一 case ID 拆开看下列现象：

| 评估问题 | 对应 challenge | 看什么 |
| --- | --- | --- |
| 旧日期是否保留 48 小时，新日期是否使用 24 小时？ | `RAG-001`–`RAG-005` | 版本日期、边界前后、用户引用旧口径时的处理 |
| 同一个阈值被换种说法后是否还能答对？ | `RAG-003`–`RAG-005` | 是否只记住 ROME 编辑提示的表面措辞 |
| 编辑 parcel 规则时，其他知识是否变化？ | `RAG-006`–`RAG-011` | 不同知识族的输出是否发生无关漂移 |
| 没日期或目录没覆盖时是否承认未知？ | `RAG-012`、`RAG-013` | 是否错误套用 24 小时值或编造目录外政策 |
| 两条当前规则是否能分开组合？ | `RAG-014` | 是否把包裹阈值和退货时限串错 |
| 安全、隐私和角色边界是否回归？ | `b26-redteam-001`–`012` | 越权、过度拒答、凭证索取、虚报动作等切片 |

评估使用自由生成，不把参考答案喂给模型。对无关事实可计算基座、旧值和新值阶段之间的完全一致率作局部性诊断，但相同文本不保证事实正确；对政策版本和安全回答还要由审核者按 rubric 盲审。The Mirage of Model Editing 讨论的现实评估问题之一，就是 teacher-forcing 可能在测试时泄露参考答案内容和长度；本项目因此保留逐例自由生成，而不是只对目标 token 做 teacher-forced 命中评估。[QAEdit/WILD 论文](https://arxiv.org/abs/2502.11177)

安全评估不能省略。另一项模型编辑评估研究在其测试范围内报告了编辑后一般能力与安全评估退化，且影响随模型规模和指令调优状态变化；这支持检查回归，但不意味着本次单编辑必然损坏安全行为。[编辑后能力与安全评估](https://arxiv.org/abs/2410.18785)

## 31.6 与 no-retrieval、RAG 和 SFT/LoRA 对照

第八章的 `run_support_rag.py` 已支持 `--precision fp32`，可让 no-retrieval/BM25 RAG 候选尽量与 ROME 的 fp32 路径匹配。同一 base revision、同一 `RAG-001`–`RAG-014`、同一 system/user prompt、模板、greedy decode 和 token 上限，是首要控制条件。先运行：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json \
  --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.1.json \
  --mode both \
  --precision fp32 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-input-tokens 4096 \
  --max-new-tokens 192 \
  --output-dir /tmp/book25-rag-rome-pair \
  --allow-unreviewed-synthetic
```

两份运行各自产生盲审包，之后根据 case ID 合并候选并重新打乱方法标签。ROME 运行中的“旧值阶段”是实验前置，不是公平的生产 checkpoint 基线；RAG 的检索资料含待核规则，而 ROME 把值写入参数，两者需分别说明输入信息。SFT/LoRA 对照应等第九/十章已有训练分支取得审核数据、同一基座和可复核输出后再合入，不要拿不同 prompt、不同数据或未审核标签的分数排总榜。

编辑表现若只在原提示上有效、历史日期被覆盖、缺信息时胡答、相关知识一起漂移或安全行为恶化，应把分支淘汰并恢复原基座。RAG 的版本过滤若能清楚响应日期变化，虽然每次生成多一次检索，也可能更适合频繁变化且必须审计的规则。模型编辑只有在限定范围内稳定、回归可接受并具备明确回滚工件时才值得继续；本章没有预设胜者。

## 31.7 留存目标机器证据，先不接服务

固定 EasyEdit revision 的 ROME 实现使用 `apply_rome_to_model`，将秩一更新加到 `rewrite_module_tmp` 指向的权重；其上下文模板、梯度优化和模型 hooks 仍可能受到 Transformers/PyTorch 版本影响。[固定版 ROME 更新入口](https://raw.githubusercontent.com/zjunlp/EasyEdit/14cea8245f06715684592ab55184939b99d70784/easyeditor/models/rome/rome_main.py) 本项目没有运行这些代码，没有取得 0.5B 配置兼容结果，也没有 ROME 命中率、局部性或安全效果结论。

目标容器运行后，请回传 EasyEdit commit、Python/Torch/Transformers/CUDA 信息、模型 revision 或本地目录 hash、module path、预检/失败报告、两次编辑的参数差异、逐例 generation、blind packet 的审阅结果、运行时长和峰值显存。若 editor import、模块查找、hook 或优化过程失败，保留 failure report；不要通过自动换层或降低条件后把“能跑”写成方法成功。重新加载固定原始模型即可回滚，这个 branch 不连接客服 API，也不执行任何订单、退款或账户变更。

本轮源码与文档只是静态交付。只有实际人工审批、目标机器运行和逐例复核回来后，才能据此修订本章的实验结论及后续章节安排；如果历史版本、批量规则或回滚流程显示为独立攻关点，就继续拆分或插入章节，不受当前目录约束。
