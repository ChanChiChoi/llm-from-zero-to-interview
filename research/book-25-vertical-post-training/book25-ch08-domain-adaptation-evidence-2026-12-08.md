# 第八章：领域继续预训练与知识适配研究记录（2026-12-08）

## 研究问题与范围

核对客服项目首轮 DAPT 是否有可用语料、怎样保持来源 split 与敏感资产边界、CPT/DAPT/SFT/RAG 各自改变什么，以及小规模因果语言模型训练与评估的实现依据。检索日期为 2026-12-08 UTC。此处的研究用于修订第八章结构、数据处理脚本和正文，不表示本项目已经运行 DAPT、RAG 或知识吸收评估。

## 直接研究来源

| 来源 | 类型/版本 | 可支持的主张 | 证据边界 |
| --- | --- | --- | --- |
| Gururangan et al., [Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks](https://aclanthology.org/2020.acl-main.740/) | ACL 2020 原论文 | 论文在四个领域、八项分类任务上研究 DAPT/TAPT，并报告特定设置下的任务收益；TAPT 数据比 DAPT 小且更贴近目标任务 | 研究对象主要是 RoBERTa 类掩码语言模型与分类任务，不能外推为 Qwen causal LM、客服生成或本项目必然收益 |
| Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) | NeurIPS 2020 原论文 | 说明 RAG 组合参数记忆与可检索的非参数记忆，并将事实溯源和知识更新列为重要问题 | 论文的具体实现是 seq2seq 模型与 Wikipedia 密集索引；不证明本项目 TF-IDF/RAG 实现质量或效果 |
| Hugging Face, [Causal language modeling](https://huggingface.co/docs/transformers/en/tasks/language_modeling) | 官方 Transformers 当前任务文档；检索时对应 Transformers 5.27.0 的项目依赖候选 | causal LM 使用左侧上下文预测下一个 token；官方教程展示文本拼接/分块、`DataCollatorForLanguageModeling(mlm=False)` 与 `Trainer` 的训练流程 | 教程数据和模型不同；API 要在目标容器中验证，文档代码不代表本项目运行结果 |
| Elhady et al., [Emergent Abilities of Large Language Models under Continued Pre-training for Language Adaptation](https://aclanthology.org/2025.acl-long.1547/) | ACL 2025 原论文 | 特定语言适配实验观察到不含原语言数据的 continued pretraining 可较早出现遗忘；验证困惑度没有揭示全部下游能力变化 | 对象是语言适配，不是客服领域；用于支持“同时测目标文本和保留能力”的评估要求，不导出本项目的混合比例或训练配方 |
| Hugging Face, [Qwen/Qwen2.5-1.5B model card](https://huggingface.co/Qwen/Qwen2.5-1.5B) 与本地[模型候选记录](book25-qwen25-small-model-candidate-2026-12-08.md) | 官方模型卡；固定 revision `8faed761d45a263340a0528343f099c05c9a4323` | 提供本册当前候选 Base checkpoint 的身份、revision 与公开许可标记 | 候选模型并未在训练容器运行；不得据模型卡推出训练耗时、质量或显存峰值 |
| [Transformers 5.27.0](https://pypi.org/project/transformers/5.27.0/)、[Accelerate 1.16.0](https://pypi.org/project/accelerate/1.16.0/)、[ijson 3.6.0](https://pypi.org/project/ijson/3.6.0/) | PyPI 官方发布元数据，检索时当前版本 | 支持锁定本轮示例脚本依赖和用 `ijson` 逐个读取 JSON split 的实现选择 | PyPI 发布不证明与目标容器中的 PyTorch/CUDA 组合兼容；PyTorch CUDA wheel 另按目标机器安装 |

## 项目内可用语料与边界

固定 ABCD manifest 记录了压缩源文件 SHA-256 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`，源 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`；本地审计记录 train 8,034 段对话/176,434 轮，dev 1,004 段对话/22,380 轮，test 1,004 段对话/22,169 轮。ABCD 适合作为公开客服文本的受控练习语料，不代表企业生产数据。

已有固定 split 审计发现完整去词汇化对话没有 train/dev 精确重复；另一次近重复复核在 11 个 dev 决策前缀上找到模板/FAQ 近邻候选，不能据此认定同一案例泄漏，但也不能把 dev 语言模型损失称为盲测。源 manifest 还指出：上游仓库的 MIT LICENSE 是否覆盖每个数据资产未获 README 确认；项目用途被限定为个人本地学习，不提交原始或对话派生文本，也不对授权范围作法律判断。上述事实沿用[ABCD 固定版本证据记录](book-25-abcd-workflow-dataset-evidence-2026-12-03.md)和[本地数据 manifest](../../projects-25-vertical-post-training/customer-support-workflow/manifests/abcd-v1.1.json)。

因此，本章脚本只读取固定源文件的 `train`、`dev` 顶层数组和 `delexed` 轮次，从 `customer` 与 `agent` 轮提取文本；排除 `action` 轮、targets、scenario、原始值和 test split。输出中的对话文本严格写到仓库外，并附源 revision/hash、角色过滤、行数与产物 hash。validation 从原始 dev split 建立；脚本还会跳过过滤后与训练对话精确相同的 dev 文本。先前的共享模板候选仍需在解释指标时交代。

第七章的版本化物流规则目前只有一个知识 family，九条 010–018 挑战及其标签/reference 仍待审核，所有 train/eval 准入门关闭。因此不能把它们拼入 DAPT corpus 或作为知识吸收 gold。首轮 DAPT 的结论范围仅限于客服文本 continuation 与数据/训练管线是否跑通；它不测“学会政策”、角色决策或安全对齐。政策知识需要多个独立、版本互斥可追踪且审核通过的 family，另行做 family-disjoint heldout 后再开评测。

## 方法与实验组织判断

1. **DAPT 只是一项候选权重分支。** ABCD 训练对话提供的是 customer/agent 文字分布；不提供可批准的客服政策，也不能把回放 action target 当成无标签知识。
2. **SFT 与 DAPT 的目标不同。** DAPT 让模型续写领域文本；SFT 需要审核过的输入—目标行为。CPT 不使用 assistant-only loss mask；数据 collator 以输入 token 复制 labels，causal LM 在模型内将 logits 对齐到下一 token 目标。
3. **RAG 的更新/溯源优势是路线假设，不是已测结果。** 本项目当前规则资产为草案，待审核后可创建小型检索基线；不得把一个虚构规则上的检索 demo 当成生产知识质量证明。
4. **语言模型验证损失不作行为代理。** 同一 tokenizer 和分块设置下比较 Base/DAPT 的 dev loss/perplexity，可说明文本 continuation 拟合的变化；还需单独的客服任务、通用能力、安全和过度拒答评估。任务数据未通过审核前，该门保持待开。
5. **从同一原始 Base checkpoint 分别启动 smoke 和主实验。** 短 smoke 仅定位依赖、解析、训练循环和显存问题，不把 smoke checkpoint 接到正式分支。方法分支保存模型 revision、语料 manifest/hash、block size、训练参数、loss、时长与显存；未有用户容器日志前全部是待运行。

## 当前工程资产与待核项

- `scripts/build_dapt_corpus.py`：以 `ijson` 流式读取固定 `train`、`dev`；生成仓库外 `train.jsonl`、`validation.jsonl` 与 manifest。
- `scripts/train_cpt.py`：以 Transformers `Trainer` 跑或评估 causal LM，使用 EOS 分隔连续对话，再打包固定长度 token block；输出本地 `run-report.json`。
- `requirements-dapt.txt`：锁定 Transformers、Accelerate、ijson；PyTorch CUDA 安装独立处理。
- 默认 Base 候选为 `Qwen/Qwen2.5-1.5B` revision `8faed761d45a263340a0528343f099c05c9a4323`。本地及远端容器的显存、训练速度、接口兼容性和结果均未验证。
- 源语料输出与权重输出都由代码限制在 Git 仓库外。生成文本长度、训练 token 数、运行峰值和最终 loss 需由用户运行后回传。

## 检索记录与未验证项

- 检索平台：ACL Anthology、NeurIPS Proceedings、Hugging Face 官方文档/模型卡、PyPI 官方发布页。
- 检索词：`Don't Stop Pretraining DAPT TAPT ACL 2020`; `Retrieval-Augmented Generation NeurIPS 2020 provenance update`; `Transformers causal language modeling Trainer DataCollatorForLanguageModeling`; `continued pretraining catastrophic forgetting language adaptation ACL 2025`; `Transformers 5.27.0 Accelerate 1.16.0 ijson 3.6.0`。
- 证据使用：算法定义/实证只引用相应论文；库行为只用当前官方文档与发布页；项目语料规模、split、许可注记只引用本地 manifest/此前固定 revision 审计。
- 未验证：训练脚本是否与用户当前安装的 Transformers/PyTorch/CUDA API 兼容；容器是否见到 GPU；DAPT 是否降低留出文本 loss；客服行为、人设、安全或一般能力是否提升/退化；RAG 是否优于权重记忆。

## 2026-12-11 补充：固定版本的 causal-LM collator 标签屏蔽行为

| 来源 | 类型/版本 | 可支持的主张 | 证据边界 |
| --- | --- | --- | --- |
| Hugging Face Transformers [`data_collator.py`](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/data/data_collator.py#L3395-L3412) | 项目依赖固定版本 v5.27.0 的官方源码 | `DataCollatorForLanguageModeling` 在 `mlm=False` 时克隆 `input_ids` 作为 labels，并把所有值等于 tokenizer `pad_token_id` 的位置改成 `-100`；这段逻辑按 token ID 判断，没有按 attention mask 区分语义 EOS 与人为补齐的 padding | 源码只证明该版本实现；“pad ID 与 EOS ID 相同会同时屏蔽真实 EOS 目标”是将此实现与 tokenizer ID 相等条件结合后的直接推论，不代表所有 collator 都如此 |

- 检索平台与词：Hugging Face GitHub 固定版本源码；`transformers v5.27.0 data_collator.py DataCollatorForLanguageModeling mlm=False pad_token_id labels -100`。
- 使用边界：这项核验说明自定义 causal-LM collator 需要按有效序列位置屏蔽 padding，保留同 ID 的 EOS 监督；不证明本地自定义 collator 已运行或与用户容器上的 tokenizer/Trainer 集成成功。相应代码和章节修改状态记在 `progress/`，不在本 research 条目记录执行历史。

## 2026-12-18 补充：ABCD 的 delexicalization 只覆盖指定片段

| 来源 | 类型/版本 | 可支持的主张 | 证据边界 |
| --- | --- | --- | --- |
| asappresearch，[ABCD README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md) | 固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`，第 Data、Scenario、Conversation 节 | README 将场景中的 Personal 字段描述为虚构客户数据；说明 delexed 对话会把某些文本片段替换成 special token，并以 account ID 为例 | 这只能证明作者描述了指定片段替换与虚构场景字段，不能推出所有邮箱、电话、数字或其它标识符都已被替换，也不能将正则命中解释为真实个人信息 |

- 检索记录：2026-12-18 UTC，GitHub 固定 revision 页面；检索/核验 `ABCD README delexed certain segments fictional personal account_id`，检查 Data、Scenario 与 Conversation 相关段落。
- 适用判断：项目语料中的邮箱样式和长数字正则计数属于本地 corpus profile，执行环境、命中口径和数量只写入 `progress/`；外部 README 不支持该本地计数，也不提供通用脱敏保证。

## 2026-12-18 补充：固定版 Transformers 的 tokenizer 加载入口

| 来源 | 类型/版本 | 可支持的主张 | 证据边界 |
| --- | --- | --- | --- |
| Hugging Face Transformers，[`tokenization_auto.py`](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/auto/tokenization_auto.py) | 官方固定版 v5.27.0 源码，`AutoTokenizer.from_pretrained` | 从模型仓库或本地目录中的 tokenizer 文件实例化 tokenizer；`revision` 参数可指向 commit ID，从而固定 tokenizer 文件版本 | 只支持指定版本的 tokenizer API/加载行为，不证明本项目目标容器可下载、缓存或成功实例化 Qwen tokenizer，也不等于模型权重已加载或可训练 |

- 检索记录：2026-12-18 UTC，Hugging Face Transformers GitHub v5.27.0；核对 `AutoTokenizer.from_pretrained` 文档字符串、`revision` 参数与固定 revision 解析路径。

## 2026-12-21 补充：tokenizer-only 运行依赖与尾块补齐

| 来源 | 类型/版本 | 可支持的主张 | 证据边界 |
| --- | --- | --- | --- |
| Hugging Face Transformers，[Installation](https://huggingface.co/docs/transformers/v5.27.0/en/installation) | 官方文档，v5.27.0 | CUDA/PyTorch 安装路径使用 `transformers[torch]`；文档把框架安装与 Transformers 主包区分 | 不能单独证明任意 tokenizer/model 都能在没有 PyTorch 的环境加载；目标模型的 tokenizer 依赖仍需实际确认 |
| Hugging Face Transformers，[Tokenizer utilities](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils) | 官方文档，v5.27.0 | `padding=True` 按当前批次最长序列补齐；单条输入不额外填充；padding 与 truncation 是独立控制项 | 这只说明 tokenizer API 语义，不验证项目的自定义 collator、labels mask 或 Trainer 集成 |

- 检索记录：2026-12-21 UTC，Hugging Face 官方 v5.27.0 文档；检索/核验 Transformers CUDA 安装选项，以及 `PreTrainedTokenizerBase.pad` 的 padding、单样本与 truncation 参数说明。
- 使用边界：项目 tokenizer-only profile 的“无 PyTorch”结论来自其本地运行记录，保存于 `progress/`；官方文档只支持安装和 tokenizer API 的解释。尾块只在长度至少 2 token 时参与 causal-LM 训练，是因为单 token 样本没有可监督的下一个 token；Trainer/collator 对短尾块的端到端兼容性仍待目标容器实跑。
