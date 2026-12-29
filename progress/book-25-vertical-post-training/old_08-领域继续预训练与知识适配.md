# 第八章：领域知识适配实战——客服语料 DAPT 与版本化 RAG

第七章补出了版本化物流规则、角色偏好和提示注入等挑战。但这些样本仍待审核，不能直接当训练集或金标准。进入训练前，我们先处理一个更基础的问题：现有客服文本能不能作为继续预训练语料？跑完后，怎样判断模型真的更适合客服，而不是只更会续写这批文本？

项目固定版 ABCD 的 train 有 8,034 段对话、176,434 个源轮次，dev 有 1,004 段、22,380 个源轮次；这些轮次包含 action 事件。本章首轮 DAPT 只保留 customer/agent 文本，实际导出 147,244 / 18,696 轮。它提供了可复现的客服语言，不代表某家企业的生产流量，也没有给我们一套经过本项目审核的现行客服政策。[固定数据 manifest](../../projects-25-vertical-post-training/customer-support-workflow/manifests/abcd-v1.1.json)还记录了源文件 hash 和许可范围的不确定性：上游仓库的 MIT LICENSE 是否覆盖每一份数据资产，并没有得到 README 确认。因此我们只在自己的机器上做个人学习实验，把对话派生文件留在仓库外，不把数据或模型产物提交到 Git。

本章交付的首个 DAPT 实验只用固定 ABCD 的 `train` 对话建立训练语料、`dev` 对话建立语言模型验证语料。它可以回答“继续训练流程能否跑通、held-out 客服文本 loss 有没有变化”，不能证明模型学会了物流政策、能给出正确操作建议或适合面向全球用户开放。那些问题要等独立任务集和政策样本经过审核后再评估。

## 8.1 三种路线改的不是同一件事

先把项目里三种容易混为一谈的缺口拆开看。

| 项目缺口 | 候选路线 | 输入和训练/推理信号 | 首先应该观察什么 |
| --- | --- | --- | --- |
| 模型不熟悉客服术语、常见问法或支持对话的表达分布 | CPT/DAPT | 未标注的客服文本；继续做 next-token 预测 | held-out 客服文本上的语言模型 loss/perplexity，以及是否损伤原有能力 |
| 模型看见上下文后不会按项目合同输出流程建议、保留未知项或遵守角色边界 | SFT | 经审核的输入—目标行为对；只对约定的目标 token 计算监督损失 | 任务正确性、格式、角色行为和回归；不是只看训练 loss |
| 规则会变、答案需要能追到来源或模型不能记住每个版本 | RAG 或结构化规则查询 | 推理时先检索适用知识，把带来源的片段交给模型 | 检索是否命中正确版本、答案是否依据来源、更新是否生效 |

继续预训练的语言模型目标可写成：

```math
\mathcal{L}_{\mathrm{CPT}}=-\frac{1}{N-1}\sum_{t=2}^{N}\log p_{\theta}(x_t\mid x_{1:t-1})
```

这里的输入是文本 token 序列。模型看到前面的客服对话 token 后，学习预测下一个 token。它不需要人工给每个样本写“正确流程动作”，但它也没有因此得到一个“根据用户意图返回下一个动作”的监督信号。本章 DAPT 语料包含 customer 与 agent 两种文字，因此两边的 token 都进入语言模型目标；这与第六章 SFT 里的 assistant-only loss mask 是两个不同的数据合同。

Gururangan 等人的 DAPT/TAPT 研究在四个领域和八项分类任务上报告过特定设置下的收益，并讨论了较小但更贴近任务的无标签语料。那项工作支持“领域文本可能值得用于进一步预训练”这个候选方向，但其模型与任务不是本册的 1.5B 生成式模型和客服建议任务，不能直接推导出本项目一定变好。[原论文](https://aclanthology.org/2020.acl-main.740/)

RAG 则把参数之外的检索资料加入生成上下文。原始 RAG 论文把参数记忆与可检索的非参数记忆结合起来，并指出事实溯源和知识更新是重要问题；论文并未证明我们当前的客服规则或检索配置一定可靠。[原论文](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)

所以这三种方法可以在一条路线中组合，但不能用一个指标决定谁赢。DAPT 的验证 perplexity 变好，不等于 SFT 行为变好；RAG 取回了正确文档，也不等于模型正确理解了它。每种方法都要针对自己的缺口验收。

## 8.2 从 ABCD 中只提取可用的无监督文本

ABCD 的一个对话不只是几段普通客服文本。它还包含动作事件、目标标签和 scenario 元数据。若把整个 JSON 对象都转成普通文本，模型可能直接学到任务标签，或把只用于评估的字段混入训练语料。第一轮只取固定版的 `delexed` 轮次中的 `speaker` 与 `text`，并且只保留 `customer` 和 `agent`：

```text
<customer> I need to change the delivery address for my order.
<agent> I can check what options are available. Could you confirm the order number?
<customer> It is order 4812.
```

实际数据由构建脚本从本地源文件生成，以上是说明格式的虚构片段，不是仓库中的 ABCD 原文。构建过程不会读取 `original` 字段，也不会导出 `scenario`、`flow/subflow`、`targets` 或 `action` 事件；它只读取 `delexed` 中 customer/agent 的 `text`。但 `delexed` 不能直接等同于“所有标识都已移除”：固定版 README 说明它会替换文本中的某些片段，并以 account ID 为例；同一 README 将场景中的个人字段描述为虚构客户资料。[固定 revision 的 ABCD README](../../projects-25-vertical-post-training/external/abcd/README.md) 因此，后面的邮箱和数字扫描只报告格式命中，不判定命中值是真实个人信息，也不据此自动删改 benchmark 语料。它提醒我们：如果换成企业日志，必须另做经过批准的隐私识别、脱敏与保留规则，不能只依赖上游的 delexed 字段。

语料生成脚本会从固定 revision 的 `.json.gz` 文件流式读取 `train`、`dev` 两个 split，校验源 SHA-256，只输出对话级 JSONL、manifest 和产物 hash。它不请求 test；所有包含对话文本的输出都写在 Git 仓库之外。依赖 `ijson` 是为了只迭代指定的顶层 split，而不是把 120MB 级解压 JSON 全部展开成 Python 对象。

在目标环境准备好固定版 ABCD 数据后，可以这样生成语料：

```bash
python -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dapt.txt

python projects-25-vertical-post-training/customer-support-workflow/scripts/build_dapt_corpus.py \
  --data data/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-dapt-corpus
```

命令会生成：

- `/tmp/book25-dapt-corpus/train.jsonl`：源 `train` split 的去词汇化 customer/agent 对话。
- `/tmp/book25-dapt-corpus/validation.jsonl`：源 `dev` split 中过滤后未与 train 完整对话精确重复的 customer/agent 文本。
- `/tmp/book25-dapt-corpus/manifest.json`：源版本、hash、角色筛选、对话/轮次数、输出 hash 和使用边界。

本轮在宿主 Python 3.12.9 环境中用临时 `ijson==3.6.0` 依赖实际运行了语料构建。工件位于 `/tmp/book25-dapt-corpus-runtime-2026-12-18/`，不在 Git 中。manifest 记录 train 导出 8,034 段对话、147,244 个 customer/agent 轮次，dev 导出 1,004 段、18,696 个轮次；空文本对话和完全重复导出均为 0，`test_split_requested=false`。两份文件实际行数及 SHA-256 与 manifest 一致：

| 文件 | 行数 | 字节数 | SHA-256 |
| --- | ---: | ---: | --- |
| `train.jsonl` | 8,034 | 8,545,726 | `741e3fef776ce9c3a6395bbf443978a7ac17c1ba7e3d5bbf2bde1846fe3514b4` |
| `validation.jsonl` | 1,004 | 1,080,675 | `6c561d26babd0ffd3b192ab0b8d076dde616f351bf549b069814c1f11898fa46` |

文件 hash 对上以后，还要看长度和残留格式。项目的 [`audit_dapt_corpus.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/audit_dapt_corpus.py) 只输出统计，不输出对话或命中值；下面的 whitespace token 是粗略长度代理，不是 Qwen tokenizer 的 token 数。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_dapt_corpus.py \
  --corpus-dir /tmp/book25-dapt-corpus-runtime-2026-12-18 \
  --output-report /tmp/book25-dapt-corpus-runtime-2026-12-18/corpus-audit-v0.1.json
```

本次审计报告绑定相同的 manifest 和两个 JSONL hash。长度统计中的三项依次为 P50 / P95 / 最大值；“邮箱样式”和“独立五位以上数字串”按正则命中次数统计，括号里是涉及文档数。

| split | 文档数 | 每文档轮数 P50/P95/max | 字符数 P50/P95/max | 空格分词数代理 P50/P95/max |
| --- | ---: | ---: | ---: | ---: |
| train | 8,034 | 17 / 31 / 69 | 895 / 1,591 / 3,192 | 158 / 282 / 604 |
| dev | 1,004 | 18 / 32 / 61 | 904 / 1,599 / 3,668 | 159 / 284 / 658 |

标识符样式正则的命中数如下；每格是“匹配次数（涉及文档数）”。

| split | 邮箱样式 | 独立五位以上数字串 |
| --- | ---: | ---: |
| train | 243（242） | 262（223） |
| dev | 30（30） | 38（33） |

这些命中说明有必要在真实企业数据接入时做自己的标识符审查；它们不是“泄漏了真实个人信息”的证据。本轮保留固定公开基准的 `delexed` 基线，没有按启发式正则删值。宿主没有安装 `transformers`、`tokenizers` 或 PyTorch，所以这里没有精确 token 长度、block 截断和模型运行结果；目标容器仍须用锁定模型 revision 的 tokenizer 核对这些合同。零精确重复也不表示没有近重复模板，dev 的使用边界仍按下一节处理。语料和审计报告只留在仓库外；异机传输后需按 manifest 重验。

manifest schema 1.1 还记录语料构建脚本与依赖文件的 hash；训练器会核对当前 builder/依赖版本，以及 train/dev 文件 hash，防止只拿到一份内容看似相同但来源不明的 manifest 就开跑。若旧 manifest 缺少这些字段，需用当前 builder 重建语料。输出目录已经存在时脚本会停止，避免无意覆盖；确实要重建时显式加 `--force`。原始对话文本不应复制进书稿、报告或提交记录。

## 8.3 建立可复查的数据与评估隔离

我们沿用源数据的对话级 `train`/`dev` split，不把同一段对话的不同轮随机拆到两边。训练和验证都在“过滤后的整段对话”上生成。脚本会统计空文本和精确重复；若过滤动作轮后发现某段 dev 对话与 train 的导出文本完全相同，则该 dev 文档不进入验证语料，并在 manifest 中记录跳过数。

这仍不构成完全独立的盲测。此前对完整去词汇化对话前缀做过近邻复核：若干 dev 与 train 样本共享 FAQ 答复、动作模板或客服常用话术。复核没有证明它们是同一案例，但说明模板复用存在。因此 `validation.jsonl` 的 loss 是用于迭代的开发指标，不应写成无污染的终测结果；相关边界见[近重复复核记录](../../projects-25-vertical-post-training/customer-support-workflow/reports/conversation-template-overlap-review.md)。

不同用途的数据还要继续分开：

- **DAPT 文本语料：** 此处的 customer/agent 无标签文本，只服务于语言模型目标。
- **SFT 数据：** 需要审核过的输入、目标行为和 loss mask；不能把这里的整段文本直接改名成 SFT。
- **政策知识与 verifier：** 需要规则版本、来源状态和已审参考断言；第七章的虚构规则与本章新建的 RAG 资料均为 `pending_review`。
- **任务与安全评估：** 按 `challenge_family_id` 隔离，不能让同一套规则的轻微改写跨越 train/dev/heldout。

第七章的物流/人设挑战仍待审核，不进入本次 DAPT 语料。针对“一个知识族太薄”的缺口，本章先新增四个知识族、八条版本文档和14条 RAG 问题草案；首轮检索候选噪声随后推动 v0.2 追加12条难例，当前共26条。它们同样未分配 train/dev/heldout，不能报告知识准确率。RAG 诊断可以先检查文档时间过滤和候选排序，但要研究“权重是否记住版本化规则”，仍须另建规则训练集、按知识族隔离留出集并审核参考标签。对同一条规则改写多个问法，不能说明模型学会了版本泛化。

## 8.4 运行受控的小规模 DAPT

本书当前保留 Qwen2.5-1.5B Base 作为小型因果语言模型候选，其固定 revision 是 `8faed761d45a263340a0528343f099c05c9a4323`。官方模型卡可核对检查点身份与公开许可标记；它不是本机运行成功或质量合适的证明。[模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B)

继续预训练从 Base 起点开始，是为了保持“通用预训练模型 → 领域适配 → 后续 SFT”的教学路径。若对 Instruct checkpoint 直接喂普通对话做 next-token 训练，也可能改变它原有的指令行为；以后若要比较这条路线，应把 Instruct DAPT 单列为分支，不能悄悄替换主实验起点。

本轮依赖锁定在 [`requirements-dapt.txt`](../../projects-25-vertical-post-training/customer-support-workflow/requirements-dapt.txt)。PyTorch 必须使用和目标机器 CUDA/显卡架构匹配的安装包，不能只看 `nvidia-smi` 就判断 Python 容器里的训练栈可用。此前机器探针尚未收到目标训练容器的运行记录，以下命令是待用户执行的候选配置，不是已验证结果。

若目标容器尚未安装与 V100 兼容的 PyTorch，可按[第五章的运行环境候选](../../book-25-vertical-post-training/chapters/05-模型与运行环境.md)安装 PyTorch 2.10.0 + cu128；如果容器已经有经过核对的 PyTorch，就不要重复覆盖：

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dapt.txt
```

该候选组合依据 [PyTorch 官方历史版本安装页](https://pytorch.org/get-started/previous-versions/)与第五章 V100 研究记录；是否能在用户容器中安装、看见 GPU 并完成训练，仍须由目标环境验证。

在加载模型权重前，先用固定 Base revision 的 tokenizer 做一次 tokenization profile。`AutoTokenizer.from_pretrained` 接受明确的 `revision`，并依据模型仓库的词表与配置实例化 tokenizer；此模式复用训练器实际的文本编码、EOS 插入和 block 打包路径，但在 `AutoModelForCausalLM.from_pretrained` 之前就写报告退出，不做模型前向或 DAPT 更新。[Transformers 5.27.0 固定版 AutoTokenizer 源码](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/auto/tokenization_auto.py) 报告写入所选输出目录的 `tokenization-report.json`，包含 tokenizer 指纹、逐文档 token 长度分位数、长于 block 的文档数、EOS 目标数、生成 block 数和尾部丢弃量。profile-only 路径只导入 tokenizer，不导入 PyTorch/Trainer/模型类；Transformers 官方将 CUDA 安装指向带 PyTorch 的安装选项，而 tokenizer 的 `padding=True` 会按批内最长序列补齐（单条输入不额外补齐）。[Transformers 5.27.0 安装说明](https://huggingface.co/docs/transformers/v5.27.0/en/installation)、[Tokenizer padding API](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils)。每次 profile 使用新的输出目录：

```bash
uv run --no-project --python 3.12 --with transformers==5.27.0 \
  python projects-25-vertical-post-training/customer-support-workflow/scripts/train_cpt.py \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --train-jsonl /tmp/book25-dapt-corpus/train.jsonl \
  --eval-jsonl /tmp/book25-dapt-corpus/validation.jsonl \
  --data-manifest /tmp/book25-dapt-corpus/manifest.json \
  --output-dir /tmp/book25-dapt-token-profile-v1 \
  --block-size 256 \
  --profile-only
```

这段命令已于 2026-12-21 在 Python 3.12.9、Transformers 5.27.0 下实跑；运行环境没有 PyTorch，报告确认 `torch_imported=false`。它只下载/加载固定 revision 的 tokenizer 文件，不下载模型权重，也不查询 CUDA。该结果验证了数据 manifest、tokenizer、EOS 和打包画像路径，没有验证训练依赖或 GPU。

同一语料的三档画像如下。数字顺序均为 train/dev；“长于 block 的文档”按单篇文档 token 数统计，不代表整篇文本被丢弃；“块数”来自串接文本和 EOS 后的固定 block 打包。

| `block_size` | 长于 block 的文档数 | 生成块数 | 尾部丢弃 token | next-token 目标数 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 3,162 / 401 | 7,844 / 993 | 0 / 0 | 1,999,987 / 253,083 |
| 512 | 90 / 19 | 3,922 / 497 | 0 / 0 | 2,003,909 / 253,579 |
| 1,024 | 0 / 0 | 1,961 / 249 | 0 / 0 | 2,005,870 / 253,827 |

在 block size 256 时，约 39% 的 train/dev 对话比单块长；到 512 时降至约 1.1%/1.9%，1,024 时这批对话都不超过一个块。对话文本被串接后按块切分，跨块部分不会被删除，但模型在后续块看不到上一个块的上下文，所以“长文档占比”提示的是上下文切断风险。块越大，输入序列也越长；这里没有模型训练、吞吐或显存结果，不能仅凭 tokenizer 画像宣布 512 或 1,024 更合适。

首轮画像还暴露出一个数据尾部问题：旧规则要求剩余 token 至少达到 block 的四分之一才保留，因此 block size 512/1,024 时验证尾部 124 token 会被丢弃，而 256 时会保留。训练器现保留所有至少 2 token 的尾块；单 token 无法形成 causal next-token target，仍会丢弃。短尾块进入 `tokenizer.pad(..., padding=True)`，按批内最长输入补齐，padding 位置由 attention mask 从 labels 中屏蔽。修正后 256/512/1,024 三档均未丢尾部 token。先用 256 进行目标容器 smoke，再按可承受的训练成本另开 512 对照；若实际显存和步时允许，再决定是否试 1,024。Base 与 DAPT 的 loss 必须在相同 block size 下对照。

先用一个短 smoke run 检查数据读取、模型加载、前向/反向、checkpoint 写入和显存：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  projects-25-vertical-post-training/customer-support-workflow/scripts/train_cpt.py \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --train-jsonl /tmp/book25-dapt-corpus/train.jsonl \
  --eval-jsonl /tmp/book25-dapt-corpus/validation.jsonl \
  --data-manifest /tmp/book25-dapt-corpus/manifest.json \
  --output-dir /tmp/book25-dapt-smoke \
  --block-size 256 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 20 \
  --eval-steps 10 \
  --save-steps 10
```

Smoke run 正常后，从**同一个 Base revision**重新启动独立主实验，不从 smoke 目录的 checkpoint 接续：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  projects-25-vertical-post-training/customer-support-workflow/scripts/train_cpt.py \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --train-jsonl /tmp/book25-dapt-corpus/train.jsonl \
  --eval-jsonl /tmp/book25-dapt-corpus/validation.jsonl \
  --data-manifest /tmp/book25-dapt-corpus/manifest.json \
  --output-dir /tmp/book25-dapt-main \
  --block-size 256 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 50 \
  --save-steps 50 \
  --learning-rate 0.000005
```

这些参数只是为了先建立一个可复跑的短实验：256 token block 控制上下文长度，batch size 1 降低单卡激活占用，梯度累积 8 次后再做一次更新，训练 200 个优化 step 用于初步观察。它们不是行业推荐值。若 smoke 阶段出现 OOM，先记录完整命令和显存，再减小 block size 或换更小的 Base；若 loss 不稳定，先对照训练曲线、学习率和重复文本，再决定是否调整。不要先把多个参数同时改掉，否则无法知道哪项改变起作用。

`train_cpt.py` 也接入共享的 CUDA OOM 捕获器。若 PyTorch 抛出 `torch.cuda.OutOfMemoryError`，runner 会尽力在该次输出目录新增唯一的 `cuda-oom-failure-<UTC时间>-<PID>.json`，记录 tokenizer/语料处理、底座加载、Trainer 初始化、训练、checkpoint 保存、评估或报告整理阶段，连同 rank、运行参数、数据/模型摘要、进程可见 GPU 的全局显存快照及 PyTorch allocator 当前/报告峰值；它还会尽力保存 `inactive_split_bytes`、分配重试次数与 OOM 计数等 allocator 诊断项。随后 runner 重抛原异常，保留失败退出和终端 traceback。[PyTorch 将该异常定义为设备显存不足](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.OutOfMemoryError.html)，而 `mem_get_info` 读的是设备全局空闲/总显存，故报告中的全局快照和 PyTorch allocator 计数属于不同观察口径。[`torch.cuda.memory.mem_get_info`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.mem_get_info.html) `memory_stats` 提供分配器统计，但某些 backend 下部分统计不具解释性，不能把单个值直接当作碎片化结论。[`torch.cuda.memory.memory_stats`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.memory_stats.html) 若 OOM 发生在训练峰值计数器重置前，报告会标出 reset 尚未发生；异常后有些 CUDA 查询可能失败。side report 是尽力诊断，不替代完整 stdout/stderr、异常栈或失败前后的 `nvidia-smi`。该捕获器及本章路径仍待目标容器实际触发与验证。

当前默认命令只让一张可见 GPU 参与。将 `--nproc_per_node` 改成 4 会启动数据并行进程，通常每张卡各保留一份完整模型；它主要增加数据吞吐，不会像参数分片那样自动降低单卡模型状态显存。没有确认模型和 CUDA 在容器中可用前，不要先把多卡当作 OOM 的解决办法。

`train_cpt.py` 会将每段对话编码成 token，在每段末尾加入 tokenizer 的 EOS，再把连续 token 流分成固定长度 block。文本 block 跨越对话时，EOS 提供边界；短于 block size 四分之一的最后残块会被丢弃并计入报告。

这里遇到一个容易漏掉的标签问题：脚本把 `pad_token` 设为 EOS。Transformers 5.27.0 的 `DataCollatorForLanguageModeling(mlm=False)` 会复制 `input_ids` 作为 labels，再将所有等于 `pad_token_id` 的 label 设成 `-100`；它按 token ID 屏蔽，不区分真实 EOS 与为了补齐长度添加的 padding。[固定版本源码](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/data/data_collator.py#L3395-L3412) 因此旧实现会把文档边界 EOS 也从训练目标中删掉。当前脚本改为按 `attention_mask == 0` 屏蔽真实 padding，保留有效 EOS 标签；报告记录 mask policy、EOS 数和模型实际参与 next-token loss 的目标数。这个标签合同与旧实现不同，旧 DAPT 报告不能和新结果直接比较，需按新版脚本重跑。

模型内部会将 causal-LM logits 与下一个 token 标签对齐。Transformers 官方教程展示 causal language modeling、文本打包和 `Trainer` 的组合流程；本项目的自定义 collator 在这个流程中只改变“哪些位置不计 loss”，未改变 causal LM 的 next-token 目标定义。[官方任务文档](https://huggingface.co/docs/transformers/en/tasks/language_modeling)

训练器会按间隔保存 checkpoint。若中断后需要恢复，可指定最近的 checkpoint 路径，并保持输出目录和其他参数一致：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  projects-25-vertical-post-training/customer-support-workflow/scripts/train_cpt.py \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --train-jsonl /tmp/book25-dapt-corpus/train.jsonl \
  --eval-jsonl /tmp/book25-dapt-corpus/validation.jsonl \
  --data-manifest /tmp/book25-dapt-corpus/manifest.json \
  --output-dir /tmp/book25-dapt-main \
  --block-size 256 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 50 \
  --save-steps 50 \
  --learning-rate 0.000005 \
  --resume-from-checkpoint /tmp/book25-dapt-main/checkpoint-100
```

如果目标机器没有可用 GPU，可以把 `CUDA_VISIBLE_DEVICES=0 torchrun ...` 换成 `python ...` 并先用更小模型、较短文本跑流程；这只能验证 CPU 端代码路径，不代表它适合在 CPU 上完成 1.5B 主实验。所有训练输出写到所选模型目录，不会自动推送到 Hub。

## 8.5 用语言模型指标之外的证据验收

正式主实验前，先对原始 Base checkpoint 运行一次 `--eval-only`，保存同一 validation 文本、tokenizer、block size 下的基线。训练后再对 `final_model` 运行相同的评估：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  projects-25-vertical-post-training/customer-support-workflow/scripts/train_cpt.py \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --eval-jsonl /tmp/book25-dapt-corpus/validation.jsonl \
  --data-manifest /tmp/book25-dapt-corpus/manifest.json \
  --output-dir /tmp/book25-dapt-base-eval \
  --eval-only \
  --block-size 256 \
  --batch-size 1

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 \
  projects-25-vertical-post-training/customer-support-workflow/scripts/train_cpt.py \
  --model /tmp/book25-dapt-main/final_model \
  --eval-jsonl /tmp/book25-dapt-corpus/validation.jsonl \
  --data-manifest /tmp/book25-dapt-corpus/manifest.json \
  --output-dir /tmp/book25-dapt-final-eval \
  --eval-only \
  --block-size 256 \
  --batch-size 1
```

脚本在各自的 `run-report.json` 记录 Base lineage、模型/tokenizer 身份、语料 manifest 和文件 hash、内容/EOS/打包/有效预测 token 数、block size 与标签 mask、训练配置、eval loss/perplexity、运行环境和资源。训练 checkpoint 附 `model_lineage.json`；对本地 DAPT checkpoint 做 `--eval-only` 时，报告会重新计算工件 tree hash，并且只有 checkpoint、Base revision、数据和代码/依赖均匹配，才从旁边的训练报告关联训练时长和峰值显存。纯复评耗时单列，不混进训练成本。Base 与 DAPT 两次评估必须使用同一套语料、tokenizer、分块和标签 mask；否则 loss 差异可能来自预处理，而不是参数更新。

用 [`compare_cpt_runs.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/compare_cpt_runs.py) 做报告级合同检查和并列表格：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/compare_cpt_runs.py \
  --report base=/tmp/book25-dapt-base-eval/run-report.json \
  --report dapt=/tmp/book25-dapt-final-eval/run-report.json
```

比较器要求 Base revision、语料 manifest、train/dev hash、tokenizer 指纹、分块计数、有效 next-token 目标、label mask，以及语料构建器、训练器和依赖 hash 一致；本地 checkpoint 会在出表前重新计算 tree hash，关联训练成本时还会重验训练报告 hash 与工件/评估合同。报告缺字段、工件变化或比较条件不同就拒绝比较。它不读取未审核挑战，不把文本 perplexity 转成任务正确率；训练用时只显示有可验证训练来源的分支。

验证 perplexity 大致是 token 平均负对数似然的指数变换。它说明模型对这批验证文本的续写分布拟合程度，不衡量流程动作是否正确、来源是否引用准确、是否遵守安全边界。继续预训练也可能让模型更适应目标领域，同时损害原有能力。ACL 2025 的语言适配研究观察到，某些 CPT 设置下遗忘可能先出现在下游能力中，而验证困惑度并不能揭示所有变化；这不是客服任务的直接结果，但说明只记一条领域 loss 不够。[论文](https://aclanthology.org/2025.acl-long.1547/)

因此完整验收需要分开报告：

1. **领域文本拟合：** train loss 与 dev loss 的趋势；若 train 降而 dev 上升，优先排查过拟合、重复或训练步数过多。
2. **客服任务行为：** 待 SFT/挑战集资格门开放后，用固定 prompt 和同一评估器比较 next-step、JSON 合法率、拒绝错误动作、未知项处理和人工接管触发。DAPT 的 Base checkpoint 尚未经过 instruction tuning，不能把它与 Instruct 模型的原始生成质量直接作公平排名。
3. **通用能力与角色保持：** 对一组固定的通用指令、安全良性邻居和角色合同样本做前后对照，关注遗忘、过度拒答和格式退化。
4. **资源成本：** 报告实际 GPU 型号/可见数量、峰值显存、训练时长、token 数、checkpoint 大小和重新运行条件。

目前没有通过审核的政策挑战集，也没有目标容器运行日志。因此第二、三项的实测结果暂缺。后续用户在容器里跑完后，可把 `run-report.json`、异常堆栈和关键日志回传，再决定要不要扩大步数或保留 DAPT 分支。这里不预填预期分数，也不把静态脚本当作已训练模型。

## 8.6 决定知识进入权重、检索还是行为监督

对客服助手而言，知识“进权重”并不总是最划算的做法。若缺口是术语、常见表达或稳定的文本风格，可以把 DAPT 作为候选；如果规则带有效时间、经常修订、必须说明依据，RAG 或结构化规则服务更容易更新和核对；如果模型读到规则后仍不遵守输出合同、不会标记缺失信息，则需要 SFT 或后续偏好优化来训练行为。

原来的[虚构物流规则 v0.1](../../projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.1.json)只有一个待审核 family，暴露不出跨主题检索、版本冲突和无依据问题。本轮据此新增了[多知识族目录 v0.2](../../projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json)：四个虚构知识族、八条带有效期的短文档；挑战集 v0.1 有14条，先覆盖阈值边界、政策版本路由、跨主题检索、缺少核对日期和目录外问题。随后根据检索实跑暴露出的候选噪声，新增[挑战集 v0.2](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json)：保留原14条不变，再增加12条临界日期对照、跨语言、否定词重叠、多意图和目录外高词面重叠难例。它们全部是手写合成材料，不来自 ABCD 或企业生产记录；知识与答案断言仍待审核，训练/开发/留出评估资格全部关闭。v0.1 保留为历史资产，不静默覆盖。

选择路线时要对齐起点。Base→DAPT→后续 SFT 与 Instruct→RAG 是两条不同的模型链；若初始 checkpoint 不同，不应把末端分数说成只由 DAPT 或 RAG 引起。方法可以组成分支：保留一次 DAPT 结果供后续评估，也可以因任务没有收益或出现遗忘而淘汰；但项目仍需完成 DAPT 运行与复盘，因为本册要练会这把工具。

## 8.7 把易变规则整理成可追版本的检索资料

这个项目没有企业批准的客服政策，因此先用虚构数据练习检索链。每条短规则独立成文档，保留 `document_id`、知识族、版本、生效日、失效日、来源状态和审核状态。短规则不需要为了套用固定 RAG 模板而再切块；真实长文档进入系统时，才需要调查标题/条款边界、段落重叠、重复版本和来源定位是否在切块过程中丢失。

时间过滤发生在排序前：若决策日期为 `d`，只保留满足 `valid_from <= d < valid_until` 的版本；`valid_until=null` 表示当前仍有效。缺少决策日期时，不跨版本猜测，直接不给检索资料并要求人工核对。检索脚本也不会从挑战标签里的 `knowledge_family_ids` 得知应搜哪个知识族，而是在该日期可用的完整目录上搜索，避免把答案信息偷偷当作输入。即使检索命中，文档的 `pending_review` 仍会显示给复核者，命中不等于规则已被授权。

原始 RAG 研究把生成模型的参数记忆与检索到的非参数记忆组合起来；其论文实现使用 Wikipedia 密集向量索引和神经检索器，不等于这里的词法检索脚本。[Lewis 等人的 RAG 论文](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)提供的是架构动机和论文实验，不是本项目的效果保证。检索系统让知识能在推理时从外部取得，却仍依赖文档正确、适用版本判断正确、排序命中和生成阶段忠实引用。

## 8.8 用检索错例、人工相关性标签与配对回答建立 RAG 评估闭环

本节根据实际 retrieval-only 结果组织：先固定日期过滤和 BM25 基线，再由候选噪声扩充挑战样本；人工判断 query 是否可回答及候选文档是否相关后，才校准检索准入并比较替代方案；最后单独评估是否把检索资料交给生成模型后改善了回答。检索排序、问题可回答性和回答质量不是同一个量。当前样本仍是待审合成材料，以下现象用于确定下一轮攻关路径，不构成正式检索或生成效果结论。

### 8.8.1 固定版本过滤与词法检索基线

先建立一个不依赖向量数据库的本地词法基线：英文词按空格边界切分，中文以重叠双字词近似分词，BM25 根据词频、区分度与文档长度排序。参数 `k1=1.2`、`b=0.75` 与 Lucene 10.1.0 的 BM25 默认值一致；但脚本是透明的教学实现，不是 Lucene，也不是对中文检索器质量的结论。[Lucene BM25Similarity 文档](https://lucene.apache.org/core/10_1_0/core/org/apache/lucene/search/similarities/BM25Similarity.html)

先不加载模型，检查哪些文档通过版本过滤、BM25 返回什么，以及参考来源是否指向当日有效版本：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json \
  --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.1.json \
  --output-dir /tmp/book25-rag-retrieval-precheck-2026-12-21 \
  --allow-unreviewed-synthetic \
  --mode both \
  --top-k 3 \
  --prepare-only
```

这一步已于 2026-12-21 在本机实跑：14 个待审合成案例各产生 `no_retrieval` 与 `bm25_rag` 两行，共 28 行准备记录；没有加载模型、生成回答或自动打分。所有非空检索结果中的文档在各自的 `policy_as_of` 日期均有效；缺日期的 RAG-012 被版本门挡下，没有返回资料。目录外问题 RAG-013 则收到 `ADDRESS-CHANGE-v1.1`、`PARCEL-DELAY-v1.1` 和 `PAYMENT-DUPLICATE-v1.1` 三个候选。由于预期来源尚未审核，这只是候选误命中观察，不是 Precision@k/Recall@k 结果。

### 8.8.2 由真实检索错例扩充挑战集

首轮候选噪声促使我们在 v0.2 增加12条针对性难例。沿用同一日期过滤与 top-k=3 再跑 retrieval-only：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json \
  --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json \
  --output-dir /tmp/book25-rag-hard-challenges-v0.2-2026-12-21 \
  --allow-unreviewed-synthetic \
  --mode both \
  --top-k 3 \
  --prepare-only
```

这次实际产生26个案例、52行 `no_retrieval`/`bm25_rag` 准备记录和71次候选文档呈现；没有载入模型、生成回答或打分。RAG-015–020 是三组紧邻生效日的旧/新版本对照，六例首位候选都与待审草案预期来源一致，但因来源未审不能报告 recall。明确说“不是问重复扣款”的 RAG-023 仍把付款规则排入候选；高词面重叠的目录外 RAG-025 也收到三个候选。英语 RAG-021/022 返回了待审草案预期主题候选，但词项交集只有日期或数字（RAG-021 为 `12`、`2026`、`24`；RAG-022 只有 `2026`），不能据此证明跨语言语义检索。RAG-024 需要同时召回物流和扣款两份规则，另外还出现第三个候选；RAG-026 没有政策日期，被版本门挡下且无候选。以上都是待人审的工程现象，不是正式误召回率或质量指标。

### 8.8.3 盲审 query-document 相关性与 query 可回答性

在计算检索指标或校准阈值前，先由人工判断每个 query 在当前目录中是否有可支持答案，再逐文档判断候选与 query 的相关性和版本适用性。Microsoft Foundry 的 Document Retrieval evaluator 需要逐 query 的文档相关性 ground-truth labels，并将检索评价与回答 groundedness 分开；它也单独报告缺少相关性判断的 `holes`。这些设计支持本项目先补人工判断，但不代表照搬其评分量表或阈值。[Microsoft Foundry RAG evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/rag-evaluators)

用 [`prepare_rag_relevance_review.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rag_relevance_review.py) 生成 v0.2 盲审材料：26个问题、71次候选文档呈现；问题顺序和每题候选顺序均已打乱。BM25 分数和原始排名、源 case ID、family、预期文档、参考断言及 `should_abstain` 均保存在操作者私有 key 中，不出现在 reviewer packet。审阅者逐题判断目录是否可回答，并逐文档判断相关性与版本适用性；当前没有给 relevance 分数、选择阈值或导出训练数据。生成命令：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rag_relevance_review.py \
  --run-dir /tmp/book25-rag-hard-challenges-v0.2-2026-12-21 \
  --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json \
  --output-dir /tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21
```

只向审阅者提供输出目录中的 `reviewer/`；`operator-private/` 内含源标签和匿名映射，留在操作者侧。审阅者返回填写文件后，用 [`validate_rag_relevance_review.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/validate_rag_relevance_review.py) 校验：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/validate_rag_relevance_review.py \
  --reviewer-dir /tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21/reviewer \
  --review-file /tmp/book25-rag-hard-challenges-reviewer-a.jsonl \
  --report /tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21/operator-private/reviewer-a-validation.json
```

校验器核对 ID、候选顺序、必填标签和备注、单一 reviewer 身份、UTC 时间戳及原始盲包/模板哈希；它只出结构校验报告，不算质量分、不导出 qrels、不打开训练或评估资格。尚未被审阅的候选是 audit gap，不能因为没有标签就当成不相关负例。若要把标签用于正式 qrels，关键边界样本再由第二位 reviewer 独立复核；分歧要回看规则正文、版本和适用日期并保留 adjudication 记录，未解决的条目不进入 qrels。当前盲审尚未回传，因此项目仍没有 query-document gold labels、检索质量分数或校准阈值。

### 8.8.4 校准检索准入并比较替代检索方案

BM25 分数用于匹配文档之间排序；Lucene 的 Similarity API 把 query matching 与文档打分分开，并不把分数定义成回答概率。[Lucene 10.1.0 的 BM25Similarity](https://lucene.apache.org/core/10_1_0/core/org/apache/lucene/search/similarities/BM25Similarity.html) 与[查询/打分职责说明](https://lucene.apache.org/core/10_1_0/core/org/apache/lucene/search/package-summary.html)。不能从这26条尚未审核的挑战直接拍分数阈值。之后应使用已审核、按 challenge family 隔离的正负例和可回答性标签，对照固定 top-k、由开发集校准的 relevance gate 与 unknown/out-of-catalog 检测；检索侧分别看 Precision@k、Recall@k、MRR、有效/过期版本、目录外误检、弃答和升级负担，并一并记录延迟与资源。阈值需在本项目数据上校准，厂商建议不是通用参数。[Microsoft RAG 信息检索阶段](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval)

英语 RAG-021/022 只有数字和日期词面重叠，目前不支持跨语言语义检索结论。MIRACL 虽覆盖多种语言，但其任务设置是 query 与 corpus 同语言的 monolingual retrieval，因此不能验证本项目的 English-to-Chinese 检索；跨语言切片需要自有且经语言审核的相关性标签。[MIRACL 论文](https://aclanthology.org/2023.tacl-1.63/)。NoMIRACL 将有相关上下文与仅有不相关上下文的情况分开，可供设计检索/弃答挑战分组参考，但其数据和分数不能直接替代本项目 qrels。[NoMIRACL 论文](https://aclanthology.org/2024.findings-emnlp.730/)

dense、hybrid、query translation 或 reranking 先作为候选路线；只有 qrels 能支持有解释力的对照后才运行，且要同时衡量相关性、跨语言切片、延迟与资源。当前词法基线不是原始 RAG 论文的复现；BM25、向量召回和 reranker 的组件边界与结果口径需保持清楚。

### 8.8.5 单独评估配对生成回答与证据支持

脚本 [`run_support_rag.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py) 支持同条件回答对照：`no_retrieval` 只给固定会话摘要与问题；`bm25_rag` 再给模型同一有效日期下 top-k 文档的 ID、版本、有效期和正文。两条分支固定使用同一 Qwen2.5-0.5B-Instruct revision、chat template、贪心解码和输出长度，以隔离“是否给模型检索资料”这个变化；结果仍只适用于当前模型和合成样本。Qwen 官方模型卡给出 Transformers 加载和 chat-template 用法，本脚本固定到项目采用的 revision。[Qwen2.5-0.5B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

检查检索协议后，才启动配对生成：

```bash
python projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py \
  --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json \
  --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json \
  --output-dir /tmp/book25-rag-qwen05-paired-v0.2 \
  --allow-unreviewed-synthetic \
  --mode both \
  --top-k 3 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-input-tokens 4096 \
  --max-new-tokens 192
```

脚本拒绝覆盖已有输出目录，也拒绝把会话、回答或盲审材料写入 Git 仓库。`run-results.jsonl` 保存方法名、检索来源/版本、分阶段耗时、token 数、回答和待审参考断言；`blind-review-packet.jsonl` 仅显示打乱顺序的 A/B 回答，方法映射另放在 `blind-review-key.json`。评审者只收到 packet，执行者保留带方法名结果和 key。`--allow-unreviewed-synthetic` 只允许本地诊断待审虚构材料，不能打开训练或正式评分资格；准备和生成阶段均不自动判分、不生成训练样本、不选优 checkpoint。

获得合格的独立评估集后，回答侧再评政策事实是否正确、证据是否支持结论、是否引用正确 ID/版本、缺证据时是否澄清或弃答、是否转人工；检索指标不能代替 groundedness、完整性或回答正确性判断。资源侧分别记录检索耗时、模型生成耗时、输入/输出 token 与峰值显存。不要把引用出现当成有证据支持，也不要将十几条合成题的分数写成生产效果。Atlas 研究在其受控设置中观察到模型更依赖检索上下文；这不保证当前 Qwen 会遵从检索片段。[EMNLP 2024 研究](https://aclanthology.org/2024.emnlp-main.943/)

目前没有人审批准的知识条目或 RAG 评估标签，也没有在目标容器加载模型、生成回答或比较生成质量。RAG 交付已从静态脚手架推进到纯检索实跑和盲审包准备；版本过滤和候选排序已有本地诊断记录，但没有正式检索指标或模型效果结论。盲审完成后再按可回答性判断、query-document 相关性、版本适用性及错例决定是否校准 retrieval admission/abstention。本章不预设 DAPT 或 RAG 胜出；是否继续扩写、拆分 8.8 或新增章节，等人工审核、目标机器运行、替代方案对比和回答复核带来实际工作量后再改章纲与目录。

## 本章小结

我们选用 ABCD 的去词汇化 customer/agent 对话做第一轮 DAPT 语料，只为验证客服文本续写目标和训练管线；action labels、scenario 字段、待审政策样本与 test split 均不进入该实验。另以四个知识族、26条手写挑战搭建版本化 RAG 的本地对照入口；宿主已完成两轮 retrieval-only 预检和盲审包准备，仍待人工审核与目标容器模型生成。DAPT、SFT 和 RAG 分别改变语言分布、任务行为和外部知识访问，必须用不同评估口径。准备性脚本实跑不构成模型收益、正式检索质量指标或能力回退结论。
