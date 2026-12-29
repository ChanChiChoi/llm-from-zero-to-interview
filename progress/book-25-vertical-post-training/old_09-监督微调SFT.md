# 第九章：用 SFT 教会模型按客服任务工作

第五章确认了一个可迁移的小模型候选，第六章把来源记录整理成了 SFT 数据格式，第七章开始补充原始 benchmark 没有的知识、人设和安全难例，第八章则准备了 DAPT 分支。现在进入监督微调（supervised fine-tuning，SFT）：给模型一条可见输入和一份经过审查的目标示范，让它通过 next-token 训练更稳定地复现这种目标行为。

本章先跑一条数据量较大的窄分支：根据客服对话历史，复现 ABCD 下一条 action event 中记录的动作名。随后补上一条目标不同的自然语言响应支线，给偏好学习、Reward Model 和 PPO 提供兼容的 policy 起点。前一分支练数据转换、chat template、loss mask 与 full-parameter SFT；后一分支练合成样本审核、family 隔离、人工写 target、assistant response 训练和可复核生成。两条分支不共享标签或分数，也都不证明模型已经获得生产权限或客服质量。

## 9.1 从通用 checkpoint 到 SFT 行为目标

预训练 Base 模型主要通过预测文本后续 token 学习语言和世界中的统计结构。它可以补全一句话，却不一定知道本项目希望它如何回答、用什么字段、何时指出缺失信息，或如何说明自己的权限边界。SFT 把这些抽象要求写成输入—示范目标，让模型在给定上下文时提高复现目标输出的概率。

InstructGPT 的公开流程展示了一种常见分工：先用人工示范训练 supervised baseline，再用人类偏好训练奖励模型与 PPO 策略。作者同时报告了对客户任务做对齐可能损害其他任务表现的“alignment tax”。因此，SFT 是把明确示范教给模型的一把锤子，不是偏好比较、安全策略、事实检索、政策验证和能力保留的总替代品。[OpenAI 的方法说明](https://openai.com/index/instruction-following/)

先看当前训练样本究竟在教什么。第六章转换器只保留原数据下一行确实是 action event、数据记录的 `gold_next_step` 为 `take_action`、且有 `gold_action_label` 的样本。训练输入是事件发生前的对话历史；目标是 ABCD 记录的动作名称，包装成 JSON。筛选条件 `take_action` 留在离线数据构建阶段，没有作为模型输入，也不是模型要预测的答案。

这个目标要读成：**已知下一条源记录属于 action event，模型复现该记录里的动作名。**它没有回答“现在应该不应该执行动作”，没有根据审核过的生产规则检查动作是否合法，也没有生成给消费者看的客服回复。ABCD 是公开 benchmark，不是企业生产日志；对应的 `raw_action_event` target mode 也不是 `approved_menu_recommendation`。所以这一支的精确率只评价 benchmark 事件复现，不能写成客服策略准确率。

按固定源审计与转换合同，当前 v0.4 筛出 train 29,186 条、dev 3,684 条；test 不导出，dev 已用于开发而不是完全盲测。保留 v0.3 的审计发现：train 有三条模型可见输入完全相同但记录标签分别为 `search-faq`、`instructions`、`shipping-status`，且这三条都没有任何客户历史。线性基线只使用至少包含一轮先前客户发言的 action 样本，因此转换合同按相同资格排除 train 的四条无客户历史 action 行；保留 v0.3 与报告作为问题证据，v0.4 用作后续实验输入。审计器 v0.2 不只核 prompt hash 和 lineage：它验证 SFT manifest 对源导出 manifest 的绑定、源 split 文件哈希与行数，再逐行核对资格筛选后的 source sample ID、动作标签和顺序；v0.4 train/dev 均精确匹配线性基线资格筛选结果。重审后没有冲突提示或 split 间 ID/对话交叉，同提示同标签的重复仍保留。该处理不证明标签正确，只消除了当前模型输入无法区分的三条冲突。对话可能有模板或 FAQ 近邻，且标签表示数据记录而非经过本项目批准的业务策略。角色/安全 response 另从 b25-cust-ch-015–038 建独立支线：24 条都是手写合成草案、覆盖 12 个 family；candidate behavior 不是监督答案，只有人工填写最终回答并通过项目草案复核后才可能进入 train/dev/holdout。

## 9.2 构造对话模板和 assistant loss mask

转换器里的 JSON 对象还不是模型输入。训练前要把结构化消息按当前模型的 chat template 转成 token 序列。一个典型样本有 system 指令、user 历史和 assistant completion；模板负责加上角色标记和轮次结束标记。不同模型训练时见过的控制 token 不同，不能拿一个模型的模板字符串直接套给另一个模型。[Transformers chat template 文档](https://huggingface.co/docs/transformers/en/chat_templating)

本项目使用固定 revision 的 Qwen2.5-1.5B Base tokenizer。训练和生成都调用它的 `apply_chat_template`；若先把模板渲染成普通字符串再用 tokenizer 编码，需避免 tokenizer 再重复添加模板已经包含的 special tokens。训练完整对话时不附加推理阶段才需要的空 assistant 起始提示；构造 prompt 时则附加该起始提示，好让模型从 assistant 轮开始生成。

数据准备不能只检查行数和 JSON schema。[`audit_sft_raw_action_inputs.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/audit_sft_raw_action_inputs.py) 对完成模板化的 prompt 做规范化哈希分组，并用 lineage 连接目标标签；审计 v0.2 还会验证源 manifest/文件哈希，并将筛选后的 source sample ID 与动作标签按顺序逐行比对，报告不保存对话文本。v0.3 暴露出完全相同的空历史 prompt 对应三个动作标签，说明当前可见输入缺少区分这些 source subflow 的信息。我们没有猜哪一个标签“错了”，而是按现有线性基线的 eligibility rule（此前至少一轮 customer）生成 v0.4，过滤四条无客户历史 train action 行。此处记录的是项目级数据取舍；若后续模型输入加入经审核的 subflow/task context、或者基线改用新合同，应重新审查样本资格与训练/评估口径。

把当前样本的消息骨架展开后，大致是：

```text
<|im_start|>system
复现固定数据下一条 action event 中记录的动作名……<|im_end|>
<|im_start|>user
目标之前的历史：
<customer> ……
<agent> ……<|im_end|>
<|im_start|>assistant
{"action_name":"verify-identity"}<|im_end|>
```

上面是结构示意，不是实际 ABCD 对话，也不是 token ID 清单。system 和 user 轮提供条件，assistant JSON 是监督目标，`<|im_end|>` 是本次 assistant 输出的结束标记。训练输入里保留 prompt，才能让模型依据它预测目标；loss mask 则决定哪些位置的预测直接参加损失。

在自回归语言模型中，模型位置 `i-1` 的输出预测位置 `i` 的目标 token。Transformers 的 `AutoModelForCausalLM` 在接收 `labels` 时会处理这个 causal shift；本项目脚本传入与 `input_ids` 同位置的 labels，不再手工左移一次。`labels=-100` 的位置被损失函数忽略，padding 位也全部屏蔽。

三种常见目标的区别如下：

| 目标范围 | 哪些 token 产生直接损失 | 当前单条 assistant completion 数据中的含义 |
| --- | --- | --- |
| 完整序列 | system、user、assistant 及控制 token，忽略 padding | 模型还要学习重现输入上下文；重复 prompt 可能占用很多训练目标 token |
| prompt-completion | 只训练 completion | prompt 仍通过注意力提供条件，不作为待预测答案 |
| assistant-only | 只训练对话中的 assistant 输出 | 忽略 system、user、tool 等非 assistant 消息，assistant 回复是直接监督对象 |

当前每条记录只有一个 assistant completion，所以 prompt-completion mask 与 assistant-only mask 覆盖相同的 completion 范围。若后面换成包含多轮 assistant 回复、tool call 和 tool response 的完整轨迹，两者就可能不同：prompt-completion 常把指定的 completion 当目标，assistant-only 则可选择对所有 assistant 输出位置训练。

assistant-only 不会把 prompt 从上下文里删掉。它只是不要求模型在直接目标上复述 system/user token；模型仍然读取 prompt，prompt 对应的隐藏表示也会通过后续 assistant token 的预测梯度影响参数。TRL 的 `assistant_only_loss` 依赖 template 能用 `{% generation %}` 和 `{% endgeneration %}` 标出 assistant 区域，不能假设任何模板自动支持该功能；Qwen2.5 的 assistant 结束标记也应核对为 `<|im_end|>`。[TRL SFTTrainer 文档](https://huggingface.co/docs/trl/v1.7.0/en/sft_trainer)

本项目训练脚本不用 TRL 的动态接口，而是显式计算边界：分别渲染“prompt 加 assistant generation header”和“prompt 加完整 assistant completion”，要求前一串 token 必须是后一串的严格前缀。若不成立，脚本会中止，而不是猜一个 mask。assistant-only 模式把前缀对应的 labels 设为 `-100`，保留 JSON completion 和 assistant 结束 token。若当前模型的 chat template 不是 prefix-preserving，就必须重新处理模板/mask 合同，不能带着错位标签开跑。

## 9.3 实施全参数小规模 SFT 候选

这一章使用的监督从固定 ABCD train split 来，转换过程和 lineage 已在[第六章](../../book-25-vertical-post-training/chapters/06-监督样本与模板.md)展开。运行机器上先生成决策前缀，再筛选 raw action event。原始数据与派生对话都放在仓库外；公开仓库有 MIT LICENSE 并不等于 README 已确认所有数据资产都受同一许可覆盖，仓库不提交对话副本或模型权重。

```bash
uv run --project projects-25-vertical-post-training/customer-support-workflow --frozen \
  python projects-25-vertical-post-training/customer-support-workflow/scripts/build_decision_samples.py \
  --data data/abcd_v1.1.json.gz \
  --output-dir /tmp/book25-decision-samples-20261218-v2

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_raw_event.py \
  --input-dir /tmp/book25-decision-samples-20261218-v2 \
  --output-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4
```

`prepare_sft_raw_event.py` 会拒绝不符合固定 source hash、行数或 lineage 合同的数据。它生成 train/dev JSONL、lineage sidecar 和 manifest。训练程序再次验证这些哈希和行数，确认 target mode 是 raw event、test 未导出，并按来源 sample ID 检查每行和 sidecar 的对应关系。

2026-12-18 本机已在 Python 3.12.9 下直接运行上面的两个数据脚本，train/dev 输出数与固定源报告一致；`uv run` 包装尚未单独核验。这只验证数据转换链。目标训练容器的 runtime/tokenizer 预检、模型加载、全参数训练、完整 dev 解码和行为评估仍未执行。

从 Base 做全参数 SFT 与训练 LoRA 是两条不同的参数更新分支。本章要求完成一条真实的小规模全参数分支；后续 LoRA/QLoRA 单独训练、加载和评估，不能因为显存或效果问题就把它们记成全参数 SFT 已覆盖。第一候选为 Qwen2.5-1.5B Base 固定 revision `8faed761d45a263340a0528343f099c05c9a4323`。如果设备资源不足，先缩短上下文、降低 micro-batch、保留 gradient checkpointing，并检查同机显存占用；若仍无法全参数运行，实际试用更小的固定版本模型完成独立分支，同时记录失败配置和分支差别。LoRA 不能代替这个尝试。

训练的是模型的全部既有参数。优化器除了要保存模型参数，还需要梯度与优化器状态；反向传播也要保存或重算中间激活。全参数更新因此比只训练少量 adapter 占用更多显存和算力。这里用短步数、单卡、FP16 和 gradient checkpointing 作为首轮候选，不把这些配置当作普遍最优值。宿主机 `nvidia-smi` 曾显示 V100，但不能据此断言训练容器或 Python 环境看得到 CUDA；目标容器必须在同一环境里完成运行时预检和模型加载，实际设备与资源数值以报告为准。

运行环境沿用第八章的 Transformers 5.27.0 / Accelerate 1.16.0。V100 候选组合固定为 PyTorch 2.10.0 + CUDA 12.8 wheel：官方历史版本页列出该安装命令，PyTorch 2.11 发行说明则指出 cu128/cu129 预编译包不再包含 Volta 支持，因此不要用未固定的 `pip install torch` 替代。[PyTorch 历史版本安装页](https://pytorch.org/get-started/previous-versions/)；[PyTorch 2.11 发行说明](https://github.com/pytorch/pytorch/releases/tag/v2.11.0)。如果目标环境已经有经过核验、可在 V100 上运行的 PyTorch，不要覆盖；否则在激活目标虚拟环境后，使用同一个 `python3` 安装 CUDA wheel 和本项目依赖：

```bash
python3 -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-sft.txt
```

独立依赖清单见 [`requirements-sft.txt`](../../projects-25-vertical-post-training/customer-support-workflow/requirements-sft.txt)。先在训练所用的同一容器与 Python 环境中运行数据、mask 和运行时预检；报告会列出 Python/PyTorch/Transformers/Accelerate 版本、PyTorch CUDA 可用性、`CUDA_VISIBLE_DEVICES`、进程可见 GPU 的型号/计算能力/总显存。预检 JSON 还会在加载模型权重前记录一个带 UTC 时间戳的 GPU memory snapshot：每张进程可见卡的当前全局空闲显存和总显存，来源是 PyTorch [`torch.cuda.mem_get_info`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.mem_get_info.html)。它是采样时刻的观测，不会为本进程预留显存，也不保证随后加载或训练一定成功；开始训练前仍要重新看目标容器内的 `nvidia-smi`。预检会打印 JSON；传入 `--preflight-report` 后，还会把同一份 JSON 写到仓库外的新路径，路径不能位于输入或训练输出目录，也不能覆盖已有报告。它加载 tokenizer，但不加载模型权重或训练。成功写出报告后若要复跑（例如换 GPU 或调整依赖、截断长度），为本次尝试换一个报告文件名；旧报告保留，不能覆盖：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-preflight \
  --loss-scope assistant_only \
  --max-seq-length 512 \
  --eval-limit 256 \
  --preflight-only \
  --preflight-report /tmp/book25-sft-assistant-only-preflight.json
```

预检需确认：输入 manifest/source hash 正确；train/dev 只有预期行数；监督 token 数大于零；assistant completion 中保留 `<|im_end|>`；没有超出上限的样本；若发生历史截断，报告会明确记录丢弃的旧轮次和被截短的单轮文本；并确认 `runtime.cuda_available=true`、可见设备与预期相符。`nvidia-smi` 适合记录宿主机的驱动/进程/显存情况；PyTorch 的 `torch.cuda.is_available()` 则直接报告当前 Python 环境的 CUDA 可用性。若两者结果不匹配，先停止训练并检查容器设备映射、CUDA wheel 和驱动，再运行 Base dev。受 `CUDA_VISIBLE_DEVICES` 屏蔽后，PyTorch 的 `visible_ordinal` 是进程内编号；结合报告中的环境变量和 `nvidia-smi` 记录识别物理设备。后续 Base/训练命令显式传 `--precision fp16`，若该环境不能使用 CUDA，脚本会在加载模型前报错，不会悄悄改成 CPU FP32。当前脚本采用“先删除最早的完整 role-tagged 历史轮次，仍超长时保留最后一轮的 token 尾部”的策略，system 指令和目标 completion 不截断。这是有记录的输入降级方式，不代表所有线上系统都应如此截断。

## 9.4 跑通训练、生成和恢复链路

先为同一 Base checkpoint 记录训练前的 task baseline。`--eval-limit 256` 会按 sample ID 的 SHA-256 稳定选取 256 条 dev 记录，避免每次跑到不同子集；最终可用 `--eval-limit 0` 重跑完整 dev。生成评估不读取 test。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-base-dev-256 \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --precision fp16 \
  --eval-only \
  --max-seq-length 512 \
  --eval-limit 256
```

接着在同一数据、Base revision、micro-batch、梯度累积、长度和步数下分别训练完整序列与 assistant-only 两个全参数分支。每个目录都保存自己独立的 checkpoint、run report 和不含对话正文的 action 预测记录；两个分支都不从另一个分支的 checkpoint 接续。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-full-sequence \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope full_sequence \
  --precision fp16 \
  --max-seq-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --eval-limit 256
```

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --eval-limit 256
```

这两个 200-step 配置是短规模起点，不是完整 epoch，也不能预先保证效果。若要恢复 assistant-only 分支，应保留原 output dir 和全部训练参数，再指定 Trainer checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --eval-limit 256 \
  --resume-from-checkpoint /tmp/book25-sft-assistant-only/checkpoint-100
```

脚本报告中的 `run-report.json` 会保存模型 revision、训练参数、数据与 lineage hash、trainable/total 参数数、截断数、dev loss、生成任务指标、软件版本、设备、峰值显存和运行时间。`dev-action-predictions.jsonl` 只保存 source ID、gold/predicted action name 与 JSON/精确匹配标志，不带对话正文；同一轮解码还会输出不含 gold 的 `verifier-predictions.jsonl`，每行只有 `sample_id` 和原始 `completion`，供第十九章用相同严格 parser/reward 合同复核。两个文件都不含输入对话，并留在仓库外。

## 9.5 对照 full-sequence 与 assistant-only 监督目标

先说明下面这次试验的精度。旧脚本收到 `--precision fp32` 时，只关闭了 FP16 选项，没有明确指定加载权重的类型。事后检查两份模型的 `model.safetensors`，各自 338 个张量全部是 BF16。报告写的是请求值，并不是实测值。因此下面的 64 行比较只描述这次旧运行，不能当作 FP32 的结果。现在的训练器在加载后会检查每个参数的类型，不符合请求就停止。

第六章预检时，同一批训练样本，整段计分有 59,981 个预测位置，只给最后的回答计分则有 2,461 个。既然前者能练习更多次，它是不是更划算？别忘了多出来的大部分位置在题干里。哪怕模型把固定的提示语背得滚瓜烂熟，动作也不一定选得更准。

我们从相同的 1.5B Base 出发，按 9.7 的 60 步配置独立训练两次。第二次仅把输出目录换成新目录，并加上 `--loss-scope full_sequence`。两次训练池都是 256 行，开发集先按编号固定抽取 64 行。两份输出全部通过格式检查。只给回答计分的模型选对 35 行，整段计分的模型选对 32 行。

这三个净命中数的差距来自哪些题？按编号配对后，31 行两者都对，28 行两者都错，4 行只有回答计分的模型答对，1 行只有整段计分的模型答对。真正影响比较的只有五行。换一组题，差距可能改变。更不能直接比较两份报告里的平均损失，因为它们给不同位置打分。

因此小样本只用来检查训练与生成是否正常。正式比较要把两份模型都放回完整的 3,684 条开发集动作记录上，用同样的长度、精度和解码设置打分。项目的比较脚本会拒绝拿子集报告冒充全量报告。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-full-sequence-full-dev \
  --model /tmp/book25-sft-full-sequence/final_model \
  --loss-scope full_sequence \
  --precision fp16 \
  --eval-only \
  --max-seq-length 512 \
  --eval-limit 0

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only-full-dev \
  --model /tmp/book25-sft-assistant-only/final_model \
  --loss-scope assistant_only \
  --precision fp16 \
  --eval-only \
  --max-seq-length 512 \
  --eval-limit 0
```

使用比较器评估这两种训练目标下的完整 dev 生成指标：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py \
  --allow-loss-scope-difference \
  --report full_sequence=/tmp/book25-sft-full-sequence-full-dev/run-report.json \
  --report assistant_only=/tmp/book25-sft-assistant-only-full-dev/run-report.json
```

该模式要求同时提供两种 loss scope，并固定 Base、训练样本选择、数据/lineage、tokenizer、截断、生成条件、训练步数、batch/累积、学习率、seed、精度、代码/依赖和 CUDA 运行环境。表格展示每个分支的实际训练样本数、loss scope 与有效监督 token 数，但只横向比较 action-name exact match、macro-F1、合法 JSON 率和成本；dev loss 不用于 full-sequence 与 assistant-only 的横向排名。`-100` 标签不参与 token 级交叉熵的平均，不同 mask 因而会改变 loss 分母；同一 dev 输入上的生成行为仍可在其余评估条件一致时比较。该口径依据 [PyTorch 2.15 CrossEntropyLoss 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) 与 [Transformers v5.27.0 causal-LM loss 源码](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/loss/loss_utils.py)。

Exact match 直接看输出动作名是否与记录标签一致；macro-F1 会让低频动作类的结果也进入平均；JSON 率检查结构目标是否遵守。某个 scope 的任务分数较高，只支持“在这份 benchmark 记录复现任务和当前训练预算下观察到差异”，不表示它更适合获批的客服菜单建议。宏观能力、过拟合、角色、安全和通用任务回归在第十一章统一检查。

## 9.6 对照 AdamW 与 GaLore 全参数优化器

假设手头只有一张 24 GiB 显卡。刚才的模型推理时只用几 GiB，为什么一训练就放不下？看看优化器记下了什么。普通 AdamW 不只保存今天的梯度，还为每个参数维护两份历史统计：一份跟踪梯度通常往哪里走，另一份跟踪梯度的平方通常有多大。模型参数越多，这两份记录就越占地方。

我们把 9.7 的 60 步实验改成显式 FP32，核对了加载后的参数类型。训练池 256 行、开发集抽取 64 行，单卡 V100，序列上限 512，微批量 1、累积 4 次。下面列出三次独立运行。最后一列只是动作命中数，不是客服答复得分。

| 监督范围与优化器 | 优化器状态张量 | 峰值已分配显存 | 训练器计时 | 命中 |
| --- | ---: | ---: | ---: | ---: |
| 只计回答，AdamW | 11.50 GiB | 28.772 GiB | 134.1 秒 | 38/64 |
| 整段计分，AdamW | 11.50 GiB | 28.772 GiB | 124.1 秒 | 35/64 |
| 只计回答，GaLore | 3.42 GiB | 17.557 GiB | 262.6 秒 | 27/64 |

要比较监督范围，看前两行；要比较优化器，看第一行和第三行。三份输出都通过格式检查。GaLore 让这次峰值落到 24 GiB 以下，但训练器记录的时间接近翻倍。不能仅凭峰值保证换到另一张卡就能训练，也不能用一次短跑断言哪种优化器最后学得更好。训练器计时还包含训练期间的评估和保存，不是纯算子计时。

复跑第三行时，在第 25 册工程目录执行 `uv sync --locked --extra gpu --extra galore`。沿用 9.7 的 60 步命令，保留 `--extra gpu` 并在 `python` 前加 `--extra galore`，另选空输出目录，追加 `--optimizer galore_adamw --galore-rank 64 --galore-update-proj-gap 50 --galore-scale 0.25`。本次有 196 个线性层参与投影。为什么状态张量少了约 8 GiB，却不能从原峰值直接减去 8 GiB 得到新峰值？因为前者在训练结束后统计，后者记录整个测量阶段的最高点，两者不一定发生在同一刻。

GaLore 是本册后训练清单中的一项优化器路线。它不冻结基座权重，也不添加 LoRA 的低秩可训练矩阵；它把选定权重矩阵的梯度投影到较小子空间，在该表示上维护 Adam 状态，再把更新映回原权重。用矩阵记号表示：

```text
G_low = Pᵀ G Q
ΔW_low = Adam(G_low, m, v)
ΔW = P ΔW_low Qᵀ
W_next = W - learning_rate × ΔW
```

`G` 是某个 `Linear.weight` 的完整梯度，`P`、`Q` 表示当前低秩子空间，`m`、`v` 是 Adam 一阶/二阶状态。实际投影方向和矩阵形状由实现处理。投影子空间会按 `update_proj_gap` 周期刷新。因为每一步仍计算完整线性层梯度，而且激活、权重与梯度仍占资源，GaLore 重点压缩的是优化器统计状态；投影矩阵和周期性 SVD 也会增加计算/临时内存。论文在自己的预训练和 GLUE 实验里报告过优化器状态节省，但那不能直接当作 Qwen2.5 客服任务的收益。[GaLore 论文](https://proceedings.mlr.press/v235/zhao24s.html)将其定义为全参数学习；Transformers 文档提供 `galore_adamw`、`optim_target_modules` 及 `rank`、`update_proj_gap`、`scale` 配置入口，并说明只有匹配的线性层使用低秩分解，其余层沿用常规优化器。[Transformers GaLore 配置说明](https://huggingface.co/docs/transformers/optimizers)

论文为便于说明给出双侧投影的一般形式；标准 GaLore 为降低投影矩阵内存，会按矩阵长宽方向选用一个投影矩阵（`PᵀG` 或 `GQ`）。`rank` 决定压缩子空间维数，越大通常保留更多梯度方向、但状态和投影成本也增加；`update_proj_gap` 决定多久重新计算子空间，太短会增加 SVD 开销，太长则可能沿着过时子空间更新；`scale` 控制映回完整权重的更新强度。适合范围必须结合实际模型尺寸、训练长度和结果再判断。[论文第 4.1–4.4 节](https://arxiv.org/html/2403.03507)

本分支与 LoRA 的区别是“仍更新完整权重，改变梯度统计的表示”；它不是 PEFT。当前对照只改变全参数优化器处理：同一 Qwen2.5-1.5B Base revision、同一 assistant-only 数据、样本选择、200 steps、batch/累积、学习率、seed、FP16 和完整 dev。新增 `galore-torch==1.0` 依赖后，旧 AdamW run report 的代码/依赖 hash 已不匹配，因此需用当前 runner 重新跑一个 AdamW 基线。两种优化器用独立目录；不能从 AdamW checkpoint 恢复为 GaLore，也不能把 GaLore checkpoint 接着用 AdamW 续训后再归因。

先在目标容器安装更新后的 SFT 依赖，然后用 GaLore 做同环境预检。该预检不下载或加载模型，但会确认固定依赖版本和 `TrainingArguments` 所需接口：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-sft.txt

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-galore-preflight \
  --loss-scope assistant_only \
  --optimizer galore_adamw \
  --galore-rank 64 \
  --galore-update-proj-gap 50 \
  --galore-scale 0.25 \
  --max-seq-length 512 \
  --eval-limit 256 \
  --preflight-only \
  --preflight-report /tmp/book25-sft-galore-preflight.json
```

训练时脚本还会在加载固定模型后，确认 `.*self_attn.*` 和 `.*mlp.*` 实际匹配到 `torch.nn.Linear`，记录模块名，并要求 rank 小于每个目标权重的两个维度。这里使用 rank 64、scale 0.25 是一次小规模试跑起点；`update_proj_gap=50` 让 200-step 实验能经历多次子空间刷新，属于教学实验设置，不是通用推荐值。

先用更新后的 runner 重跑 assistant-only AdamW 参考，再以完全相同训练参数跑 GaLore；不要把两个运行放进同一输出目录：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only-adamw-v2 \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --optimizer adamw_torch \
  --precision fp16 \
  --max-seq-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --eval-limit 256

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only-galore-r64-gap50 \
  --model Qwen/Qwen2.5-1.5B \
  --revision 8faed761d45a263340a0528343f099c05c9a4323 \
  --loss-scope assistant_only \
  --optimizer galore_adamw \
  --galore-rank 64 \
  --galore-update-proj-gap 50 \
  --galore-scale 0.25 \
  --precision fp16 \
  --max-seq-length 512 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100 \
  --eval-limit 256
```

完整 dev 评估时分别加载各自的 final model 并设置 `--eval-limit 0`：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only-adamw-v2-full-dev \
  --model /tmp/book25-sft-assistant-only-adamw-v2/final_model \
  --loss-scope assistant_only --precision fp16 --eval-only --max-seq-length 512 --eval-limit 0

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --output-dir /tmp/book25-sft-assistant-only-galore-r64-gap50-full-dev \
  --model /tmp/book25-sft-assistant-only-galore-r64-gap50/final_model \
  --loss-scope assistant_only --precision fp16 --eval-only --max-seq-length 512 --eval-limit 0

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/compare_sft_runs.py \
  --allow-optimizer-difference \
  --report adamw=/tmp/book25-sft-assistant-only-adamw-v2-full-dev/run-report.json \
  --report galore=/tmp/book25-sft-assistant-only-galore-r64-gap50-full-dev/run-report.json
```

比较器只有在 optimizer treatment 是唯一训练协议差异时才接受这条受控对照，并逐分支展示优化器状态 Tensor storage、峰值 allocated/reserved、样本/秒、训练时间、动作 exact match、macro-F1 和合法 JSON。optimizer-state 字节统计递归检查 `optimizer.state` 中的 Tensor storage（包括 GaLore 状态对象），不含权重、梯度、激活、Python 标量状态和临时 workspace；不能拿它替代 GPU 总显存。若 GaLore 接口、目标层或 rank 检查失败，先保存 preflight 和报错，再核对安装版本/模块名；若速度或行为退化，可按数据说明将分支淘汰，但不能省略实操或把论文数字搬成本项目结果。当前没有目标容器的 GaLore 兼容性、显存、吞吐或质量结果；这些命令和结论仍待实际运行。

## 9.7 检查模板错位与训练失败

**64 道题全部得零分，模型真的一道也没学会吗？**

这次零分发生在 9.5 所述的旧环境里。20 步文件中的 338 个张量也都是 BF16。下方命令使用修正后的加载方式，真正指定了 FP32；可以用它复查同一问题，但别把复现零分当成成功条件。

沿用第六章的 `work` 和第五章的单卡环境。我们先从同一份 1.5B Base 权重分别训练 20 步和 60 步。每次都在 256 条训练记录中取样，每次更新累积 4 个单样本批次。两次运行独立开始，不是从第 20 步恢复。请用新的输出目录，预留模型和优化器检查点所需的磁盘空间。

```bash
scripts=customer-support-workflow/scripts
export USE_HUB_KERNELS=NO
for steps in 20 60; do
  run="$work/action-$steps"
  uv run --locked --extra gpu python "$scripts/train_sft_raw_event.py" \
    --input-dir "$work/sft" --output-dir "$run" --max-train-samples 256 \
    --eval-limit 64 --max-seq-length 512 --precision fp32 \
    --max-steps "$steps" --eval-steps "$steps" --save-steps "$steps" \
    --gradient-accumulation-steps 4 --learning-rate 5e-5 \
    --generation-batch-size 4 --max-new-tokens 24 || break
  uv run --locked --extra gpu python "$scripts/diagnose_action_completions.py" "$run"
done
```

这里有个推理探针没暴露的问题。首次离线运行时，程序在第 0 步尝试加载本地没有的 `kernels-community/rotary` 第 2 版算子，连第一次参数更新都没做。我们关闭可选的 Hub 算子后才跑通。遇到这类错误，先看失败发生在哪一行；此时调整学习率没有意义。

20 步模型的 `run-report.json` 显示，动作精确匹配率和格式通过率都是零。打开 `dev-action-predictions.jsonl`，第一条预测是空值。可按相同的 `sample_id` 找到 `verifier-predictions.jsonl` 中模型实际写出的内容，开头明明是 `{"action_name":"pull-up-account"}`，而且和这道题的历史动作一致。问题出在右花括号之后：模型又接着写了一段无关文字。

想象你把这份输出交给只接受一个 JSON 对象的程序。人知道读到哪里停，程序却不能擅自猜测第二段是不是更正了第一段。所以正式评分仍然要求整条输出合格。[诊断脚本](../../projects-25-vertical-post-training/customer-support-workflow/scripts/diagnose_action_completions.py)另做一次检查：用 `raw_decode` 读取开头的对象，记录它结束的位置，再看后面是否还有非空白字符。它只统计，不改写原始预测。

结果是 64 条全都有完整的动作对象，也全都带有多余尾文。只看第一个对象，14 条动作与历史一致，另外 50 条仍然不一致。这就排除了“生成上限太短，连第一个对象都没写完”对这批零分的解释。即使能让模型在第一个对象之后立刻停笔，也不能解决另 50 条的选错问题。

换成独立训练的 60 步模型，先核对两份预测里的样本编号和参考动作，64 行逐一对应。再用原来的严格标准判卷：

| 训练预算 | 整条输出格式合格 | 首个对象的动作与记录一致 | 格式和动作同时正确 |
| --- | ---: | ---: | ---: |
| 20 步 | 0/64 | 14/64 | 0/64 |
| 60 步 | 64/64 | 35/64 | 35/64 |

这次不但尾文消失了，首个动作也多答对了 21 条。可如果只盯着格式通过率，剩下 29 条动作不一致的样本就会被忽略。反过来，单看精确匹配率从零升到 54.69%，又会错过前一个模型已经能写出动作对象的事实。

能不能据此推荐所有人训练 60 步？这两个模型见过的样本量不同，训练器还会按总步数安排余弦学习率下降，前 20 步的学习率轨迹也不完全相同。我们比较的是两套训练预算，不是沿同一条训练轨迹多走 40 步。要看同一模型先学会什么，可以在一次训练中保留多个检查点，再用这批题逐次回放。

再看精度修正后的 20 步复跑。检查点和最终文件中的 338 个张量都已是 FP32。这次 64 条全部通过格式检查，29 条动作正确，峰值已分配显存为 28.772 GiB。旧运行的峰值只有 14.407 GiB。原本以为要多练几十步才能消除尾文，现在发现同样的步数也能交出格式完整的答案。仅凭这一次复跑不能断言 FP32 总是更好，却足以提醒我们：排查训练失败时，除了看命令行，还要核对实际加载的权重。

训练进程结束只证明代码走完了，不证明监督目标正确。遇到问题时先按现象拆查：

| 现象 | 先核对什么 | 可能原因和处理 |
| --- | --- | --- |
| 预检报 prefix mismatch | tokenizer revision、训练/推理 template、assistant generation header | 模板在 prompt/full 渲染间不前缀一致；停止训练，修正模板/边界后重新生成 mask |
| assistant-only supervised token 为零或很少 | completion 结构、`<|im_end|>`、labels 的 `-100` 区域 | prompt 边界错位或 completion 没被保留；不要用 loss 正常下降来掩盖 |
| OOM 出现在第一个 backward | preflight 的带时间戳空闲显存快照、启动前 `nvidia-smi`、CUDA 可见卡、模型加载是否成功、序列长度和 per-device batch | 先标出失败阶段。模型权重加载前就失败时，检查底座精度/量化方式和当时空闲量；forward/backward 失败时，优先单独调小微批次或序列长度，或启用 gradient checkpointing。每次改动用新输出目录并重新预检；若改序列长度，记录其改变了训练合同。不要静默截断样本，也不要因 LoRA 参数少就推断底座权重和激活不占显存 |
| loss 明显下降但 JSON 输出仍无效 | task exact match、JSON parse 失败、EOS 是否在 target 中 | 模型可能在学上下文 token 而非 assistant 输出，或目标格式被模板破坏；查看 assistant-only 运行与短样本生成 |
| 输出复制 prompt 或不停止 | prefix mask、assistant end token、生成的 EOS 配置 | 检查 assistant header 是否误当 target、是否漏训练 `<|im_end|>`、生成端 stop token 是否匹配 |
| assistant-only 指标提升但其他任务退化 | 后续经审核的通用能力、安全、人设评估轨；检查样本、目标合同和版本 | SFT 可能以其他能力损失换取当前标签拟合；单一 raw-event dev 不能诊断或决定 checkpoint 晋级 |

OOM 诊断要把设备全局状态和 PyTorch 本进程状态分开。预检的 `gpu_memory_snapshot` 是模型加载前一次查询；真正启动前重新运行 `nvidia-smi`，因为其它进程可能已经改变可用量。成功运行的报告中，`peak_allocated_gib` 近似追踪 PyTorch 张量实际占用峰值，`peak_reserved_gib` 是 PyTorch 缓存分配器管理过的峰值；缓存中未被张量使用的块也可能显示为设备已用显存，二者差值本身不能证明碎片化。[PyTorch CUDA 2.10 文档](https://docs.pytorch.org/docs/2.10/notes/cuda.html#memory-management)区分了 allocated 与 reserved，并说明 `empty_cache()` 只能释放未占用的缓存块，不能释放仍被张量占用的显存。

[共享捕获器](../../projects-25-vertical-post-training/customer-support-workflow/scripts/cuda_oom_reporting.py)供 DAPT、raw-action 全参数 SFT、PEFT、response-SFT 与 DPO runner 调用。runner 捕获 PyTorch `torch.cuda.OutOfMemoryError` 后，会尝试在本次输出目录写一份新的 `cuda-oom-failure-<UTC时间>-<PID>.json`，记录失败阶段、命令参数、已收集的数据/模型摘要、runtime/allocator 设置、当前 allocator 计数、allocator 报告的峰值及采样时的全局 GPU 显存；若版本和 backend 提供对应计数，还会保存 `inactive_split_bytes`、分配重试次数、OOM 次数和请求字节数等 `memory_stats` 项。[PyTorch 的统计 API](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.memory_stats.html)注明 `cudaMallocAsync` backend 下部分值可能恒为零，因此要先看报告里的 allocator backend，不能由某一数字直接断定碎片化。报告同时标出峰值计数器重置所在阶段；如果模型加载阶段就失败，计数器可能尚未重置。失败后的 CUDA 查询是尽力收集，部分字段可能带 `capture_error`。runner 会重新抛出原异常，因此进程仍以失败退出，完整 traceback 仍由终端提供。[PyTorch 2.10 将 `torch.cuda.OutOfMemoryError` 定义为设备内存不足异常](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.OutOfMemoryError.html)。

这份 side report 不能代替命令、完整 stdout/stderr、预检 JSON 与失败前后目标容器的 `nvidia-smi` 输出；也不能把其他 CUDA/驱动异常自动判成 OOM。诊断时先按报告阶段区分模型加载、trainer 初始化、训练更新、checkpoint 保存、loss 评估和生成评估，再检查 traceback 与显存证据。不要用另一次成功运行的峰值替代失败现场。只有 allocator 统计显示较多 inactive split blocks 时，才把 `PYTORCH_ALLOC_CONF=max_split_size_mb:...` 作为最后手段单独试验；官方文档指出它可能降低性能，不能作为默认 OOM 开关。下一次尝试用新输出目录，并一次只改一个资源变量，才能把效果变化归因到具体调整。

固定数据的 SFT 只能复现其记录标签。要让模型学习经过审核的政策决策、客服助手人设或安全替代行为，必须先让相应样本与 reference 通过审核并拥有独立 family/split，再按相应 target mode 生成新的 SFT 视图。第七章的待审样本仍不能用于训练。后续 LoRA 章节会在相同任务合同下比较 adapter 更新；第十一章复盘当前 raw-event 的完整 dev 指标与错例，通用能力、人设和安全回归则在各自样本及规则审核后分别执行，再到第二十七章综合比较。

## 9.8 补齐偏好学习所需的自然语言响应 SFT 支线

第十二至十四章要比较自然语言偏好、Reward Model 和 PPO policy。第九至十一章当前 raw-action 目标只输出记录动作名的 JSON，不能拿来初始化这条 policy。因此项目新增 `assistant_behavioral_response` 支线，起点选用与 PPO 相同的 Qwen2.5-0.5B-Instruct 固定 revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`，避免把不同任务或不同底座误接成一个实验。[固定模型 revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2)

当前知识/人设扩展 v0.4 的响应轨有 24 条手写合成草案、12 个 family，覆盖规则生效时点、customer-reported 与 mock 状态、偏好资料同意/作用域、客户后续改口、助手动作权限、账户恢复与核验边界等。031–032 通过 `profile_ref` 和查找时点关联资料；审核包生成器用项目 resolver 生成或复核模型可见的 canonical profile 状态，并记录 resolver hash。它们仍全部 `pending_review`；其中 `candidate_behavior_for_review` 只是审核线索，不是可训练的人工示范。难度增加是为了把待攻关点拆开观察，不代表样本自动适合训练；每条仍需审查输入是否充分、候选目标是否有依据、是否应删除或改写。[数据质量证据记录](../../research/book-25-vertical-post-training/book25-challenge-data-quality-evidence-2026-12-17.md)说明了外部研究的适用边界。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py review-packet \
  --output-dir /tmp/book25-response-sft-review-20261218-v8
```

本命令生成 v0.4 审核包，附审核说明 v0.3。manifest 会记录原始样本、profile store、resolver 源码及模型可见状态的 lineage/hash；审核上下文包含 resolver 实现。先阅读 `review-instructions.md`，并核对 manifest 中的 packet、template、说明和 `review-context/` 文件 hash；随包副本让审核者可以离线查看项目章程、角色卡、安全行为政策、任务合同、偏好资料合同与样例、响应 rubric 和合成物流知识。把 `review-template.jsonl` 复制到私有审核目录，逐条填写。审核答案由人重写；不能直接把 candidate behavior 批量复制成 approved target。审核人还要核对偏好资料的 consent、scope、有效期和模型可见性；未获同意或超出作用域的偏好值不得泄露给模型。不确定或合同未决的记录可标为 `needs_clarification` 并留在 `exclude`；导出器会保留该审核状态而不让它进入训练。相同 `challenge_family_id` 的近邻必须一起进入 train、dev、holdout 或 exclude 之一。审核包逐条绑定来源样本、渲染后的 prompt、项目章程/角色卡/安全策略/行为合同/偏好资料合同/rubric、引用的合成知识与偏好资料、审核生成脚本，以及完整的审核包条目摘要。导出时会重新计算这些摘要；只要输入或审核上下文发生变化，就拒绝旧审核回执并要求重生成、重新审核。哈希用于发现流程输入变化，不替代人工核读或可信签名。三个 split 都非空且 family 不交叉后再导出：

逐条审样、记录上下文和保留争议/验证状态，是本项目的质量管理选择，不代表哈希能证明目标正确；数据集标注质量研究也把标注者管理、分歧仲裁和数据验证列为需要报告的环节，并提醒一致性统计容易被误用。[审样流程证据记录](../../research/book-25-vertical-post-training/book25-response-sft-review-evidence-2026-12-17.md)

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py export \
  --review-file /tmp/book25-response-sft-private/review-decisions.jsonl \
  --output-dir /tmp/book25-response-sft-v4
```

这里的审核和准入只表示个人学习项目允许把合成样本用于训练，不代表真实公司的角色卡、安全条款或客服政策审批。导出器将合同哈希、来源 hash、reviewer、review time 和 family split 写入 manifest/JSONL；它拒绝待审标签、被改写的输入、family 泄漏以及空 split。当前 12 个 family 仍是小型合成练习数据，不能代表企业流量；审核后若无法给 train/dev/holdout 各留独立 family，就继续补样本或暂缓导出，不从 holdout 临时挪样本补训练。

先用固定 tokenizer 检查 chat template、prompt/full 前缀、assistant end token、样本和目标 token 数。超过上限时脚本直接失败，要求显式提高长度或修改审核样本，不静默截断：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v4 \
  --output-dir /tmp/book25-response-sft-preflight \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 1024 \
  --preflight-only
```

在调数据前先固定 Base dev 参照；当前使用模型 revision 与 PPO 支线相同：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v4 \
  --output-dir /tmp/book25-response-sft-base-dev \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --loss-scope assistant_only \
  --precision fp16 \
  --eval-only \
  --max-seq-length 1024
```

短训一条全参数 assistant-only 分支。命令显式指定 FP16；如果 Python 进程不可用 CUDA，脚本会在加载模型前失败。报告中的设备信息仍需结合目标容器实际空闲显存判断，不把 0.5B 模型等同于显存承诺：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v4 \
  --output-dir /tmp/book25-response-sft-full \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 1024 \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --eval-steps 100 \
  --save-steps 100
```

训练期的 dev token loss 会使用 approved target，但 `dev-response-predictions.jsonl` 只写输入和模型输出，不暴露 reference、模型来源或 family，供第十一章生成盲化 rubric packet；不能只看 loss 选择 checkpoint。固定配置与 checkpoint 后，才用保留集生成盲化输出。命令要求 `--eval-only --eval-split holdout`：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v4 \
  --output-dir /tmp/book25-response-sft-holdout-final \
  --model /tmp/book25-response-sft-full/final_model \
  --eval-only \
  --eval-split holdout \
  --loss-scope assistant_only \
  --precision fp16 \
  --max-seq-length 1024
```

响应型 `preflight-report.json` 与最终 `run-report.json` 都记录 Python 进程的 CUDA 可见性、设备型号/计算能力/总显存、CUDA 环境变量与主要软件版本；preflight JSON 额外记录带 UTC 时间戳的全局空闲显存快照。快照只反映采样时刻，不是显存预留或训练可行保证，训练前须重新检查设备状态。`run-report.json` 还会记录 train/dev 或最终 holdout 的数据 hash、更新参数、loss scope、生成预测 hash 和峰值显存。`*-response-predictions.jsonl` 的生成文本仍需由第十一章工具打包并按版本化 rubric 评分；脚本不输出自动安全分或业务正确率。若需将响应型 LoRA adapter 接入 PPO，使用相同数据合同在第十章运行 `--method lora`，并固定底座、target mode 与 report hash。当前没有任何审批回执、导出数据、模型预测或训练指标，以上命令待用户在目标容器执行。

## 本章小结

SFT 把一份具体示范变成模型的 token 预测目标。能否学到目标行为，不只由 optimizer 决定，还受输入边界、chat template、completion 与 mask 的对齐、训练的参数范围和示范标签质量影响。本项目保留 raw-action benchmark 分支，并新增与偏好/PPO 同目标模式的自然语言响应分支；报告必须记录各自数据合同、模型 revision、人工评估和训练设备，不能横向混排两个 target mode。

新增响应分支目前只有样本草案、审核/导出代码和训练入口，全部准入门仍关闭；本章所有代码与命令均未在目标容器实跑，不能报告效果或把候选配置说成已验证。结果回来后先审 manifest、mask/token 计数、生成预测和人工 rubric，再按实际问题调整总纲、章目、是否拆出新章及训练分支。任何结论都只对对应合成任务和版本合同成立，不代表企业生产效果。
