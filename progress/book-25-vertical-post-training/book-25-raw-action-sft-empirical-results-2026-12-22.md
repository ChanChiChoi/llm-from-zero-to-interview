# 第25册 raw-action 后训练实证记录（2026-12-22）

## 2026-12-26 · 从第二章导出重新训练

**完整开发集比较已通过。** 会话 23972 中 `compare_sft_runs.py --allow-loss-scope-difference` 退出 0。两条 FP32 AdamW 分支用同一批 256 条训练样本跑 60 步，在相同的 3,684 道开发题上，assistant_only 命中 1,930，full_sequence 命中 1,782；净多 148 道（4.02 个百分点）。不同监督范围的 dev loss 不横比。保留 assistant_only 作历史动作基线，不据此选择面客模型，也不追加 ABCD 调参。GaLore 不属于这次比较。

6.3–6.5 已改为退款案例，区分成对与单条评价、验证器与过程反馈、教师与学生生成。6.4.2 从 `all-assistant_only-60/dev-action-predictions.jsonl` 按 `valid_json`、`exact_match` 交叉计数，格式通过但动作不符 1,754 条；按 `(gold_action_name, predicted_action_name)` 分组，`select-faq` → `search-faq` 46 条。这是重算已有预测，不是强化学习实跑。下一步复核 6.6 和工程复现入口，按退靴证据变化设计下一章。

正式 `all-assistant_only-60` 已完成。逐行对照 `sft/dev.lineage.jsonl` 和 `sft/dev.jsonl.gz` 的 ID、顺序与动作，3,684 个唯一 ID，3,684 条 JSON 合格，独立复算命中 1,930（52.3887%），报告宏 F1 0.268398。会话 61141 已进入 `all-full_sequence-60`，尚未比较。第六章已据训练文件及来源文件前三行重写 6.1，修正 6.2.3–4 及安全类近邻分组说法。下一步继续 6.3–6.5。

第六章 6.6.2 新增公开客服安全草案 v0.1 分组实验。24 条、12 组，种子 42 按行留六条有六组跨集，按三个不同家族留出为零。仅审计分组，不改变审核资格；与内部坐席行为样本不是同一批。继续精修 6.1 和 6.2.3–6.5，尤其检查旧材料的角色与版本。

接续顺序（原话 57）：先收尾第六章，再按顺序审视、实施和重写第七、八章。以下第九章动作预测只依赖第六章导出，是提前执行的独立对照，不代表前章完成。保留在跑评估并收取结果，不据此转入第十章。

2406、21094 均退出 0。修正后 verified-assistant_only-60、verified-full_sequence-60、verified-galore60 开发子集命中 38、35、27/64，格式均通过。比较工具现核验训练和评估报告的实际参数类型；新报告通过精度检查，旧报告按预期被拒。正式全量评估使用会话 61141（卡 0，输出依次为 all-assistant_only-60、all-full_sequence-60、all-galore60；batch 4、生成 16、长度 512、最多 24 token），先查进程再读报告。旧 90089 与该组隔离。

修正后 verified-assistant_only-20 训练与评估完成，checkpoint 和 final_model 各 338 个张量为 F32，格式 64/64，命中 29/64，峰值 28.772 GiB。旧 sft256-galore60（18531 已退出 0）最终 338 个张量均为 BF16，格式 0/64，优化器状态 1,200,150,528 字节，峰值 8.33 GiB。显式 FP32 的 verified-galore60 在会话 21094；其余修正后训练仍由会话 2406 顺序执行。

**精度更正优先。** 对 sft256-native、sft256-native60、sft256-full60 三个模型逐个读取 safetensors 头部，每份 338 个张量均为 BF16。旧代码仅 fp16 分支传 dtype，报告的 fp32 是按开关推断。已显式传 dtype、校验所有参数并写入 verified_parameter_dtypes。会话 2406 在卡 0 顺序复跑 verified-assistant_only-20、verified-assistant_only-60、verified-full_sequence-60。会话 18531 卡 2 的 GaLore 是修正前启动，须另验精度。90089 正在跑旧模型开发集，循环第二项会读取新 runner，不能作为同配置正式对照；不要合并分数。后续均先检查活进程与实际报告。

同预算全序列分支 `sft256-full60` 完成。逐行核对 64 条 ID 和标签，两边均合格，assistant_only 独对 4，full_sequence 独对 1，均对 31，均错 28。正式比较工具按预期拒绝子集。已启动顺序全量评估（会话 90089，工作目录 `/tmp/tmp.UnSVtOaXWG`，日志 `dev-assistant_only.log`、`dev-full_sequence.log`，输出 `dev-助手范围名` 即 `dev-assistant_only` 和 `dev-full_sequence`）。先查询原进程，不要重复启动。参数 `--eval-only --eval-limit 0 --max-seq-length 512 --precision fp32 --batch-size 2 --generation-batch-size 16 --max-new-tokens 24`。完成后核对两份 run-report 再运行 compare_sft_runs.py。GaLore 依赖已锁定、安装并验证导入，仍需实际训练。

后续复核：`diagnose_action_completions.py` 对 sft256-native 逐条核对，64 条都有首个动作对象和尾文，14 条首个动作与标签匹配。另从相同 Base 独立训练 sft256-native60，max/eval/save steps 同改为 60，退出 0。核对开发集 ID 和参考动作逐行一致，64 条格式通过，35 条精确匹配。不同总步数会改变 cosine 调度；不是同一轨迹。已写入 9.7。

`/tmp/tmp.UnSVtOaXWG/sft` 经逐行审计得到 29,186/3,684 条。第六章双预检：256 条训练记录，长度上限 512，assistant_only 与 full_sequence 分别监督 2,461 和 59,981 个位置。预检使用 CPU，未加载模型。开发集固定抽 64 行。

第五章同一快照、1 号 V100。首次离线运行因缺少 kernels-community/rotary v2 在第 0 步退出（train20.log）。改用 `USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1` 后在新目录 sft256-native 跑完。训练器 train_sft_raw_event.py，参数 `--max-train-samples 256 --eval-limit 64 --max-seq-length 512 --precision fp32 --max-steps 20 --eval-steps 20 --save-steps 20 --gradient-accumulation-steps 4 --learning-rate 5e-5 --generation-batch-size 4 --max-new-tokens 24`。训练池大小不等于实际读过的样本数。保存 checkpoint-20 和 final_model，run-report.json 和 dev-action-predictions.jsonl 显示 64 条均未通过单键 action_name 对象解析，动作精确匹配为零。不能断言全部是 JSON 语法错误。接下来保持样本不变，回放实际生成并检查长度限制、模板及训练步数。

## 目的与范围

本记录只保存本轮真实运行、故障定位、对照结果和交接。工作区 `/data/zzc/book25-runtime/` 是仓库外隔离运行环境，没有修改仓库训练脚本或第25册正文。结论限定于 ABCD raw-action-event 条件任务：已知当前行是 action event，只预测其记录的 `action_name`，不代表端到端客服策略、公开消费者回复质量或线上效果。

## 环境与数据

- 运行机 4 张 Tesla V100-PCIE-32GB；GPU0 跑全参数训练与全量评估，GPU1 跑 LoRA，GPU2 用于诊断加载，GPU3 有其他进程占用（约 12.6 GiB）。
- 隔离虚拟环境 `/data/zzc/book25-runtime/venv`：Python 3.12.9、torch 2.10.0+cu128、transformers 5.27.0、accelerate 1.16.0、PEFT 0.22.0；为 TF-IDF 对照临时安装 scikit-learn 1.10.0、scipy 1.18.1。
- 数据：`raw-action-event-sft-v0.4` 的 train/dev 29,186/3,684 行；train `.gz` sha256 `5cb14994...`，dev `.gz` sha256 `0f648f05...`；manifest `b89a04b5...`。dev 512 截断 81 行。
- 模型：Qwen2.5-1.5B Base 本地快照 `/data/zzc/book25-runtime/hf-cache/fixed-snap`；权重 `model-1.5b.safetensors` sha256 `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796`。run report 的 `model.revision` 为 null（本地目录加载），不能写成已固定 Hub revision；本地文件哈希已单独记录。

## 真实运行结果

### 1. 1.5B Base 与全参数 SFT（dev 256 子集）

| 运行 | 状态 | 步数/训练样本 | lr | train loss | dev eval_loss | valid JSON | exact acc | macro-F1（报告口径） | 峰值 alloc/reserved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5B Base dev | scored | 无训练 | - | - | 4.3820 | 0.0 | 0.0 | 0.0 | - |
| fp32 60步 | trained_and_scored | 60 / 1024 | 5e-5 | 0.7885 | 0.2692 | 1.0 | 0.445312 | 0.1639（union 42类口径）；gold-30 重算 0.22946 | 14.412 / 16.184 GiB |
| fp32 300步 | trained_and_scored | 300 / 4096 | 5e-5 | 0.2702 | 0.10178 | 1.0 | 0.742188 | 0.65032（gold 30类口径，`labels_in_metric=30`） | 14.425 / 16.16 GiB |

300步训练：effective batch 4，warmup 6，cosine，assistant_only，max_seq_length 512，`train_runtime=812.9s`，生成256条约54.3s。60步与300步使用同一稳定 SHA-256 sample_id 选择逻辑；dev 256 中5条带截断标志，300步这5条中1条正确，非截断正确率0.753（256子集口径）。

### 2. 300步全参数模型全量 dev 评估

- 运行目录 `outputs/eval-15b-base-fp32-300step-full-dev`；报告 `status=scored`，`sample_count=3684`，`eval_loss=0.106156`，`valid_json_rate=1.0`，`exact_action_accuracy=0.743214`，`macro_f1=0.667564`，`labels_in_metric=30`，`generation_seconds=740.501`。
- 全量 dev 中 81 行因 512 截断；截断行正确率 0.3951（81行中32正确），非截断正确率 0.7510。gold 30 类与预测 30 类一致，因此 gold-30 与 union 口径相同（0.667564）。
- 高频类正确率示例：`pull-up-account` 708/708? 核对值 0.9138（708支持）、`verify-identity` 0.8042（383）、`search-faq` 0.7787（235）、`validate-purchase` 0.8821（229）、`enter-details` 0.4554（213）、`ask-the-oracle` 0.7892（185）、`record-reason` 0.3976（166）、`select-faq` 0.9801（151）、`update-order` 0.7027（148）、`membership` 0.7943（141）。
- 前几类混淆：`record-reason→ask-the-oracle`（30）、`search-faq→pull-up-account`（28）、`enter-details→subscription-status`（27）、`search-pricing→search-timing`（26）、`make-purchase→update-order`（23）、`verify-identity→pull-up-account`（22）。
- 注意：这里的 `record-reason` 0.3976 是全量 dev 口径，与256子集此前记录不同，不混用。

### 3. 传统基线 TF-IDF + LinearSVC（同一 dev 256 子集）

脚本 `tfidf_baseline.py`（TF-IDF 1–2gram, min_df=2, max_features=60000；LinearSVC random_state=42；相同 SHA-256 sample_id 子集）：

| 训练行数 | dev 行数 | accuracy | macro-F1（gold-30） |
| --- | --- | --- | --- |
| 1,024 | 256 | 0.671875 | 0.547392 |
| 4,096 | 256 | 0.777344 | 0.622669 |
| 29,186（全量） | 256 | 0.859375 | 0.809026 |

结论：同一个 dev 256 子集、同为 4,096 个训练样本时，1.5B 300 步 SFT 的准确率 0.742187 低于 TF-IDF 的 0.777344，但 macro-F1（gold-30 口径）0.65032 高于 TF-IDF 的 0.622669；1,024 行 TF-IDF 为 0.671875 / 0.547392。使用全部 29,186 行训练时 TF-IDF 达到 0.859375 / 0.809026，仍高于 300 步 SFT。不能把“参数更多”说成“必然更高”；线性基线训练数据暴露量更大、训练目标不同，且 SFT 只跑 300 步。另：1.5B 300步在 dev 256 子集的 macro-F1 0.65032 与全量 dev 0.667564 是两个不同分母，不可混用。

### 4. LoRA 训练成功但生成输出退化（待修复）

- 跑了两轮 300 步 LoRA（`all-linear`，rank16/alpha32/dropout0.05，fp32，4096训练行，dev 256）：lr=1e-4 与 lr=3e-4，均 `trained_and_scored`，可训练参数 18,464,768（1.18%），峰值 alloc 7.0 GiB / reserved 7.701 GiB，train_loss 1.1147/1.0588，dev eval_loss 0.9274/0.9105。
- 但两轮生成指标均 `valid_json_rate=0.0`、`exact_action_accuracy=0.0`、`macro_f1=0.0`。人工检查：模型输出均以合法 JSON 动作开头（如 `{"action_name":"pull-up-account"}`），随后不生成 `<|im_end|>`，而是继续生成重复/乱码 token（如 `��取\n<src`、`(egt{...}`）。用 `JSONDecoder.raw_decode` 取第一个 JSON 前缀，256条中 179 条首段动作与 gold 一致（约 0.699），说明动作部分学到了一部分，但 `<|im_end|>` 结束符未学会/生成分布被破坏。
- 诊断观察：加载独立 base 与 PEFT adapter 对同一真实样本做前向，LoRA 在第147/281/270位置（`"}` 之后）给 `<|im_end|>` 概率约 0.0004，且 argmax 是乱码 token；对完整序列（含 `<|im_end|>\n`）的 teacher-forcing 前向却给 `<|im_end|>` 概率 1.0？本轮最后诊断显示同一样本 PEFT 前向在 pos 147（`"}` 后）prob=0.00042，argmax 乱码；移除 assistant 后的 `\n` 不改变 prompt 长度；全参数 300步模型在同条件生成能正常输出 `<|im_end|>`。需注意：直接加载 adapter 时 EOS/结束符行为与训练时不一致，且 `peft_config` 加载为 `inference_mode=True`、`disable_adapters=False`。下步应检查：训练时 assistant_only 标签是否真的覆盖 `<|im_end|>` token（代码显示 completion_ids 含 `<|im_end|>`，应覆盖）；保存的 adapter 是否有 `<|im_end|>` 对应的 lm_head 未训练问题（LoRA 只改 q/k/v/o/gate/up/down，lm_head 冻结，而 Base 对 `<|im_end|>` row 的 norm 0.414 较低）；或 `generate` 中 `eos_token_id` 传参/`generation_config` 冲突导致只在生成长度结束后停止。**不能把 0 分作为 LoRA 最终结论。**
- 已启动一次带 `modules_to_save=["lm_head"]` 的隔离补丁对照 `sft-15b-base-lora-head-fp32-300step-lr3e4`（仅 `/data/zzc/book25-runtime/localproj` 的本地 patch，未改仓库），截至记录时仍在训练。

## 阻塞与未完成

- 全参数 `--precision fp16` 原脚本路径仍失败：加载即 `torch.float16` 且全部参数 requires_grad，Trainer/GradScaler 触发 `ValueError: Attempting to unscale FP16 gradients.`；本地“fp32 权重 + fp16 autocast”4步 probe 能运行（`sft-15b-base-fp16fix-probe`，峰值 alloc 28.8 GiB），但未作为正式对照。当前正式结果均为 fp32。
- LoRA 生成退化尚未解决，不能宣称参数高效微调取得有效任务结果。
- 0.5B Instruct 链路验证结果（`valid_json_rate=1.0, acc=0.0625`）只能证明脚本链路，不能作为正式效果。
- 其他后训练分支（响应型 SFT、偏好、安全、蒸馏、RLVR、GRPO、多模态等）没有本轮训练结果；此前台账均为待审/无训练资格。
- 本记录未修改仓库正文、总纲、目录或章纲；下一步才进入第25册按实证骨架重写。

## 交接

1. 先拿到 LoRA 生成退化原因和至少一次可复现的有效 LoRA 结果（或明确记录不可用原因），再冻结“全参数 vs LoRA vs TF-IDF”对照表。
2. 将本记录中的数字与全量 dev、256 子集、gold-30 与 union 口径在最终表里明确分栏；不要把 256 子集 0.742188 与全量 0.743214 混为同一分数。
3. 进入重写前按规范执行模块 01/02a/03 设计研究与联网核验，研究事实写 `research/`，目录和章纲写 `写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/`；当前 34 章工作地图与 57 项待实操台账不得冒充已完成的成书。
