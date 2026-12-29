# 第二十章：用 GRPO 训练客服任务的可验证行为

第十九章已经把一个可以自动判定的目标写成 verifier：模型输出必须是严格 JSON，动作名必须属于固定 ontology，最后才与 ABCD 中记录的动作事件比较。本章把它接入一次小规模强化学习更新，走完“prompt → 多个模型回答 → verifier 打分 → 组内相对优势 → 更新 policy → 固定 dev 复核”的链路。

这条首发实验的目标很窄：给定目标 action event 之前的历史，复现 ABCD 固定版本记录的动作名。它不判断该动作在客服业务里是否合规、是否应该执行，也不向客户发送回复。ABCD 是公开在线零售客服数据，不是企业生产日志；本轮也不把尚未审核的菜单规则和合成政策答案拿来充当 reward。

## 20.1 先挑一个 verifier 真能判定的客服任务

RL with Verifiable Rewards（RLVR）要先有一份足够可信的判定合同。数学答案可由计算器或标准答案核对，代码可以运行测试；在当前客服项目里，动作菜单的状态边、重试和终止语义还没有通过业务审核，不能直接把菜单命中率叫作策略正确率。因此第一条训练支线沿用已经固定的 `raw_action_event`：当任务样本已知对应一个 action event 时，模型根据目标事件前的历史输出源数据记录的动作名。[ABCD 固定版数据说明](../../projects-25-vertical-post-training/external/abcd/README.md)和[项目任务合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/task-behavior-contract-v0.3.md)限定了这条任务的输入与标签。

要把下列三个目标分开：

- **source-event 复现**：答案是否与固定数据中的动作名完全一致；本章运行这个目标。
- **策略合规**：当前状态下动作是否符合经过审核的规则；本章没有足够的批准标签来训练它。
- **客户结果**：这次动作是否真正解决了问题；当前源标签不能说明这一点。

所以即使 verifier 在 dev 上给出很高的 exact match，也只表示模型更会复现这份 benchmark 的标签。不得把它写成“客服流程模型更正确”或“业务风险下降”。如果后续审核通过某些人工构造的状态边或政策 reference，需要单独建数据版本、verifier 版本和 held-out family；不能把不同来源的 reward 合成一个不透明的总分。

## 20.2 一组回答如何产生相对优势

监督微调（SFT）给模型一条示范答案，让它模仿。GRPO 则从同一个 prompt 采样一组回答，分别由 verifier 评分，再让 policy 更倾向于组内表现较好的回答。它源于 DeepSeekMath 对 Group Relative Policy Optimization 的介绍；该方法以一组回答的相对奖励估计优势，不训练 PPO 中独立的 value critic。[DeepSeekMath 原文](https://arxiv.org/abs/2402.03300)介绍了它作为 PPO 变体的动机。省掉 critic 不代表训练免费：同一 prompt 要生成多条回答，rollout 仍占主要时间与算力。

本轮每个 prompt 采样 $G=4$ 条 completion。每条只有在格式与动作 ontology 两道门都通过、并且动作名与 gold 完全匹配时才得 $r_i=1$；其他有效目标行得 $r_i=0$。格式合法率和 ontology 命中率会单独记为诊断指标，不追加“格式奖励”或部分奖励。未知 gold 直接拒绝进入训练。

组内相对优势把一条回答的 reward 和同组平均值比较：

```math
\hat A_i = \frac{r_i-\bar r}{s_r+\epsilon}
```

举例说，四条回答的 reward 若为 $[1,0,0,1]$，均值为 $0.5$，两条答对的优势为正，两条答错的优势为负；policy gradient 会相对增加前者生成路径的概率，降低后者的概率。若四条都答错或都答对，组内没有可区分的信息，标准差为零，TRL 会把这类平组作为零优势处理。此时继续增加训练步数并不会自动创造新监督信号，应该先查采样温度、组大小、目标难度和当前模型能力。

GRPO 仍然涉及当前 policy、采样时的旧策略概率和可选的 reference KL 约束。TRL v1.19.0 的 `beta=0` 会关闭 reference KL；本项目首轮先用它减少一个显存变量，随后可单独比较启用 KL 的分支。每条 completion 的 outcome reward 会作用于该回答的生成 token，因此极短的结构化 JSON 任务与长推理任务在长度归一化上不能不加区分地沿用同一配置。

## 20.3 准备 prompt-only 数据与 LoRA 起点

GRPO 的训练集不能把标准 SFT 的 `completion` 原样传入训练器。若模型能在 prompt 中看到答案，就不再是在 rollout 后依靠 reward 学习。`prepare_grpo_raw_action.py` 从固定 raw-action SFT export 中读取 prompt 和参考标签，写出如下字段：

```json
{
  "prompt": [
    {"role": "system", "content": "……只复现源数据动作名……"},
    {"role": "user", "content": "目标之前的历史：\n……"}
  ],
  "gold_action_name": "verify-identity",
  "sample_id": "固定的来源样本标识"
}
```

`gold_action_name` 只作为 TRL reward callback 的元数据列；`remove_unused_columns=False` 保留它供 verifier 使用，但它不会进入模型 prompt。`sample_id` 用来把同一个 prompt 下的多条 rollout 分组，计算组内 reward 方差。数据仍绑定原始 SFT manifest、lineage 和固定 ontology hash；train/dev 导出，test 不导出。

先完成第九章的 raw-action assistant-only SFT，并保留输出目录中的 `final_model/`、`run-report.json` 和 `model_lineage.json`。GRPO 从这份已训练 checkpoint 开始，再加一层 LoRA；这让两阶段任务保持同一 source-event 目标。当前 LoRA rank 为 16、alpha 为 32，属于待目标容器确认的短实验配置，不代表最优值。数据、模型和运行产物都应留在仓库外。

在目标容器中安装固定版本依赖。PyTorch 需按该容器 CUDA 版本单独安装；此 requirements 文件不替用户选择 CUDA wheel：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-grpo.txt
```

先从 SFT 导出 prompt-only 数据：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_grpo_raw_action.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --output-dir /tmp/book25-training-signals/raw-action-event-grpo-v0
```

脚本核对来源 revision、manifest、train/dev 行数、JSON schema、动作 ontology 和逐行 lineage。若字段、hash、行数或 target 不匹配，它会停止，不会猜测转换方式。产物位于 `/tmp`，包含对话文本和 reward gold，不应提交到 Git。

GRPO 样本还需适配模型上下文长度。训练脚本先用 checkpoint 自带 tokenizer 计算 prompt token 数，再从最早的完整历史轮次开始截断；若只剩一个超长轮次，则保留末尾 token。它会在 preflight 里记录删掉的历史轮次和截短的末轮数，且若仍超出预算就报错，不静默切掉 system 指令或 completion。dev 子集按 `sample_id` 的 SHA-256 稳定选择，可与第九章相同 `--eval-limit 256` 的 SFT 子集对照。

TRL v1.19.0 有一个容易让实验名实不符的默认值：`GRPOConfig.loss_type` 默认是 `dapo`，该选项按全局累积 batch 的有效 token 数聚合 loss；它不是完整 DAPO 系统配方。因此本首发分支显式设为 `loss_type="grpo"` 和 `scale_rewards="group"`；若省略 `loss_type`，应将运行准确记录为“TRL DAPO loss 配置”，不能写成原始 GRPO 对照或完整 DAPO 实操。[TRL v1.19.0 GRPO 文档](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer)说明了该版本的 loss 类型、reward callback 和 `remove_unused_columns` 行为。[固定版本配置源码](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/grpo_config.py)可核对参数默认值。

## 20.4 运行、评估与故障定位

先做 preflight。它核验依赖版本、GRPO prompt manifest、SFT checkpoint/report 关系、checkpoint hash、LoRA 训练配置、token 长度和组大小整除条件；会加载 tokenizer，但不加载模型权重或开始训练：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_grpo_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-grpo-raw-action \
  --variant grpo \
  --max-train-samples 512 \
  --eval-samples 256 \
  --max-prompt-tokens 1024 \
  --max-completion-length 64 \
  --max-new-tokens 64 \
  --num-generations 4 \
  --batch-size 1 \
  --gradient-accumulation-steps 4 \
  --max-steps 100 \
  --preflight-only
```

检查 `preflight-report.json`：train/dev 选中行数、token 截断、SFT 输入 manifest hash 和模型 tree hash 都要符合预期。单卡下 `1 × 1 × 4` 的有效 prompt batch 可被 4 个 generation 整除。若 prompt 超长，先检查 tokenizer 与角色标签；不要为了通过预检无记录地删掉关键历史。

再用同一个目录运行小规模更新：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_grpo_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-grpo-raw-action \
  --variant grpo \
  --max-train-samples 512 \
  --eval-samples 256 \
  --max-prompt-tokens 1024 \
  --max-completion-length 64 \
  --max-new-tokens 64 \
  --num-generations 4 \
  --batch-size 1 \
  --gradient-accumulation-steps 4 \
  --max-steps 100 \
  --save-steps 50
```

训练结束后脚本保存独立 LoRA adapter、版本/哈希/run report、TRL 的随机采样 dev reward metrics，以及对同一 256 条 dev prompt 做 greedy decode 的 `dev-grpo-verifier-predictions.jsonl`。后者每行只有 `sample_id` 和原始 completion，可以再独立运行第十九章的离线 verifier：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-grpo-raw-action/dev-grpo-verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev \
  --allow-subset \
  --report /tmp/book25-grpo-raw-action/dev-verifier-report.json
```

主要比较项是与同一 dev ID 子集上的 SFT exact event accuracy、macro-F1、JSON 合法率、ontology 成员率、completion 长度、训练耗时和峰值显存。GRPO trainer 的采样 reward 与 greedy dev 指标用途不同：前者观察训练时多样 rollout 的 reward，后者用于固定解码方式的 checkpoint 对照。二者都不能替代策略审核或客户体验评估。

| 观察到的现象 | 先检查 | 下一步依据 |
| --- | --- | --- |
| `frac_reward_zero_std` 或 `verifier/flat_prompt_group_rate` 很高 | 每个 prompt 的四条回答是否全对/全错；采样温度、格式失败、动作类别和截断率 | 若整组没有差异，先分析 prompt 难度和采样多样性；若需要扩难例，按项目数据合同新增来源标记与独立 held-out families |
| format valid rate 低、ontology rate 低 | JSON 重复键/额外字段、生成长度上限、动作拼写与 label 分布 | 修复 completion 合同或采样设置后，建立新 verifier 版本并重算；不加格式部分分掩盖错误 |
| train reward 上升、greedy dev accuracy 下跌 | 小类 action、上下文长度、重复对话模板、SFT→GRPO 的 token 截断差异 | 暂停晋级，按切片回放错误；比较更小学习率/步数或另一个独立采样设置 |
| reward 高但业务审核仍未通过 | 当前 reward 的参考源是什么 | 这是预期边界：source-event exact match 不是策略合规标签，不应让模型自动执行动作 |
| 训练耗时或显存超预算 | completion 数约为 prompt 组数的四倍、上下文预算、LoRA/gradient checkpointing 和设备实际可见资源 | 先记录失败配置与资源峰值；再用受控小样本、短步数或另一个 LoRA rank 做独立分支 |

若后续构造审核通过的政策 challenge set，应把它作为单独 verifier/reward 分支，与原始事件 benchmark 分开报告；不能将 policy reward 和 raw event reward 简单相加来追求更高曲线。

## 20.5 用 Dr. GRPO 做受控对照

GRPO 的标准 token loss 会按每条 completion 的实际长度做平均；长推理输出因此会受到长度相关的归一化影响。Dr. GRPO 将这个分母固定为配置中的最大 completion 长度，并关闭组内 reward 标准差缩放，以降低论文分析的长度偏差和 prompt 难度偏差。[Dr. GRPO 论文](https://arxiv.org/abs/2503.20783)提出这两个改动来修正 R1-Zero 风格训练中的优化偏差。TRL v1.19.0 中要同时设置 `loss_type="dr_grpo"` 和 `scale_rewards=False`；后者仍保留组均值中心化，但不除以组内标准差，更新幅度因此更直接受二元 reward 和 batch composition 影响。只换 loss 名称而继续用组内标准差缩放，不是这里比较的 Dr. GRPO 配置。

本项目的 reward 是二元 source-event exact match，completion 是短 JSON。长推理场景的长度问题未必会在此任务显著出现，因此这条实验首先验证实现、资源和同一 dev 行为；它不预设 Dr. GRPO 会赢。runner 的 `--variant dr_grpo` 只改变 loss/reward scaling，其他设置、SFT checkpoint、稳定选择的 train/dev ID、seed 和生成预算应与 `--variant grpo` 相同。每个分支使用独立输出目录，防止 adapter、checkpoint 和报告混写；恢复训练时 runner 还会核验原 preflight 的方法配置、数据/checkpoint hash 和样本 ID，拒绝跨 variant 续训。

先在 Dr. GRPO 专属目录做 preflight：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_grpo_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dr-grpo-raw-action \
  --variant dr_grpo \
  --max-train-samples 512 \
  --eval-samples 256 \
  --max-prompt-tokens 1024 \
  --max-completion-length 64 \
  --max-new-tokens 64 \
  --num-generations 4 \
  --batch-size 1 \
  --gradient-accumulation-steps 4 \
  --max-steps 100 \
  --preflight-only
```

核对 `preflight-report.json` 中的 `variant`、`loss_type` 和 `scale_rewards`，并与 GRPO 分支的 train/dev subset hash、数据与 SFT checkpoint hash 对齐。通过后，用同一命令和目录移除 `--preflight-only` 再训练。报告中的 `completion_length_tokens` 是固定 greedy dev 解码的长度摘要和达到 `max_new_tokens` 的比例；它不冒充训练 rollout 长度统计。对比两条分支的 verifier exact match、macro-F1、JSON/ontology 合法率、各动作切片、greedy completion 长度、训练 reward/平组率、训练耗时和显存。若差异小于运行波动或本任务长度过短，就记录为“该任务未显示明显收益”，不外推到长推理任务。

训练完成后还可用第十九章的独立 verifier 审计 Dr. GRPO 输出：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-dr-grpo-raw-action/dev-dr-grpo-verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev \
  --allow-subset \
  --report /tmp/book25-dr-grpo-raw-action/dev-verifier-report.json
```

## 20.6 用 TRL AsyncGRPO 跑 DAPO 组件分支

固定的 TRL v1.19.0 同步 runner 不能仅靠 `loss_type="dapo"` 覆盖完整 DAPO。原论文把 Clip-Higher、动态采样、token-level policy-gradient loss 和 overlong reward shaping 作为组合配方。项目因此新增独立的 TRL 1.20.0 AsyncGRPO-LoRA 分支；AsyncGRPO 在 TRL v1.18.0（2026-11-13）已成为稳定 API，v1.18.0 发布记录把零优势组过滤明确称作 DAPO 的动态采样，当前分支锁定后续的 v1.20.0。它需要单独运行的 vLLM server。这个版本选择不改动 GRPO/Dr. GRPO 的 v1.19.0 环境。[DAPO 原论文](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf)、[TRL v1.18.0 与 v1.20.0 发布说明](https://github.com/huggingface/trl/releases)和[AsyncGRPO 官方文档](https://huggingface.co/docs/trl/async_grpo_trainer)提供了配方与接口依据。

当前分支按四个组件配置：

1. **Clip-Higher**：低端裁剪 `epsilon=0.2`，高端裁剪 `epsilon_high=0.28`。这是小实验的起始值，不是按客服数据调出的最优点。
2. **动态采样**：AsyncGRPO 丢弃组内 reward 全相同的 prompt group，并从保留组继续填充训练更新。训练日志中的 `frac_zero_std_groups` 用来观察被过滤组的比例。raw-action 二元 reward 下，平组通常是全对或全错；叠加超长惩罚后，超长程度不同的失败回答可能产生差异 reward，因此过滤条件作用于所有 reward 函数相加后的总分。
3. **token-level policy loss**：设置 `score_centering=False`，使用带 Clip-Higher 的 clipped objective；AsyncGRPO 按 optimizer step 中实际参与训练的 token 总数归一化。异步 rollout 还会使用 vLLM importance-ratio mask 处理采样策略滞后/不匹配，这是 AsyncGRPO 带来的实现条件，不属于 DAPO 原论文配方本身。
4. **soft overlong reward shaping**：第二个 reward callback 读取 `completion_ids`。设最大生成长度为 $L_{max}=128$、缓冲区为 $L_{cache}=32$，在不超过 $96$ token 时惩罚为 0；超过后按

   $$r_{length}=\max\left(-1,\frac{L_{max}-L_{cache}-|y|}{L_{cache}}\right)$$

   线性下降，达到 128 token 时为 -1。这个边界是项目短 JSON 任务的配置，不照搬论文的长推理长度。

数据仍是 prompt-only，gold action 只进入可序列化的模块级 reward 函数，completion 从 tokenizer token ID 计长；不会用 format/ontology 诊断分去冒充部分正确。LoRA 使用 rank 16，先选 512 条 train、256 条 dev、4 条 rollout/prompt、100 个 optimizer steps。源事件标签只支持“复现记录动作名”的结论，不表示政策合规或业务效果。

训练侧必须安装 TRL 的 `vllm` 与 `kernels` extras：AsyncGRPO 通过 vLLM server 采样，训练进程也用 vLLM Python 客户端完成权重同步。服务是独立进程，但不是训练环境之外可以完全省略的依赖。当前锁定 `trl==1.20.0`、`vllm==0.35.0`、`aiohttp==3.13.3`；TRL v1.20.0 声明 vLLM server 兼容范围 `>=0.23.0,<0.36.0`，0.35.0 在该范围内。请在单独虚拟环境安装，避免影响原有 GRPO/Dr. GRPO 的 v1.19.0 环境。PyTorch 仍需按容器 CUDA 版本先单独安装：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dapo-async.txt
```

先核对训练侧 `python3 -m pip show vllm` 版本为 0.35.0；若 vLLM server 在另一台机器上，也在服务环境安装同一版本，并确保它能访问训练输出目录下的临时 adapter cache。TRL v1.20.0 支持的 vLLM 范围是 `>=0.23.0,<0.36.0`，v0.35.0 是本次研究日期 2026-12-10 时的候选锁定版本；安装前还要按目标 GPU、CUDA 和驱动选择/核对 wheel。AsyncGRPO 文档要求 vLLM server 与训练使用不同 GPU；同机时分别设置设备号，跨机时还需检查 NCCL 网络与共享目录。以下使用 BF16 举例；若设备不支持 BF16，server 改用 `--dtype float16`，训练命令传 `--precision fp16`。TRL 文档要求开发模式开放在线权重同步；LoRA 热更新还需启用 runtime LoRA 更新。

本项目进度记录的当前宿主机是 Tesla V100 32GB，计算能力 7.0；现行 vLLM 官方安装要求 NVIDIA GPU 计算能力至少 7.5，TRL AsyncGRPO 在 NVIDIA 上使用的 FlashAttention 3 训练 kernel 要求 Ampere（8.0）或更新架构。因此，下面的当前版本分支不能在这台 V100 主机上完整运行：训练卡需至少 Ampere，vLLM server 卡需满足所选 vLLM 版本的硬件要求，并与训练卡分开。runner preflight 会记录可见训练 GPU，并在实际训练时拒绝不兼容计算能力。目标机的 vLLM wheel、CUDA 和驱动仍需单独核对。[vLLM GPU 要求](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)、[AsyncGRPO 官方文档](https://huggingface.co/docs/trl/async_grpo_trainer)、[Transformers FlashAttention 支持表](https://huggingface.co/docs/transformers/en/nvidia_gpu)、[NVIDIA V100 计算能力表](https://developer.nvidia.com/cuda/gpus/legacy)。

```bash
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=1
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 \
  vllm serve /tmp/book25-sft-assistant-only/final_model \
  --host 0.0.0.0 --port 8000 --dtype bfloat16 --gpu-memory-utilization 0.9 \
  --weight-transfer-config '{"backend":"nccl"}' \
  --logprobs-mode processed_logprobs \
  --enable-lora --max-lora-rank 16 --max-loras 3 \
  --max-model-len 2048
```

`max-loras=3` 对应 `max_staleness=1` 时 trainer 所需的 adapter 版本缓存下限；本配置不设置多 API worker，以满足 runtime LoRA 更新限制。训练 `output_dir` 下的 `.vllm_lora/` 缓存必须由 vLLM server 读取；远端 server 需要共享文件系统。若训练和 vLLM 共用一张卡，两个进程会各自保留模型，显存预算可能不够；优先在不同 GPU 上分配训练/推理，或先根据设备显存下调并验证 vLLM 的 KV cache 空间。AsyncGRPO 不提供 colocate 模式。

先在目标环境完成数据、checkpoint、tokenizer、依赖与长度预检：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dapo_async_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dapo-async-raw-action \
  --vllm-server-url http://localhost:8000 \
  --max-train-samples 512 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 128 \
  --overlong-buffer 32 --max-new-tokens 128 \
  --num-generations 4 --token-budget 1536 \
  --max-concurrent-rollouts 16 --max-staleness 1 \
  --max-steps 100 --precision bf16 --preflight-only
```

核对 preflight report 的 train/dev sample ID hash、SFT checkpoint hash、`epsilon_high`、超长惩罚阈值和 server URL；确认 vLLM 使用相同 checkpoint、dtype、可访问的 `trainer/` 输出目录且权重同步健康后，使用相同参数去掉 `--preflight-only` 再启动训练。若单卡显存或 runtime LoRA 不兼容，先记录失败配置、server 日志和峰值资源，再根据真实问题改成双卡或调整预算，不要把未跑通写成方法效果。

脚本保存 adapter/checkpoint、trainer log history、`frac_zero_std_groups`、训练耗时、训练进程峰值显存和固定 greedy dev predictions。将 dev predictions 交给第十九章 verifier 独立复核，再对照同 ID 的 SFT、GRPO 和 Dr. GRPO 结果。注意本任务输出是短 JSON 分类；这条实验能验证四组件接线、reward、动态过滤、server 权重同步和评估闭环，不能单凭它判断 DAPO 对长 CoT 的收益。TRL AsyncGRPO 还采用异步 vLLM 实现和对应的重要性比率处理，因此不声称复现原论文使用的 verl 系统。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-dapo-async-raw-action/dev-dapo-async-verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev --allow-subset \
  --report /tmp/book25-dapo-async-raw-action/dev-verifier-report.json
```

## 20.7 用 GSPO 把重要性比率改到整条回答

GRPO 的 verifier 给整条回答一个结果分数，但标准 GRPO 为每个生成 token 分别计算当前策略与采样策略的概率比。GSPO 针对这个单位不一致提出序列级重要性比率：一条回答只得到一个 ratio，并由这一个值决定整条回答是否进入裁剪区间。这样优化权重的单位与 reward 的单位一致。论文还将该设计用于缓解长序列上逐 token 比率波动，以及 MoE 更新时专家路由变化造成的训练不稳定；这些是论文的大模型实验结论，不是当前客服任务已经验证的效果。[GSPO 原文](https://arxiv.org/abs/2507.18071)

对同一个 prompt 的第 $i$ 个 completion，设生成 token 数为 $|y_i|$。先逐 token 计算当前模型相对旧策略的 log-probability 差，再对有效 completion token 求平均，最后取指数：

$$
s_i(\theta)=\exp\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\left[\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})-\log\pi_{\theta_{old}}(y_{i,t}\mid x,y_{i,<t})\right]\right)
$$

平均 log ratio 等价于 token 概率比的几何平均。它不会把几十个 token 的微小比率直接相乘成极大或极小的序列概率比，同时仍保留“整条回答在新旧策略下相对变化了多少”的信号。之后，GSPO 在 prompt 的回答组内计算相对优势，并用一个序列 ratio 与这一回答共享的优势形成裁剪目标：

$$
J_{GSPO}(\theta)=\mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\min\left(s_i(\theta)\hat A_i,\;\mathrm{clip}(s_i(\theta),1-\epsilon_{low},1+\epsilon_{high})\hat A_i\right)\right]
$$

沿一次训练更新看它的变化：

1. 旧策略对同一 prompt 采样 $G=4$ 条回答，训练引擎保存这些 completion token 的 log probability；输入历史和 reward 标签仍按前文合同隔离。
2. Verifier 给每条回答算二元 source-event reward，同组 reward 通过均值和标准差形成相对优势。TRL 的组标准化实现给标准差加 $10^{-4}$，并记录 `frac_reward_zero_std`；整组 reward 全相同就没有有效的相对学习信号。
3. 更新阶段对每条回答的有效生成 token 计算当前/旧策略 log-probability 差，先按 completion mask 过滤，再沿 token 维度求平均并取指数。prompt token、padding 和回答外的 token 不参与这个平均。
4. 把序列 ratio 复制到该回答的 token 位置，与共同的优势和左右裁剪边界计算 surrogate loss；`grpo` loss 对每条回答的 token 项做长度平均，再在回答间取均值。更新后重新生成下一批 rollout。

还要确保实验里确实出现“旧策略样本由新策略更新”的情况。TRL v1.20.0 的 `num_iterations` 默认值是 1；同步采样时，样本只用于一次更新，ratio 起点为 1，当前策略和生成策略几乎重合，GRPO 与 GSPO 的 ratio 差异不容易体现在结果上。对照脚本把 `num_iterations=4` 固定为同一批 rollout 的四次更新，并令 `steps_per_generation=gradient_accumulation_steps=4`；两种算法的 optimizer step 数、每个 prompt 的 group size 和总训练预算仍保持一致。TRL v1.20.0 会缓存生成批次并复用，同时在需要时保存旧策略 token log-probability，使后续更新能计算真实的策略漂移。[固定版配置说明](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py)和[trainer 的 batch reuse / old log-probability 逻辑](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)支持这项设置。这个参数也增大同一批样本的 off-policy 程度，因此要检查训练日志里的 `clip_ratio/low_mean`、`clip_ratio/high_mean`、`clip_ratio/region_mean` 和 loss；若四次更新出现过早大面积裁剪或退化，再用独立配置降低迭代次数。同步 runner 不会产出完整的 importance-ratio 分布统计；该类采样比率指标在 TRL 中受 vLLM importance-sampling correction 路径控制，而本分支没有启用它。

只设置 `importance_sampling_level="sequence"` 还不够。TRL v1.20.0 的 `dapo`、`bnpo`、`dr_grpo` 和 `cispo` 分支会把 token 贡献相加，配上序列 ratio 后会让长 completion 获得更大的总权重。若目标是对应 GSPO 论文的序列级目标，要同时设置 `loss_type="grpo"`，并显式记录这组参数。[固定版配置源码](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py)和[固定版损失实现](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)给出了序列 ratio 的形状、loss 聚合以及其他 loss 的提示。

论文中 GSPO 的左、右裁剪范围分别为 $3\times10^{-4}$ 和 $4\times10^{-4}$；同一论文使用 $0.2$ 和 $0.27$ 作为调优后的 GRPO 对照。ratio 已改成长度归一化后的序列几何平均，因此不能把 DAPO 的 $0.2/0.28$ 通用起始值照抄给 GSPO。项目分支将这两组边界写入配置和运行报告，并在同一个 TRL 1.20.0 环境中提供 GRPO/GSPO 两种 importance-sampling level，确保 package 版本、SFT 起点、reward、prompt ID、LoRA、seed 与 greedy dev 解码一致；两个方法使用独立输出目录。

本项目还要留意奖励信息量：二元 exact-match reward 下，同一 prompt 的四条回答可能全部对或全部错。TRL v1.20.0 会把这类组的中心化优势置为零并记录其比例，不会自动像 DAPO 动态采样那样丢弃并补充该组。因此 GRPO 与 GSPO 对照不叠加 DAPO 过滤；先观察 `frac_reward_zero_std` 和 reward 分布。如果平组率过高，应该先检查任务难度、生成多样性和 verifier，而不是把训练步数继续加大。

### 在同一版本下准备 GRPO / GSPO 对照

TRL 与 CUDA 依赖隔离在本分支的 requirements 文件中；环境要求 Python 3.11 或更新版本，PyTorch 至少 2.6，并需按目标容器的 CUDA 单独安装：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-gspo.txt
```

下面两个配置必须从同一 raw-action SFT checkpoint、同一 prompt-only 数据版本开始。以下命令要在同一个 Bash shell 中执行，以便复用 `COMMON_ARGS`。先分别做 preflight；检查两份报告的 train/dev sample ID hash、数据 manifest hash、SFT checkpoint hash、样本截断和 batch 组整除条件一致，只应在 `variant`、`importance_sampling_level`、GSPO 专属裁剪范围上看到预期差异：

```bash
COMMON_ARGS=(
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json
  --max-train-samples 512 --eval-samples 256
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64
  --num-generations 4 --num-iterations 4 --batch-size 1 --gradient-accumulation-steps 4
  --max-steps 100 --save-steps 50 --seed 42
)

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_gspo_compare_raw_action.py \
  "${COMMON_ARGS[@]}" --variant grpo --run-dir /tmp/book25-grpo-trl120-matched \
  --preflight-only

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_gspo_compare_raw_action.py \
  "${COMMON_ARGS[@]}" --variant gspo --run-dir /tmp/book25-gspo-raw-action \
  --preflight-only
```

确认预检身份和样本 hash 一致后，在单卡上先后运行两条分支。以下仍使用同一组参数，只移除 `--preflight-only`：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_gspo_compare_raw_action.py \
  "${COMMON_ARGS[@]}" --variant grpo --run-dir /tmp/book25-grpo-trl120-matched

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_gspo_compare_raw_action.py \
  "${COMMON_ARGS[@]}" --variant gspo --run-dir /tmp/book25-gspo-raw-action
```

脚本报告会固化重要源码 hash、依赖版本、train/dev sample ID hash、方法配置、trainer log、reward 平组率、训练耗时、显存峰值和 greedy dev 预测。把 `/tmp/book25-gspo-raw-action/dev-gspo-verifier-predictions.jsonl` 与对应 GRPO 文件分别送入第十九章 verifier，再对齐同一 dev ID 的 exact event accuracy、macro-F1、JSON/ontology 通过率、各动作切片、长度分布和资源消耗。采样 reward 表示 rollout 行为，greedy dev 则用于固定解码的 checkpoint 比较；不能拿其中一个替代另一个。

这里的 completion 是短 JSON，因此短实验主要验证序列 ratio 的实现、超窄裁剪设置、零方差组、资源成本和同任务行为差异。它并没有复现长推理或 MoE 训练，也不足以检验 GSPO 论文最主要的长度/路由稳定性主张。如果两种方法差异很小，应如实记录“当前短 JSON 任务没有显示明显收益”。若后续需要让长度相关问题成为可观察攻关点，再依项目样本合同另建多步、可程序验收的合成客服挑战集；需要分开记录来源、审核状态和 family 切分，不能把合成 reward 混入 ABCD source-event reward，更不能把未审核的政策规则当作业务正确标签。

## 20.8 DCPO：同一个 prompt 的历史奖励如何改变策略更新

GRPO 有两个容易在真实跑批时遇到的限制。第一，同一个 prompt 采样出的回答如果全都得 0 或全都得 1，组内标准化奖励会变成零，当前组没有相对学习信号。第二，每个 token 都用相同固定裁剪范围时，旧策略原本几乎不可能生成的 token 与高概率 token 被同样限制。DCPO 把三处改动放到一起处理：跨轮次同 prompt 奖励平滑（SAS）、逐 token 的概率自适应裁剪（DAC）和 response 内 token 平均后跨 response 求和的 OTM loss。[DCPO 论文](https://arxiv.org/html/2509.02333v2)将它用于 RLVR；论文里的数学推理结果不代表当前客服任务会有相同提升。

项目采用第十九章的 prompt-only source-event 数据与严格 verifier。reward 仍只是复现 ABCD 固定版本记录的动作名；DCPO 并没有因此学会业务上该不该执行某个动作。当前实现是单卡 PyTorch + LoRA 的小规模适配，借用作者论文的机制，不是作者基于 Verl/Ray 的分布式代码复现。作者仓库当前 README 描述的默认运行入口是多 GPU；论文实验使用 32 张 H20、每个 prompt 16 个回答，prompt/response 最大长度为 1024/3072。我们的单卡设置只验证代码路径和任务行为，不能横向比较论文性能。[作者公开实现](https://github.com/lime-RL/DCPO)

### 20.8.1 SAS：同一问题的奖励历史作为第二个参照

对某个 prompt 第 $i$ 次采样的 $G$ 条回答，先算当前组的均值与标准差，再算该 prompt 历次回答累计分布的均值与标准差。当前组标准化优势记作 $\hat A_{new}$，累计分布标准化优势记作 $\hat A_{total}$。DCPO 把它们按访问次数组成两种平滑优势，再选择绝对值更小的那个：

```math
\begin{aligned}
\hat{SA}_{new,j}^{i}&=\frac{i-1}{i}\hat A_{new,j}^{i}+\frac{1}{i}\hat A_{total,j}^{i}\\
\hat{SA}_{total,j}^{i}&=\frac{1}{i}\hat A_{new,j}^{i}+\frac{i-1}{i}\hat A_{total,j}^{i}\\
\hat A_{j}^{i}&=\arg\min_{a\in\{\hat{SA}_{new,j}^{i},\hat{SA}_{total,j}^{i}\}}|a|
\end{aligned}
```

这不是把不同 prompt 的 reward 混成一个全局 baseline；一个复杂工单和一个简单工单的成功率本就可能不同。历史以稳定 `sample_id` 为键。假设第一次某 prompt 的奖励为 `[1, 0, 0, 1]`，下一次恰好四个回答都得 0：只用当前组时第二次的优势全是 0；SAS 会把第二组放进这个 prompt 自己的累计分布，形成较小但可能非零的优势信号。若历史和当前组都没有变化、累计标准差仍为 0，优势仍是 0；SAS 不会凭空创造正确答案或训练信号。

工程上必须跨 checkpoint 保存每个 prompt 的 `times / mean / std`。否则一旦断点恢复，前面采样过的奖励消失，后续优势就会变成另一套算法。样本数也要够：本 runner 每次取一个 prompt 的 $G$ 个回答，默认训练子集 64 条、运行 100 个 rollout group；若要明显观察同一 prompt 的跨轮次统计，可把子集缩到 16 条并运行 64 个 group，让每条 prompt 在多轮中反复出现。过往奖励来自较旧策略，策略分布变化很大时可能变得陈旧；所以记录每个 prompt 的访问次数、当前组奖励与累计均值/方差，不能只看 RUR 一个比例。

标准差口径有一个实现核对点：论文附录 A.7 公式写总体标准差，作者公开 `core_algos.py` 的 `torch.std` 调用使用 PyTorch 默认样本标准差。两者会缩放优势幅度。脚本提供 `--sas-standard-deviation sample|population`；默认 `sample` 是为了对齐查阅到的公开 core 实现，`population` 对齐论文公式。比较方法时要把该字段与脚本/运行报告一起存档。[论文附录 A.7](https://arxiv.org/html/2509.02333v2)；[作者公开 core 代码](https://raw.githubusercontent.com/lime-RL/DCPO/main/verl/trainer/ppo/core_algos.py)

### 20.8.2 DAC：罕见 token 使用更宽的 ratio 范围

对第 $t$ 个生成 token，设旧策略实际采样它的概率为 $q_t$，当前策略相对旧策略的概率比为 $r_t=p_t/q_t$。固定裁剪给所有 token 同一个上下界；DAC 根据 $q_t$ 动态计算边界：

```math
\ell_t=0.5+0.5\sqrt{\max(1-4\epsilon_{low}/q_t,0)},\qquad
u_t=0.5+0.5\sqrt{1+4\epsilon_{high}/q_t}
```

论文配置取 $\epsilon_{low}=0.16$、$\epsilon_{high}=0.20$，并把正负优势下的 ratio 最大值限为 10。用两个 token 概率看区别：若 $q=0.05$，界限约为 `[0.50, 2.56]`；若 $q=0.90$，约为 `[0.77, 1.19]`。低概率 token 得到更宽的上行空间，较高概率 token 的空间更窄。优势符号决定 clipped surrogate 的哪一侧真正截断梯度；负优势遇到极大 ratio 时还要看 dual-clip cap，不能只画上下界就认为每个 token 都会按区间外立即变零梯度。

训练代码在旧策略 rollout 时逐 token 保存 log probability，再以 `q=exp(old_logp)` 得到概率。为保证保存的概率对应采样分布，首发 runner 固定 temperature 1、top-p 1，并且不启用其它 logits warper。若后续改变采样温度、top-k、拒绝采样或异步推理，必须先处理 rollout probability 和训练 ratio 的分布不一致问题，不能只把生成命令的温度改掉。

作者论文的动态界限配置是 `(0.16, 0.20)`；公开 GitHub `main` 的 `run_dcpo.sh` 当前可见 `CLIP_RATIO_HIGH=0.28`。由于查询到的 README/core/shell 没有被绑定到固定 commit，该差异不能默默忽略。本项目用论文附录的 `(0.16, 0.20)`，并把分支标作“论文参数的自编工程适配”，不是作者仓库复现。若后续需要准确复现公开仓库，先固定 Git SHA，再追踪最终生效的配置。[论文训练设置](https://arxiv.org/html/2509.02333v2)；[作者动态 run script](https://raw.githubusercontent.com/lime-RL/DCPO/main/recipe/dcpo/run_dcpo.sh)

### 20.8.3 OTM：每条回答先平均，再把回答贡献相加

对每个回答内部的有效 completion token 计算 clipped policy objective，按该回答 token 数取平均，然后对回答求和：

```math
\mathcal{J}_{OTM}(\theta)=\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left(r_{i,t}(\theta)\hat A_i,\operatorname{clip}(r_{i,t}(\theta),\ell_{i,t},u_{i,t})\hat A_i\right)
```

对每个回答做 token mean，避免长回答因为 token 更多而自动拿到更大的总权重；跨回答相加，则保留同一组各回答优势的相对尺度。它与常见 GRPO 对回答再除以 $G$ 不同，梯度总量会随生成回答数和有信号回答数变化。因此不要复制既有 GRPO 的学习率就预期相同更新幅度：要同时记录 OTM loss、优势尺度、梯度裁剪、有效 response 数和训练步数。

DCPO 论文像 DAPO 一样不在该目标里加入 reference KL。项目 runner 因而不加载第二份参考模型，减少一项显存和计算负担；这不等于 KL 在所有任务都无用，也不代表安全约束已经解决。相应风险通过独立固定 dev、错误切片与后续人工审核发现，而不是把 source-event reward 扩写成策略正确。

### 20.8.4 RUR 和 TCR：响应层信号与 token 裁剪不能混看

论文定义 RUR 为非零 advantage 的生成回答数除以生成回答总数。它表示回答获得了非零优势，不表示回答准确，也不保证它有非零梯度：动态裁剪还可能让这条回答里的部分或全部 token 落到不更新区域。因此本项目报告 `rur_nonzero_advantage`，并另报 directional clipping、dual clipping 和 `tcr_any_clipping`。

论文的 TCR 是每个 microbatch 内被裁剪 token 占比，再对 microbatch 求平均。当前 runner 一次处理一个 prompt group，并把该组作为 microbatch；正优势越过动态上界、负优势低于动态下界及负优势超过 ratio cap 都算进入裁剪分支。由于训练架构和聚合口径不同，项目 TCR 用于比较同一 runner 的训练阶段和配置，不能直接拿来声称复现论文图表。论文定义见[原文 5.2–5.3 节](https://arxiv.org/html/2509.02333v2)。

### 20.8.5 安装、预检和训练 DCPO-LoRA

该 runner 复用本章已校验的数据、SFT lineage、严格 verifier 和 dev 解码 helper；DCPO 的 advantage、clip 和 OTM loss 在独立脚本内显式实现。依赖与普通 GRPO 环境分开安装；PyTorch 必须按目标机器的 CUDA 版本单独安装：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dcpo.txt
```

先做不加载模型权重、不训练的 preflight：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dcpo_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dcpo-raw-action \
  --max-train-samples 16 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
  --num-generations 4 --update-epochs 4 \
  --max-steps 64 --save-steps 16 --warmup-steps 8 \
  --sas-standard-deviation sample --preflight-only
```

检查 `preflight-report.json` 的数据/SFT/ontology hash、稳定 train/dev ID hash、token 截断、依赖版本、统计口径和配置。它会加载 tokenizer 与模型配置，但不会加载模型权重或调用 GPU。然后在目标容器选择一张卡运行相同配置，去掉 `--preflight-only`：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dcpo_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dcpo-raw-action \
  --max-train-samples 16 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
  --num-generations 4 --update-epochs 4 \
  --max-steps 64 --save-steps 16 --warmup-steps 8 \
  --sas-standard-deviation sample
```

每个 rollout group 对一个 prompt 采样四个答案；4 个 update epochs 复用这组 completion 和旧策略 log probability，使第一轮 ratio 从 1 开始，后续轮次能观察策略更新后的 ratio 与动态裁剪。训练时关闭 LoRA 与模型 dropout，仍让主模型处于训练态以启用 gradient checkpointing；配置文件会记录被置零的基础 dropout 字段，保持 rollout 与 update 概率尽量对齐。64 个 rollout groups 最多对应 256 个 optimizer updates；遇到全零优势组时脚本跳过 optimizer step，仍将该轮和历史 SAS 状态写入日志。`rollout-events.jsonl` 逐条保存训练 completion、reward、advantage、长度和 verifier reason codes，便于回放奖励异常。检查采样 reward、group 平组率、RUR、每轮 OTM loss、ratio 范围、TCR、SAS 累计状态、optimizer step 数、显存、耗时及失败报告。默认小训练子集让同一 prompt 多次回访，便于观察跨轮次统计；结论不能解释成 16 条提示词上的泛化效果。

断点保存 `adapter/`、optimizer/scheduler/scaler、Python/NumPy/Torch RNG、prompt 顺序游标、SAS per-prompt 累计状态和训练日志。恢复时必须保留原 `--run-dir`、preflight 和全部训练参数，只把 `--resume-from-checkpoint` 指向同一目录下的 checkpoint，例如：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dcpo_raw_action.py \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dcpo-raw-action \
  --max-train-samples 16 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
  --num-generations 4 --update-epochs 4 \
  --max-steps 64 --save-steps 16 --warmup-steps 8 \
  --sas-standard-deviation sample \
  --resume-from-checkpoint /tmp/book25-dcpo-raw-action/checkpoints/step-000032
```

最终 `run-report.json` 与 `dev-dcpo-verifier-predictions.jsonl` 可对照同 train/dev hash 的 GRPO/GSPO 报告。为匹配总预算，可将 DCPO 设为 64 groups × 4 update epochs；TRL 同步 GRPO/GSPO 设置 4 次 rollout reuse 与 256 个 optimizer steps，使其也约有 64 组 rollout。比较时保持同一 SFT 起点、prompt ID、reward、LoRA、seed、采样参数和评估切分；DCPO OTM 的 loss 总量不同，学习率/梯度裁剪仍需作为方法配置记录，不能因数字相同就称完全等价对照。离线复核 dev 预测：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-dcpo-raw-action/dev-dcpo-verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev --allow-subset \
  --report /tmp/book25-dcpo-raw-action/dev-verifier-report.json
```

### 20.8.6 用项目结果判断 DCPO 是否值得晋级

先确认 group reward 是否经常平坦、当前组和累计统计是否按 stable ID 更新、非零优势回答比例是否确实上升；再看 token ratio/TCR 是否按预期变化，以及 dev exact-event accuracy、JSON/ontology、各动作切片与 SFT/GRPO/GSPO 是否回归。若 RUR 上升但 TCR 很高，回答虽有优势，token 仍可能被裁剪；若 TCR 很低但 dev 变差，低裁剪比例不是质量收益。若本任务短 JSON 让 TCR 差异很小，或者 16 条小训练集使指标方差过高，应保留这是任务适配的限制，先据真实问题决定是否扩充经过审核的多步挑战样本或另开隔离实验。

## 20.9 DHPO：把 token 细节和整条回答变化混在一个更新里

GRPO 的 ratio 逐 token 计算，保留局部差异；GSPO 把一条回答的 log-ratio 求长度归一化均值，再把同一个 sequence ratio 用于该回答的 token。项目 reward 是每条 completion 一个 0/1 分数，所以需要比较两种粒度各自给出的更新信号。DHPO（Dynamic Hybrid Policy Optimization）将它们按 token 混合，并在混合前分别裁剪。作者公开实现提供固定 50/50 的 `dhpo_avg`，以及按 token entropy 变化的 `dhpo_entropy`；论文把 entropy 当作权重信号，并指出较高不确定性时更偏 token ratio。[DHPO 论文](https://aclanthology.org/2026.findings-acl.1883/)；[作者核心实现](https://github.com/XMUDeepLIT/DHPO/blob/main/verl/trainer/ppo/core_algos.py)

对 response $i$ 的 token $t$，令 $r_{it}$ 是 token importance ratio，$s_{it}$ 是 GSPO 风格的长度归一化 sequence ratio，$w_{it}$ 是混合权重：

```math
r_{it}=\exp(\log\pi_\theta(y_{it})-\log\pi_{old}(y_{it})),\qquad
s_{it}=\exp\left(\frac{1}{|y_i|}\sum_t[\log\pi_\theta(y_{it})-\log\pi_{old}(y_{it})]\right)
```

在实现中，$s_{it}$ 的数值对同一条回复的 token 相同；straight-through 写法让该 sequence 级数值仍沿每个 token 当前 log-probability 的路径传播梯度。然后计算混合权重：

```math
m_{it}=w_{it}r_{it}+(1-w_{it})s_{it}
```

项目代码对 `dhpo_avg` 设 $w_{it}=0.5$。`dhpo_entropy` 先在每条 completion 内对当前策略 token entropy 做 min-max 归一化，再计算 $w_{it}=\sigma(\tilde H_{it}-0.5)$，并对该权重 stop-gradient。若某一 token 的 entropy 在本条回复里处于归一化低端，权重大约为 $\sigma(-0.5)=0.38$；在高端约为 $\sigma(0.5)=0.62$，因此它改变的是 token/sequence 两支的相对占比，不是 reward 或优势。

DHPO 的重点在“先分别 clip，再混合”：

```math
\tilde m_{it}=w_{it}\operatorname{clip}(r_{it},0.8,1.28)+(1-w_{it})\operatorname{clip}(s_{it},0.8,1.28)
```

论文附录 D 给 token 与 sequence 两个分支各自设置 `epsilon_low=0.2, epsilon_high=0.28`；它们的数值相同，但仍是两套独立信任区间。不能将 GAPO/GSPO 数学实验使用的 `0.003/0.005` 搬来当作 DHPO sequence clip。DHPO 使用 group reward 的均值/样本标准差形成优势，与本项目 GAPO/GSPO 对照的“不除标准差”口径不同；比较结果时必须保留这个算法差异。[DHPO 论文附录 D](https://arxiv.org/html/2601.05607)

### 20.9.1 DHPO-A 固定平均混合

固定权重 $w_{it}=0.5$，即每个 completion token 的更新同时接收 token ratio 与 sequence ratio 的等权贡献。项目从第九章 raw-action assistant-only SFT checkpoint 开始，使用相同的 prompt-only 数据与 verifier，在一张可见 CUDA GPU 上做 PyTorch + LoRA 小规模适配。新增的 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_dhpo_gapo_raw_action.py` 不是作者的 Verl 分布式实现；它把固定混合和 entropy 混合实现为独立方法配置。DHPO 两个 ratio 分支分别使用论文给出的 (0.2, 0.28) clipping 区间，训练不添加 reference KL。

脚本按每个分支的独立 run directory 绑定代码、依赖、数据、SFT、ontology hash、稳定 train/dev ID、rollout completion、reward/advantage、ratio/clip 诊断、greedy dev 和资源信息。PyTorch 需按目标容器 CUDA 单独安装，其他依赖使用新锁文件：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dhpo-gapo.txt
```

先以 DHPO-A 为基线，用固定数据和 SFT 产物做 preflight。它会核对文件并加载 tokenizer/config，但不加载模型权重或训练：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dhpo_gapo_raw_action.py \
  --method dhpo_avg \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dhpo-gapo/dhpo-avg \
  --max-train-samples 16 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
  --num-generations 4 --update-epochs 4 \
  --max-steps 64 --save-steps 16 --warmup-steps 8 --preflight-only
```

确认报告里的 tokenizer 截断、样本 ID hash、依赖版本和方法配置后，在一张可见 GPU 上运行相同命令并去掉 `--preflight-only`。

### 20.9.2 DHPO-E 熵指导混合

DHPO-E 只把固定权重换成由当前策略 token entropy 导出的权重：本项目在每条 completion 内做 min-max 归一化，再用 $\sigma(\tilde H_{it}-0.5)$ 计算 $w_{it}$，并对权重停止梯度。论文定义的熵需要遍历词表上的 token 分布；本项目实现从当前 response logits 计算精确熵，按每 8 个 token 位置分块、在 no-grad 下累积，避免把熵计算图留在反向路径。相对 DHPO-A，这多了全词表归约与临时 logits 处理；分块控制中间张量大小，但实际时间和显存代价仍待目标容器测量。

这是论文方法到本项目的一个实现选择，不能把本地分块参数说成算法规定。另一个任务边界来自逐 completion min-max：短 JSON 内若各 token entropy 相同，分母会被 epsilon 下限保护，归一化值全部为 0，权重落在 $\sigma(-0.5)\approx0.38$，而不是恢复到固定平均的 0.5。样本很短或熵差异很小时，权重主要反映该回答内部的相对位置，未必能表示不同回答间的绝对不确定性；应同时检查 entropy weight 分布和回答长度，不能预设 DHPO-E 更好。

复用 20.9.1 的输入、预算、SFT 起点与命令参数，只将方法和目录换成 DHPO-E。完成同样的 preflight 后，再以相同参数移除 `--preflight-only` 运行训练：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dhpo_gapo_raw_action.py \
  --method dhpo_entropy \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-dhpo-gapo/dhpo-entropy \
  --max-train-samples 16 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
  --num-generations 4 --update-epochs 4 \
  --max-steps 64 --save-steps 16 --warmup-steps 8 --preflight-only
```

### 20.9.3 匹配起点比较与长轨迹外推边界

两个 DHPO 分支各自运行 preflight 和训练，使用独立目录：

| 方法 | 运行目录 | 两个 DHPO 分支之间改变什么 |
| --- | --- | --- |
| `dhpo_avg` | `/tmp/book25-dhpo-gapo/dhpo-avg` | 固定 50/50 ratio 混合 |
| `dhpo_entropy` | `/tmp/book25-dhpo-gapo/dhpo-entropy` | 由当前策略 entropy 决定每 token 的混合权重 |

两支固定相同的 SFT checkpoint、prompt IDs、rollout 数、seed、学习率、LoRA、更新次数、采样参数和 verifier，唯一方法差异是 $w$ 的定义。除同一 dev 的 JSON/ontology/source-event verifier 外，比较 reward 平组、loss/clip、token 与 sequence ratio、entropy weight、completion 长度、峰值显存和耗时；`run-report.json` 保存汇总，`rollout-events.jsonl` 用于逐条回放 completion、reward、advantage 和 verifier reason code。若 DHPO-E 的额外熵计算使成本显著增加但 dev 行为没有可复测改善，可以淘汰该分支，不需要让其进入后续方法。

当前任务是短 JSON，只能检查本项目中的接线、局部行为和资源代价，难以复核论文关于长数学推理中 entropy、长度和探索的结论；论文也在不同模型与数学任务上评估，不能将论文结果外推为客服业务收益。代码执行成功不等于效果占优。只有目标容器日志显示现有回答的 entropy/长度范围不足以形成可辨别对照时，才根据受控样本合同设计合成挑战，不预先伪造业务标签。

## 20.10 GAPO：给组里少见的正确回答更多上裁剪空间

这里的 GAPO 指 **Group Adaptive Clipping Policy Optimization**。论文指出，固定上裁剪边界可能过早压制困难 prompt 中稀有的正确 rollout；它保留 GRPO/GSPO 的 reward 与 surrogate，只按同一 prompt 组中正确 rollout 数 $c$ 调整每条正确 rollout 的 upper clip。若组大小为 $k$，正确 completion 使用：

```math
\epsilon_{hi}(c)=\epsilon_{lo}+(\epsilon_{hi}^{max}-\epsilon_{lo})\frac{k-c}{k-1}
```

错误 completion 使用固定 $\epsilon_{lo}$。项目选择论文数学实验的一组 GSPO 尺度作为起始值：$\epsilon_{lo}=0.003$、$\epsilon_{hi}^{max}=0.005$。当 $k=4$ 时，正确回答数量 $c=1,2,3,4$ 对应的正确回答上裁剪宽度依次约为 `0.0050, 0.0043, 0.0037, 0.0030`，错误回答始终为 `0.0030`。这只调节重要性比率的裁剪门，不会创造新的正确回答，也不改变 verifier 奖励。[GAPO 论文](https://aclanthology.org/2026.emnlp-main.1882/)；[作者裁剪代码](https://github.com/Sheng-J/GAPO/blob/main/gapo/clip.py)和[loss 实现](https://github.com/Sheng-J/GAPO/blob/main/gapo/loss.py)

本脚本的 `gapo` 与 `gspo_fixed` 共用 GSPO length-normalized sequence ratio、同一 clip lower bound、无标准差 group-centered binary advantage、SFT 起点和评估；二者唯一的目标函数差别是 GAPO 对每条回答设置的 upper clip。以 4 个 rollout 为一组，`c=0` 时所有奖励相同，优势全为零；`c=4` 时也是全组无相对优势。GAPO 不会修复这种平组，故报告仍需观察 `flat_reward_group` 和实际 optimizer step 数。若目标容器显示大多数组平组或几乎没有 rollout 成为正确答案，再根据错误回放判断是否需要经审核、独立切分的挑战样本；不能预先杜撰策略标签来制造“成功率”。

### 20.10.1 避免把三种 GAPO 缩写方法混成一套算法

Group Adaptive Policy Optimization 用每个 prompt 的高信噪奖励区间中位数替换组均值来计算优势；Group-Aware Policy Optimization 从整组输出的多样性和覆盖属性构造组级奖励。它们既不同于彼此，也不同于本节已经交付 runner 的 Group Adaptive Clipping Policy Optimization。DCPO 也有两种独立方法：本章 20.8 的 Dynamic Clipping Policy Optimization 与工作章纲暂列 20.11 的 Distribution-Centric Policy Optimization。方法名、机制和代码入口都必须写全，不能让缩写复用掩盖实现范围。[Group Adaptive Policy Optimization 论文](https://aclanthology.org/2026.findings-acl.875/)；[Group-Aware Policy Optimization 论文](https://aclanthology.org/2025.emnlp-main.1649/)；[Distribution-Centric Policy Optimization 论文](https://arxiv.org/abs/2601.12730)

后两种 GAPO 已列为本章独立实操路线：优势去噪分支用隔离的合成奖励扰动检验抗噪表现，并在干净标签上评估；组感知分支先建立经审核的多种有效回答，再比较有效覆盖和错误多样性。当前二元 source-event verifier 与单一 canonical action 不能直接证明这两种方法有任务收益。两条路线已有项目内 runner 或候选审核/导出流程，但尚无获批的 Group-Aware 数据、目标容器训练或评估结果；对应工作位置暂列为 20.12 和 20.13，后续可移动、拆并或增章。

### 20.10.2 按同一组 rollout 比较 fixed GSPO 和 GAPO

先复制 20.9.1 的 preflight 命令运行固定 GSPO 对照，再复制该命令切换至 GAPO；两条分支只替换方法与独立目录：

| 方法 | 运行目录 | 作用 |
| --- | --- | --- |
| `gspo_fixed` | `/tmp/book25-dhpo-gapo/gspo-fixed` | GAPO 的 fixed-GSPO 对照 |
| `gapo` | `/tmp/book25-dhpo-gapo/gapo` | 按组正确回答数动态调整序列上裁剪 |

确认各自的 preflight 后，运行相同命令并去掉 `--preflight-only`；两个 run directory 不可复用。`gapo` 的 `rollout-events.jsonl` 会记录每个回答的组内正确数和 `gapo_eps_hi`。检查不同 $c$ 下阈值是否按公式变化，并同时看 verifier reason codes、reward 方差、active clip、更新步数、dev JSON/schema/ontology 与 source-event 指标。即使 source-event dev 上升，也只支持“这次固定任务提高了 benchmark 记录复现”，不支持业务策略正确性。

### 20.10.3 方法证据与项目边界

GAPO 论文的主要实验是数学和代码任务，模型、组大小、reward 稀疏度和裁剪尺度与这里的 Qwen2.5-3B-Instruct 客服短 JSON 任务不相同。`0.003/0.005` 是据论文 Qwen2.5-Math-1.5B 配置选取的可核验起点，不是本任务调优后的结果。作者代码支持 linear、harmonic、exact 等 schedule；本脚本只实现论文线性 Eq. 11，并使用 GSPO 序列比率。它是透明标注的单卡公式适配，不是官方 8×H200/Verl 配方复现。只有用户回传 preflight、训练/失败报告、dev report、日志、显存和耗时后，才能继续判断方法是否有可复测收益，以及是否需另开挑战数据分支。

DHPO、Group Adaptive Clipping GAPO、Distribution-Centric DCPO、稳健优势估计 GAPO 与 Group-Aware GAPO 的代码、依赖和命令目前都是静态交付；没有安装依赖、执行 preflight、加载模型权重、调用 GPU、训练或评估。Group-Aware 已从工作章纲扩展为候选合同、审核/导出脚本和 TRL LoRA runner，但候选仍待人工审核。这里的 20.9–20.13 是当前工程问题下的工作分组；后续目标机器结果、样本审核或新的方法覆盖证据可以继续拆分、合并、移位或增加章节，不由当前总纲和目录锁定。

## 20.11 Distribution-Centric Policy Optimization：沿目标分布做熵调节

本节的 DCPO 指 Distribution-Centric Policy Optimization，与 20.8 的 Dynamic Clipping Policy Optimization 不同。论文把探索信号写成分布级正则：rollout 仍由当前策略以温度 1 采样；训练另构造由熵阈值控制的温度目标分布，并用 token-level importance ratio 估计目标分布下的 REINFORCE 正则。它依赖两项不同信号：策略更新的 clipped ratio r，以及分布调整用的 rho = pi_old^T / pi_old。两者不能合并成一个 clip 参数。[Distribution-Centric DCPO 论文](https://arxiv.org/html/2601.12730)；[作者代码](https://github.com/597358816/DCPO)

本项目把分支接入共享 RLVR 变体 runner `train_dhpo_gapo_raw_action.py` 的 `distribution_dcpo` 方法。它从生成接口取得逐 token scores，在每个采样 prefix 上计算完整词表的下一 token entropy；先对每条 completion 的 token entropy 求长度平均，再对同一 prompt 的 completions 等权平均，作为该组的策略熵估计。这遵循论文先对单条输出做 token 平均、再对输出和 prompt 取期望的定义；有限 rollout 只近似当前 prompt 的期望，不是完整 prompt 分布上的精确策略熵。[论文的策略熵定义](https://arxiv.org/html/2601.12730) 之后按阈值选择高温或低温目标，计算每个已采样 token 的 rho，并将 alpha × rho × reward 加到组标准化 advantage。默认取高/低温度 1.2/0.8、熵阈值 0.5、alpha scale 0.1 与对称 clip 0.2/0.2，均是论文配置起点。组 accuracy 为 0 时项目适配将 alpha 置 0，避免除零；该组 reward 全为 0 时也没有额外正向信号。

当前 entropy 是单个 prompt 的 sampled rollout 估计：每条 completion 等权，completion 内先按 token 平均；这不等于对完整 prompt 分布及其所有可能 rollout 求期望。日志同时保存组熵估计、每条 completion 熵、目标温度是否由阈值触发、rho 和 completion 长度，便于检查长度权重与温度切换。该 runner 是单卡 PyTorch-LoRA 公式适配，不是论文 8×A800 的 Verl 配方。生成保留逐 token scores 以计算 rho，额外显存与耗时待用户目标容器测量。原任务的 source-event 二元 verifier 可以先比较熵与准确率变化，但不支持“多种客服答法覆盖更好”的结论。

先在用户目标容器安装与该共享 runner 配套的依赖，再执行 preflight。示例沿用已审核的 raw-action 数据和 SFT 起点；需按目标容器实存路径替换 ontology/checkpoint：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dhpo-gapo.txt

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dhpo_gapo_raw_action.py \
  --method distribution_dcpo \
  --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
  --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
  --run-dir /tmp/book25-distribution-dcpo/raw-action-event \
  --max-train-samples 16 --eval-samples 256 \
  --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
  --num-generations 4 --update-epochs 4 \
  --max-steps 64 --save-steps 16 --warmup-steps 8 \
  --dcpo-entropy-threshold 0.5 \
  --dcpo-temperature-low 0.8 --dcpo-temperature-high 1.2 \
  --dcpo-alpha-scale 0.1 --preflight-only
```

确认 preflight 中的数据/SFT hash、entropy threshold、温度规则、alpha 公式和 clip 参数后，重跑同一命令并去掉 --preflight-only。比较时从相同 SFT、train/dev IDs、seed、rollout 数和预算运行第20.3节 GRPO 基线；固定评估解码，检查每组 reward、熵、温度切换、alpha、rho 分布、clip 比例、JSON/ontology、source-event、动作切片与资源。两个 runner 的训练栈和更新实现不同，不能把超参相同描述成完全等价消融。若 entropy 上升但 source-event 或安全回归，保留失败结果，不以探索指标单独晋级。

## 20.12 Group Adaptive Policy Optimization：用稳健组基线承受受控奖励噪声

这里的 GAPO 是 Group Adaptive Policy Optimization，核心改动在组内优势基线。它与 20.10 的 Group Adaptive **Clipping** Policy Optimization 不同：后者改变的是正确回答的上裁剪范围，本节则从同一组 reward 中找一个相对集中的区间，用区间中位数代替均值。作者论文讨论的是带噪、偏斜的真实代码编辑 reward；其数据规模、任务和效果不能直接搬到本项目客服短 JSON 标签上。[ACL 2026 论文](https://aclanthology.org/2026.findings-acl.875/)；[作者公开实现](https://github.com/TsingZ0/verl-GAPO)。

### 20.12.1 组内怎样选出自适应基线

标准 GRPO 先把同一 prompt 的 reward 求均值，再看每个回答比均值高还是低。若一组是 `[1, 1, 1, 0]`，平均值为 `0.75`；一个孤立的 0 会把三条 1 的优势压小。GAPO 的做法是先把 reward 从小到大排序，再寻找包含指定数量样本且范围最窄的连续窗口。窗口里 reward 越集中，越像这一组的主簇；它的中位数 $Q$ 被用作基线。

令组大小为 $G$、区间比例为 $\tau$，窗口样本数取 $k=\lceil G\tau\rceil$。对于排序后的 reward $r_{(1)},\ldots,r_{(G)}$，选择宽度最小的 $k$ 项窗口：

```math
j^* = \underset{j=1,\ldots,G-k+1}{\mathrm{arg\,min}}\left(r_{(j+k-1)}-r_{(j)}\right),\qquad
Q=\mathrm{median}\left(r_{(j^*)},\ldots,r_{(j^*+k-1)}\right)
```

然后将基线中心从组均值换成 $Q$。本项目按作者公开 median-div 代码的口径，用绕 $Q$ 的样本均方根缩放：

```math
A_i=\frac{r_i-Q}{\sqrt{\frac{1}{G-1}\sum_{m=1}^{G}(r_m-Q)^2}}
```

作者实现除以 $G-1$，论文排版的 Eq. 4 显示除以 $G$；本 runner 选择前者，并把约定写进 preflight，避免把两种结果当成同一配置。[论文与实现口径核对](../../research/book-25-vertical-post-training/book25-ch20-acronym-collisions-evidence-2026-12-17.md)。

看一组四条 reward `[1, 1, 1, 0]`，设 $\tau=0.5$，就有 $k=2$。最窄窗口是 `[1,1]`，所以 $Q=1$。绕 $Q$ 的分母为 $\sqrt{1/3}\approx0.577$，优势为 `[0,0,0,-1.732]`。同一组的普通 GRPO 样本标准差为 `0.5`，优势为 `[0.5,0.5,0.5,-1.5]`。GAPO 不只是让数字“更稳”：它把更新参照点移到主要 reward 簇，因而可能让少数离群回答得到更大的相对更新。

这并不保证奖励噪声会被抑制。如果组里只有一个误标的正例 `[0, 0, 0, 1]`，最窄窗口会选 `[0,0]`，$Q=0$；错误的正例仍得到正优势，且会比标准 GRPO 的正优势更大。GAPO 调整基线，不会判断哪一条标签是错的。全组相同则分母为零，项目实现把整组优势设为零。论文也指出单个连续区间对多峰 reward 分布有局限，$\tau$ 和 group size 会影响它把什么视为主簇；作者论文中的 $\tau=0.5$ 只是其代码编辑任务配置，不能视为客服最优值。

### 20.12.2 用干净 verifier 造训练压力视图

当前 ABCD `raw_action_event` 标签只支持复现固定源数据里的动作名，没有人工噪声标注协议。为了观察优势基线遇到扰动后会怎样，本项目先不修改 prompt、数据文件或 clean gold，而是在每个 rollout 经过原 verifier 后，以可控概率翻转训练用的二元 reward。这是合成压力实验，不是人工标注，也不是对企业噪声率的估计。

`train_dhpo_gapo_raw_action.py` 新增 `grpo_token` 与 `gapo_robust` 两个 token-level PPO/GRPO 目标，二者使用相同的对称 `0.2/0.2` token clip、LoRA、optimizer、采样和训练预算。`grpo_token` 用组均值和样本标准差；`gapo_robust` 用最窄区间中位数和绕 $Q$ 的样本 RMS。runner 在 reward 产生后、计算优势前做 corruption；随机位由 seed、sample ID、rollout step 和组内回答序号经 SHA-256 稳定生成。它保留每条 clean reward、training reward 和 flip 标记，源文件和 clean verifier 都不被改写。

一次实验先跑四个独立目录，组成“优势方法 × 扰动率”的 $2\times2$ 对照：两个方法分别跑 clean reward 和 25% 翻转概率。先安装与共享 runner 对应的锁定依赖，再复制下方 Bash 函数。第一轮以 `preflight` 调用四次；检查数据、SFT checkpoint、样本 ID、噪声规则、区间参数、loss/clip 配置后，再用同样四条调用把最后一个参数改为 `train`。需要更改模型、数据或预算时，四支一起改，避免单边漂移。

```bash
run_gapo_case() {
  local method="$1" noise_rate="$2" run_name="$3" phase="${4:-preflight}"
  local -a phase_args=()
  if [[ "$phase" == "preflight" ]]; then
    phase_args+=(--preflight-only)
  fi
  python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dhpo_gapo_raw_action.py \
    --method "$method" \
    --dataset-dir /tmp/book25-training-signals/raw-action-event-grpo-v0 \
    --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
    --sft-checkpoint /tmp/book25-sft-assistant-only/final_model \
    --sft-run-report /tmp/book25-sft-assistant-only/run-report.json \
    --run-dir "/tmp/book25-gapo-robust/$run_name" \
    --max-train-samples 16 --eval-samples 256 \
    --max-prompt-tokens 1024 --max-completion-length 64 --max-new-tokens 64 \
    --num-generations 4 --update-epochs 4 \
    --max-steps 64 --save-steps 16 --warmup-steps 8 \
    --gapo-robust-tau 0.5 --reward-noise-rate "$noise_rate" \
    --seed 42 "${phase_args[@]}"
}

python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-dhpo-gapo.txt

run_gapo_case grpo_token 0.00 grpo-clean preflight
run_gapo_case gapo_robust 0.00 robust-clean preflight
run_gapo_case grpo_token 0.25 grpo-flip025 preflight
run_gapo_case gapo_robust 0.25 robust-flip025 preflight

run_gapo_case grpo_token 0.00 grpo-clean train
run_gapo_case gapo_robust 0.00 robust-clean train
run_gapo_case grpo_token 0.25 grpo-flip025 train
run_gapo_case gapo_robust 0.25 robust-flip025 train
```

运行后，`preflight-report.json` 绑定脚本、依赖、prompt split、SFT 起点、`tau`、噪声率和噪声 key；`rollout-events.jsonl` 逐条保存 clean/noisy reward、是否翻转、优势、`Q`、区间上下界/宽度/样本数和分母。`run-report.json` 同时保存 clean 与 training reward 统计、dev predictions、运行时间和显存。四个分支输出不能复用目录。上述命令与代码块为静态审阅、未运行；依赖、模型、CUDA 兼容及实际结果等用户在目标容器回传后再复核。

### 20.12.3 先看 clean dev，再判断噪声条件下的差别

训练时 corrupted reward 只影响 advantage 和参数更新。每个分支末尾的 greedy dev 生成仍由原 verifier 对未扰动标签评分，另输出 `dev-{method}-verifier-predictions.jsonl`。可按既有 verifier 命令逐目录复核，例如：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py \
  --input-dir /tmp/book25-training-signals/raw-action-event-sft-v0.4 \
  --predictions /tmp/book25-gapo-robust/robust-flip025/dev-gapo_robust-verifier-predictions.jsonl \
  --ontology projects-25-vertical-post-training/external/abcd/ontology.json \
  --split dev --allow-subset \
  --report /tmp/book25-gapo-robust/robust-flip025/dev-verifier-report.json
```

对齐四个 run 的 train/dev sample-ID hash、SFT checkpoint、生成预算、seed 与更新次数，先查 clean/noisy reward 均值和翻转数，再看 Q/窗口宽度、平组率、零分母组、优势分布、ratio/clip、真实优化步数、干净 dev exact event accuracy、macro-F1、JSON 合法率、ontology 命中率、动作类别切片、completion 长度、峰值显存和训练时长。若差异只出现在 corrupt 训练 reward 上而 clean dev 没变化，不算模型改善；若差异出现在 clean dev，也只能说本次固定 split 与合成翻转率下观察到差异。出现明显差异后至少用多个 seed 重跑，先排除采样波动。

这一导出器只提供 train/dev，且项目已将官方 test 排除在训练和反复调参之外；所以这里的 clean dev 是干净的开发集，不是最终盲测 holdout。要作晋级或生产决策，必须另建未查看的 family-isolated clean holdout，并经审核后再使用。随机独立翻转也不会模拟标注员习惯、样本家族偏差、verifier 规则缺口或歧义样本的结构性标签错，因此实验结果不支持真实客服反馈有 25% 噪声，更不支持生产推荐。若 clean 任务几乎没有奖励冲突，合成压力结果仅用于检查方法行为；下一轮应由真实审阅争议、歧义与漏标记录决定要不要扩充数据、改 verifier 或改本章组织。

### 20.13 Group-Aware Policy Optimization：让组奖励看见有效覆盖

第二十章已经有三种名字相近的 GAPO/DCPO 方法：Group Adaptive **Clipping** Policy Optimization 改 upper clip；Group Adaptive Policy Optimization 用高信噪 reward 区间中位数作优势基线；本节的 Group-Aware Policy Optimization 则把一个 prompt 下的整组输出作为 reward 计算单位。它没有另造一个 policy loss，而是先从整组 completion 计算 reward，再交给 GRPO 的相对优势与 clipped policy objective。论文这样做，是为了让训练信号能表达“这组输出覆盖了哪些有效答案”，而不是把每条输出孤立打分。[Anschel et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1649/)

设一个 prompt 允许 $L$ 种有效输出。对同一 prompt 采样 $G$ 条 completion，先剔除无效输出，再看每个有效类别在**有效 completion**里的频率。若一类输出在本组出现得越多，它的单条 reward 越低；本组少见的有效类别则获得更高 reward：

```math
f_v=\frac{\#\{i:o_i=v\}}{\#\{i:o_i\in V\}},\qquad
R_i=\begin{cases}
1-(f_{o_i}-1/L), & o_i\in V \\
-1, & o_i\notin V
\end{cases}
```

比如本 prompt 有三种被批准的摘要格式 `A/B/C`，某组有效输出为 `[A,A,B,C]`，有效类别频率就是 `[0.5,0.25,0.25]`。两条 `A` 的频率奖励低于 `B/C`，训练更新会给较少见的有效形式更大相对优势。invalid 输出固定为 `-1`，因此多样性奖励不会把未知、不安全或不合规输出算作覆盖收益。之后这个 reward 向量仍进入标准 GRPO 组优势处理；如果整组只有一个有效类别，频率相同，优势归一化后没有更新信号。整组全无效时也是同样的平组问题，需要在日志中显式报告。

项目现有 `raw_action_event` 每条记录只有一个固定事件标签，其他动作不等价；不能拿动作类别数量当作“可接受答案”的数量。自然语言 rubric 允许多种写法，也不等于它们自动构成有限、等权、可验证的集合。为隔离方法，本项目暂建[输出覆盖实验合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/group-aware-output-contract-v0.1.md)和 8 条[合成候选](../../projects-25-vertical-post-training/customer-support-workflow/gapo/group-aware-candidates.draft-v0.1.jsonl)：场景包括系统结果缺失、项目能力边界、不可信引用和来源区分；每题给出三条精确摘要文本。所有样本当前均为 `pending_review`、`split=exclude`，没有任何训练/开发/留出资格。reviewer 必须逐条确认所有文本语义等价且同等可接受。只要有一条更弱、漏关键信息或增加风险，均匀覆盖目标就不成立，需先修改或排除。

这个实验只检验模型能否在**给定的已批准候选**之间选择和复述，并不训练自由生成的多样客服能力，也不代表实际客服产品需要随机轮换摘要。论文的实验使用 Qwen2.5 Instruct 的 LoRA，在合成随机列表（4–12 个选项）中选取一个项目；作者在 ACL 记录中说明代码将公开，但该记录没有链接公开的作者实现。因此本节提供的是项目内最小适配，不能写成作者代码复现。论文的多样性与 benchmark 结果也不外推为本项目效果。[论文方法与实验](https://aclanthology.org/2025.emnlp-main.1649.pdf)

训练前先冻结经审核的候选集合，按 `challenge_family_id` 划分 train、development 和 frozen holdout。两个隔离分支共用 prompt、完整 assistant-response SFT 起点、LoRA、随机种子、group size、训练步数、optimizer 和解码预算：一支对所有有效候选给相同 correctness reward；另一支按组内有效类别频率计算 reward。固定字符串 verifier 让实验可复现，但也把任务限制在枚举文本选择上。报告 exact-valid rate、每组覆盖数、valid-only 类别频率、valid-only 与含 invalid 桶的 JS divergence、平奖励组率、重复率和 family 切片；对错误输出另做 rubric 盲审，核对事实来源、未知项、角色和安全。

先在项目外生成审核包并阅读 `instructions.md`。审核者逐项检查 prompt 与三个选项，只有语义等价且质量同等的完整集合才可批准；不要为了凑类别批准较弱答案：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_group_aware_dataset.py packet \
  --source projects-25-vertical-post-training/customer-support-workflow/gapo/group-aware-candidates.draft-v0.1.jsonl \
  --output-dir /tmp/book25-group-aware-review-v0.2
```

将原模板复制为独立填写副本，保持 `review-template.jsonl`、`instructions.md` 和 `packet-manifest.json` 不变：

```bash
cp /tmp/book25-group-aware-review-v0.2/review-template.jsonl \
  /tmp/book25-group-aware-review-v0.2/review-template.completed.jsonl
```

审核完成后，导出器逐例核对源行 hash、原始空白模板与说明文件 hash、全部候选 ID、等价性决定和 family split。只有三种文本全部获批为同等有效，样本才会导出；每个 approved family 必须只属于一个 split，且 train/dev/frozen holdout 都要有已批准样本：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_group_aware_dataset.py export \
  --source projects-25-vertical-post-training/customer-support-workflow/gapo/group-aware-candidates.draft-v0.1.jsonl \
  --packet-manifest /tmp/book25-group-aware-review-v0.2/packet-manifest.json \
  --review-template /tmp/book25-group-aware-review-v0.2/review-template.completed.jsonl \
  --output-dir /tmp/book25-group-aware-approved-v0.2
```

下面两支使用同一个已完成的全参数 response-SFT checkpoint 和 run report。依赖继续用第20章锁定的 TRL 1.19.0 环境；如果 CUDA/PyTorch 与目标机不匹配，需按目标 CUDA 单独装 PyTorch。`--preflight-only` 先校验获批数据、完整 SFT checkpoint、chat template、group batch、split 和软件版本，不加载模型权重；确认两份 preflight 一致后，分别删掉该参数训练：

```bash
run_group_aware_case() {
  local variant="$1" run_name="$2" phase="${3:-preflight}"
  local -a phase_args=()
  if [[ "$phase" == "preflight" ]]; then
    phase_args+=(--preflight-only)
  fi
  python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_group_aware_response.py \
    --variant "$variant" \
    --dataset-dir /tmp/book25-group-aware-approved-v0.2 \
    --sft-checkpoint /path/to/approved-response-sft/final_model \
    --sft-run-report /path/to/approved-response-sft/run-report.json \
    --run-dir "/tmp/book25-group-aware-runs-v0.2/$run_name" \
    --max-steps 8 --save-steps 4 --learning-rate 5e-6 \
    --batch-size 1 --gradient-accumulation-steps 4 --num-generations 4 \
    --max-prompt-tokens 2048 --max-completion-length 128 \
    --eval-rollouts-per-prompt 24 --eval-generation-chunk-size 4 \
    --eval-temperature 0.8 --seed 42 --precision auto "${phase_args[@]}"
}

python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-grpo.txt

run_group_aware_case grpo_valid grpo-valid preflight
run_group_aware_case gapo_frequency gapo-frequency preflight

run_group_aware_case grpo_valid grpo-valid train
run_group_aware_case gapo_frequency gapo-frequency train
```

The runner requires a completed `assistant_behavioral_response` full-parameter SFT report and verifies the checkpoint tree hash. It uses the same TRL `GRPOTrainer`, `loss_type="grpo"`, `scale_rewards="group"`, beta, sampling settings and LoRA configuration in both runs; only the reward callback differs. The callback groups by `sample_id`, requires a complete rollout group, exact-matches candidate text, applies the finite-set frequency reward, and records group coverage and flat-reward rate. After training it samples each dev and frozen-holdout prompt repeatedly, reporting class distribution, exact-valid rate, coverage, repeat rate and JS divergence. Viewing this frozen-holdout method comparison consumes that set; do not reuse it for later hyperparameter tuning. The 8-row synthetic set is a mechanics pilot, not a statistically reliable quality ranking.

The current candidate pack remains pending. Do not install or run the branch until a reviewer approves every variant used in the task; no approval, preflight, model result or benefit claim exists yet. Static code and commands are a transferable starting point, not a claim that the method already ran.

## 本章资料

- Li et al., [Distribution-Centric Policy Optimization](https://arxiv.org/html/2601.12730)：熵阈值控制的温度目标分布、on-policy rollout、双 importance sampling 与 REINFORCE 正则；[作者仓库](https://github.com/597358816/DCPO)含论文和可选实现/工件。
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)：GRPO 的原始提出与论文方法定义。
- Hugging Face, [TRL v1.19.0 GRPO Trainer](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer) 与 [固定版本 `grpo_config.py`](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/grpo_config.py)：reward callback、prompt 数据、batch 约束与损失配置默认值。
- Hugging Face, [TRL v1.18.0 release notes](https://github.com/huggingface/trl/releases/tag/v1.18.0)、[TRL v1.20.0 release notes](https://github.com/huggingface/trl/releases/tag/v1.20.0)、[v1.20.0 dependency metadata](https://github.com/huggingface/trl/blob/v1.20.0/pyproject.toml) 与 [AsyncGRPO Trainer 文档](https://huggingface.co/docs/trl/async_grpo_trainer)：stable AsyncGRPO、零优势组过滤、异步 vLLM、Clip-Higher、token 归一化和 reward callback 接口。
- Zheng et al., [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)：GSPO 的序列级重要性比率、裁剪目标、论文对照裁剪边界及长序列/MoE 实验主张。
- Yang et al., [DCPO: Dynamic Clipping Policy Optimization](https://arxiv.org/html/2509.02333v2)：SAS、动态概率裁剪、OTM、TCR/RUR、论文超参与数学 benchmark 范围；[作者公开实现](https://github.com/lime-RL/DCPO)和动态 [`core_algos.py`](https://raw.githubusercontent.com/lime-RL/DCPO/main/verl/trainer/ppo/core_algos.py)、[`run_dcpo.sh`](https://raw.githubusercontent.com/lime-RL/DCPO/main/recipe/dcpo/run_dcpo.sh)用于核对代码配置边界。
- Min et al., [Dynamic Hybrid Policy Optimization for RLVR](https://aclanthology.org/2026.findings-acl.1883/) 与[论文附录超参](https://arxiv.org/html/2601.05607)：DHPO-A 固定混合、DHPO-E entropy 混合、branch-specific clipping；[作者实现](https://github.com/XMUDeepLIT/DHPO)用于核对 ratio、梯度和裁剪实现。
- Jia et al., [Group Adaptive Clipping Policy Optimization](https://aclanthology.org/2026.emnlp-main.1882/) 与[作者 GAPO 实现](https://github.com/Sheng-J/GAPO)：正确 rollout 数驱动的上裁剪边界及线性策略；另两种同/近名算法见[Group Adaptive Policy Optimization](https://aclanthology.org/2026.findings-acl.875/)与[Group-Aware Policy Optimization](https://aclanthology.org/2025.emnlp-main.1649/)。
- Zhang et al., [GAPO: Robust Advantage Estimation for Real-World Code LLMs](https://aclanthology.org/2026.findings-acl.875/) 与[作者 `core_algos.py`](https://raw.githubusercontent.com/TsingZ0/verl-GAPO/main/verl/trainer/ppo/core_algos.py)：最窄高信噪 reward 区间、中位数 adaptive Q 与 median-div 实现；论文代码任务结果及多峰区间限制不外推到客服项目。
- Anschel et al., [Group-Aware Reinforcement Learning for Output Diversity in Large Language Models](https://aclanthology.org/2025.emnlp-main.1649/)：组级 frequency-aware reward、有限有效候选集合和 LoRA 随机列表实验；论文作者代码在 ACL 页面标为将公开，不能把本项目后续最小实现说成作者实现复现。
- Hugging Face, [TRL v1.20.0 `grpo_config.py`](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py) 与 [`grpo_trainer.py`](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)：固定版本的 `importance_sampling_level`、ratio mask、loss 聚合和 `frac_reward_zero_std` 实现。
- vLLM, [Weight Transfer 文档](https://docs.vllm.ai/en/stable/training/weight_transfer/)：在线权重同步开发模式和服务端权重更新接口。
- [Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783)：Dr. GRPO 的长度/难度偏差分析与目标改动。
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf)：DAPO 组合配方及其训练组件。
- Sebastian Raschka, [Build Your Own Reasoning Model: A Full Video Course](https://magazine.sebastianraschka.com/p/building-reasoning-models)：课程按 verifier reward、相对优势、log probability、训练 loop 与稳定性诊断组织 GRPO 实践，供本章讲解路径参考，不是项目效果证据。

GRPO、Dr. GRPO、DAPO AsyncGRPO、GSPO、Dynamic Clipping DCPO、DHPO-A/E、Group Adaptive Clipping Policy Optimization、Distribution-Centric DCPO、稳健优势估计 Group Adaptive Policy Optimization 与 Group-Aware Policy Optimization 均只有代码/命令静态交付；Group-Aware 另有待审候选合同/数据和审核导出流程，组奖励 runner 已写好。所有方法仍无目标容器 preflight、训练、模型输出、dev 指标、显存/耗时或业务策略结论。不能把方法来源核验、目录标题或代码静态交付写成已运行或已验证收益。用户回传运行报告后，按相同 prompt ID 对齐 SFT 与各分支，并检查 reward 平组率、RUR/TCR、ratio/loss/clip、熵、扰动、覆盖、安全、JSON/ontology 指标、小类 dev 变化、completion 长度、资源和运行波动；再据结果决定是否造合成挑战或重排章节。全册总纲和各章目录随实际审核、运行、评估持续修订，不把当前章节数量、顺序或章纲作为固定标准。
