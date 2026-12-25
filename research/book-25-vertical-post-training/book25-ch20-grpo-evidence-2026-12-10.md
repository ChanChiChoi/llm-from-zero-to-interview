# 第20章 GRPO / RLVR 研究证据（2026-12-10）

## 研究范围

- 目标：为客服流程项目的 prompt-only RLVR/GRPO 实验核验方法动机、组内优势、TRL custom reward 接口、数据列保留、batch 约束、loss 默认值，并核对 GRPO 与 Dr. GRPO 的配置差异及 TRL DAPO loss 与完整 DAPO 配方的边界。
- 版本范围：TRL 官方文档与源码固定在 v1.19.0；研究日期为 2026-12-10。项目依赖选择与同仓库 DPO 等支线保持同一 TRL 主版本。
- 检索词：`DeepSeekMath GRPO original paper`; `TRL v1.19.0 GRPO custom reward function remove_unused_columns`; `TRL v1.19.0 GRPOConfig loss_type dr_grpo scale_rewards`; `Understanding R1-Zero-Like Training Dr. GRPO fixed denominator`; `DAPO four key techniques original paper`。

## 来源及可支持范围

| 来源 | 类型 / 版本 | 支持的事实 | 不能据此推出 |
| --- | --- | --- | --- |
| Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) | 原始论文，arXiv v3，2024-04-27 | GRPO 作为 PPO 变体提出；以同一问题的一组采样输出及其奖励估计相对优势；论文说明省去单独 value model 的方法动机 | 不证明该方法对客服任务有效，也不直接决定本项目模型、样本数或学习率 |
| [TRL v1.19.0 GRPO Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer) | 官方固定版本文档 | 训练样本要求 `prompt`；自定义 reward 函数可接收 `prompts`、`completions` 与数据集其他列；`remove_unused_columns=False` 保留 reward 函数需要的额外列；`num_generations` 与有效 batch 的整除关系；reward 方差为零的组指标；GRPOConfig 有多个 loss type | 文档示例不是本地训练或客服数据上的效果证据；某版本字段不能推广到其他 TRL 版本 |
| [TRL v1.19.0 `grpo_config.py`](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/grpo_config.py) | 官方固定 revision 源码 | 该版本 `loss_type` 默认是 `dapo`，而不是 `grpo`；`beta`、`num_generations`、`scale_rewards` 等字段定义 | 不能说明项目环境已装好这些依赖，或某配置的实测效果/显存需求 |
| [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) | 原始论文，arXiv v2，2025-10-06 | 论文分析 GRPO 在长推理训练中的 response-length bias，并提出 Dr. GRPO | 不证明短 JSON 分类/复现任务一定有相同偏差，也不证明 Dr. GRPO 在本项目更好 |
| [TRL v1.19.0 GRPO Trainer 文档的 loss types 与 advantage 说明](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer) | 官方固定版本文档 | `dr_grpo` 使用对应 `max_completion_length` 的固定归一化常数；`scale_rewards=False` 关闭标准差缩放，但仍以组均值构造相对优势；loss type `dapo` 使用全局有效 token 数归一化 | 参数存在不等于项目运行成功；关闭缩放也意味着更新幅度依赖原始 reward scale 和 batch composition |
| [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://papers.nips.cc/paper_files/paper/2025/file/a4277440d50f1f15d2cb4c14f7e0c0d2-Paper-Conference.pdf) | NeurIPS 2025 原始论文 | 论文把 Clip-Higher、Dynamic Sampling、Token-Level Policy Gradient Loss、Overlong Reward Shaping 列为关键技术组合 | TRL 的一个 `loss_type="dapo"` 参数不能据此视为完整复现论文的 trainer/system、数据与所有技术 |
| Sebastian Raschka, [Build Your Own Reasoning Model: A Full Video Course](https://magazine.sebastianraschka.com/p/building-reasoning-models) | 作者课程/工程教学资料 | 讲解路径从生成候选、verifier 奖励、相对优势、log probability、训练循环扩展到 loss/KL/稳定性日志和结果复核；可作为初学者教学组织样本 | 课程结构不证明它对本书读者一定更有效，也不提供客服项目的结果 |

## 2026-12-10 补充：TRL AsyncGRPO 与 DAPO 组件实现

| 来源 | 类型 / 版本 | 支持的事实 | 不能据此推出 |
| --- | --- | --- | --- |
| [TRL v1.18.0 release notes](https://github.com/huggingface/trl/releases) | 官方 release，2026-11-13 | AsyncGRPO 在 v1.18.0 升为稳定 API；release notes 将零优势组过滤说明为 DAPO 的 dynamic sampling，平组在进入 forward/backward 前被丢弃 | 不证明某本地容器、GPU、vLLM 版本或模型可兼容，也不证明客服任务收益 |
| [TRL v1.20.0 `pyproject.toml`](https://github.com/huggingface/trl/blob/v1.20.0/pyproject.toml) | 官方固定版本依赖元数据，核查于 2026-12-10 | `trl[vllm]` extra 声明 `vllm>=0.23.0,<0.36.0`、`aiohttp>=3.13.3` 和 `requests`；`kernels` extra 为训练 kernel 提供额外依赖 | extra 的版本范围不是针对目标 CUDA/GPU 的安装保证；范围内仍需选定并核实实际 wheel |
| [TRL AsyncGRPO Trainer 文档](https://huggingface.co/docs/trl/async_grpo_trainer)、[固定 v1.20.0 vLLM client](https://github.com/huggingface/trl/blob/v1.20.0/trl/generation/vllm_client.py) | 官方 trainer 文档与固定版源码，核查于 2026-12-10 | AsyncGRPO 连接独立 vLLM server，要求 trainer 与 server 使用不同 GPU；NVIDIA 训练侧用 `flash-attn3` kernel；支持 `epsilon_high`、`score_centering=False` clipped surrogate、optimizer-step 全局 token 归一化、平组过滤与补足更新、接收 `completion_ids` 的 reward callback；LoRA 动态更新要求 server flags、足够的 `max_loras` 和可共享 adapter cache；默认权重传输 client 需要训练侧存在 vLLM Python 包与 `requests` | 异步实现与 importance-ratio mask 不等于原始 DAPO/verl 系统；包/API 静态兼容不表示运行或客服任务收益 |
| vLLM [Weight Transfer 文档](https://docs.vllm.ai/en/stable/training/weight_transfer/) 与 [NCCL backend 文档](https://docs.vllm.ai/en/stable/training/weight_transfer/nccl/) | 官方在线服务和训练同步文档，核查于 2026-12-10 | 服务端需开启 developer mode 暴露 weight-transfer HTTP endpoints；NCCL backend 用于训练/推理分离 GPU（也可跨节点），可在线更新 inference weights | 不据此推断单卡双进程一定有足够显存、用户网络/NCCL 一定连通或 adapter 同步已验证 |
| [vLLM releases](https://github.com/vllm-project/vllm/releases) | 官方 release 页面，核查于 2026-12-10 | v0.35.0 于 2026-12-08 发布，落在 TRL v1.20.0 声明的 vLLM 范围内，本项目将其作为本次实验锁定候选 | “当前最新”会变化；即使版本号在 TRL 范围内，目标容器 CUDA/GPU wheel、驱动和 NCCL 仍需核对 |
| vLLM [GPU 安装要求](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)；NVIDIA [Legacy CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus/legacy)；Transformers [NVIDIA GPU backend table](https://huggingface.co/docs/transformers/en/nvidia_gpu) | 当前官方硬件文档 | vLLM stable NVIDIA CUDA 支持要求为 compute capability 7.5+；NVIDIA 表将 V100 列为 7.0；Transformers 对 FlashAttention 3 标示 Ampere 或更新架构，即 8.0+ | 不代表其他旧 vLLM 或自行编译版本都不能用；本项目不尝试旧接口替代当前 TRL 1.20.0 AsyncGRPO，故不能据此判断旧版本组合能否实现动态 LoRA/权重同步 |

### 实现边界与配置影响

- 采用独立 `requirements-dapo-async.txt` 锁定 TRL 1.20.0、vLLM 0.35.0、aiohttp 3.13.3 等异步分支依赖，保留现有 GRPO/Dr. GRPO 的 TRL 1.19.0 环境。AsyncGRPO 的 server 是独立进程并占用另一张 GPU，但 TRL trainer 侧也需要 vLLM Python 包与权重传输客户端；若 server 跨机器运行，服务端需匹配 vLLM 版本并共享 adapter cache。PyTorch 按目标 CUDA 单独安装。
- DAPO branch 配置 `epsilon=0.2`、`epsilon_high=0.28`、`score_centering=False`，并提供二元 source-event reward 与以 `completion_ids` 计数的 soft overlong reward。总 reward 相同的 prompt group 被动态过滤；length shaping 会让部分 otherwise incorrect completions 获得不同总分，因此不应将零平组率简单解释成“全答错/全答对”。
- 小任务配置 `max_completion_length=128`、`overlong_buffer=32` 是工程试验参数：惩罚从 96 token 后开始，在 128 token 到 -1。输出是短 JSON 标签，不是长 CoT；该分支能验证组件接线，不能验证 DAPO 在长推理任务的收益。
- AsyncGRPO 训练时需要 vLLM 作为采样器，并用在线权重同步及 adapter cache；它的采样/训练延迟、显存和概率校正形成额外实现条件。代码静态交付不等于完整原论文系统复制。
- 上一条项目进度记录的宿主机是四张 Tesla V100 32GB（CC 7.0）；当前官方 vLLM stable 要求至少 CC 7.5，AsyncGRPO 训练 kernel 需 Ampere CC 8.0+。因此本实现对该宿主机应报告不兼容，并转到至少 Ampere 的机器验证；trainer 与 vLLM 还需分配不同 GPU。此约束来自硬件/API 组合，不是数据集或算法效果问题。

## 对项目实现的影响

- 通过 `prompt` 与独立 `gold_action_name` 元数据列把 SFT export 改为 prompt-only GRPO 输入；reward callback 独占 gold，completion 不进入模型上下文。
- TRL callback 同时接收 `sample_id`，从多条同 prompt completion 计算组内 reward 方差，并保留 format-valid 与 ontology-membership 作为独立诊断；它们不是额外 reward。
- 训练配置显式写 `loss_type="grpo"`，避免 TRL v1.19.0 默认落到 DAPO loss 后仍被误报为原始 GRPO。
- 同一 runner 增加固定对照：原 GRPO 使用 `loss_type="grpo"` 与 `scale_rewards="group"`；Dr. GRPO 使用 `loss_type="dr_grpo"` 与 `scale_rewards=False`。两者共享 SFT 起点、prompt ID、reward、seed 和 rollout 设置，使用不同 run directory；dev verifier report 另报 greedy completion token 长度和达到生成长度上限的比例，作为输出长度的有限诊断，而不是训练 rollout 长度报告。
- 把 DAPO 记作两层接口：TRL `loss_type="dapo"` 是 token-level loss 聚合/归一化方式；论文级 DAPO 还包含多项采样、clip 和超长处理技术。若项目要完成 DAPO 实操，必须锁定兼容实现并明确逐项覆盖，不能只切换 loss 字段。
- 初始小实验拟设 `num_generations=4`、`per_device_train_batch_size=1`、`gradient_accumulation_steps=4`、`beta=0.0`、LoRA 与短步数；这些都是需要目标容器 preflight/训练评估的项目选择，不是论文推荐值或已验证结果。
- 同一个 raw-action 目标仅测固定 ABCD 标签复现。由于菜单政策状态边仍待审核，奖励结果不能解释成客服策略正确性。

## 未验证项

代码、正文和命令仅静态审阅，没有执行数据转换、TRL callback、模型加载、preflight、训练、GPU 或评估；尚无用户目标容器兼容性、GRPO/Dr. GRPO reward、group variance、dev accuracy、completion length、耗时或峰值显存结果。用户回传实测后，再决定当前 20.1–20.6 是否足够承载出现的问题，或需增删、拆并和重排章节。
