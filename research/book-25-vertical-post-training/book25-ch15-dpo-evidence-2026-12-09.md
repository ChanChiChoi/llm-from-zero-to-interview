# 第十五章 DPO 方法与 TRL 运行证据（2026-12-09）

## 研究范围

- **读者任务：** 在客服流程建议项目中，用审核过的人类 chosen/rejected 数据从响应型 SFT 模型训练一个 DPO 分支，并能解释它和 RM+PPO 的工程差异。
- **核验范围：** DPO 的目标与参考策略、偏好数据格式、TRL 1.19.0 的 chat-template/tokenization、PEFT reference adapter、beta/预计算参数和训练日志；不据此推断本地效果。
- **检索日期与版本：** 2026-12-09；TRL v1.19.0 固定版文档、源码；NeurIPS 2023/2024 原始论文。
- **检索入口：** 网络搜索官方 TRL、GitHub 固定 tag 和 NeurIPS proceedings；并检查仓库内 Chapter 12–14 的偏好 schema、响应型 SFT lineage 与当前项目状态。

## 核心来源与支持范围

| 来源 | 类型/版本 | 支持的事实 | 不能支持的结论 |
| --- | --- | --- | --- |
| [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) | 原始方法论文，NeurIPS 2023 | 从带参考策略约束的 reward maximization 和偏好模型假设推导 DPO；单阶段地用偏好比较训练 policy，不在优化循环中单独拟合 reward model 并做 PPO rollout。 | 不证明任意数据、模型、beta 或评估集下均稳定、低成本或优于 PPO；论文实验结果不等同本项目运行结果。 |
| [TRL DPOTrainer docs v1.19.0](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer) | 官方框架文档，固定版本 | conversational preference 数据的 prompt/chosen/rejected 格式、trainer 自动使用 chat template、DPO loss、beta、日志指标、预计算 reference log-prob 与 PEFT 使用方式。 | 不代表其它 TRL 版本的 API 或显存结果；pairwise validation 不能作为行为/安全质量结论。 |
| [TRL dataset formats v1.19.0](https://huggingface.co/docs/trl/v1.19.0/dataset_formats) | 官方框架文档，固定版本 | 对话偏好样本显式放 prompt 与 assistant chosen/rejected completion。 | 不证明本项目的 prompt、标签或 rubric 有效。 |
| [TRL DPOTrainer source v1.19.0](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/dpo_trainer.py) 与 [raw source](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py) | 固定 tag 源码 | 数据预处理应用 chat template；对 prompt、prompt+chosen、prompt+rejected 的 token ids 取 common prefix 确定 completion 起点；PEFT SFT adapter 会被复制为冻结 reference adapter；偏好 collator 可按 max_length 截断。 | 仅支持对 v1.19.0 实现路径的陈述，不说明后续版本行为或本机训练成功。 |
| [TRL DPOConfig source v1.19.0](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_config.py) | 固定 tag 源码 | sigmoid loss 默认值；文档说明较高 beta 对应较小的 policy/reference 偏离；`precompute_ref_log_probs` 可在训练期间不保留 reference 模型；配置及适用限制。 | 不提供适合本项目数据的最优 beta/learning rate，也不提供硬件实测。 |
| [Unpacking DPO and PPO: Disentangling Best Practices for Learning from Preference Feedback](https://proceedings.neurips.cc/paper_files/paper/2024/hash/404df2480b6eef0486a1679e371894b0-Abstract-Conference.html) | 对照研究，NeurIPS 2024 | 该研究系统分析 preference data、学习算法、reward model 和策略 prompts 等因素；报告数据和方法影响取决于实验任务与设置。适合支持“比较时控制其他因素”。 | 论文摘要的数字不能外推为 DPO/PPO 的普遍胜负，也不预测本项目结果。 |

## 研究结论边界

- TRL 的 API、PEFT reference-adapter 创建方式、beta 参数口径和 tokenization 细节仅对应所引 v1.19.0 固定文档与源码；框架升级后需要重新核对，不能把版本绑定结论写成永久接口事实。
- 论文和框架文档不能确定特定数据上的最佳 beta、学习率或训练预算，也不能证明目标硬件上的显存、耗时、稳定性或客服行为收益。
- DPO pairwise validation 指标只能说明模型对被评估比较对的拟合情况。真实行为、安全、语言覆盖和模型选择仍需匹配条件的独立评估；相关运行状态与编辑决定由 `progress/` 维护。

## 2026-12-18 补充：DPO 的 CUDA OOM 阶段记录

| 来源 | 类型/版本 | 支持内容 | 边界 |
| --- | --- | --- | --- |
| PyTorch [`torch.cuda.OutOfMemoryError`](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.OutOfMemoryError.html) | 官方 PyTorch 2.10 API 文档，2026-12-18 查阅 | 将设备内存不足异常暴露为可识别的异常类型，供 DPO runner 对这类 OOM 增加阶段性诊断 | 不证明所有 CUDA/驱动资源故障都以此 Python 类型抛出，也不保证异常后的 CUDA 统计仍然可读 |
| PyTorch [CUDA semantics / Memory management](https://docs.pytorch.org/docs/2.10/notes/cuda.html#memory-management) | 官方 PyTorch 2.10 文档，2026-12-18 查阅 | `memory_allocated`、`memory_reserved` 及高水位接口用于观察 PyTorch allocator 状态 | 统计值受 CUDA allocator 状态与 reset 时点影响；不能单独说明 OOM 根因或系统级剩余容量 |
| PyTorch [`torch/cuda/memory.py` v2.10.0](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/cuda/memory.py) | 固定 tag 官方源码，2026-12-18 查阅 | 导出 `get_allocator_backend()`，其源码返回当前 `PYTORCH_ALLOC_CONF` 选用的 allocator backend；该版本也实现 memory counters | 固定源码证明 API 在该 tag 中存在，不证明目标环境的特定 allocator/backend 或异常后 API 调用可用 |

**项目适配与证据边界：** `train_dpo.py` 现把 tokenizer/preflight、底座与 adapter 加载、DPOTrainer/reference 初始化、训练、偏好验证、checkpoint 保存、资源采样和报告写入阶段接入共享 `cuda_oom_reporting.py`。通用 `failure-report.json` 继续只记录 trainer.train/evaluate 的一般异常；识别到 `torch.cuda.OutOfMemoryError` 时另尽力写 `cuda-oom-failure-<UTC>-<PID>.json`，保留原异常、非零退出和 traceback。共享 helper 延迟导入 PyTorch，不改变调用方原有的 preflight import 路径。该路径尚未在目标容器运行，诊断项可用性、失败阶段匹配和报告落盘仍待实测。

- 检索平台与关键词：PyTorch 2.10 官方 API/CUDA semantics 文档；`torch.cuda.OutOfMemoryError`; `memory_allocated reserved max_memory_allocated`。
- 未验证：DPO tokenizer/model/reference 初始化 OOM 捕获、训练/评估时副报告写入、异常后 CUDA 查询和报告目录复用行为；需由用户目标环境实跑确认。
