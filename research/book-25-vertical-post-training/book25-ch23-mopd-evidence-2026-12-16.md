# Multi-Teacher On-Policy Distillation（MOPD）研究记录（2026-12-16）

## 研究问题与证据范围

核对第五册后训练术语中提到的多教师 on-policy distillation，确认该方法如何连接领域 RL teacher、共同 SFT 起点、student rollout 和教师反馈；重点摘录论文给出的两种目标实现及其报告边界。本记录只保存论文来源、方法定义和作者实验主张，不表示本项目已运行或复现论文。

## 核心方法

- Ma et al., [“MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training,” arXiv:2606.30406v1](https://arxiv.org/html/2606.30406v1), 2026-06-29。查阅 §§1、3.1–3.3、4.1–4.4 及 Appendix A.2 hyperparameters。
- 论文把流程组织成三阶段：先以广覆盖 SFT 获得统一 checkpoint；每个目标领域从相同 SFT checkpoint 独立进行领域 RL 得到专家 teacher；student 再从该 SFT checkpoint 初始化，在多领域 prompt 上生成自己的 trajectory，并将每条 prompt 路由到其领域 teacher。teacher 对 student trajectory 的 token 分布评分，student 以 per-token reverse KL 更新。领域 RL 可采用与领域相符的不同 recipe，作者强调 teacher runs 彼此独立。
- 作者将 MOPD 与四类整合方式比较：Mix-RL 联合训练、按顺序进行的 Cascade RL、用教师 rollout 做离线 SFT 的 Off-Policy Finetune、参数空间 merge。论文讨论前两种的跨域干扰/顺序遗忘、离线 imitation 的 exposure mismatch 和权重合并的不稳定。这些是方法动机与作者分析，不是对所有领域或任务的普遍结论。

## Reverse-KL 的两种实现

对 prompt $x$、student rollout $y=(y_1,\dots,y_T)$ 和由领域 $d$ 路由来的 teacher $\pi_{\phi_d}$，论文的基础目标是沿 student trajectory 逐 token 最小化 reverse KL，并对每条 trajectory 按 $1/|y|$ 取平均：

```math
\mathcal{L}_{\mathrm{rev\text{-}KL}}=\mathbb{E}_{x,\,y\sim\pi_\theta}\left[\frac{1}{|y|}\sum_t\sum_v\pi_\theta(v\mid x,y_{1:t-1})\log\frac{\pi_\theta(v\mid x,y_{1:t-1})}{\pi_{\phi_d}(v\mid x,y_{1:t-1})}\right].
```

### Policy-gradient implementation

论文把 sampled-token reverse-KL 梯度写成 REINFORCE/PPO 风格项，以 teacher/student sampled-token log-probability 差作为逐 token advantage：

```math
\hat A_t=\mathrm{sg}\left[\log\pi_{\phi_d}(y_t\mid x,y_{1:t-1})-\log\pi_\theta(y_t\mid x,y_{1:t-1})\right],\qquad
\hat A_t^{\mathrm{clip}}=\mathrm{clip}(\hat A_t,-A_{\max},A_{\max}),
```

```math
\mathcal{L}_{\mathrm{PG}}=-\mathbb{E}_{x,y}\left[\frac{1}{|y|}\sum_t\hat A_t^{\mathrm{clip}}\log\pi_\theta(y_t\mid x,y_{1:t-1})\right].
```

其中 `sg` 表示停止梯度。其监督只使用 student 实际采到的 token；两侧 clip 用于限制该 advantage 幅度。Appendix A.2 报告 $A_{\max}=5$，这是论文配置，不是其他模型、数据或项目的通用默认值。

### Corrected top-k distillation

论文在 teacher top-k token 集合上采用带一阶修正项的 generalized-KL 目标：

```math
\mathcal{L}_{\mathrm{TopK}}=\mathbb{E}_{x,y}\left[\frac{1}{|y|}\sum_t\sum_{v\in\mathrm{TopK}_{k}(\pi_{\phi_d})}\left[\pi_\theta(v)\log\frac{\pi_\theta(v)}{\pi_{\phi_d}(v)}-\pi_\theta(v)+\pi_{\phi_d}(v)\right]\right].
```

作者说明额外的 $-\pi_\theta(v)+\pi_{\phi_d}(v)$ 项校正 top-k 截断偏差，使截断目标在选中 token 上师生概率相等时达到最小值；简单截取 reverse-KL 再归一化不具备同一性质。Appendix A.2 的 top-k 设置为 $k=64$。作者还指出 top-k teacher-prefill payload 比传输完整词表分布小；这项系统收益依赖服务/通信实现，单纯在本地保留 full logits 的 trainer 不会自动复现。

## 本地 rollout 的采样配置核验

`projects-25-vertical-post-training/customer-support-workflow/requirements-distillation.txt` 固定 Transformers 5.27.0。该 revision 的 [`_get_logits_processor`](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/generation/utils.py#L1543-L1546) 仅在 `top_k` 非 `None` 且不等于 `0` 时加入 `TopKLogitsWarper`；因此本项目向 `generate()` 明确传入 `top_k=0` 可以关闭该版本默认的 top-k 截断。与同样显式传入的 `temperature=1`、`top_p=1` 配合，解决了本地 MOPD rollout 可能误用 GenerationConfig 默认 top-k 的问题。此源码证据只核实 Transformers 5.27.0 的 top-k 处理，不证明其他 logits processor、模型自定义 generation config 或其他 Transformers 版本均不会改变采样分布。

## 作者报告与适用边界

- 论文主实验使用 Qwen3-30B-A3B，覆盖 Math、Instruction Following 和 Software Engineering；其对比指标按每域 SFT student 到 RL teacher 的 headroom 做归一化。作者在此设置下报告 MOPD 的 normalized score 为 0.9373，Mix-RL 为 0.8818。实验数值绑定该模型、域、训练数据和评估集，不能外推成小模型客服收益。
- 论文另报告把流程应用到 MiMo-V2-Flash，并给出不同 benchmark 上 student、teacher、MOPD 的分数。作者的工厂/产品部署描述支持“有一个工业规模应用报告”这一事实，不支持本地单卡同步 runner 具有相同规模或系统性能。
- §4.4.2 作者报告其 same-origin teacher 设置下 distillation 初始 KL 较低、优化较稳定；用分布差别很大的 external teacher 替代时观察到退化/发散。该结论来自论文的 Qwen3 设置，不能表述为所有 teacher/student 必须同源的定理。工程实验应保持 source SFT hash，并在 deviation 时单独记录。
- §3.3 描述异步 teacher prefill service 与 rollout sampling 重叠，并报告其部署中 teacher prefill 几乎没有可测 wall-clock overhead。这个结论取决于作者的 serving 架构和并行资源；单 GPU 顺序加载/评分需要自己测量 teacher load、prefill、student generation、总时长和峰值显存。
- 两个 MOPD objective 的比较在作者固定 teacher/data budget/hyperparameter 的实验中接近，但论文仍报告了不同领域上的差别。不能因公式都实现就选定其一，应按同起点、同 prompts、同预算的领域行为评估决定。

## 缩写消歧

第五册第17章还介绍另一项题名为 [“Multi-Rollout On-Policy Distillation via Peer Successes and Failures”](https://arxiv.org/abs/2605.12652) 的方法，并指出它也会被写成 MOPD。这里的论文全称是 **Multi-Teacher On-Policy Distillation**（arXiv:2606.30406）。书稿、覆盖表和引用应优先写全称或 arXiv ID，不能仅凭 MOPD 三个字母推断同一方法。
