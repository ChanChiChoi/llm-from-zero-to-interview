# 第二十四册第 62 章：EAGLE 与 EAGLE-3 研究记录

## 研究范围与检索

- 检索日期：2026-12-09。
- 问题范围：用一条候选树解释 EAGLE/EAGLE-2/EAGLE-3 的候选表示、draft 和 target 的分工、分支核验、随机采样与回滚；比较它们和独立 draft model 的系统取舍，并给出可执行的版本/工作负载验收方法。
- 检索词：`EAGLE speculative sampling feature uncertainty paper`、`EAGLE-2 dynamic draft tree context-aware`、`EAGLE-3 training-time test direct token prediction multi-layer feature fusion`、`vLLM EAGLE3 draft model serving docs`、`EAGLE tree verification beginner tutorial`。
- 复用入口：[推测解码正文研究证据：SGLang serving 路径](book24-speculative-decoding-evidence-2026-12-09.md)和[第二十四册推测解码与协议适配证据](book24-speculation-and-protocol-evidence-2026-12-02.md)。本轮重新核对论文和 vLLM 当前入口；发现并修正旧研究记录中的 EAGLE arXiv 链接错误：2306.08007 指向另一篇神经形态计算论文，EAGLE 正确入口为 2401.15077。

## 可支持的正文判断

1. **EAGLE 改变候选来源，不取消 target 核验。** 原始 EAGLE 在 draft 阶段使用 target 的中间表示，并把前移一位的 token 信息送入候选模块，以应对采样后不同 token 分支带来的 feature 不确定性。target 仍负责核验，并按 speculative sampling 规则决定正式输出。
2. **EAGLE-2 改变候选树的构造。** 它根据当前 draft 的置信度估计候选节点的接受可能性，动态扩展较有希望的分支并重新排序；这是上下文相关树形调度设计，不是把 draft model 换成另一个模型。
3. **EAGLE-3 改变 draft 的训练和表示路线。** 论文提出去掉 feature prediction constraint，直接预测 token，融合 target 的低、中、高层表示，并在训练期间模拟多步生成、把 draft 自身的输出反馈到后续步骤。EAGLE-3 论文描述其兼容 EAGLE-2 的 draft-tree technique；这不代表每个 serving runtime 都支持相同组合。
4. **树核验需要分支感知的 attention 和采样逻辑。** target 核验树上的候选时，分支 token 不能互相作为上下文；每个候选只允许看到自己祖先路径。随机采样的接受与修正要遵循树算法，不能把线性候选的逻辑无条件套给树。
5. **树上的 acceptance rate 分母容易误导。** 原始 EAGLE 论文指出，树的同一位置可能提出多个 token，但最终只接受一条路径上的 token，简单的 accepted/proposed rate 不适合作为树的独立效果结论。报告应给出核验轮次、提议节点、最终提交 token、有效接受长度和各自分母。
6. **EAGLE 仍有独立候选模块与紧密接口成本。** 它不是完整的小型 draft LLM，但仍需训练/加载候选模块，并依赖 target hidden feature、layer 对齐、token embedding/LM head、位置编码及 runtime 实现；不能把“附加 head”理解成零成本或通用可插拔。
7. **部署和比较必须绑定版本与 workload。** vLLM 当前 EAGLE 文档分别示范 EAGLE、EAGLE-3 draft checkpoint，以及将 EAGLE-3 draft 打包在 target checkpoint 子目录中的用法。文档是当前接口入口，不是任意 checkpoint/硬件已经验收的证据。vLLM 工程博客也报告其测试中最佳候选长度随模型与任务变化；其测试条件不能推广到其他环境。

## 来源、阅读位置与用途

| 来源 | 版本/位置 | 本章用途 | 证据边界 |
| --- | --- | --- | --- |
| [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://proceedings.mlr.press/v235/li24bt.html) | Li et al., ICML 2024；§2、§3.1–3.2、§4.1、§4.3、实验指标说明 | 支持 target 特征上的自回归 draft、前移 token 消歧、树候选、tree attention 和树上验证 | 方法与论文实验限其模型、任务、采样、batch 与实现；论文明确树上的简单 acceptance rate 不适合作为通用指标 |
| [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) | Li et al., 2024；§3.2、§4.1–4.2 | 支持依据上下文和 draft confidence 动态扩展、重排树节点，以及分支只看祖先的 attention mask | 论文算法设计与实验，不是当前 serving release 的支持矩阵 |
| [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) | Li et al., NeurIPS 2025；§1、§2.2、§3.1–3.2、§4 | 支持直接 token draft、多层特征融合、training-time test、与 EAGLE-2 draft-tree technique 的关系 | 论文报告数字限其模型、数据、任务、batch、硬件和 runtime；不作为通用加速保证 |
| [vLLM EAGLE Draft Models](https://docs.vllm.ai/en/latest/features/speculative_decoding/eagle/) | vLLM `latest` 文档；2026-12-09 检索 | 支持当前 EAGLE/EAGLE-3 配置形状、draft checkpoint 和 target 子目录打包方式 | `latest` 会变；必须按固定 release、target 和 draft artifact 核验 |
| [vLLM Speculators：Eagle-3](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/algorithms/eagle3/) | Speculators stable 文档；2026-12-09 检索 | 作为 EAGLE-3 从训练/评估到 vLLM serving 的实践入口 | 支持模型表和命令依赖该项目版本及其验证环境 |
| [Exploring Speculative Decoding in vLLM on AMD GPUs](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus) | vLLM 工程博客，2026-08-23；EAGLE-3 与 tuning sections | 支持先用 checkpoint 建议做起点、按 workload 测量 proposal length 和性能的工程讲解 | 文章数据限所列模型、数据集、AMD MI300X/MI355X、ROCm 与 vLLM 配置；不外推加速数字 |
| [原始链接核验：arXiv 2306.08007](https://arxiv.org/abs/2306.08007) | arXiv 元数据页，2026-12-09 核对 | 证明旧稿所用 ID 对应另一篇题为 “Leveraging dendritic properties to advance machine learning and neuro-inspired computing” 的论文 | 仅用于识别并纠正错误链接，不作为 EAGLE 技术依据 |

## 讲解选择与未验证项

- 正文组合使用一条 draft tree 的全貌、同一请求上的 A/B 分支轨迹、独立 draft 与 EAGLE 的资源/接口对照，以及正式/临时状态表。树图说明分支结构，执行轨迹说明如何选中一条分支；二者不能互相替代。
- 先用直白过程解释 EAGLE 的特征预测与 token 分支，再对照 EAGLE-2 的动态树和 EAGLE-3 的直接 token、多层特征、训练时模拟，避免按论文年份堆公式。
- 用 A/B 标签代表教学用 token 节点；示意文本不表示 tokenizer 一定以词语切分。所有节点/接受数字都是教学设定，不冒充模型测试结果。
- 未下载权重、转换 checkpoint、启动 vLLM/SGLang、验证树 mask/grammar/rollback、跑 benchmark 或核验目标 GPU。命令来自当前文档且是配置形状示意，不是本地执行记录。
