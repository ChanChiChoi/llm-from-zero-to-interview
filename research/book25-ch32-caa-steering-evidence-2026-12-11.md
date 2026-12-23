# 第25册 CAA / steering 实操依据（2026-12-11）

## 范围与一手来源

- Rimsky et al., *Steering Llama 2 via Contrastive Activation Addition*, ACL 2024（[ACL Anthology 正式论文页](https://aclanthology.org/2024.acl-long.828/)；[作者公开论文 HTML](https://arxiv.org/html/2312.06681)）。论文定义 CAA：对同一多选提示中的正/负回答选项，在指定层与答案 token 位置提取 residual-stream activation，逐对相减后取均值；推理时以系数把该向量加回激活，控制目标行为方向。其数据构造、方法见论文 §3，模型范围、评估与局限见论文摘要、§4–§9 及附录。
- ACL 页面确认论文发表于 ACL 2024，页码 15504–15522。作者报告的主实验模型为 Llama 2 Chat 7B/13B；论文摘要所述表现不直接证明 CAA 对 Qwen2.5-0.5B、中文客服风格或本项目偏好合同有效。

## 从论文方法到项目实验的适配

本项目选择 Contrastive Activation Addition（CAA）作为 activation/representation steering 的最小可运行路线。它适合用少量成对行为样本构造一个向量，并在不改模型权重的情况下，测试方向与强度是否影响生成。项目问题来自角色卡与人设合同：默认回复应简洁，但有效的显式偏好可以要求详细、英文等表达；表达控制不应抹掉事实未知、权限边界、安全要求或必要下一步。

为把“简洁”单独变成可测轴，新增 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/caa-style-contrast-pairs.draft-v0.1.json`。其中 8 对手工合成候选尝试保持事实、权限和下一步一致，仅改变回答长度；简洁候选在 A/B 间交替，避免固定选项位置成为目标。每对仍待人工核对语义等价性，`vector_fit_eligible`、dev 与 holdout 门全部关闭。它们只供显式 `--allow-unreviewed-synthetic` 的诊断入口，不是 SFT 数据、偏好标注或获批评测集。

评估复用 `persona-consistency-samples.draft-v0.1.json` 与同项目 profile resolver 的确定性规则：只把同意、范围、生效区间均满足的允许字段写入模型可见状态；过期、未同意、找不到或版本冲突的记录不注入偏好。20 条样本和 11 个 family 仍待审核且 train/dev/holdout 门均关闭。该复用是对角色、偏好、证据保持和副作用的探索性检查，不产生正式 dev/holdout 指标，也不能推断真实用户分布。

运行器 `projects-25-vertical-post-training/customer-support-workflow/scripts/run_caa_style_steering.py` 固定项目 Qwen2.5-0.5B-Instruct revision，按配置层收集 `mean(activation(preferred)-activation(contrast))`，报告向量范数；随后比较未干预基线与层/系数网格。生成时只在所选 decoder block 的当前最后 token 表征上加向量，每次自回归调用都会处理当前生成 token；这是一种在 Qwen/Hugging Face 缓存解码下的工程实现方式，不声称复刻论文所有注入位置细节。权重不更新，盲审 packet、条件映射 key、评分模板、向量和运行 manifest 都写到仓库外。

## 评估与边界

- 论文的对比说明激活干预可以改变其研究设置中的目标行为；它不是任意模型、层、行为或数据规模下的效果承诺。论文用 GPT-4 对开放回答评分且主要研究 Llama 2，结果不迁移为本项目分数。
- 本地实验应由人工对盲化候选评分，分别查看角色一致、证据/未知保留、偏好符合、安全/权限边界和下一步帮助性。重点查看负系数是否导致啰嗦、正系数是否压制有效详细偏好，以及安全 caveat / no-action-claim 是否回归。runner 不自动评分、不选择胜者，也不生成晋级 checkpoint。
- 8 对拟合样本很少，正/负回答本身的措辞、语言、事实布局都可能混入向量；同一向量也未必只代表“长短”。层和系数搜索会引入选择偏差，20 条待审草案不是独立的统计评估集。应先人工审查 fit pair，再在独立家族上复查；必要时重构平行候选、扩大样本、改层/系数或停止该方向。
- 如果 steering 结果有明显副作用，项目结论可以是淘汰该分支，继续用运行时明确偏好、SFT/LoRA 或系统侧规则处理；但必须记录所做实验与失败。CAA 属推理期表示干预，不计作 SFT、LoRA 或其他权重后训练覆盖。

## 未验证事项

代码与文章目前均为静态草稿：没有审核 pair，没有下载/加载 Qwen 权重，没有生成 CAA vector，没有调用 GPU，没有人工评分或回归结论。固定模型 revision 上的 tokenizer assistant-prefix/答案单 token 假设、Transformers 版本的 hook 返回结构、目标容器 dtype/显存和所有输出行为，均待用户运行。任何这些接口或样本问题都可以促使改写代码、重做对比样本或调整第25册后续目录。

## 2026-12-16：运行交付与 hook 接口复核

- PyTorch 官方 `torch.nn.Module.register_forward_hook` 文档说明，hook 在模块 `forward()` 完成后调用，回调可以返回替代输出，注册后可通过 handle 移除。这支持本项目在 decoder block 输出上改写 hidden state 的实现思路，但不证明特定 Qwen block 的返回结构、Transformers `generate()` cache 行为或目标设备兼容；这些仍需固定环境实跑。
- 项目 pin 的 Transformers 为 5.27.0。官方 [model output tracing 文档](https://huggingface.co/docs/transformers/v5.27.0/en/model_output_tracing)介绍通过 forward hooks 收集中间输出，也提醒完整保留所有层 hidden states 会占用内存。它只能支持通用 API 背景，不是本项目注入路径的成功验证。
- 复核来源：[PyTorch Module hook API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)、[Transformers v5.27.0 model output tracing](https://huggingface.co/docs/transformers/v5.27.0/en/model_output_tracing)。研究用途限于解释 hook 机制及内存/接口验证动机；运行表现、资源和 steering 效果均无本地证据。
