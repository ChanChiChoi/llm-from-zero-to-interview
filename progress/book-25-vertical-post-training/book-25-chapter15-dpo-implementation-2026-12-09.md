# 第25册第十五章 DPO 实操交付（2026-12-09）

## 本轮改动

- 新增第十五章正文，沿客服流程建议项目解释 DPO 的 policy/reference、偏好 pair 目标、chat template、数据准入、LoRA/全参数运行、训练诊断和与 PPO-RLHF 的工程取舍。
- 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py` 与 `requirements-dpo.txt`，固定 TRL 1.19.0、Transformers 5.27.0、PEFT 0.22.0、Accelerate 1.16.0、Datasets 4.7.0；可从全参数 response SFT checkpoint 或兼容 LoRA adapter 起步。
- DPO 输入复用第十三章的 `reward-preference-dataset-v0.2` train/validation manifest 和 family split，以便偏好数据与 RM/PPO 分支可对照。脚本会验证 approved human-preference 状态、target mode、候选文本 hash、manifest 与 split hash、family/prompt 隔离及 SFT 起点 lineage。
- `--preflight-only` 使用 TRL 固定版 tokenization/common-prefix 规则扫描 chosen/rejected 长度和 prompt 边界；超长/边界异常样本会拒绝训练。训练结果保存 reference 配置、数据/模型 hash、日志、pairwise metrics、资源峰值和失败报告。
- 新增 DPO 研究证据条目；同步第25册目录、项目 README 和实操覆盖台账。

## 状态与证据边界

- 当前四对手写 pilot 仍为 `pending_review`，没有可用 canonical 偏好训练数据；响应型 SFT 数据和 checkpoint 也未获批/未运行。因此本轮没有运行 preflight、模型下载、推理、训练或评估，没有本地 DPO 结果。
- 代码只做静态审阅。依赖与 CUDA/目标容器兼容性、训练显存/时长、TRL checkpoint 导出和用户机器行为均待实跑；DPO 在覆盖台账中的状态仍为“待实操”。
- 当前 15.1–15.5 大纲可承载已知机制、数据合同、运行、诊断和 PPO 对照，所以本轮未增删节或改写目录。用户再次确认：总纲可以优化；每章内部目录和是否插入新章，都要等后续实际数据、运行、评估暴露问题时更新，当前章节数、标题和章纲均不是冻结标准。真实数据预检、训练故障、SFT/reference 兼容或独立评估若显出单独教学的新攻关点，就调整小节或增章，并同步目录、章纲、正文及台账。

## 研究入口

- DPO 原论文与 TRL v1.19.0 固定版文档/源码见 [`book25-ch15-dpo-evidence-2026-12-09.md`](../../research/book-25-vertical-post-training/book25-ch15-dpo-evidence-2026-12-09.md)。
- 正文：[`15-DPO直接偏好优化.md`](../../book-25-vertical-post-training/chapters/15-DPO直接偏好优化.md)。
- 运行入口：`projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py`；依赖：`projects-25-vertical-post-training/customer-support-workflow/requirements-dpo.txt`。

## 后续接续

1. 等 Chapter 12 的候选 prompts、SFT targets、人工偏好 sidecar 和评估样本获审核，形成有足够独立 family 的 canonical preferences；不要将当前手写 pilot 当训练结果。
2. 用户在目标容器完成 response SFT 和 LoRA/full preflight 后，再运行 DPO 的 `--preflight-only`，核对 tokenizer、长度、family、data/model hash 与剩余磁盘/显存。
3. 运行 DPO-LoRA 与全参数候选分支，记录成功或失败的实际日志、显存、时长、产物 hash、pairwise validation 与独立盲评；由用户回传结果后再更新取舍和目录。
4. 对照 RM/PPO 时保持兼容 SFT 起点、同一偏好 train/validation split 和同一独立 holdout；不得将 implicit reward accuracy 当行为安全评分。

## 最后静态核校

- 按固定版 TRL 1.19.0 DPOConfig 源码补清 beta 解释：该版本文档写明 beta 越大，policy 相对 reference 的偏离越小；正文仍注明具体项目效果需要控制变量实测。
- 区分 `preflight-report.json` 与实际训练产物，并把 `failure-report.json` 的覆盖范围限定为 `trainer.train()` / `trainer.evaluate()` 异常；模型加载和 trainer 初始化异常仅抛出终端错误。
- 完成脚本 AST 语法解析、目标 Markdown 的本地链接与代码围栏检查、相关文件尾随空格检查，以及已跟踪目录/README 文件的 `git diff --check`。没有执行依赖安装、模型下载、preflight、推理、训练或评估。

## 2026-12-18 补充：DPO OOM 失败阶段旁路报告

- 回看 DPO 执行入口发现，现有 `failure-report.json` 只在 `trainer.train()` 和 `trainer.evaluate()` 异常路径写出；底座模型加载、LoRA adapter 加载、TRL DPOTrainer/reference 初始化、最终 checkpoint 保存等阶段没有独立 OOM 诊断。
- 新增共享 `projects-25-vertical-post-training/customer-support-workflow/scripts/cuda_oom_reporting.py`，以懒加载 PyTorch 的捕获器覆盖 raw-action SFT、PEFT、response-SFT 与 DPO。DPO OOM side report 记录阶段、运行参数、模型/偏好摘要、allocator/GPU 可用快照、入口与 helper hash；只识别 `torch.cuda.OutOfMemoryError`，然后重抛异常。训练/验证的一般异常仍保留原有 `failure-report.json`，现在含 phase 字段，且失败报告写入错误不覆盖原始异常。
- 更新第十五章、项目 README、后训练覆盖台账和 DPO 研究记录。正文区分一般训练失败报告与 CUDA OOM 阶段报告；没有扩大 DPO 技术目标或改变章结构。
- **静态核验：** raw-event SFT、PEFT、response-SFT、DPO 四个 runner 与 helper 通过 AST 解析；目标文本文件无尾随空白；相关 tracked 文件 `git diff --check` 通过。目标容器未运行，未执行 Torch import、tokenizer、preflight、模型加载、训练或评估；helper 的 OOM 分类、落盘和异常后显存查询仍待目标环境实测。
- **结构原则与交接：** 总纲、目录、章节拆分仍是工作版本。本轮不凭静态疑虑新增章节；若真实 DPO 运行的 reference/显存失败形成独立攻关内容，再按实际报告决定扩充 15.3 或调整相邻章节。
