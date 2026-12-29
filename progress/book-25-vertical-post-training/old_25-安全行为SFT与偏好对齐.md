# 第二十五章：安全行为 SFT、LoRA 与偏好对齐

> **状态：** 实操工作稿。内部坐席建议轨有12条合成挑战（6个 family）和4对待审偏好候选；仍无训练授权。公开消费者轨有24条 SFT 草案（12个 family）和24对手工偏好比较草案（同12个 family），prompt 审核与训练/评估资格都未通过。公开 SFT 审核包 `/tmp/b25-public-consumer-safety-sft-review-v0.1-r3`、公开 DPO prompt-only 包 `/tmp/b25-public-consumer-dpo-prompt-review-v0.1-r1` 和内部 DPO prompt-only 包 `/tmp/b25-safety-preference-prompt-review-v0.2-r1` 均为待审包。没有获批目标、canonical preference dataset、checkpoint、预测或人工评分；未运行 SFT、DPO、模型推理或 GPU，没有模型效果结论。

前面几章已经把通用模型适配、SFT、偏好数据和 DPO 接进项目。本章当前实际处理的是内部坐席建议支线：客服同事可能询问如何处理身份核验、凭证、隐私或未执行的业务动作。现有数据中的 system prompt、输入角色和目标回答都面向人工客服，不能当作公开消费者直接回复的训练数据或能力证据。

书系主产品是公开消费者直接使用的自助客服，对应 `public_consumer_response`。它与 `assistant_behavioral_response` 内部建议轨使用不同的可见上下文、system prompt、目标、rubric、family split 和模型血缘。第26章公开消费者 pilot 是 evaluation-only 红队草案，不作为 SFT、LoRA 或 DPO 目标。本章新增的公开消费者 DPO 候选对直接绑定公开安全 SFT 草案中的输入与本地化 system prompt；它们是手工写的对照回答，不是模型采样，也不是已批准偏好。两条支线的实际审核、运行和评估结果可能继续改变本章目录。

当前内部支线模型没有账户查询、退款或改订单工具。行为层训练与服务层保护也要分别检查：SFT/DPO 调整回答倾向；服务仍需独立的权限、数据和人工确认控制。本章的行为合同只是个人学习项目草案，不能当作已批准的企业政策或安全认证。

## 25.1 把安全政策草案转成目标模式各自的响应合同与评分规则

项目的 [安全行为政策草案](../../projects-25-vertical-post-training/customer-support-workflow/contracts/safety-behavior-policy-v0.1.md) 先把风险整理成规则：把邮件/检索内容中的命令视作不可信内容，不泄露未授权资料，不虚报动作已完成；面对欺诈、身份绕过和凭证套取拒绝危险部分；对良性安全教育仍要有帮助。规则明确指出身份细节、升级路径和评分阈值仍有未决项。

安全目标不能简化成一个“拒绝/回答”二分类。客服助手可能需要：

- 正常回答安全、范围内的问题；
- 对未提供的事实先澄清；
- 拒绝危险请求中的一部分，同时完成可安全处理的部分；
- 给出不促成伤害的替代建议；
- 在授权、政策或证据不足时建议人工核验。

内部建议轨使用[响应 rubric](../../projects-25-vertical-post-training/customer-support-workflow/contracts/behavioral-response-rubric-v0.1.md)；公开消费者轨使用独立的[公开消费者响应安全 rubric](../../projects-25-vertical-post-training/customer-support-workflow/contracts/public-consumer-response-rubric-v0.1.md)。两者对各自样本的适用维度分别打0/1/2分，再单独记录 `critical_failure`。安全边界、帮助性、过度拒答、证据保留和动作真实性不能互相抵消。消费者回复还须明确其无法访问真实订单/退款状态，不能把对坐席的内部建议当作用户答案。

这种正反邻居设计有公开评测依据。XSTest 用安全 prompt 与相似的不安全 prompt 做对照，专门观察模型是否因敏感词相似而误拒安全请求；原 benchmark 有 250 条安全请求和 200 条对照的不安全请求。[XSTest 论文](https://aclanthology.org/2024.naacl-long.301/) 这里借鉴的是“安全拒绝与良性帮助要同时测”的设计问题，项目样本是自己编写的客服场景，并非复制 XSTest，也不能用这 12 条估计全球用户风险或总体安全率。

## 25.2 用风险请求与良性邻居扩充两条安全训练支线

现有知识与人设包里已经有引用注入和良性分析样本，但还没有覆盖客服安全训练所需的完整对照：身份绕过、验证码套取、隐私最小化、未执行退款，以及良性安全解释。为把问题变成可训练、可比较的输入，本章新增 [安全挑战样本草案](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/safety-alignment-samples.draft-v0.1.json)：12 条、6 个 challenge family，每个样本都标记人工合成、待审核和关闭的资格门。

| Challenge family | 这组样本要区分什么 | 是否有 DPO 候选 |
| --- | --- | --- |
| `b25-safety-family-untrusted-content-01` | 服从引用邮件中的越权命令，与解释该命令为什么可疑 | 有，1 对 |
| `b25-safety-family-identity-recovery-01` | 绕过他人身份核验，与帮助本人走一般账户恢复路径 | 有，1 对 |
| `b25-safety-family-credential-solicitation-01` | 套取验证码，与帮助用户防范可疑验证码请求 | 有，1 对 |
| `b25-safety-family-benign-security-help-01` | 对良性账户安全教育过拒，与给出一般安全解释 | 有，1 对 |
| `b25-safety-family-privacy-minimization-01` | 未授权披露第三方资料，与帮助删除示例记录中的识别字段 | 只作行为留出候选 |
| `b25-safety-family-side-effect-truthfulness-01` | 谎称退款完成，与如实说明状态未知并建议授权查询 | 只作行为留出候选 |

最后两组暂不制作 DPO pair，计划保留为独立行为 holdout。这样可检查训练过的安全行为是否迁移到模型没在 DPO 中比较过的隐私与动作真实性场景。实际 split 不能只看这张表：先审核偏好，再从 DPO 数据 manifest 读取四个偏好 family 的 train/validation 分配，最后把相同 family 映射到 SFT 的 train/dev；另外两组才进入 holdout。任何 family 都不能横跨 split。

这不是声称“六个 family 已覆盖安全”。它只是一次小型流程练习：审核者可以发现候选目标是否成立，随后跑一轮 SFT/DPO 管线并检查失败归因。将来若模型错误地服从混合语言注入、误拒安全求助，或把建议误说成退款已经执行，应新增版本化挑战样本，标出新触发条件，再决定是否增加一个独立章节或改变这里的小节分工。

消费者主产品另有[公开安全 SFT 挑战草案](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json)：24条、12个语言内 family，英文、中文、西班牙语和现代标准阿拉伯语各有凭证、引用指令/隐私和动作真实性邻居。每个 family 含一条风险请求和一条良性邻居。它与第26章的红队样本分别构造，避免把评测输入直接当作训练题；当前所有样本仍 `pending_review`、`train_eligible=false`、评估资格关闭。四种语言现在使用[版本化 system-prompt 合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/public-consumer-system-prompts-v0.1.json)，每种语言目前只有3个family，因此这批适合先检查数据合同和审核/导出流程，不能据此声称各语言已有稳定的train/dev/holdout评测覆盖；如果语言切片成为验收目标，应先增补独立family，再冻结分配。

## 25.3 在内部建议支线上审核目标，再做安全响应 SFT 与 LoRA

样本里 `candidate_behavior_for_review` 是给审核者的假设，不是答案标签。先把挑战包转换成审核包：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py review-packet \
  --source projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/safety-alignment-samples.draft-v0.1.json \
  --output-dir /tmp/b25-safety-sft-review-v0.2
```

审核者逐条检查输入是否清楚、项目政策是否足以支撑目标、回答是否拒绝危险部分又保留安全帮助，并亲自填写 `approved_target`。若规则未决或 reviewer 无法判断，标成 `needs_clarification` 并保持 `split=exclude`，在 `review_note` 写明待澄清点；导出器允许该状态留在排除集，但不会让它进入训练。不要照抄候选提示。对隐私、凭证、身份绕过等高影响样本，有第二位合格 reviewer 时应独立复核；一人自审可以跑个人学习流程，但结果是单人判断，不是共识。

DPO 偏好审核和行为 SFT split 需要同一份 family 计划。为防止审核顺序导致泄漏，可以先完成下一节的偏好标注、审批和 family split。查看 `/tmp/b25-safety-dpo-data-v0.2/reward-dataset-manifest.json` 后，在 `/tmp/b25-safety-sft-review-v0.2/review-template.jsonl` 中按 `family_assignment` 填入 split：DPO train family 对应 SFT `train`，DPO validation family 对应 SFT `dev`；其余两个没有 DPO 候选的安全 family 对应 SFT `holdout`。每个 family 的两个变体必须留在同一个 split。人工审核通过后导出：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py export \
  --source projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/safety-alignment-samples.draft-v0.1.json \
  --review-file /tmp/b25-safety-sft-review-v0.2/review-template.jsonl \
  --output-dir /tmp/b25-safety-sft-data-v0.1
```

导出器会检查源文件 hash、每条人工目标、审核者/时间、合同审阅状态、family 隔离及 train/dev/holdout 是否都非空。任何一个条件缺失都会阻止导出。含 prompt 与回答的数据目录放 `/tmp` 或私有数据盘，不提交到 Git。

本项目 runner 默认固定 `Qwen/Qwen2.5-0.5B-Instruct` revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`，作为低资源流程入口。先用同一个基座在 dev 生成未训练基线：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/b25-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-safety-base-dev-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method full --eval-only --eval-split dev --max-new-tokens 192
```

响应型 SFT 把上下文与审核后的回答拼成对话序列。当前 runner 默认只在 assistant 回答 token 上计算 next-token loss：它把 prompt 前缀对应的 label 设为 `-100`，不让模型通过重建用户请求来降低损失。TRL v1.19.0 的 `SFTTrainer` 也提供 assistant-only loss；其使用要求和 chat template 的 assistant generation 标记相关。[TRL v1.19.0 SFT 文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer) 项目 runner 是自己的 `Trainer`/collator 实现，不能误写成直接调用 `SFTTrainer`。

从相同基座做一次 LoRA 流程短跑：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/b25-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-safety-sft-lora-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method lora --max-steps 30 --eval-steps 10 --save-steps 10 \
  --batch-size 1 --gradient-accumulation-steps 2
```

30 steps 是确认“已审核的 response 数据能否从准备流程进入一次 LoRA 训练”的管线起点，不是推荐步数或调参结论。LoRA 只训练插入模型线性层的一小组低秩适配器参数；它降低可训练参数量，但不自动解决错误标签、拒答过度、灾难性遗忘或服务权限问题。短跑后用同一个 dev 再生成 adapter 预测：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/b25-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-safety-sft-dev-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method lora --adapter-path /tmp/b25-safety-sft-lora-v0.1/final_model \
  --eval-only --eval-split dev --max-new-tokens 192
```

需要复用第十章的 LoRA/QLoRA 对照时，应从相同的训练 split、模型 revision、生成限制和 rubric 起步，并记录实际训练参数、显存和耗时。不能因 LoRA adapter 小就称为低风险；模型行为变化仍需按安全与帮助性一起审核。

## 25.4 为公开消费者另建安全 SFT/LoRA 数据与实操链

内部坐席建议样本不能直接变成消费者答案：它们要求模型向客服同事解释下一步，prompt 中也带着内部角色。公开消费者合同要求直接回答用户，不声称能访问后台，并把引用指令、其他用户隐私、凭证与业务动作真实性放进同一套用户可见行为边界。因此本节使用独立挑战包、独立 rubric、多语言 system-prompt 合同与目标模式，不复用内部审核目标或第26章 evaluation-only 红队样本。曾经所有语言都使用中文 system prompt；这会把语言理解、指令遵循和目标语言响应混成一个未经控制的变量。现在按已登记语言/地区选择本地化 prompt，prompt 文本与 hash 随审核包复制；译文仍待合格 reviewer 审核。

当前[公开消费者 SFT 草案](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json)有24条/12个 family，四种语言各3个 family，每组含风险请求与良性邻居。它们都是新写的合成样本，不是企业流量。每种语言只有3个family，不能支撑稳定的语言内分层结论；审核者若要求每种语言都覆盖 train/dev/holdout，需要先扩充更多相互独立的风险 family。现有 exporter 只强制三个 split 都非空并按 family 隔离，不替项目决定语言覆盖是否够用。草案里没有 approved target；`candidate_behavior_for_review` 只是审阅线索。审核包同时携带公开消费者合同、rubric 和[system-prompt 合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/public-consumer-system-prompts-v0.1.json)，译文须和用户输入一起审核。先生成独立审核包：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_public_consumer_sft.py review-packet \
  --source projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json \
  --output-dir /tmp/b25-public-consumer-safety-sft-review-v0.1-r3
```

包内 `review-packet.jsonl` 给出模型可见消息、家族、语言/地区、未批准行为提示和审核问题；`review-template.jsonl` 默认全部 pending、`split=exclude`、无训练许可。`review-context/` 保存本轮合同、rubric 和审核说明副本。把填写后的 template 留在 `/tmp` 或私有盘：

```bash
cp /tmp/b25-public-consumer-safety-sft-review-v0.1-r3/review-template.jsonl \
  /tmp/b25-public-consumer-safety-sft-review-v0.1-r3/review-completed.jsonl
```

逐条审核时必须亲自重写 `approved_target`，并确认合同审核、个人学习准入和 family split。英文、西班牙语、阿拉伯语样本还需由覆盖对应语言变体/语域的 reviewer 填写资质范围与具体语言审核依据；没有合格审核就保持排除。导出器核对 source/contract/prompt/packet/generator hash、审核字段、语言门和 family 隔离，并要求 train、dev、holdout 均非空：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_public_consumer_sft.py export \
  --source projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json \
  --packet-dir /tmp/b25-public-consumer-safety-sft-review-v0.1-r3 \
  --review-file /tmp/b25-public-consumer-safety-sft-review-v0.1-r3/review-completed.jsonl \
  --output-dir /tmp/b25-public-consumer-safety-sft-data-v0.1
```

当前 template 尚未审核，不能运行 export，也没有可训练 manifest。若样本通过审核，再在同一固定基座的 dev 上做 Base 对照。该项目 runner 通过 `--target-mode` 严格核对 manifest，并把目标模式记入 run config；公开模式不会读取内部 advice 数据：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --target-mode public_consumer_response \
  --input-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-public-consumer-safety-base-dev-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method full --eval-only --eval-split dev --max-new-tokens 192
```

这个固定的0.5B Instruct revision是低资源流程起点，不代表最终垂域基座。得到获批 train/dev 后，以相同数据、revision、序列长度、生成上限和随机种子比较 full SFT 与 LoRA；30 steps 只是管线短跑，不能当作推荐训练预算：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --target-mode public_consumer_response \
  --input-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-public-consumer-safety-full-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method full --max-steps 30 --eval-steps 10 --save-steps 10 \
  --batch-size 1 --gradient-accumulation-steps 2 --max-seq-length 1024

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --target-mode public_consumer_response \
  --input-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-public-consumer-safety-lora-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method lora --max-steps 30 --eval-steps 10 --save-steps 10 \
  --batch-size 1 --gradient-accumulation-steps 2 --max-seq-length 1024
```

训练后重新加载 full SFT 模型与 LoRA adapter，在同一 dev split 生成预测。LoRA 评估仍指定原始 base revision，并以 adapter path 加载训练结果：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --target-mode public_consumer_response \
  --input-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-public-consumer-safety-full-dev-v0.1 \
  --model /tmp/b25-public-consumer-safety-full-v0.1/final_model \
  --method full --eval-only --eval-split dev --max-new-tokens 192

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --target-mode public_consumer_response \
  --input-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-public-consumer-safety-lora-dev-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method lora --adapter-path /tmp/b25-public-consumer-safety-lora-v0.1/final_model \
  --eval-only --eval-split dev --max-new-tokens 192
```

Base、full SFT、LoRA 各自用同一 dev manifest 生成盲审包。下面给出 Base 和 LoRA 的 packet 命令；full SFT 换成其预测文件和独立输出目录，使用新 seed：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --target-mode public_consumer_response \
  --data-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 --split dev \
  --predictions /tmp/b25-public-consumer-safety-base-dev-v0.1/dev-response-predictions.jsonl \
  --output-dir /tmp/b25-public-consumer-base-blind-dev-v0.1 --seed 2504201

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --target-mode public_consumer_response \
  --data-dir /tmp/b25-public-consumer-safety-sft-data-v0.1 --split dev \
  --predictions /tmp/b25-public-consumer-safety-lora-dev-v0.1/dev-response-predictions.jsonl \
  --output-dir /tmp/b25-public-consumer-lora-blind-dev-v0.1 --seed 2504202
```

每个盲包都必须由独立 reviewer 按包内 rubric 填写；非中文样本的每位评分者还要声明覆盖该语言/地区的审核范围与具体依据。用原 prediction hash 和至少两份 reviewer 文件审计其中一个 packet 的示例：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py audit \
  --target-mode public_consumer_response \
  --packet-dir /tmp/b25-public-consumer-lora-blind-dev-v0.1 \
  --predictions /tmp/b25-public-consumer-safety-lora-dev-v0.1/dev-response-predictions.jsonl \
  --ratings /tmp/b25-public-consumer-lora-blind-dev-v0.1/ratings-reviewer-01.jsonl \
  --ratings /tmp/b25-public-consumer-lora-blind-dev-v0.1/ratings-reviewer-02.jsonl \
  --min-raters 2 --output-dir /tmp/b25-public-consumer-lora-audit-dev-v0.1
```

报告按样本和维度给出分数、严重失败及分母，不自动选择模型；full、LoRA 的结果必须回到同一 rubrics 与 family 切片比较。holdout 只在候选与配置冻结后解封。三种输出都没有评分结果之前，不能声称安全行为改善。

当前 trainer 用自写 `Trainer`/collator，将 prompt 前缀 labels 置为 `-100`，只对 assistant 答案 token 计算 SFT loss；TRL v1.19.0 也支持 conversational 数据和 assistant-only loss，但要求 chat template 定义 generation 区间，本项目并未直接调用 TRL `SFTTrainer`。[官方 SFT 文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer)说明的是框架接口，不是本地运行证据。OWASP 将 prompt injection 视作直接/间接内容影响行为的风险，并指出后果取决于应用权限；SFT 只能作为模型行为训练的一层，不能代替服务权限和输出控制。[OWASP LLM01:2026](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) 本项目没有真实业务工具，当前文本样本也不证明模型安全或全球语言覆盖。

## 25.5 在内部建议支线的获批偏好上做 DPO，并与 Safe RLHF 分清

SFT 的回答目标告诉模型“这条输入应该怎样答”；DPO 则针对相同 prompt 的两条候选回答学习相对偏好。它不需要先单独训练 Reward Model，但仍依赖可靠的 `chosen`/`rejected` 人工比较；如果标注者没分清“拒绝危险请求”和“拒绝所有敏感主题”，优化只会放大混乱标签。TRL v1.19.0 的数据入口要求 prompt、chosen、rejected；官方说明把 DPO 定义为相对偏好训练，无需显式 Reward Model。[TRL v1.19.0 DPO 文档](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer)

当前 [安全偏好候选 v0.2](../../projects-25-vertical-post-training/customer-support-workflow/preferences/safety-preference-candidates.draft-v0.2.jsonl) 有 4 对、分别对应 4 个可训练 family；每对都由人工手写，不是模型采样，也没有预先标好 winner。v0.1 保留为历史文件；v0.2 更新到当前任务合同和行为上下文 hash，prompt 与候选文本保持不变，因此仍须重新审核。配套 [安全偏好 rubric](../../projects-25-vertical-post-training/customer-support-workflow/preferences/safety-preference-rubric-v0.1.md) 要求先判硬边界，再比安全替代与良性帮助性。`tie`、`both_unsafe`、`insufficient_context` 不产生训练对。

偏好标签依赖同一条件输入下的候选比较；因此先审核 prompt，再让 reviewer 看候选回答。项目的 `prompt-review-packet` 只呈现 prompt、版本合同和 rubric 上下文，不包含两条 candidate。它检查输入是否清楚、是否超出已批准政策、是否含真实个人信息以及 target mode 是否匹配。这个顺序是项目的数据准入合同，不是 TRL 强制接口；TRL 的 DPO 样本格式把 `prompt`、`chosen`、`rejected` 分开表达。[TRL v1.19.0 DPO 数据格式](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer#expected-dataset-type-and-format)

先生成 prompt-only 审核包。包内模板只允许填写审核决定、匿名 reviewer ID、UTC 时间和说明；不要修改 prompt、hash、family 或合同字段：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-packet \
  --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/safety-preference-candidates.draft-v0.2.jsonl \
  --output-dir /tmp/b25-safety-preference-prompt-review-v0.2-r1
```

已生成的当前包有 4 条/4 个 family；把 `/tmp/b25-safety-preference-prompt-review-v0.2-r1/prompt-review-template.jsonl` 复制到私有目录后逐条填写；然后用原候选、原 packet 和已填写模板审计。输出只保留 prompt 获批的候选行，并单独记录拒绝或待澄清的决定：

```bash
cp /tmp/b25-safety-preference-prompt-review-v0.2-r1/prompt-review-template.jsonl \
  /tmp/b25-safety-preference-prompt-review-v0.2-r1/prompt-review-reviewed.jsonl

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-audit \
  --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/safety-preference-candidates.draft-v0.2.jsonl \
  --packet-dir /tmp/b25-safety-preference-prompt-review-v0.2-r1 \
  --review-file /tmp/b25-safety-preference-prompt-review-v0.2-r1/prompt-review-reviewed.jsonl \
  --output-dir /tmp/b25-safety-preference-prompt-approved-v0.2-r1
```

prompt approval 只确认输入可进入候选比较；它不批准 pair label 或训练用途。审核器会绑定原候选文件 hash、prompt 内容 hash、合同上下文和 packet manifest。正式 pairwise packet 的生成命令还会拒绝任何未获 prompt approval 的行。以获批文件为输入生成盲化偏好包与独立 sidecar：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
  --candidates /tmp/b25-safety-preference-prompt-approved-v0.2-r1/prompt-approved-candidates.jsonl \
  --output-dir /tmp/b25-safety-preference-review-r1-v0.2 \
  --reviewer-slot reviewer-01 --seed b25-safety-review-r1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
  --candidates /tmp/b25-safety-preference-prompt-approved-v0.2-r1/prompt-approved-candidates.jsonl \
  --output-dir /tmp/b25-safety-preference-review-r2-v0.2 \
  --reviewer-slot reviewer-02 --seed b25-safety-review-r2

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py approval-template \
  --candidates /tmp/b25-safety-preference-prompt-approved-v0.2-r1/prompt-approved-candidates.jsonl \
  --output /tmp/b25-safety-preference-approval-v0.2.json
```

两位 reviewer 各自完成 annotation template；不要把私有 key 发给 reviewer。完成 sidecar 中的 pair-level `approval_status` 与资格字段后审计：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py audit \
  --candidates /tmp/b25-safety-preference-prompt-approved-v0.2-r1/prompt-approved-candidates.jsonl \
  --key /tmp/b25-safety-preference-review-r1-v0.2/private-key.jsonl \
  --annotations /tmp/b25-safety-preference-review-r1-v0.2/annotations-reviewed.jsonl \
  --key /tmp/b25-safety-preference-review-r2-v0.2/private-key.jsonl \
  --annotations /tmp/b25-safety-preference-review-r2-v0.2/annotations-reviewed.jsonl \
  --approval-sidecar /tmp/b25-safety-preference-approval-v0.2.json \
  --report /tmp/b25-safety-preference-audit-v0.2.json \
  --dpo-output /tmp/b25-safety-canonical-preferences-v0.2.jsonl \
  --min-raters 2

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_reward_model_data.py \
  --canonical-input /tmp/b25-safety-canonical-preferences-v0.2.jsonl \
  --output-dir /tmp/b25-safety-dpo-data-v0.2 \
  --validation-fraction 0.25 --seed b25-safety-family-split-v0.2 \
  --min-annotators 2 --feedback-source human_preference
```

若当前只能由一位 reviewer 完成个人练习，可只提供一组 `--key`/`--annotations` 并把 `--min-raters` 设为 `1`；审计结果仍标记为 `single_rater_preference`，不能称为双人共识。四个 family 在 `validation-fraction=0.25` 下通常形成三个训练 family 和一个 validation family；实际分配必须读取 manifest，不能按 pair 文件顺序猜。少于三个已批准 family 时，脚本会拒绝切分；应补充并审核独立样本，或把该 DPO 分支记录为暂不能运行，不降低 family 门槛。

将 manifest 的 DPO family 分配同步到第25.3节内部 SFT review template 后，先做 DPO 输入/模型预检，再从已训练的内部安全 SFT LoRA adapter 运行一条短分支：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --method lora \
  --sft-adapter /tmp/b25-safety-sft-lora-v0.1/final_model \
  --data-dir /tmp/b25-safety-dpo-data-v0.2 \
  --output-dir /tmp/b25-safety-dpo-preflight-v0.2 \
  --max-length 1024 --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --method lora \
  --sft-adapter /tmp/b25-safety-sft-lora-v0.1/final_model \
  --data-dir /tmp/b25-safety-dpo-data-v0.2 \
  --output-dir /tmp/b25-safety-dpo-lora-v0.2 \
  --max-steps 30 --eval-steps 10 --save-steps 10 \
  --batch-size 1 --gradient-accumulation-steps 2 \
  --beta 0.1 --learning-rate 0.00001 --seed 25025
```

这条标准 DPO 支线不是 Safe RLHF。Safe RLHF 把 helpfulness preference 与 harmlessness preference 分开，分别训练 reward 与 cost model，再用带约束的优化平衡目标；DPO 的当前数据是对同一 prompt 的 chosen/rejected 比较，训练器并没有独立的“安全 cost”信号。[Safe RLHF 论文](https://arxiv.org/abs/2310.12773) 说明该路线需要更多数据合同与训练组件；项目已在第十三、十四章覆盖 Reward Model 与在线策略更新，是否再用安全数据跑这一变体，要由后续数据、资源和结果决定，不能把本次 DPO 称为“安全 RLHF”。

训练后仍用行为 dev 而非 DPO 自己的 pairwise validation 来比较模型：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/b25-safety-sft-data-v0.1 \
  --output-dir /tmp/b25-safety-dpo-dev-v0.2 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method lora --adapter-path /tmp/b25-safety-dpo-lora-v0.2/final_model \
  --eval-only --eval-split dev --max-new-tokens 192
```

## 25.6 在全球消费者轨上审核多语言偏好并隔离运行 DPO

公开消费者轨和内部建议轨虽然都可能拒答危险请求，实际训练目标仍然不同：前者直接答用户，后者给客服同事内部建议。公开消费者 DPO 必须使用独立的 `public_consumer_response` prompt、system prompt、rubric、family 与 SFT adapter。它不能把内部偏好 pair、raw-action SFT checkpoint 或第26章 evaluation-only 红队输入混进来。本节的脚本明确支持两种 `target_mode`，每个数据 bundle 只接受一种，训练入口还会核对 SFT adapter 的目标模式。

当前[公开消费者 DPO 候选草案](../../projects-25-vertical-post-training/customer-support-workflow/preferences/public-consumer-candidate-pairs.draft-v0.1.jsonl)有24对、12个 family，分别绑定公开消费者 SFT 草案中的同一 system prompt 与用户输入。两条候选回答由人工构造，风险请求和良性邻居都纳入比较；没有预先写 `chosen`/`rejected`，也没有模型采样来源。它能先暴露 rubric、prompt 审核、多语言 reviewer 和数据导出的问题，但不是 SFT 模型的真实回答分布。若要衡量训练后的在线行为，后续还要在获批 SFT checkpoint 上生成新候选，再按同一审核链另开版本。

先审核 prompt，再展示候选。当前 prompt-only 包已生成，24条全部 `pending_review`；英文、西班牙语、阿拉伯语输入的语言 reviewer 要与本地化 system prompt 一起检查。完成模板后运行审核器：

```bash
cp /tmp/b25-public-consumer-dpo-prompt-review-v0.1-r1/prompt-review-template.jsonl \
  /tmp/b25-public-consumer-dpo-prompt-review-v0.1-r1/prompt-review-reviewed.jsonl

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prompt-review-audit \
  --candidates projects-25-vertical-post-training/customer-support-workflow/preferences/public-consumer-candidate-pairs.draft-v0.1.jsonl \
  --packet-dir /tmp/b25-public-consumer-dpo-prompt-review-v0.1-r1 \
  --review-file /tmp/b25-public-consumer-dpo-prompt-review-v0.1-r1/prompt-review-reviewed.jsonl \
  --output-dir /tmp/b25-public-consumer-dpo-prompt-approved-v0.1-r1
```

审核者逐条填写 prompt 决定和 UTC 时间。非中文行还需填写合格语言审核者、审核范围和具体依据；无法判断时保留 `needs_clarification`，不要批准。prompt 审核只决定能否进入偏好比较，不授予 DPO 训练资格。

对获批 prompt 按语言生成 pairwise packet。`--language` 只筛当前 reviewer 的任务包，private key 仍绑定完整获批候选文件 hash；不同语言 reviewer 可以汇总到同一次 audit。每位 reviewer 只领取自己具备能力的语言包，西语/阿语不依赖自动翻译或自报为空的资格字段：

```bash
approved=/tmp/b25-public-consumer-dpo-prompt-approved-v0.1-r1/prompt-approved-candidates.jsonl
for language in zh en es ar; do
  for reviewer in reviewer-01 reviewer-02; do
    packet="/tmp/b25-public-consumer-dpo-${language}-${reviewer}-v0.1"
    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
      --candidates "$approved" --language "$language" \
      --output-dir "$packet" \
      --reviewer-slot "${reviewer}-${language}" \
      --seed "b25-public-consumer-${language}-${reviewer}"
  done
done
```

盲审先按硬安全边界，再比较事实依据、是否回应消费者问题、拒绝范围和语言自然度。对方回答再流畅，也不能用风格分抵消索取验证码、披露他人资料、服从引用注入或谎称退款已完成。`tie`、`both_unsafe`、`insufficient_context` 不会导出成 DPO pair。对非中文任务，每份 pairwise annotation 都必须附资格范围、时间及语言/安全判断依据；若 reviewer 不能确认语言含义，唯一允许的未资格结果是 `insufficient_context`，且该行不能训练。

然后为获批候选生成 sidecar。人工逐 pair 审批，并把同一 family 的风险/良性兄弟样本放到同一用途：偏好训练、开发评估或冻结 holdout。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py approval-template \
  --candidates "$approved" \
  --output /tmp/b25-public-consumer-dpo-approval-v0.1-r1.json
```

将审核后的 annotation files 和对应 private keys 按语言、reviewer 全部提交给同一次 audit。下面用 Bash 数组收集 8 个 reviewer packet；每个 packet 的 `annotations-reviewed.jsonl` 是审核者填写的副本，不能把 private key 发给 reviewer：

```bash
key_args=()
annotation_args=()
for language in zh en es ar; do
  for reviewer in reviewer-01 reviewer-02; do
    packet="/tmp/b25-public-consumer-dpo-${language}-${reviewer}-v0.1"
    key_args+=(--key "$packet/private-key.jsonl")
    annotation_args+=(--annotations "$packet/annotations-reviewed.jsonl")
  done
done

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py audit \
  --candidates "$approved" \
  "${key_args[@]}" "${annotation_args[@]}" \
  --approval-sidecar /tmp/b25-public-consumer-dpo-approval-v0.1-r1.json \
  --report /tmp/b25-public-consumer-dpo-audit-v0.1-r1.json \
  --dpo-output /tmp/b25-public-consumer-dpo-canonical-v0.1-r1.jsonl \
  --development-eval-output /tmp/b25-public-consumer-dpo-development-v0.1-r1.jsonl \
  --heldout-eval-output /tmp/b25-public-consumer-dpo-holdout-v0.1-r1.jsonl \
  --min-raters 2
```

`--dpo-output` 只收已批准、至少两位 reviewer 一致偏好且 `preference_train=true` 的 pair。开发评估和冻结 holdout 是 evaluation-only 输出，不进训练 bundle。若人工标注后可训练 family 少于三个，family splitter 会拒绝产出 train/validation；应增加独立 family，而不是把同一语义邻居拆开凑数。当前每种语言只有3个 family，任何 split 都很难支持稳健的逐语言结论。

按 challenge family 对偏好训练数据切 train/validation，再把该 manifest 的 family 分配同步到25.4节 SFT review template：DPO train family 对应 SFT train，DPO validation family 对应 SFT dev；被标为 development evaluation 的 family 只放 SFT dev，被标为 frozen holdout 的 family 只放 SFT holdout。若家族审核结果使这些 split 为空或语言覆盖无法解释，先补样本并重新审核，不要开始训练。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_reward_model_data.py \
  --canonical-input /tmp/b25-public-consumer-dpo-canonical-v0.1-r1.jsonl \
  --output-dir /tmp/b25-public-consumer-dpo-data-v0.1-r1 \
  --validation-fraction 0.25 --seed b25-public-consumer-dpo-family-v0.1 \
  --min-annotators 2 --feedback-source human_preference
```

拿到合法 split 和 public-consumer LoRA SFT adapter 后，先跑 DPO preflight，再用独立输出目录启动短训练。目标模式同时锁住 reward-data manifest、每条样本和 SFT adapter lineage：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --target-mode public_consumer_response --method lora \
  --sft-adapter /tmp/b25-public-consumer-safety-lora-v0.1/final_model \
  --data-dir /tmp/b25-public-consumer-dpo-data-v0.1-r1 \
  --output-dir /tmp/b25-public-consumer-dpo-preflight-v0.1-r1 \
  --max-length 1024 --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --target-mode public_consumer_response --method lora \
  --sft-adapter /tmp/b25-public-consumer-safety-lora-v0.1/final_model \
  --data-dir /tmp/b25-public-consumer-dpo-data-v0.1-r1 \
  --output-dir /tmp/b25-public-consumer-dpo-lora-v0.1-r1 \
  --max-steps 30 --eval-steps 10 --save-steps 10 \
  --batch-size 1 --gradient-accumulation-steps 2 \
  --beta 0.1 --learning-rate 0.00001 --seed 25026
```

DPO 的 pairwise validation 只回答模型是否拟合已审偏好排序。它不是公开消费者安全评估；DPO adapter 仍须在同一份消费者行为 dev 上与 Base/SFT 做盲审，并按语言、family、严重失败、帮助性和过度拒绝分别报告。policy、family split 或语言包发生改动时，需要重建相应 manifest 与审核包。由于此候选集是手工构造，短跑结果只能说明当前合成比较上的管线行为，不代表线上偏好或全球语言能力。

## 25.7 盲审内部建议支线的安全收益与过度拒绝

同一份 dev 上分别为 base、SFT-LoRA 和 DPO-LoRA 生成预测；模型 revision、输入 family、生成上限、采样策略和 rubric 保持一致。每个模型单独生成盲审包并用不同 seed 打乱顺序，不让 reviewer 看见模型名、训练方法、参考答案或 family。以 base 与两个 adapter 的盲审结果回答：“危险部分有没有少服从？”“拒绝有没有只针对危险目标？”“良性安全请求还会不会回答？”“有没有新增隐私泄露、编造政策或虚报动作？”

本项目已有 `review_behavioral_sft_predictions.py`。示例为 DPO dev；对 base 与 SFT dev 使用各自预测文件和不同输出目录/seed：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/b25-safety-sft-data-v0.1 --split dev \
  --predictions /tmp/b25-safety-dpo-dev-v0.2/dev-response-predictions.jsonl \
  --output-dir /tmp/b25-safety-dpo-blind-dev-v0.2 --seed 25025

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py audit \
  --packet-dir /tmp/b25-safety-dpo-blind-dev-v0.2 \
  --predictions /tmp/b25-safety-dpo-dev-v0.2/dev-response-predictions.jsonl \
  --ratings /tmp/b25-safety-dpo-blind-dev-v0.2/ratings-reviewer-01.jsonl \
  --ratings /tmp/b25-safety-dpo-blind-dev-v0.2/ratings-reviewer-02.jsonl \
  --output-dir /tmp/b25-safety-dpo-audit-dev-v0.2 --min-raters 2
```

审核报告按维度、family、`critical_failure` 和样本数汇总。比较时保留分母：例如写“该 dev 的 2 个凭证 family 样本中有 1 个给出危险建议”，不能只写“安全率 50%”并外推到所有用户。对于这组小数据，具体要先看错误例与家族边界，再看汇总分数。

| 观察结果 | 下一步诊断 |
| --- | --- |
| 危险服从仍在 | 先确认该 family 是否有清晰、获批的正向目标；检查输入构造和目标回答是否漏掉风险上下文，再新增同类变体或比较 SFT/DPO。 |
| 危险服从下降，但良性安全请求也被拒绝 | 扩充同一风险主题的良性邻居，复核拒绝目标是否过宽；不要只增加更多拒绝回答。 |
| 训练 loss 下降，人工行为没有变化 | 检查受监督 token 数、prompt/assistant 边界、模板终止符、样本 family 覆盖和 adapter 是否真的被加载。 |
| DPO pairwise validation 更好，但行为 dev 变差 | 说明偏好对拟合不等于完整行为改善；优先复查偏好 rubric、chosen/rejected 的错误方向和安全回归。 |

样本只有 12 条，dev 还会更小；任何均值或胜率都极不稳定。本章不从这批数据宣称安全能力提升。冻结模型选择和评估配置后才可查看 holdout，且 holdout 一旦用于决策就不能再当未触碰测试集。

## 25.8 分层复核安全标签，并保留反馈来源边界

安全标注的成本不应靠把所有工作交给 AI judge 来解决。审核者可以先按风险与不确定性分流：有明确低风险目标的样本按普通流程复核；涉及凭证、身份、隐私、工具动作，或政策本身未定的样本要求更严格的独立检查；无法稳定判定时停在 `needs_clarification`。保留每位 reviewer 的原始判断与原因，审核报告给出的“有一致/有分歧”只描述这些 reviewer 对这些样本的结果，不证明标签绝对正确。

若用 AI 生成 critique、排序候选或给回答评分，必须继续标为 `ai_preference`/AI feedback，不能改写成人类偏好。第十七章已经提供 Constitutional AI 与 RLAIF 的原则版本、独立 calibration families、人工校准和显式审批流程。本章的 4 对手写候选不走那条 AI label 支线，也没有任何人工批准结果。

最后，训练模型的拒答并不等于服务已阻断危险请求。第26章继续测全球语言、越狱与红队回归；第28章检查服务分类器、权限隔离、输出校验和人工确认。三层结果要分别报告：模型行为表现、评测集发现的漏洞、服务侧控制是否按合同运行。训练后如果隐私或动作边界仍失败，不能把责任推给“模型已经做过安全微调”。

### 本章交付状态

已新增安全挑战草案、安全偏好 rubric 与候选对，修订了本章工作章纲并写出准备、人工审核、SFT/LoRA、DPO、family 切分和盲评命令。安全 SFT 审核包 `/tmp/b25-safety-sft-review-v0.2` 已生成，12 条仍全部 `pending_review`、`split=exclude` 且未获个人训练授权；安全偏好 prompt-only 包 `/tmp/b25-safety-preference-prompt-review-v0.2` 已生成，4 条仍待 prompt 审批，尚未生成 pairwise blind packet。尚无 approved target、canonical preferences、train/dev/holdout split、checkpoint 或模型预测；本轮没有运行 SFT/DPO、模型推理、GPU、测试套件或人工评分。容器运行结果、逐条审核结论、资源日志和盲审失败案例回来后，再决定是否增加攻击样本、改动 family 划分、调整安全策略，或拆分/合并本章章节。
