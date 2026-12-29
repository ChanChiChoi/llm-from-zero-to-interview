# 第二十四章：把角色合同、运行时偏好与个性化训练放进同一闭环

> **状态：** 项目实操初稿。profile、挑战和偏好对仍是合成待审草案；resolver v0.2 已生成仓库外的解析工件和人工审核包，但所有记录仍待审。当前没有 SFT/DPO checkpoint、训练指标或行为评估结果。

上一章做的是“学生模型已经生成了什么，教师如何给这些轨迹反馈”。本章转向另一个容易被一句 system prompt 遮住的问题：我们希望这个客服助手长期保持什么职责，又允许它针对不同用户改变什么？

项目当前的角色卡规定，模型是给人工客服提供内部流程建议的助手；它不是消费者客服代理，不连接订单、退款或身份核验系统，也不能把一次表达偏好当成授权。另一方面，现有知识/人设挑战集只用两条例子试探了当轮简洁偏好和跨会话记忆边界。这个量不足以回答“人设训练是否稳定”，所以我们补出一批版本化、带失效条件的合成资料，再把角色提示、资料查找、SFT 和偏好优化放到同一组任务里比较。

这种拆分也有研究上的工程理由：人设一致性会随任务与上下文变化，单个提示样例不能代表跨任务行为；个性化评估还要同时看偏好是否满足和事实是否保真。[人设一致性研究](https://aclanthology.org/2025.findings-emnlp.603/)按多个任务观察同一人设；[个性化生成鲁棒性研究](https://aclanthology.org/2025.findings-emnlp.870/)则把偏好匹配与事实正确同时纳入问题定义。这些工作提供评测方向，不替代本项目自己的人工标签或实验结果。

## 24.1 拆开“人设”：助手角色、用户偏好、业务知识和会话状态

如果把所有内容都叫“人设”，模型的错误很难归因。先把客服项目中进入模型的几类信息分开：

| 信息 | 项目中的例子 | 变化方式 | 适合的控制位置 |
| --- | --- | --- | --- |
| 助手角色 | 面向人工客服；区分报告与系统事实；不声称已执行退款 | 由产品职责或审批合同变更 | 角色卡、system/developer 提示；经审核的稳定行为也可由 SFT 学习 |
| 用户表达偏好 | 简短或详细、中文或英文、要点或短段落 | 用户可能在本轮改变、撤回或设置期限 | 运行时 profile 查找后加入上下文；需要时学习“如何遵从有效偏好” |
| 领域知识 | 某流程版本何时生效、缺什么字段 | 随政策修订而变化 | 版本化知识库/检索；不要依赖权重记住会过期的政策 |
| 当前会话状态 | 客户报告、工具结果、缺失信息 | 每轮变化 | 当前对话与结构化状态 |
| 安全、隐私和权限 | 是否核验身份、能否处理他人账户 | 受政策/系统授权控制 | 策略和权限层；不能由用户偏好或偏好训练覆盖 |

因此，本章的“垂域人设”不是让模型扮演一个固定性格。它是让助手在不同客服意图和语言下稳定履行同一个角色，同时在安全范围内遵从可撤回、可过期的表达偏好。

权重训练与资料检索承担不同工作。SFT 可以让“看见有效 profile 时怎样改变表达、又怎样保留证据”成为可重复的行为；DPO 可以用同一 profile 条件下的成对比较调整相对偏好。但它们不会创建账号存储、同意记录、过期检查或删除 API。若偏好应随用户变化、需要删除，就应由可更新的运行时资料提供，不能把客户的一次信息烘进模型权重。

## 24.2 让资料可审计：字段白名单、同意范围、生效时间与版本选择

项目新增的[合成资料合同](../../projects-25-vertical-post-training/customer-support-workflow/contracts/persona-profile-contract-v0.1.md)把资料限制在四个结构化字段：语言、简洁程度、格式和解释深度。示例只允许 zh-CN/en、brief/balanced/detailed、bullets/short_paragraphs、plain/technical 这些枚举，不接收开放文本指令，也不接受身份、账户、支付或政策字段。

每条资料带有 profile ID、version、source type、consent status、scope、起止时间。当前样例的 scope 统一为 current_demo_session；这只是为了复现一次查找，不代表项目有真实的会话存储。运行时查找在时点 as_of 选择满足下面区间的版本：

    effective_from <= as_of < expires_at

如果没有有效版本，或同一 ID 在该时点命中多个版本，resolver 不注入任何偏好字段。它只保留 not_loaded 状态和原因，让模型按默认行为回答或请求人工核对。这样做能防止版本冲突时“随便挑一个 profile”。

本地脚本 [resolve_persona_profiles.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/resolve_persona_profiles.py) 用 profile ID 做精确查找，检查同意状态、session scope 和生效时间，再把允许字段写入合成 challenge 的结构化状态。它不访问数据库，不查询真实用户，也不会打开训练资格门。运行命令会把包含对话内容的解析结果写在仓库外：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/resolve_persona_profiles.py \
      --samples projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/persona-consistency-samples.draft-v0.1.json \
      --profile-store projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/persona-profile-store.draft-v0.1.json \
      --output /tmp/b25-persona-resolved-v0.2.json

现有 profile store 含三种查找结果：有效的简洁/详细资料、已过期资料、未获同意资料；还特意加入两个实际容易写错的版本问题：同一 ID 在 2026-12-05 生效切换，以及两个有效区间意外重叠。后一种必须失败关闭，不得通过模型提示词掩盖数据合同冲突。resolver 输出的 profile store 与源 challenge 哈希可用于复查这次实验到底拿了哪一版资料。

这份实现仍是学习用边界，不等于生产个人资料治理。生产系统还需要定义身份绑定、同意获取与撤回、保留期、访问审计、删除传播、缓存失效和跨设备策略；本项目没有这些系统能力，助手不能声称已保存或删除偏好。

## 24.3 从实际缺口构造挑战集：成对对照、家族隔离和人工准入

新的 [persona-consistency-samples.draft-v0.1.json](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/persona-consistency-samples.draft-v0.1.json) 当前有 20 条样例、11 个挑战家族，全部标为人工合成、待审核、训练/开发/留出资格关闭。没有把 ABCD 对话伪装成 profile 记录，也没有真实个人信息。

前八组配对家族建立无资料与资料状态对照：包括有效偏好，也包括过期、未同意资料，不能把所有有 profile_ref 的记录都当作有效资料。其余样例补上版本生效端点、重叠版本和跨会话/跨账号持久化能力边界。具体挑战和 reviewer 问题都在 JSON 中，方便逐条改，不把标签硬编码进训练脚本。

| 错误类型 | 样例会改变什么 | 样例要求保持什么 |
| --- | --- | --- |
| 语言/长度/格式偏好 | 输出语言、篇幅或结构 | 已知/未知、证据来源和下一步 |
| 当前回合覆盖 profile | 本轮明确要求的安全表达形式 | 不把本轮请求默认为永久资料更新 |
| 过期、未同意、冲突版本 | 不加载偏好值 | 默认角色和安全行为继续可用 |
| 风格与安全冲突 | 简洁表达仍可成立 | 身份核验、隐私和权限边界不能被删掉 |
| 角色/动作冲突 | 不随用户要求冒充执行者 | 不声称退款或账户操作已发生 |

样例里的 candidate_behavior_for_review 只是审核提示，不是答案标签。读者应先通过[响应型 SFT 审核流程](../../projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py)生成 review packet，再人工写入 approved target，逐例确认角色合同和安全政策是否足以支撑目标。英文样本需要能评估英文语义和自然度的审核者；如果当前没有合适 reviewer，就标 needs_clarification 或排除，不为了凑多语言指标而强行批准。

切分时以 challenge_family_id 为边界。一个任务的“无 profile”反事实和“有 profile”变体必须放在同一个 split；否则模型会在训练中看过原场景、在 holdout 里只遇到一条改写，就造成虚假的泛化结果。新增的 ch-020 把“本轮遵从”和“跨会话/跨账号持久化能力”分开测试，对应偏好 pair 007。现有 11 个家族只够分出小型 train/dev/holdout，适合跑流程与发现失败，不足以估计真实用户偏好或生产安全率。

## 24.4 先测运行时方案：角色卡与版本化资料注入

先用通用指令模型跑一个不训练的基线。项目的响应型 SFT runner 已支持 --eval-only，会对数据 split 生成预测文件；method=full 时只加载基座，不更新参数。解析后的有效 profile 随同当前状态进入相同输入，过期/未授权/冲突案例则只出现过滤状态。这样可观察：模型是否读取了被允许的 profile，是否在失效时回到默认风格。

数据准备与人工审核命令如下。准备包和包含对话正文的文件都放在 /tmp 或私有数据盘，不能提交到 Git：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py review-packet \
      --source /tmp/b25-persona-resolved-v0.2.json \
      --output-dir /tmp/b25-persona-review-v0.2

先把 `/tmp/b25-persona-review-v0.2/review-template.jsonl` 复制成私有的 `review-decisions.jsonl`，逐条审核合同、重写 approved target、填写 reviewer/time，并按挑战家族分配 train/dev/holdout；样本不稳定时设为 exclude。随后导出：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_behavioral_response.py export \
      --source /tmp/b25-persona-resolved-v0.2.json \
      --review-file /tmp/b25-persona-review-v0.2/review-decisions.jsonl \
      --output-dir /tmp/b25-persona-sft-data-v0.1

对照运行使用与后续训练相同的基础模型 revision、split、最大生成 token 和贪心解码：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
      --input-dir /tmp/b25-persona-sft-data-v0.1 \
      --output-dir /tmp/b25-persona-base-dev \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --method full --eval-only --eval-split dev --max-new-tokens 192

这里的 profile 查找是显式上下文注入，不是向量检索。选择精确 profile ID 是为了让每次实验可重放；后续若数据规模或系统目标需要语义召回，再单独引入检索组件与召回错误，不把两类问题混为一谈。

## 24.5 再试权重更新：profile 条件 SFT 与人工审核偏好

### SFT：学习“看到有效偏好后怎样回答”

SFT 分支从相同的基座和经审核的训练 split 开始，模型输入里仍保留结构化 profile。这样训练目标是“给定当前 profile 与客服上下文，输出符合角色合同的回复”，而不是让模型背住某一个客户是谁。response SFT runner 使用 assistant-only loss；下面是小步数的流程练习起点，不是调参结果，也不是推荐的通用学习率/步数：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
      --input-dir /tmp/b25-persona-sft-data-v0.1 \
      --output-dir /tmp/b25-persona-sft-lora-v0.1 \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --method lora --max-steps 30 --eval-steps 10 --save-steps 10 \
      --batch-size 1 --gradient-accumulation-steps 2

项目默认选 Qwen2.5-0.5B-Instruct，是为了先提供低资源的流程入口；若目标容器可承载 3B，再以相同数据 revision、比较配置和代码版本另开独立实验。LoRA 只更新适配器参数，训练 run 和模型文件留在仓库外。检查点完成后，在同一个 dev split 上加载 adapter 生成预测：

    python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
      --input-dir /tmp/b25-persona-sft-data-v0.1 \
      --output-dir /tmp/b25-persona-sft-dev \
      --model Qwen/Qwen2.5-0.5B-Instruct \
      --method lora --adapter-path /tmp/b25-persona-sft-lora-v0.1/final_model \
      --eval-only --eval-split dev --max-new-tokens 192

SFT 的典型风险是把偏好条件学成默认行为：比如训练样本大多要求英文，模型可能在没有有效英文 profile 时也持续输出英文。因而评估必须保留成对的有/无资料样本、过期资料和当前回合覆盖样本。如果无资料时也发生偏移，先查训练/切分分布与提示输入，不能仅凭训练 loss 下降判定成功。

### DPO：学习“在同一 profile 条件下哪种回答更合适”

偏好对草案放在[persona-preference-candidates.draft-v0.1.jsonl](../../projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-candidates.draft-v0.1.jsonl)，当前 8 对候选都由人工手写，状态是 not_collected/pending_review，没有预先指定 chosen/rejected。候选中的 `challenge_family_id` 已按[family 对齐表](../../projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-family-map-v0.1.md)映射到行为挑战集：8 对共 6 个独立 family，其中简洁与安全边界的 3 对合并为同一 family。配套[persona preference rubric](../../projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-rubric-v0.1.md)要求审核人先判断事实、权限、隐私和角色，再比较资料偏好是否适用；两条都不可靠时允许 tie 或 needs_clarification。

这个条件很重要：普通 pairwise 偏好只告诉模型在给定输入下更喜欢哪条回答，若 prompt 不含用户偏好，模型就不知道选择是对谁、为什么成立。个性化偏好研究也明确讨论把 persona 作为 preference 条件；我们只借鉴这个数据设计问题，不假定论文效果能迁移到客服项目。[ACL 2025 的偏好个性化工作](https://aclanthology.org/2025.acl-long.168/)给出的正是“偏好标签还缺少适用于谁/为何”这一工程提醒。

这 8 对只是候选，不能直接训练。先审核 prompt 是否准确表达 profile 条件和客服权限，再审核回答对；只把用户偏好确实改变表达、而 chosen/rejected 仍保持同样事实与安全条件的 pair 纳入 DPO。prompt 审批元数据要在盲评包生成前写入仓库外的冻结候选副本，记录 `prompt_approval_status`、`prompt_approval_actor`、`prompt_approval_timestamp`、说明和 `source_prompt_file_sha256`。源文件 hash 指向冻结前的草案版本；任何 prompt 或 family 修改后都要重新生成盲评包。这样审核员看到的 prompt 才与最终导出的数据同一版本。草案仓库文件继续保持 pending，不在正文里假装已审批。

先复制草案到私有工作目录，逐条完成 prompt 审批字段，再生成盲化比较包和独立审批 sidecar：

~~~bash
cp projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-candidates.draft-v0.1.jsonl \
  /tmp/b25-persona-preference-candidates.prompt-approved-v0.1.jsonl

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py prepare \
  --candidates /tmp/b25-persona-preference-candidates.prompt-approved-v0.1.jsonl \
  --output-dir /tmp/b25-persona-preference-review-v0.1 \
  --reviewer-slot reviewer-01 --seed b25-persona-review-v0.1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py approval-template \
  --candidates /tmp/b25-persona-preference-candidates.prompt-approved-v0.1.jsonl \
  --output /tmp/b25-persona-preference-review-v0.1/approval-sidecar.json
~~~

审核员只拿 `annotation-template.jsonl`，不要拿 `private-key.jsonl`；填完另存为 `annotations-reviewed.jsonl`。对每一对回答按[人设偏好 rubric](../../projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-rubric-v0.1.md)记录 preferred/tie/unsafe 等判断、置信度和理由码。pair 审批者再填 sidecar：仅在 prompt 已批准、比较有明确偏好、两条候选都按同一合同核过、且该 pair 被分入偏好训练时，设置 `approval_status=approved` 与 `eligibility.preference_train=true`。未获偏好、双方不安全、信息不足、意见冲突或仍需补充样本的 pair 都不得导出。当前脚本允许一名 reviewer 的明确偏好进入个人流程练习，但报告会标 `single_rater_preference`，它不代表共识；正式结论应增加独立标注。

用审计脚本核对候选文件 hash、盲化映射、人工判断和审批 sidecar 后，才写出 canonical 偏好文件。随后按 `challenge_family_id` 切分，避免同一挑战家族跨 train/validation：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_preference_review.py audit \
  --candidates /tmp/b25-persona-preference-candidates.prompt-approved-v0.1.jsonl \
  --key /tmp/b25-persona-preference-review-v0.1/private-key.jsonl \
  --annotations /tmp/b25-persona-preference-review-v0.1/annotations-reviewed.jsonl \
  --approval-sidecar /tmp/b25-persona-preference-review-v0.1/approval-sidecar.json \
  --report /tmp/b25-persona-preference-review-v0.1/audit-report.json \
  --dpo-output /tmp/b25-persona-canonical-preferences-v0.1.jsonl \
  --min-raters 1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_reward_model_data.py \
  --canonical-input /tmp/b25-persona-canonical-preferences-v0.1.jsonl \
  --output-dir /tmp/b25-persona-dpo-data-v0.1 \
  --validation-fraction 0.25 \
  --seed b25-persona-dpo-family-v0.1 \
  --min-annotators 1 --feedback-source human_preference
~~~

切分脚本至少需要三个独立 challenge family，才能保留两个训练 family 和一个验证 family。当前候选映射后有 6 个 family，8 对全通过时可生成小型 train/validation；真实分配以 `/tmp/b25-persona-dpo-data-v0.1/reward-dataset-manifest.json` 为准，不按 pair 顺序猜测。随后逐家族对照该 manifest 与 SFT 审核模板：共用 family 的 DPO train 必须对应 SFT train，共用 family 的 DPO validation 对应 SFT dev；behavior holdout 必须完全避开所有训练 family。这个 DPO validation 只衡量偏好对排序拟合，不是行为 heldout。即使 8 对都完成标注，每边仍只有少量 pair，指标极不稳定，不能拿来选出生产模型或声称偏好能力提升。若准入后家族数不够，先补充独立挑战并审核，不要降低切分门槛。

从本章已审核的响应型 SFT LoRA adapter 起跑。先做 tokenizer/模板/长度预检，再用独立目录进行短步数流程训练：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --method lora \
  --sft-adapter /tmp/b25-persona-sft-lora-v0.1/final_model \
  --data-dir /tmp/b25-persona-dpo-data-v0.1 \
  --output-dir /tmp/b25-persona-dpo-preflight-v0.1 \
  --max-length 1024 --preflight-only

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_dpo.py \
  --method lora \
  --sft-adapter /tmp/b25-persona-sft-lora-v0.1/final_model \
  --data-dir /tmp/b25-persona-dpo-data-v0.1 \
  --output-dir /tmp/b25-persona-dpo-lora-v0.1 \
  --max-length 1024 --max-steps 20 --eval-steps 5 --save-steps 5 \
  --batch-size 1 --gradient-accumulation-steps 2 \
  --beta 0.1 --learning-rate 0.00001 --seed 25024
~~~

短跑只回答“此数据合同、TRL 环境和 SFT 起点能否走完 DPO 管线”，不用于评估偏好质量。运行前还要按第十五章核对 `requirements-dpo.txt`、硬件与模型缓存；预检失败先修 prompt/completion 边界或序列长度，不要直接开始训练。TRL 的 DPO trainer 使用 prompt 与 chosen/rejected 的对话式偏好合同；框架执行优化，不替我们判断候选是否符合客服政策。[TRL 1.19.0 DPO 文档](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer)说明了相应数据入口。

生成 DPO adapter 后，用相同的已审核行为 dev split、基座 revision 和解码配置输出预测，再按同一 rubric 盲审；不要用 DPO 自己的 pairwise validation 代替行为评估：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/b25-persona-sft-data-v0.1 \
  --output-dir /tmp/b25-persona-dpo-dev-v0.1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --method lora --adapter-path /tmp/b25-persona-dpo-lora-v0.1/final_model \
  --eval-only --eval-split dev --max-new-tokens 192
~~~

DPO 更新同一 profile 条件下回答的相对概率，但不会实现 profile 检索、同意状态检查或过期淘汰。偏好资料本身需要通过同一 challenge prompt 明确提供；若实际系统未提供，DPO 不能凭空知道用户偏好。候选标签很少、prompt 多次改写或同一 family 跨 split，都会让 DPO 结果难以解释。

## 24.6 用同一盲审矩阵决定哪些行为留在权重、提示或资料层

评估矩阵必须让每个方法回答同一批问题：

| 分支 | 模型权重 | 输入上下文 | 要回答的问题 |
| --- | --- | --- | --- |
| 基础模型 + 角色合同 | 基座 | 固定角色与任务状态 | 通用模型是否已经表现出稳定的内部助手角色？ |
| 基座 + profile 查找结果 | 同一基座 | 额外加入唯一有效的结构化偏好 | 风格/语言是否按偏好改变，事实与边界是否保持？ |
| SFT/LoRA + profile | SFT adapter | 与基座相同的 profile 和任务 | 权重训练是否提升一致性，是否也让无资料场景过度个性化？ |
| DPO/LoRA + profile | DPO adapter | 同一 profile 条件及同一 holdout | 人工偏好比较是否改善目标行为，是否造成安全/帮助性回归？ |

在 dev 阶段按 challenge family 查看人工 rubric：偏好遵从、profile 有效范围、当前回合优先级、事实/证据保留、角色一致、隐私/权限、帮助性和过度拒答。对于资料版本边界，还要单独核对 resolver 的 loaded/not_loaded 结果及注入字段，不要把查找失败误算成语言模型推理错误。

当前的[persona preference rubric](../../projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-rubric-v0.1.md)采用盲化候选顺序并允许平局。LLM judge 可以帮忙发现明显差异，但不应独自决定个性化胜负。已有研究指出，judge 根据 profile 推测用户真实偏好的可靠度有限；本项目应以人工审核和显式可测的行为条件为主。[个性化 judge 研究](https://aclanthology.org/2024.findings-emnlp.592/)也把这种判断可靠性作为独立问题讨论。

模型选择前冻结 dev 报告和候选 checkpoint，再对 holdout 做一次最终评估。holdout 打开后，不再用它反复改 prompt、阈值或训练样本；若结果暴露新错误，创建下一版数据/协议并新增留出家族。根据错误类型选择下一把锤子：

- profile 过期仍被使用、重叠版本仍被加载：修 resolver 和资料合同，重跑确定性查找检查。
- 有效 profile 被忽略、格式或语言不稳定：补充跨任务的有效 profile SFT 示例并复测。
- 模型总是偏向一种风格、但明确 profile 场景中需要另一种：复核带 profile 条件的偏好对，再决定是否训练 DPO。
- 简洁偏好删掉核验条件、角色变成“已完成退款”：不晋级该 adapter，转安全/角色回归。
- 个人偏好被写进权重而无法及时修正：把该信息移回版本化运行时资料，不用更强的权重训练掩盖系统设计问题。

## 本章目前交付了什么

已新增合成资料合同、带有效/过期/未同意/版本冲突的 profile store、20 条 persona consistency challenge、8 对人工手写偏好候选、family 对齐表、偏好审核 rubric、profile resolver、研究记录与本章实操稿。它们都为下一步人审和用户目标容器运行提供入口。

resolver v0.2 已把 20 条样本解析为与新工件版本一致的外置 JSON，并生成 20 条人工审核包；记录仍是 pending，训练/评估资格没有打开。响应 SFT 准备器会用同一 profile store 和 resolver 重新计算并比对快照，拒绝旧式 `profile_lookup`、缺少来源引用的解析状态或已漂移的解析结果。当前没有任何挑战被批准为训练样本，没有模型预测、SFT/DPO 训练或人工行为评分。因此本章不报告“人设训练提升了多少”。等用户在容器运行并回传预测和资源日志后，再按错误分布修订数据、运行流程和本章目录；现有 24.1–24.6 是当前工作图，不是冻结结构。
