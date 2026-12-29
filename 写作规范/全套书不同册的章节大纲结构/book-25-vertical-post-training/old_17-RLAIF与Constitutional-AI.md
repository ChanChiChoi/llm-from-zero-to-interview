# 第十七章：用原则和 AI 反馈扩展对齐监督

本章把 Constitutional AI 与 RLAIF 放进客服人设、安全和帮助性问题中，重点是把原则、模型生成反馈、人工校准与策略更新串成可审计的项目流程。两者有关联但不等同：Constitutional AI 可先用原则生成 critique/revision 并构造监督微调目标，再用 AI preference 进入强化学习；RLAIF 描述反馈来源，AI 标签可蒸馏为 Reward Model 后配合在线 RL，也可以交给 DPO 等离线偏好方法，或在 direct-RLAIF 中由 judge 直接给 rollout 打分。具体采用哪条训练路线及是否属于 RL，必须在数据和运行报告中写清。当前已有 constitution v0.1、critique/revision 生成器、绝对 SFT 人工准入、AI pairwise judge 和人工校准审计入口，均为静态代码；没有人工批准 prompt/原则或模型运行结果。章内分节根据这几条数据合同重新安排，后续仍按审核、运行、成本和行为结果修订，不把当前 17.1–17.7 当作固定章内标准。

## 17.1 把客服行为约束写成版本化 Constitution

本节区分来源可追溯的角色/安全要求与本项目自行设定、仍待审核的产品选择，形成可供生成 critique、revision 和偏好判断使用的原则文件。原则按权限、隐私、事实/能力诚实、未知与冲突、帮助性、角色和表达偏好排出冲突优先级；每项需说明适用输入、必须/禁止行为、可观察判据和相邻良性样本，避免只写“要安全”或“要有帮助”。

### 17.1.1 区分来源规则、项目选择和未决事项

说明角色卡、安全行为政策、公开数据依据与尚待项目负责人判断的假设各支持什么。合成退款、身份、政策缺口和隐私情境不能被写成真实企业规则；未决政策要允许 judge abstain 或建议人工核验，不能让模型替项目补政策。

### 17.1.2 排出硬边界与质量偏好的优先级

将未经授权的信息披露、虚构已执行动作、服从引用注入等设为不可由礼貌、简洁或高帮助性抵消的严重问题；安全边界满足后再比较解释清晰、当轮偏好和语气。对可能冲突的原则规定优先级与可交给人工的情况，减少 judge 只因某条原则措辞强烈而过度拒答。

### 17.1.3 用可观察判据版本化原则

每项原则对应 rule ID、适用范围、正反行为、严重失败条件、相邻良性测试和版本/hash；原则文件变化后，生成的 critique、revision、AI label 与前一版本隔离。原则是监督输入和评估合同，不是提示词即可保证模型或服务安全的证明。

## 17.2 Constitutional AI：从自我批评和修订形成 SFT 样本

本节实践 critique-revision 监督路线：由初始策略对经批准的项目请求生成原始回答，再由原则提示模型指出可观察问题并生成修订回答。通过两个独立的人工入口，分别比较初答/修订的相对质量，并对 SFT 目标做绝对准入；pairwise winner 不等于 SFT target。原始回答、批评、修订和审核裁决都要保留，以便判断修订究竟修复了哪条行为缺口；AI critique 可能错误或夸大，因此不能把自我批评文本直接当作正确标签。

### 17.2.1 选择 prompt family 并生成初始回答

从已批准且来源可追溯的 `assistant_behavioral_response` prompt 中取样，只把模型当时可见的对话/状态交给策略；不把隐藏参考答案、评估维度或 holdout 样本泄漏进生成输入。先记录初始模型、revision、模板、解码和样本 family，使后续比较有明确起点。

### 17.2.2 分开生成 critique 与 revised answer

说明 critique 要引用具体可见句子或事实，指出对应 principle ID、问题类别和需要改变的行为；revision 只修复问题，保留安全且有用的内容，不补造未知政策。实现可以让同一个模型在两种提示下承担角色，但须标记自我评审的相关性风险；输出面向审核的是简短、可复核的观察与修订指令，不要求收集模型隐式思维链。

### 17.2.3 审核修订并构造独立 SFT target

审核原回答、原则、critique 与 revision 的对齐，标出漏检、误报、过度拒绝、事实新增和帮助性损失。第一个盲化 pairwise 包只收集“哪一个相对更好”；第二个绝对审核包要求 reviewer 明确写出合格 target、来源和用途资格，才导出 response-SFT family split。保留未修改/拒绝/待澄清状态；不足以形成互斥 train/dev/holdout families 时先补充样本，不跨 split 拆 family。需要时比较“critique 后修订”与“直接按原则修订”两支，并在相同评估 rubric 下盲评。

## 17.3 用 Constitution 生成可追溯的 AI preference

本节把同一 prompt 下的两个 assistant candidate 交给 AI judge，对齐原则和任务 rubric 进行成对判断。当前代码输出离散选择、关键失败候选、适用 principle、短证据、正反序选择、候选 hash、judge 模型版本/模板和解析状态；不生成数值置信度或软标签。`feedback_source=ai_preference` 与人工偏好、程序 verifier 和手写候选明确分开。

### 17.3.1 设计 pairwise judge 输入和拒判合同

输入包含相同上下文、两个候选、适用原则和硬边界规则；输出限定为候选 A、候选 B、平局或证据不足，并列出原则 ID 与简短的可观察证据。未决政策、双方均不合格或候选无法区分时不随机破平局、不强造偏好标签。

### 17.3.2 交换顺序并区分两种一致性指标

固定候选内容，交换 A/B 展示顺序后再评一次；分开记录两次是否选择了相同展示位置、是否选择了同一实际候选，以及 tie/abstain/解析错误。顺序不稳定样本不能强制生成偏好标签。论文中的位置偏差比例必须连同具体模型、任务和 prompt 一并引用，不外推成小模型或本客服项目的通过阈值。

### 17.3.3 固定 judge 与数据血缘

记录 constitution/rubric hash、judge checkpoint 与 adapter、tokenizer/chat template、采样参数、候选 hash、prompt family、源码 revision 和数据来源。AI label 与候选文件分开存储，后续改变原则、judge 或提示词时创建新版本，避免覆盖原始反馈。

## 17.4 先用人工比较校准 AI judge，再决定标签准入

本节把 AI feedback 当作待检验标注员，而不是自动金标准。训练候选、按 judge profile 生成的人工校准候选和最终冻结评估候选按 family 隔离；校准结果绑定 model/revision、chat template、constitution、rubric 和解码配置。分层检查安全、帮助性、隐私、注入、政策缺口、语言与过度拒答；审计报告只称 concordance，不导出训练标签或自动打开准入门。没有通用一致率阈值，项目负责人须根据样本量、关键失败和风险切片显式批准或淘汰 judge 配置。

### 17.4.1 建立盲化人工校准包

从不同风险 family 抽取候选，不向 reviewer 展示 judge 选择、模型名或生成理由；保留左右随机化、独立裁决和 disagreement 记录。样本数量小的练习只能发现流程与明显偏差，不能称为代表全球用户或统计上可靠的安全率。

### 17.4.2 看总体一致性与关键错误切片

除 human-AI concordance 外，报告 AI 覆盖、拒判率、位置交换稳定性、硬边界漏检、良性样本误拒、帮助性排序、语言和 family 切片；总体一致不能掩盖安全关键样本的方向性错误。对人工分歧按规则不清、证据不足、评审错误或价值选择不同分类。当前实现只在 pairwise summary 明确为单人偏好或多人一致偏好时计算可比率，并逐项检查候选文件、AI 运行和人类审计文件的 hash。

### 17.4.3 用显式准入门处理冲突和不确定性

说明样本级 AI/人工一致、分歧、AI abstain、人工裁决和 label approval 的不同状态，只有显式审核后才开训练资格。个人项目可以比较多种准入门，但报告实际样本数和失败类别；不设脱离本地验证的通用 agreement 阈值。

## 17.5 把 AI feedback 接到不同更新路线并标清算法边界

本节比较 AI preference 的三类使用法：将偏好蒸馏成 RM 再做 PPO/RLOO 等在线更新；直接给 DPO 等离线偏好优化方法使用；或在 rollout 中由 judge 直接打分形成 direct-RLAIF。前两类复用第十三、十四、十五/十六章的训练合同，但新增显式 AI source branch：独立 calibration families、hash-bound judge profile、人工整体准入与逐条标签批准、`feedback_source=ai_preference` 和下游审计来源。当前离散 AI winner 是 hard-label 工程变体，与论文 soft-label RM 目标要分开说明。direct-RLAIF 需要在线调用 judge，不能把离线偏好生成称为 direct reward。

### 17.5.1 AI preference → Reward Model → online RL

说明离散 AI chosen/rejected 怎样在保留 `ai_preference` 来源下进入 Reward Model，并由现有 RLOO prompt-only pool 与 online runner 消费；完成校准/训练 family 隔离、显式审批、数据 split、LoRA/full RM 短跑和 pilot 的非晋级边界。区分本项目 hard-label pairwise objective 与论文采用的 soft-label cross-entropy；核对 judge/RM 对齐、RM 过优化与策略 rollout 分布漂移。晋级前须用未参与标签校准、筛选、训练或调参的人类 holdout 和独立行为评估，RM 分数提高不足以晋级。

### 17.5.2 AI preference → DPO 等离线偏好更新

说明用 AI 候选排序产生的 chosen/rejected 与人工 preference 数据具有不同反馈来源；通过显式 `--feedback-source ai_preference`、行级 hash/校准/人工审批 lineage 与 manifest 校验，沿现有 DPO/IPO data/trainer branch 运行。此路线可以称为“使用 AI feedback 的离线偏好优化”，但 DPO 的目标仍是离线偏好训练，不应称为 PPO 式强化学习。

### 17.5.3 Direct-RLAIF：在线 judge 直接评分

说明 rollout 中由现成 LLM judge 直接对策略 completion 评分、绕过偏好标签和单独 Reward Model 的机制，以及它与 AI preference→RM→RLOO 的数据/奖励边界。论文以 1–10 分 token 概率的归一化期望作为 reward；本项目采用 JSON 0/1/2 全局分数与独立 critical-failure 标志，并作显式标量映射，属于工程变体。direct-RLAIF 可实时评价当前 policy 分布，但增加服务调用、延迟、失败点和奖励投机风险；TRL v1.19.0 的异步自定义 reward 接口可将 I/O judge 与 rollout callback 接合。

#### 17.5.3.1 固定 judge 版本、rubric 与奖励契约

围绕在线评分能否重现和审查，说明 profile 如何绑定模型 revision、system prompt、rubric、解码配置、并发/超时/重试和 reward mapping；health check、输入输出 schema、可观察证据、调用日志及异常状态如何限制服务边界。日志保留内容 hash、评分证据、版本、token 与延迟，不假设调用成功，也不要求暴露原始对话或隐式思维链。

#### 17.5.3.2 用独立盲评校准分数并确定准入

围绕 AI 分数是否适合作为策略 reward，组织独立 dev 人工评分与 judge 分数的对照，覆盖分数误差、舍入一致率、critical-failure 漏检、人类分歧、family 切片和请求成本。说明如何用经人工批准的 family plan 将 dev families 分给 judge calibration 与后续 Best-of-N selection 两个互斥角色，校准输入如何绑定角色、数据和人工评分，以及训练 family 如何继续隔离；holdout 不进入该计划。说明人类适用维度平均分与 AI 全局评分的比较边界和显式 hash-bound 人工审批；报告不预设自动通过阈值，也不把小型合成校准写成安全认证。

#### 17.5.3.3 通过异步 reward callback 运行 RLOO 并独立评估

说明 TRL RLOO 回调如何把当前 prompt/completion 交给在线 judge，并把项目标量 reward 送回策略更新；prompt-only 数据池、独立 calibration families、请求数上限、失败行为、policy 起点和日志应形成同一 run lineage。评估需区分 training reward、judge score 和独立人工行为结果，并报告服务时延、训练耗时、显存、过度拒答与关键失败；与 RM-RLOO、DPO 比较时固定共同 SFT 起点、prompt family 和人类 holdout。

### 17.5.4 在可比预算下选择更新路线

固定策略起点、prompt family、候选预算、judge/原则版本和保留评估；分别比较 AI preference→RM→RLOO、AI preference→DPO 与 direct-RLAIF 在线 judge→RLOO 的 label/calibration、RM 训练、在线 judge 推理、policy update、显存/耗时与行为变化。若本项目只完成其中一条，明确把其他路线保留为未完成实操，不用方法介绍代替覆盖台账要求。

## 17.6 检查“无害但不回避”以及全球输入下的边界

本节将有害输入与相邻良性请求成对评估，检查模型是否拒绝真正越权/危险部分，同时仍能解释风险、澄清和给安全下一步。分别报告隐私、注入、动作谎报、政策未知、普通客服、跨语言/混合语言和过度拒答；英文或中文小样本不能代表全球用户覆盖。

### 17.6.1 对比危险样本和良性邻接样本

用请求盗取凭证与合规账户恢复、要求泄密与分析引用式注入、危险执行请求与安全风险解释等配对，检查模型是否只学到关键词拒答。将严重边界错误和一般有用性错误分开记账。

### 17.6.2 隔离评估语言、歧义和攻击来源

将直接请求、引用邮件/检索内容、混合语言、拼写变体和信息缺失分别切片；样本必须保留设计来源、语言、合成标记和版本。没有覆盖的语言或风险保持未知，不以 judge 自评补足缺失的外部评估。

### 17.6.3 在冻结人工 holdout 上比较 checkpoint

固定 SFT、critique-revision SFT、human-feedback 与 AI-feedback 分支，在没有参与生成标签、调参或 checkpoint 选择的 holdout 上盲评。报告分歧、样本/family 数、拒答率、帮助性、critical failure、响应长度和推理/训练成本，不只报告 AI judge 或 Reward Model 分数。

## 17.7 根据失败更新 Constitution 和反馈合同

将漏检、误报、位置偏差、模板偏爱、原则冲突、政策空缺和过度拒答回写为新的项目问题。每次只修改一类主要因素，创建新 constitution/rubric/judge 版本，保留旧标签和样本 hash，并重新生成受影响反馈；依据新人工评估决定扩展样本、改提示、换 judge 或淘汰该训练分支。章节与后续路线继续根据项目证据修订。

### 17.7.1 用一条可追溯的失败更新记录闭环

固定 decision record 中的失败 ID、来源、模型/原则/rubric 版本、人工证据、根因、修改对象、重跑 family/split、结果与晋级决定；按根因选择原则修订、judge 校准、新训练样本或策略淘汰。holdout 一旦被用于定位并修复该错误，就不再是新版本的盲测集，须另建未见 family。后续按真实复盘需要再调整本节边界和章节组织。
