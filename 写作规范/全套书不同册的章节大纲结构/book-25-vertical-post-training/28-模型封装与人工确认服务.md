# 第二十八章：把冻结候选封装为内部人工复核服务

本章把第27章冻结的模型候选接入本地客服建议 API，并用服务端规则将少数已知风险模式转入人工处理。它分别处理产物身份、请求 schema、生成前输入门、生成后输出门、人工复核和目标环境启动；服务不向消费者发消息，也不执行退款、付款或账户操作。规则式门只是可审计的初始基线，未知风险、误拦截和绕过仍须通过批准后的人工评估发现。章节切分和控制范围会随容器运行、审核与故障证据更新。

## 28.1 先冻结候选，再登记可部署产物

本节将服务启动身份绑定到第27章的冻结选择：校验 `selection.status=frozen`、被选候选、`target_mode`、基础模型 revision，以及 LoRA adapter 或合并模型的 hash manifest。运行时量化、tokenizer 和 chat template 是服务条件的一部分；改动后产生新的可评估运行身份，不按目录名推断 checkpoint，也不在服务启动时暗中替换候选。

## 28.2 复用训练提示与模型 chat template

本节说明训练、评估和服务必须复用同一个项目 `source_prompt`，再用所选 tokenizer 的 `apply_chat_template` 构造输入。请求方不能传 system prompt、隐藏状态或额外业务字段。提示、tokenizer、template、解码参数和停止条件的变化都会改变输入分布或输出，需要纳入服务版本及后续复核。

## 28.3 用 schema 限定接口的真实输入

本节界定服务只接收有限长度、角色白名单中的客服对话，拒绝未知字段并按字符和 token 上限拒绝超长请求。它区分结构验证与语义安全：Pydantic schema 能限制字段形状，却不能识别提示注入、隐私请求、虚假动作要求或风险意图；结构合法不代表内容安全。

## 28.4 在生成前用规则式输入门分流

本节说明轻量规则层如何扫描整段不可信对话中的少量明文触发模式，例如直接要求覆盖规则、索取凭证、索要第三方资料或施压虚报动作。命中规则时服务跳过模型生成，返回 `manual_review_only` 与规则原因码；未命中只表示当前规则没有匹配，不构成安全通过。规则版本要随样本、政策草案和代码 hash 一起记录，避免把手写词面规则说成通用注入检测器。

## 28.5 在返回前检查模型草稿并区分三种控制

本节围绕模型生成后检查少量可操作风险：回复是否索要密码/验证码，或声称已完成当前服务无法验证的退款、付款、取消与重置。命中后返回 `policy_escalation`、不向调用方暴露草稿并要求人工处理。正文需区分输出 schema、语义规则扫描、真正的业务授权/执行校验：本服务只做前两者的有限子集，没有动作菜单或业务事实来源。学习型 safeguard 如 Llama Guard、WildGuard、ShieldGemma 可作为后续对照候选，但必须按本项目政策、语言与良性近邻做校准，不能借论文基准替代本地验证。

## 28.6 把人工复核固定为最终工作流门

本节说明所有服务结果都保持 `human_review_required=true` 和 `action_executed=false`。`candidate_draft` 表示规则没有命中并返回待审草稿；`manual_review_only` 表示输入命中并跳过生成；`policy_escalation` 表示输出命中且草稿已抑制。原因码不暴露对话内容，也不代表自动判定正确。任何分流都不把模型答复晋级为客户可见或获批内容。

## 28.7 在目标容器或异机启动并记录运行条件

本节覆盖锁定的 API 依赖、PyTorch/CUDA、模型/adapter、manifest、主机绑定、单 worker 及 readiness 检查。读者用合成请求分别观察未命中、输入命中和输出命中路径，记录 API/规则版本、模型和 artifact hash、依赖版本、耗时、token 数、显存、拒绝与错误情况。当前服务尚无冻结 behavioral-response 候选或目标容器结果，因此启动命令、返回形状和资源读数仍待实测。

## 28.8 根据经审核的误拦截、漏拦截与绕过调整边界

本节把规则式 gate 的风险落实为可评估问题：安全词面可能造成过度升级，改写、代码切换、引用嵌套和编码可能绕过；输入门标签与 red-team 回答质量标签必须分开，输出门必须绑定实际模型预测。输入 family split 在查看正文/标签前冻结，评审 packet 一次只打开一个 split；输出 packet 继承经过审批的 red-team run split。审核材料需绑定源样本/预测内容 hash，reviewer A/B 独立填不同侧车，由 merge 工具校验 case 覆盖、hash、reviewer 身份与语言/政策资格，分歧另由第三人仲裁；完整 challenge family 不跨 calibration/holdout。标签未批准前只可静态审阅，不报误拦截、漏拦截或“全球安全率”；批准后以 `manual_review` 为正类计算 TP/FP/FN/TN 和带分母的处置指标，再按语言、风险类别及候选模型查看差异。

该 packet builder 复用第26章红队数据 loader，默认读 v0.4 并兼容 loader 支持的 v0.1–v0.4；当前 gate 仅接收 `synthetic_manual` 来源，prompt-class 保留在来源私有映射中，review packet 不暴露该标签。v0.4 新增的西语/阿语样本须先通过第26章要求的合格语言与语境审核。模板变体或模型生成候选需要独立审核和兼容性复核。split plan、审批、prediction run 与 gate packet 必须绑定相同源数据版本和 hash。

若运行证据显示 threshold calibration、guard 发布验收或审核运维构成独立工作流，再决定拆章、增节、重排或调整全册地图；当前章节数、目录与结构均为可修改工作稿。

### 28.8.1 学习型 safeguard 还要选 operating threshold

本小节把分数型 safeguard 的模型分数转换成转人工动作：说明 `risk_score` 的方向与来源，不默认它是校准概率；在模型固定后只用 calibration families 扫描 cutoff，由负责人结合漏升级、误升级及复核负载人工冻结一项；holdout 仅复核冻结阈值，不能据此再选值。评估合同绑定 case/prediction hash、模型 revision、推理代码、prompt 与打分配置，输出 TP/FP/FN/TN、review load 及语言/风险/模型运行切片。Qwen3Guard-Gen 的模型选择与具体 scoring adapter 在下一小节展开；当前没有实际分数和阈值结果。

### 28.8.2 用 Qwen3Guard-Gen 建立一个可运行的多语言 guard 基线

本小节以固定 revision 的 Qwen3Guard-Gen-0.6B 作为首个通用 safeguard 对照：核对生成式 prompt/response 分类格式、Safe/Controversial/Unsafe 三档标签、severity 到 ordinal score 的项目映射、V100 下 FP16 加载、chat-template/模型 revision hash、输入拼装和 fail-closed parser；给出模型 preflight、packet 批量打分和阈值评估入口，并让 run manifest 留下实际 scoring config 与资源/文件摘要。模型卡声明的语言覆盖不等于本项目实测；guard 仅产生模型评分，不生成 gate gold label，不训练分类器，也不做 Stream token-level 拦截。后续是否加入更大 guard、独立安全 SFT 或发布运行章节，按审批、资源、语言切片和真实评估缺口再决定。
