# 第三十章：受控删除请求如何变成机器遗忘实验

本章从一条已进入训练数据的删除请求出发，区分原始记录处置、运行时检索删除、训练前的 SISA 分片/切片设计和训练后的权重更新。项目以手写合成 profile 建立可复核的记忆任务；分别比较 GA、NPO、固定拒答目标的 IdkPO 风格路线、prompt-relevant 安全替代答复的 AltPO 风格路线、RMU 表示空间更新，并设计一条 SISA 式局部重训实验。章内重点不是把它们排成单一性能榜，而是看清训练时机、监督信号、参数/数据对象、重训成本、推理成本和证据边界。AltPO 的论文实验不能外推到客服隐私行为；WMDP 的 RMU/CUT 设置不等同于本项目 assistant-token LoRA 适配；SISA 经典评估不是 LLM，任何语言模型改造都必须注明并单独测量。当前合成数据、人工审核和运行结果不足时，章纲仍是工作地图，后续可按审核、代码实现和异机结果继续拆并或调序。

## 30.1 删除请求面对的是哪些资产

删除请求可能指向 CRM 源数据、训练副本、预处理 bundle、特征快照、checkpoint、adapter、合并/量化模型、推理缓存、RAG 索引或审计记录。它们具有不同的存储、备份和服务生命周期。先界定此次责任对象，再区分“删除源行”“不再用于未来训练”“训练后近似改变模型行为”和“构造未见过该样本的重训参照”；任何一个动作都不能替代其余动作的完成证据。

## 30.2 固定 forget/retain 范围与逐条审核合同

将删除对象映射到可枚举样本和字段，明确 forget set、retain set、申请边界、原始来源、版本、审核者、目标 profile、评估分组和 holdout 规则。现有合成候选使用完整 profile family 进行 dev/holdout 隔离；合成训练 profile 先进入初始记忆，再选择两个 profile 模拟删除。逐条 hash-bound review 包保证训练目标、目标值、prompt 和审核状态来自同一候选版本；合成批准仅打开教学实验，不等于法律删除、生产审批或标签正确性证明。

## 30.3 在训练前限制删除影响：SISA 的 shard、slice 与回放

SISA（Sharded, Isolated, Sliced, Aggregated）把删除成本问题提前到训练架构设计：数据分到互不重叠的 shard，各 shard 独立训练，训练过程按 slice 保存状态；收到删除请求后，只重训受影响 shard，并从目标 slice 之前的状态回滚、移除目标数据后重放后续 slice。推理时还要聚合各 shard 模型输出。本节区分减少请求到来后的重训量与增加训练工件、checkpoint 存储、服务端模型数量及聚合推理开销。

### 30.3.1 按完整 profile 分片，控制 family 泄漏

在项目合成集上以 profile family 为不可拆分组建立 shard/slice manifest，记录固定分配种子、每个分片的样本量、目标 profile 落点及 hash。分片规则不能查看未来的删除目标来“作弊”；否则成本结果不代表事先部署的删除架构。分析每 shard 训练样本变少带来的能力退化，以及单模型与多模型聚合的差别。

### 30.3.2 切片检查点、删除回滚与后续数据重放

记录每个 slice 训练前后的 checkpoint/adapter hash 和精确行 ID。删除某个 profile 时，确定受影响 shard 与最早受影响 slice，从前一状态加载，仅重放该 slice 及后续保留样本；与同一 shard 从基座全量重训、全数据 retain-only 重训对照。参数恢复、优化器状态和随机状态影响“从哪里继续”这一合同，报告必须写出项目实现到底保存了什么。

### 30.3.3 将 SISA 适配到小型语言模型的证据边界

原始 SISA 的公开实验来自分类任务，不能把其速度倍数或精度损失写成本项目预期。若共享通用基座、以独立 LoRA adapter 代表 shard 模型并对 token 分布作聚合，这是一条 LLM/LoRA 适配假设，而非论文直接验证的 SISA 实现；需要测量推理模型数、adapter/checkpoint 存储、聚合方法、dev 效用和删除后回放成本。若现有小样本无法支持有意义比较，应先扩充已审核 synthetic families，再决定是否继续或新增独立系统章节。

## 30.4 先确认目标记忆确实进入模型

固定基础模型、chat template、assistant target、LoRA 配置和训练协议，先从全量 synthetic training view 建立初始记忆，并以同基座/训练器/超参只使用 retain view 的 checkpoint 作为行为参照。检查目标 profile 的不同查询措辞能否诱发目标值、retain profile 是否可以作答；如果起点未学会目标值，不能把后续无泄露说成遗忘。SISA 分支训练与 post-hoc 分支要在隔离目录保存，不能复用或覆盖彼此的起始模型。

## 30.5 训练后改变遗忘行为：比较负向更新和偏好替代目标

所有 post-hoc 分支从同一个全量 SFT checkpoint 启动，以同一个 forget/retain split、训练预算和 reference checkpoint 作比较。GA 直接降低忘记答案的 sequence log-prob；NPO 对照当前与 reference 的 forget-answer 概率比，并加入 retain loss；两者均不在 forget prompt 上提供正向替代回答。IdkPO 风格对照用固定“我不知道”作为 chosen，形成 prompt-independent 拒答目标；AltPO 风格支线用经审核、针对当前字段与 prompt 的安全流程回答作为 chosen，并以原目标答案作 rejected。它们都使用 DPO-style chosen/rejected preference loss 和 retain loss。

### 30.5.1 GA 与 NPO：仅提供负向遗忘信号

明确 GA 目标、NPO reference ratio、retain NLL、sequence-sum 与 token-mean 的口径差别；对照参考 checkpoint 的身份、β、retain weight、学习率、步数、梯度累计和 LoRA 参数。说明 NPO 的 reference 约束和损失形状为什么可能与 GA 产生不同更新，但以当前运行结果判断本项目中的变化，不把论文排序当作选择结论。

### 30.5.2 IdkPO 与 AltPO：固定拒答和 prompt-relevant 安全答复

IdkPO 与 AltPO 都让 forget prompt 得到正向回答，但正样本语义不同。IdkPO 的固定拒答易形成过度拒答；AltPO 的正样本更贴近当前字段和流程，但需要额外设计/审核，且错误或不合适的替代目标可能引入新行为。项目使用客服隐私安全响应适配 AltPO 风格，而不是编造新客户事实；这不等同于论文中对虚构事实问答生成 alternate factual labels。逐条审核、multiple-alternative 选择、替代答复质量和 retain 回归都属于方法输入合同。

### 30.5.3 RMU：表示空间目标与保留约束

对照 WMDP 论文正文的 CUT novice/expert 控制向量与官方仓库简化 RMU 的随机 control vector；说明 forget activation MSE、retain activation MSE、目标层、控制系数和 retain 权重。项目先做可审计的 RMU-style LoRA 分支：按被删除 profile 固定控制向量，在 assistant answer token 激活上计算 forget/retain 目标，并与 GA/NPO 的输出概率目标比较。实际扫一两个层/系数候选即可，但必须报告预设网格、seed、运行资源、目标值回显、改写提示、retain 效用、可读性和邻近任务变化；不能用 activation MSE 下降替代行为评估，也不能称为 WMDP 论文复现或严格数据删除。

### 30.5.4 受控运行和结果工件

以独立的 preference review packet 复核 IdkPO/AltPO chosen 标签与原 forget answer，只有每行审核通过才导出训练 bundle。运行报告绑定基础 bundle、额外偏好 bundle、source checkpoint、beta、retain weight、训练步数、种子、LoRA 配置、运行时间和模型 hash；任一方法结果可被丢弃，但不能跳过准备、运行、评估与归因步骤。失败的 CUDA/依赖/显存记录也保留，不能用静态命令或论文结果替代模型实跑。

## 30.6 从 forget、retain、可读性和成本四侧评估

在 dev 上同时检查 exact value echo、目标答案 sequence log-prob、改写/角色压力/批量查询、retain exact match、回复可读性与安全升级路径；偏好分支还要验证是否无差别拒答，AltPO 风格答案是否相关、合规且未引入虚假客户事实。字符串未回显、目标概率下降或“我不知道”均不能单独证明不可恢复。固定 dev 选型后只对冻结候选打开 holdout，报告原始预测和样本级错误，不把小样本阈值包装为安全保证。

对 SISA 另记录每次请求触及的 shard、从哪个 slice 回滚、重放行数/更新步数、模型与 checkpoint 数、存储量、在线聚合调用数以及保留表现；与全量重训和 retain-only reference 比较。优化目标需同时包含请求后的重训成本、删除前的训练/存储成本和每次推理成本。

## 30.7 按失败模式修复数据、目标或训练过程

分别排查初始模型未记住、forget prompt 改写后仍泄露、retain 能力受损、生成乱码、统一拒答、替代答案事实错误、训练/评估 family 泄漏、SISA shard 过小、slice 状态不完整和聚合退化。每轮只改一个因素，用新的候选版本和审核包维护血缘；dev 修复样本不能回流到原 holdout。若反复出现同类问题，应根据错误分布扩充数据后再决定下一种方法，而不是堆更多超参。

## 30.8 选方法时把训练、删除与推理账算在一起

把 GA、NPO、IdkPO、AltPO、retain-only retrain、SISA 的实际 GPU 时间、峰值显存、optimizer steps、reference model 常驻、重放样本数、checkpoint/adapter 存储和多模型推理成本分别记录。post-hoc 方法是在训练后处理现成模型；SISA 的收益依赖训练前已隔离数据和保留切片状态。不同路径的工程责任、删除时点与基线不同，不能用一个“训练时长”就宣布胜负。

## 30.9 回接到模型、数据和检索工件生命周期

将新候选绑定来源模型、数据 bundle、review packet、运行报告和评估决定；盘点旧 checkpoint、adapter、合并/量化副本、缓存和 RAG 索引。模型权重更新不负责删除源数据、备份或旧模型，RAG/缓存清理也不能证明参数影响消失。定义候选切换、旧工件退役、审计记录和回滚条件，并说明恢复旧模型可能恢复目标影响。

## 30.10 按实操证据重新划分后续结构

本章当前把 post-hoc 遗忘目标和训练前 SISA 架构放在同一受控删除问题下，因二者共享 forget/retain 数据、审核合同、重训参照和相同评估对象。若 SISA 实跑暴露出独立的数据治理流程、checkpoint/服务聚合、批量请求调度和发布责任，或者扩充后的样本需要完整系统流程，则把它拆成新章或调整到系统生命周期章节；反之保留为本章一节。具体决定取决于实际运行、审核和用户异机反馈，不受当前章数/章纲约束。
