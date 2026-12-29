# 第三十四章：完成项目交付并为后续垂域迁移留出边界

本章把前面各条训练和控制路线收成一个可复核的项目包。交付的对象不是一份孤立权重，而是能回答“它由什么数据和规则产生、实际在哪个环境运行、结果由谁按什么标准检查、为何被选择或淘汰、换一台机器怎样重建”的证据链。项目可以采用 SFT、LoRA、偏好优化、RLHF/RLAIF、可验证强化学习、蒸馏、安全训练、人设训练、知识编辑、遗忘或运行时控制中的不同组合；这些分支不自动构成一条必然晋级的流水线。

本章是当前工作稿。项目状态截至 2026-12-15：ABCD 数据审计和传统文本基线已有本地运行记录；第33章的18张人工合成截图已在仓库外渲染并逐张完成图面 QA，题目和标签仍待人工审核，processor、VLM 和 LoRA SFT 尚未运行。审核包已补齐逐样本上下文 hash 与独立填写说明，仍没有任何样本获批。其他后训练分支多数已有草案、脚本和命令，但数据审核、目标容器训练与评估仍待回传；没有已验证的后训练 checkpoint、跨方法选择结论或生产证据。覆盖台账逐项记录状态；总纲、目录和本章组织继续随实操证据调整。

## 34.1 从数据到候选模型，画出可追溯的血缘

交接时先画出一张能沿着文件和摘要值逐步核对的图。每个模型候选都要能回到它使用的基座、训练/评估数据清单、任务合同、提示模板、代码版本和运行环境；每个结果也要能回到实际接受评分的预测文件和评分规则。Google Cloud 的 MLOps 实践文档把数据准备、训练、评估、模型验证、服务和监控连成生命周期，并建议保存每次运行的版本、参数、时间和产物指针；本项目沿用这些追踪目的，但不依赖 Google Cloud 平台。[Google Cloud MLOps 指南](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning?hl=en)

```mermaid
flowchart LR
  source["固定公开数据与合成挑战"] --> prep["字段审计、审批与 split manifest"]
  contract["任务、角色与安全合同版本"] --> prep
  base["基座模型与不可变 revision"] --> run["独立方法分支和运行报告"]
  prep --> run
  code["源码版本、依赖锁、配置与命令"] --> run
  run --> artifact["adapter / checkpoint 与工件 hash"]
  protocol["冻结评估合同、dev 与盲审"] --> compare["候选选择记录"]
  artifact --> compare
  compare --> package["交付包、服务配置与回滚点"]
  package --> target["目标环境预检与人工监督"]
```

对一个具体分支，至少能填出以下关系：

| 关系 | 要留存的证据 | 为什么需要 |
| --- | --- | --- |
| 数据与任务 | 数据来源/版本、SHA-256、字段可见性合同、样本审批状态、family split manifest、训练目标合同 hash | 说明模型究竟学了什么任务，以及评估数据是否曾进入训练 |
| 基座与方法 | 模型 ID 和 revision、父候选 ID/工件 hash、方法名、训练信号、配置与脚本版本、依赖锁 | 说明这是哪个模型的哪一种更新；LoRA 还要保留其加载所需的基座和 adapter 配置 |
| 单次运行 | 稳定 run ID、完整命令、开始/结束时间、退出码、硬件和软件版本、日志/资源报告位置 | 将“有训练脚本”与“这条命令实际跑完”区分开，并为失败复盘留下入口 |
| 评估与选择 | evaluation contract hash、split/data manifest hash、预测/评分报告 hash、样本与 family 分母、必需 gate、人审状态、选择理由 | 说明比较成立的条件；结果数字本身不足以决定晋级 |
| 交付工件 | adapter 或模型目录 tree hash、tokenizer/processor/template 版本、许可证/使用条件、服务配置与回滚候选 | 换机器时才能确认拿到的文件和评估过的是同一份 |

真实对话、原始预测、人工评审理由和 reviewer 身份放仓库外；版本库保留可公开的汇总、源文件 hash 和相对路径。hash 能检查文件是否变化，但不证明内容质量、授权状态或标签正确。合成候选还要带来源类型、设计目的、父样本/知识版本和人工审批状态；不得从“哈希匹配”跳到“可训练”。

## 34.2 用证据类型描述进度，不把静态准备当作结果

项目进度不能只用“完成/未完成”一列。建议按证据来源分别登记，多个状态可以并存：

| 证据类型 | 可以说明 | 不能说明 |
| --- | --- | --- |
| 外部来源支持 | 某方法或接口在所引论文、官方文档或固定源码中的定义与公开行为 | 本项目环境已兼容，或已获得相同效果 |
| 静态检查 | 源码/JSON/合同文件结构通过指定审阅或解析 | CLI、模型、训练、服务或评估已运行 |
| 项目本机运行 | 所记录的环境、输入和命令产生了该报告或工件 | 另一容器能运行，或真实业务会有同样表现 |
| 用户目标容器运行 | 用户回传的日志、版本、工件 hash 和指标支持该环境下的观察 | 企业生产试点或正式验收 |
| 人工/领域审核 | 指定审核人员按固定 rubric 审核了所绑定的样本/输出 | 小型单人审核等同独立共识，或自动代表全球用户 |
| 生产证据 | 已授权上线范围内的监控、事故和复核记录 | 对未经评估的新场景也成立 |

第25册当前已有真实本机证据：固定 ABCD 版本的文件哈希、结构审计、数据切分与若干传统基线结果记在[项目 README](../../projects-25-vertical-post-training/customer-support-workflow/README.md)及相应章节/报告中。它们只支撑当时固定任务、切分和环境下的观察。第33章还新增了截图渲染与逐张图面 QA 证据，但样本内容/标签尚未获批，也没有 processor 或模型运行结果。第25册大部分后训练技术仍处于“静态代码交付、数据/审批门待完成、目标容器待运行”状态，逐项以[后训练实操覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)为准；当前没有已审核的完整训练集、经用户目标容器验证的后训练 checkpoint、跨方法选型结论或生产上线证据。

硬件观察也要写清层级和时间。2026-12-11 的 `nvidia-smi` 输出显示 shell 可见四张 V100，但没有做 PyTorch CUDA 探针、模型加载或训练；因此这只是主机可见性记录，不能写成模型/依赖已兼容。换到执行容器后，仍需记录 Python、PyTorch/CUDA、Transformers、TRL、PEFT、模型 revision、设备和峰值显存。

每个分支的记录建议使用 `not_run`、`preflight_failed`、`run_failed`、`ran_unreviewed`、`evaluated_not_selected`、`selected_for_next_stage` 等明确状态。失败不是要删掉的脏记录：保存命令、退出码、错误摘要、资源使用和修复假设，后续即可判断是数据合同、依赖、显存还是方法本身的问题。只有真正运行并完成它所属类别的评估，覆盖台账里的“待实操”才能更新；代码齐全不等于覆盖完成。

## 34.3 比较方法分支，并记录晋级、淘汰和方法边界

后训练路线包含不同更新对象和监督来源。CPT、SFT、LoRA/QLoRA、偏好优化、RLHF/RLAIF、RLVR/PRM 和蒸馏会使用不同训练目标；模型知识编辑和遗忘是有特定目标的参数更新；CAA 改变运行时表示，prompt/RAG/profile memory 通过系统输入或外部状态控制行为，服务策略门负责拦截和升级请求。安全红队、人评和跨阶段评估提供证据，本身不是权重更新算法。比较时先说明改变的是权重、推理状态还是系统组件，再选相应的指标与操作成本。

同一阶段的候选尽可能共享任务合同、基座 revision、输入样本、split、提示模板、解码、评分人和 rubric。若方法监督信号或任务输出不同，就分组报告，不把 raw-action accuracy、人设 rubric、安全漏升级率、GPU 小时和人工分钟加成单一总分。每种方法都要有自己的运行报告和结论；不合适的结果可以不传给下一个阶段，但该方法仍须完成本册承诺的最小实操闭环。

模型选择按以下顺序进行：

1. 冻结候选 ID、评估合同和 dev/calibration 数据 manifest；检查目标合同和可比指标一致。
2. 在 dev 上比较候选，先检查硬性行为/安全 gate，再读任务指标、语言与 challenge-family 切片、失败样本、耗时和峰值显存。
3. 写下选择理由、淘汰理由和未解决风险，冻结候选集合 hash；不能因为一个平均分高就忽略严重失败或长尾切片。
4. 只有选择冻结后，才对选中候选打开 holdout。holdout 发现的问题可以触发新版本或新挑战，但不得把旧 holdout 错例直接回灌后仍沿用同一 holdout 声称盲测。
5. 未晋级候选保留为 `not_selected` 或 `blocked`，明确后续可复用的代码、数据和经验，不把它的 checkpoint 混入下一分支。

本项目已提供[候选选择记录模板](../../projects-25-vertical-post-training/customer-support-workflow/contracts/checkpoint-selection-record.template.json)、[记录审计脚本](../../projects-25-vertical-post-training/customer-support-workflow/scripts/audit_checkpoint_selection_record.py)和[checkpoint 工件 manifest 脚本](../../projects-25-vertical-post-training/customer-support-workflow/scripts/create_checkpoint_artifact_manifest.py)。选择审计检查候选身份、评估合同与 split、必要 gate、holdout 时序及证据字段，不替人排序或批准模型；MLflow 等实验平台也可以记录 run、参数、指标和文件，但当前仓库没有部署它。[MLflow Tracking 文档](https://mlflow.org/docs/latest/tracking/)说明了它可记录这些运行信息；工具是否引入应由多人协作、远端存储和审计需求决定。

## 34.4 组装可以复核、可以迁移的项目交付包

被选中的候选至少要附四类材料：

1. **项目合同**：当前任务、允许用途、明确禁止项、人工复核责任，以及数据/角色/安全政策版本。此项目只给客服提供内部候选建议，不自动执行退款、订单修改或对外发送。
2. **复现材料**：源码 commit 和干净状态说明、依赖锁、完整启动命令、环境变量、模型与 tokenizer/processor revision、数据和配置 hash、训练/评估日志与运行摘要。若 checkout 有未提交改动，要附 patch hash 或源码快照，不能只写一个 Git commit。
3. **模型材料**：LoRA adapter、合并 checkpoint 或多模态模型所需工件；注明类型、hash、基座 ID/revision、adapter target modules、dtype、tokenizer/processor 与 chat template。Hugging Face 的模型卡指南同样建议明确用途/限制、训练参数、数据和评估结果，并允许标注 adapter 与基座的关系；本项目采用这类信息结构，但不需要公开上传权重。[Model Cards 指南](https://huggingface.co/docs/hub/main/model-cards)
4. **运行手册**：目标机器加载/预检步骤、服务配置、API 请求示例、始终人工确认的边界、日志与隐私策略、已知风险、故障处理和回滚候选。部署前重新验证包版本、GPU 能力、显存、processor、输入输出 schema、时延和失败回退；原机器能 `nvidia-smi` 不足以代替目标机器预检。

合并 checkpoint 的 hash manifest 可在目标环境实际产物生成后执行：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/create_checkpoint_artifact_manifest.py \
  --candidate-id "b25-candidate-001" \
  --model-id "Qwen/Qwen2.5-0.5B-Instruct" \
  --model-revision "REPLACE_WITH_IMMUTABLE_REVISION" \
  --artifact-dir /tmp/b25-handoff/model-merged \
  --output /tmp/b25-handoff/checkpoint-artifact.json
```

该命令会拒绝读取/写入仓库内部路径，并计算权重目录的 tree SHA-256；LoRA 分支应交付 adapter hash、adapter 配置和所依赖的精确基座，不要把 adapter 当作独立完整模型。填完 selection record 后可以运行：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_checkpoint_selection_record.py \
  --record /tmp/b25-handoff/checkpoint-selection-record.json
```

审计输出是结构与时序检查，不证明模型有效、安全或有发布资格。上述命令和正文步骤目前属于静态交付；在目标容器真正执行前，不得记录为已验证代码。

个人项目可在仓库外按如下方式整理交付目录：

```text
b25-handoff-<candidate-id>/
├── README.md                    # 用途、限制、重建步骤、联系人/责任角色
├── selection-record.json       # 冻结候选与选择理由
├── model-card.md               # 基座、训练信号、数据范围、评估、限制
├── manifests/                   # 数据/代码/环境/模型/评估合同的 hash 与版本
├── reports/                     # 聚合指标、资源、错误分类、风险和人审结论
├── artifacts/                   # adapter 或合并模型；受许可证和权限控制
├── serving/                     # API 契约、依赖、配置和启动命令
└── rollback.md                  # 回退到哪个不可变候选及如何验证
```

公开仓库只保存允许分享的脚本、文档、无敏感信息的模板与聚合结果；原始对话、预测正文、reviewer 身份、私有审批记录、访问凭据和模型文件按使用条件另行保存。若使用模型注册表，登记 model version 到训练 run 和评估记录的关系，而不是只登记一个可覆盖的 `latest` 标签。Google Cloud 文档也把旧模型指针和本次评估指标纳入运维记录；它们对回滚有用，但回滚演练仍需在项目目标环境实际执行。

## 34.5 企业迁移前复核，并根据新证据修订目录

ABCD 与人为构造的挑战数据适合复现流程，不代表任何企业数据、客服策略或全球用户分布。迁移到企业环境前，至少逐项找业务/数据/安全负责人重新确认：

| 迁移项 | 必须核对的问题 |
| --- | --- |
| 数据权利与隐私 | 数据能否用于训练和外部模型？哪些字段可见、可留存、可导出？删除、更正和保留期如何执行？ |
| 业务合同 | 谁批准流程与动作规则？策略冲突、版本生效时间、未知状态和必须转人工的条件是什么？ |
| 评估代表性 | 语言、渠道、客户类型、流程长尾、攻击方式、图片/附件和人工工作量是否覆盖真实使用范围？每一类标签由谁审核？ |
| 人工监督 | 哪些输出永远需要人工确认？分歧由谁仲裁？安全事件和错建议如何上报？ |
| 系统边界 | 模型是否有工具/API 权限？执行动作和发送消息是否由独立授权层控制？输入输出日志如何最小化？ |
| 运维与回退 | 目标硬件/依赖是否兼容？谁监控质量和漂移？何时停用、回滚、冻结反馈或重新训练？事故后由谁复盘？ |

NIST 的生成式 AI 风险 Profile 建议依组织情境维护模型与数据来源、已知问题、监督职责和评估记录，并安排持续风险复查；这是一种风险管理参考，具体企业仍要由其责任人判断法律、政策和业务要求。[NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) 本项目没有企业授权数据、正式政策 owner、生产监控或线上事故证据，所以当前交付只能说明学习项目的可复核状态，不构成企业发布许可。

目录是项目当前状态的导航，不是锁定项目变化的合同。每当容器运行暴露新依赖/硬件问题、人工审核发现标签争议、不同方法产生新的性能与成本取舍、线上/服务演练暴露新的控制边界，先写入本册 progress，再判断应修改当前小节、拆并章节、插入新章或重排路线；覆盖台账保持方法覆盖不丢，目录只反映当下最清楚的组织。总纲可以同步调整以承接新的项目定位。当前 34 章及各章目录都只是工作版。

本章对应的研究依据、可复用接口与当下未完成项见[本章研究记录](../../research/book-25-vertical-post-training/book25-ch34-project-handoff-evidence-2026-12-11.md)、[项目 README](../../projects-25-vertical-post-training/customer-support-workflow/README.md)、[后训练实操覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)和[项目进度交接](book-25-project-start-2026-12-03.md)。
