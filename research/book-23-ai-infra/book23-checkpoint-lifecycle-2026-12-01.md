# 第 23 册第 10 章：Checkpoint 生命周期研究记录

- 检索日期：2026-12-01
- 研究问题：分布式训练 checkpoint 怎样保存并行状态、处理异步 staging、提交完整版本、加载到相同或不同布局，以及验证恢复和生命周期策略。
- 范围：PyTorch Distributed Checkpoint 2.15 文档与教程、PyTorch async recipe、DeepSpeed 当前 checkpoint API、AWS S3 单 key/多 key 一致性、PyTorch deterministic algorithms。未推导统一保存间隔公式、硬件吞吐或最优 retention 数量。

## 主要发现

1. PyTorch Distributed Checkpoint 2.15 支持多 rank 并行保存和加载；典型 checkpoint 包含多个文件，且文档描述对受支持的状态形式在 load 时可对不同并行规模/拓扑重新分片。它需要目标模型/状态提供相应 sharding 信息；此能力不是所有框架和所有 checkpoint 格式的通用属性。
2. PyTorch DCP 文档说明 stateful objects 的 state_dict/load_state_dict 可接入保存与恢复；model 和 optimizer state 可由 get_state_dict/set_state_dict 等 API 处理。应用仍要显式管理额外状态，例如训练 step、数据游标和其自定义状态。
3. PyTorch DCP 2.15 文档警告保存的 state_dict 不保证跨 PyTorch 版本向后兼容。因此格式/schema/framework version 应在 checkpoint metadata 中记录，升级时需做兼容性测试或显式转换。
4. PyTorch async recipe 描述 async_save 先 staging state_dict，再异步写入。默认 staging 可将状态复制到 CPU memory；它保护后续训练参数变更不影响待序列化快照，但会提高 CPU 内存，并可能有 D2H staging 开销。recipe 建议管理 future、等待上传完成，通常限制并发 in-flight checkpoint 数量以控制内存压力。async API 与具体 staging 功能随 PyTorch 版本变化。
5. DeepSpeed 当前官方入门文档说明 save_checkpoint/load_checkpoint 可管理 model、optimizer、LR scheduler state，并允许 client state 保存训练 step 等用户状态；其 distributed save 示例要求所有相关 processes 调用保存方法，不能随意只让 rank 0 执行。这是 DeepSpeed API 约定，不是每种 checkpoint 库的统一规则。
6. DeepSpeed ZeRO 文档支持从分片 checkpoint 转换/汇总模型权重，但转换占用 CPU 内存，且导出权重与完整训练状态 resume 的用途不同。当前 DeepSpeed 版本对 universal checkpointing、parallelism 和 elastic resume 有特定支持边界，不应宣称任意 GPU 数或 layout 都能恢复。
7. AWS S3 文档规定对象 PUT/DELETE 具有强 read-after-write 一致性；更新同一 key 原子，但不支持多 key 原子更新，且并发写同一 key 需应用处理。因此将分布式 checkpoint 的多 shard 发布到 S3 时，需另设符合后端语义的 commit metadata/pointer/manifest 协议。
8. PyTorch deterministic algorithms 文档说明相同输入在相同软件和硬件下可得到确定输出的要求需要显式约束；即使启用 deterministic algorithms，这一设置本身也不足以保证应用可复现。因此保存 RNG、data order 与 config 能支持状态恢复，但不能单独承诺逐位一致训练轨迹。
9. Checkpoint 调度间隔是任务级恢复目标、保存与 staging 开销、故障/抢占记录、作业时长和存储成本之间的权衡。官方框架文档不提供适用于所有大模型任务的固定最优间隔，本章不引入带虚构系数的解析公式。
10. DeepSpeed 将 activation checkpointing 作为训练期激活内存优化机制单独描述；它与把训练状态保存到持久存储以便中断恢复的 checkpoint 不是一件事。

## 来源与证据边界

### PyTorch Distributed Checkpoint 2.15

- URL：<https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html>
- Getting Started：<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>
- 支持：多 rank checkpoint、FSDP/并行 state dict、load-time resharding、状态对象抽象及加载前状态布局需求。
- 边界：PyTorch DCP API 和其支持的 state_dict/planner/parallelism 组合；saved state_dict 文档注明不保证跨版本 backward compatibility。

### PyTorch Asynchronous Saving with DCP

- URL：<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>
- 支持：async_save staging 与上传阶段、CPU staging memory、D2H 影响、futures、排队和 in-flight 管理；recipe 标注版本特性。
- 边界：PyTorch DCP 的具体实现，不代表所有框架的异步保存路径；性能收益要在应用时间线上实测。

### DeepSpeed Model Checkpointing

- API：<https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html>
- Getting Started / checkpoint API: <https://www.deepspeed.ai/getting-started/>
- 支持：DeepSpeed 保存训练状态、调用者 client state、分布式 rank 参与约定、ZeRO 模型权重导出。
- 边界：DeepSpeed 版本、ZeRO stage 和 Universal Checkpointing 支持矩阵；不可泛化至其他 checkpoint backend 或所有并行布局。

### DeepSpeed Activation Checkpointing

- URL：<https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html>
- 支持：DeepSpeed 中 activation checkpointing 属于训练期激活内存优化 API。
- 边界：不描述持久化训练状态、分布式 checkpoint 的存储格式或中断恢复语义。

### Amazon S3 — data consistency model

- URL：<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html>
- 支持：S3 对象 PUT/DELETE read-after-write、同一 key 原子更新、无跨 key 原子更新和并发写语义。
- 边界：AWS S3 当前服务定义，不代表其他 object store 或兼容 API 的服务保证。

### PyTorch deterministic algorithms

- URL：<https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html>
- 支持：确定性算法的输入、软件和硬件前提；启用该设置本身并不充分保证整体应用可复现。
- 边界：该 PyTorch API 的确定性约束说明；完整逐位复现还受模型、通信、数据加载和运行环境影响。

## 对章节修订的影响

- 将旧章节长篇“16项坏样本审计”替换为状态机、平台决策点和真实恢复验证。
- 删除未经测量的 Adam/checkpoint 大小倍数、保存/加载吞吐效率系数、异步重叠率、固定 RPO/RTO、跨区成本与硬门槛公式。
- 用 PyTorch DCP 的 load-time reshard 作为可支持实例，同时说明它是状态格式与框架能力，不等于所有训练平台的弹性恢复。
- 明确异步只改变 staging/写入的调度方式，不消除快照一致性、CPU/GPU copy、资源争用、future 完成和提交流程。
- 区分模型权重导出、训练状态 checkpoint 与 activation checkpointing；把 RNG、dataloader 和用户状态列为需要应用显式管理的候选。
- 在 commit 流程里按后端语义提交完整版本，不依赖对象存储 rename 或多 key 原子事务。

## 2026-12-08 官方资料复核补充

本补充记录本次精修时重新核对的当前官方资料。它更新框架能力和版本边界，不记录章节进度或编辑决定。

### PyTorch Distributed Checkpoint 与异步 staging

- Distributed Checkpoint 主文档：<https://docs.pytorch.org/docs/main/distributed/checkpoint.html>；稳定文档：<https://docs.pytorch.org/docs/stable/distributed.checkpoint.html>。本次检索日期：2026-12-08。当前主文档描述多 rank 并行保存/加载、受支持状态的加载时重分片，以及 `AsyncStager`/`DefaultStager` 的 staging 选项；API 组合和 staging 行为须按使用的 PyTorch 版本核对。
- PyTorch 2.15 DCP 文档：<https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html>；教程：<https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>。文档说明 DCP 通常生成多个文件，并要求加载前创建目标状态布局；保存的 state dict 不保证跨 PyTorch 版本向后兼容。适用边界是 DCP 支持的 state dict、planner 和并行布局，不是任意框架的通用转换能力。
- PyTorch 2.15 异步保存教程：<https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html>，页面说明 `async_stager` 与 `DefaultStager` 自 PyTorch 2.9 引入。教程区分 staging completion 与 upload completion，说明默认异步保存中的设备到主机 staging 仍可能阻塞训练线程；异步 staging 可在计算期间安排复制，但会占用后台线程、CPU 和内存。训练更新快照依赖的原状态前，应按具体 stager/API 等待 staging 完成；上传 future 完成前仍不能将 checkpoint 当作已持久化版本。教程和 API 会随版本变化，需以实际部署版本复核。

### DeepSpeed Universal Checkpointing 与格式边界

- DeepSpeed Universal Checkpointing 实践指南：<https://www.deepspeed.ai/tutorials/universal-checkpointing/>。本次检索日期：2026-12-08，页面标注近期更新。指南给出普通 DeepSpeed checkpoint、转换为 Universal 格式、再通过相应加载选项恢复的流程。不同并行方式的支持条件并不相同；指南中的 AutoEP 拓扑调整要求目标模型参数名称、形状和专家数等条件匹配，且只支持所列的数据并行规模与 AutoEP 布局变化，不代表可在任意模型家族、参数命名或并行布局之间转换。
- DeepSpeed 配置文档：<https://www.deepspeed.ai/docs/config-json/>。当前配置说明将旧的 ZeRO-3 elastic checkpoint 配置标为弃用并指向 Universal Checkpointing。旧 elastic 选项不能用来承诺新部署环境下的任意弹性恢复；应按当前 DeepSpeed 版本和 Universal 格式的具体支持路径验证。
- DeepSpeed 模型 checkpoint 文档：<https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html>。ZeRO 分片状态的训练恢复接口与合并成普通模型 state dict 的权重导出是不同用途；合并过程有额外内存要求。相关细节随 DeepSpeed 版本、ZeRO 阶段和模型布局变化。

### 存储提交、终止窗口和恢复语义

- Amazon S3 一致性模型：<https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html>。S3 官方说明单 key 更新是原子的、成功 PUT 后可读，但不提供跨多个 key 的原子更新。该结论只适用于 Amazon S3 当前服务语义；其他对象存储需分别核对。
- Kubernetes 容器生命周期 Hooks：<https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/>；Pod 生命周期：<https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/>。`PreStop` 执行时间包含在 Pod 的 termination grace period 中；期限耗尽后容器仍会被终止。因此终止 hook 是有限的收尾窗口，不是 checkpoint 一定完成的保证。结论只描述 Kubernetes 生命周期行为，不替代具体调度器的抢占协议。
- PyTorch deterministic algorithms：<https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html>。该选项会在可用时选择确定性操作，或对没有确定性实现的操作报错；文档明确说明单独开启它不足以保证整个应用可复现。
- PyTorch activation checkpointing：<https://docs.pytorch.org/docs/2.15/checkpoint.html>。该机制在反向传播时重新运行部分前向计算，以计算开销换取激活内存；它不等同于持久化训练状态以应对进程中断。

以上内容为官方文档核对，未执行训练保存/恢复、跨布局迁移、存储后端故障或 Kubernetes 抢占实验；实际耗时、可恢复性和版本兼容需在目标环境验证。
