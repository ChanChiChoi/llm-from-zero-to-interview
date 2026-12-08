
# 第 21 章研究记录：Checkpoint 策略（2026-12-02）

## 研究问题
核验 PyTorch Distributed Checkpoint 的分布式保存、异步 staging/upload、resharding 和格式兼容边界；DeepSpeed checkpoint 与 ZeRO 权重导出的区别；Kubernetes preemption 的终止宽限；存储生命周期规则；重审旧稿中的保存频率公式、异步一致性和“release checkpoint”定义。

## 主要发现
1. **PyTorch DCP** 支持多 rank 并行保存分片状态，并可处理 load-time resharding；文档同时说明不同 PyTorch 版本之间保存的 state_dict 不保证向后兼容。使用具体 checkpoint 格式时必须记录框架版本并验证恢复路径。[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)
2. **DCP async_save** 先将 state_dict staging 到缓冲区（默认 CPU memory），再在另一线程写出。Future 可区分 staging 完成与上传完成；多请求会增加内存压力，官方示例建议管理并发并避免无限排队。异步写盘不代表 snapshot 复制/设备到主机 staging 零阻塞；新 staging 机制及版本能力要按实际 PyTorch 版本检查。[Asynchronous Saving with DCP](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
3. **DeepSpeed** 提供训练 checkpoint 接口和 ZeRO checkpoint 到普通 state_dict 的转换工具。权重整合/export 与保留 optimizer、scheduler 等恢复状态不是一回事，转换也可能需要额外 CPU 内存。[DeepSpeed Model Checkpointing](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html)
4. **Kubernetes preemption** 会让 victim Pod 进入 graceful termination period；若其未及时退出会被强制终止。这个机制只给 Pod 终止时间，不保证训练框架 checkpoint 能在窗口内完成；平台策略必须兼顾 termination grace、写入时长和任务失败恢复。[Pod Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/)
5. **对象存储生命周期** 的删除/转换规则与版本控制有关。以 S3 为例，过期动作在非版本化桶中可永久删除对象，版本化桶则还涉及当前和非当前版本。生产保留规则要按具体存储产品、版本控制和 legal hold 行为验证，不能把“删除对象”当成跨后端一致操作。[S3 Lifecycle Configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)
6. RPO 可以用 step、token 或时间表达，但间隔触发与“最后一个 committed snapshot 到故障时”的实际损失不同；异步 upload backlog、staging 时刻、检查点失败和训练速度变化都会影响损失。策略应以实际 committed snapshot 和恢复演练验证。
7. 同步/异步 checkpoint 保存和加载的状态范围由训练框架、optimizer、RNG、data sampler、distributed topology 和 checkpoint format 决定；resume state、评估权重及发布 artifact 应分开标识。

## 对正文的修订决定
- 把“release checkpoint”改为发布/导出产物，与可恢复训练 checkpoint 分离。
- 删除固定策略示例、通用覆盖率、存储预算公式和 16 条坏策略 demo。
- 把 async 保存拆为一致状态捕获、staging、持久化、校验和平台登记，并记录每阶段的完成结果。
- 不把 Kubernetes preemption 说成可靠的 checkpoint 通知；周期性 checkpoint 才是基线保障，终止时钩子只能尽力保存。
- 恢复流程按具体框架版本、并行布局和可选转换路径判断，不给全局 immutable 字段表。
- 删除“latest 损坏/发散”作为一概而论的说法；以多用途保留和校验/恢复证据说明回滚价值。

## 来源与未验证边界
来源为 PyTorch、DeepSpeed、Kubernetes 和 AWS S3 官方文档，截至 2026-12-02 检索。异步 staging API、checkpoint serializer 与兼容能力随版本变化；S3 生命周期只作对象存储示例。未运行训练、checkpoint 写入/恢复或抢占演练；PDF 未读取。

## 2026-12-08 复核补充

1. **PyTorch DCP 异步保存教程 2.15** 说明标准 `async_save` 将磁盘写入异步化，但 D2H staging 通常仍在主线程，可能阻塞训练；PyTorch 2.9 引入的 `DefaultStager` 可把 state-dict 构建和 D2H copy 移到后台线程，同时占用 CPU。返回对象区分 `staging_completion` 和 `upload_completion`；教程在后续修改训练状态前等待 staging，在结束/提交下一 checkpoint 前等待上传完成，并示范限制 in-flight 请求数量。[PyTorch Asynchronous Saving with DCP](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
2. **PyTorch DCP 2.15** 教程说明支持的分布式状态可以按不同 world size 加载，并要求加载前构造目标状态、提供分片信息；DCP 文档不保证 saved state_dict 跨 PyTorch 版本向后兼容。适用边界是 DCP 支持的 state_dict、planner 和并行布局。[DCP 2.15](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) [DCP Getting Started](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)
3. **DeepSpeed Model Checkpointing 0.20.3** 文档说明 ZeRO 2/3 checkpoint 可整合成普通 fp32 `state_dict` 供 DeepSpeed 外加载或分享，转换可能需要较多 CPU 内存；此导出 API 和 DeepSpeed 训练 checkpoint 恢复 API 的使用目的不同。[DeepSpeed Model Checkpointing](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)
4. **DeepSpeed Universal Checkpointing** 指南于 2026-12-07 更新。其示例流程是保存普通 ZeRO checkpoint、转换为 Universal 格式，再以 Universal load 配置恢复。当前 AutoEP 对模型参数名/形状及专家数量、有效拓扑有明确条件；文档所述拓扑调整有范围，不代表任意架构或并行布局都能转换。[DeepSpeed Universal Checkpointing](https://www.deepspeed.ai/tutorials/universal-checkpointing/)
5. **Kubernetes 当前 Pod Priority and Preemption 文档**说明 victim Pod 获得其配置的 graceful termination period，示例默认值为 30 秒；未在期限内退出会被强制终止。`PreStop` 执行时间包含在同一 termination grace period 内，hook 在 TERM 前运行；Kubernetes 文档说明 hook delivery intended to be at least once，因此处理逻辑应允许重复调用。[Pod Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/) [Container Lifecycle Hooks](https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/)
6. **Amazon S3 生命周期配置**说明未开启版本控制时 Expiration 可永久删除对象；开启/暂停版本控制时 Expiration 对当前版本增加 delete marker，非当前版本还需要 `NoncurrentVersionExpiration` 单独删除。Expiration 不自动移除未完成 multipart upload，需要相应 AbortIncompleteMultipartUpload 规则。[S3 Lifecycle Configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html)

本轮未执行训练保存、异步队列压力测试、跨拓扑转换、存储后端故障或 Kubernetes 抢占/终止演练。异步时延、恢复兼容性、宽限期预算和清理行为需要按目标框架、版本、调度器及存储后端验证。
