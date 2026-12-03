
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
