# 第十四册 nn.Module 注册、状态与恢复语义核验（2026-12-02）

本条仅记录本轮联网核对到的框架语义、教学资料和工程经验，不记录正文审阅状态或修改历史。

## 核验问题

- 一个对象怎样进入 `nn.Module` 的参数树、buffer 集合和子模块树？
- 注册状态如何影响 optimizer 参数、设备迁移与 `state_dict`？
- 保存模型权重、恢复训练状态和复用旧权重分别需要什么？
- `train/eval`、DDP 与 `torch.compile` 对模型模块边界有什么约束？

## 官方 API 与教程证据

- **PyTorch 2.15 `nn.Parameter`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parameter.Parameter.html)。`Parameter` 赋给 `Module` 属性后会自动进入参数遍历；普通 Tensor 赋值不会有相同效果。该区别是为了不把模型临时缓存误注册成权重。
- **PyTorch 2.15 `nn.Module`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)。模块允许通过属性形成嵌套树。`ModuleList` 中的子模块会被正确注册并被 Module 方法遍历；普通 Python list 不提供该保证。`register_buffer` 用于不作为模型参数但仍属模块状态的 Tensor；持久 buffer 默认进入 `state_dict`，`persistent=False` 只改变其是否保存。`Module.to()` 递归迁移注册参数和 buffer；浮点/复数可按目标 dtype 转换，整数类型保持原 dtype。
- **PyTorch 2.15 `state_dict`**：[Module API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html) 与[官方解释教程](https://docs.pytorch.org/tutorials/recipes/recipes/what_is_state_dict.html)。默认包含注册参数与持久 buffer；返回字典是浅拷贝，条目仍引用模块参数和 buffer，因此保存“最佳状态”后继续训练时应显式复制需要保留的值。自定义 extra state 或 state-dict hooks 可扩展内容，不能假定每个 value 都是 Tensor。
- **PyTorch 2.15 保存/加载教程**：[基础模型加载](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) 与[一般 checkpoint](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)。模型权重一般由代码重建相同结构、再加载 `state_dict`；恢复训练还需保存 optimizer 等训练状态。推理前需切换 eval 状态。`weights_only=True` 限制加载过程可执行内容的范围，不等于对任意不可信输入的完整安全保证。
- **PyTorch 2.15 Module API 的训练/设备/加载规则**：[Module API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html)。`eval()` 等同于 `train(False)`，只影响实现了训练/评估行为差异的模块；它不是关梯度。文档对 `cuda()` 明确提示迁移可能使参数成为不同对象，因而应在创建 optimizer 前完成迁移。`load_state_dict(strict=False)` 只放宽 key 匹配；`assign=True` 保留 checkpoint Tensor 的属性，除非启用参数交换机制，否则应在加载后创建 optimizer。
- **PyTorch 2.15 DDP**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。DDP 创建时要求所有参数和 buffer 已注册，包装后不应再增删；各进程参数注册顺序必须一致。标准实现依赖参数梯度累积到 `.grad`，不直接支持用 `autograd.grad` 替代。未注册对象不会自动进入 DDP 的参数同步管理。
- **PyTorch 2.15 `torch.compile` troubleshooting**：[官方排障文档](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html)。建议把编译施加在问题较少的训练/评估步骤、顶层模块或子模块；DDP/FSDP wrapper 场景下，可考虑编译交给 wrapper 的内部模块。初次编译、重编译和 graph break 会影响实际耗时；应与 eager 路径比较并检查日志，不能由一次编译成功推断稳定加速。

## 面向初学者与工程实践的资料

- **PyTorch 官方 State Dict 教程**：[What is a state_dict in PyTorch](https://docs.pytorch.org/tutorials/recipes/recipes/what_is_state_dict.html)。它把 state dict 表述为模块名到参数/缓冲状态的映射，并通过简单模型展示 key 与模型层的对应，适合把 API 名称落实到可查看对象。
- **PyTorch 官方保存与加载教程**：[Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html)。用“重建同结构模型—加载权重—切换 eval—推理”演示权重恢复的实际顺序；教程用于讲解顺序，不代替完整训练续跑 checkpoint 设计。
- **PyTorch Lightning checkpoint 指南**：[Saving and loading checkpoints](https://lightning.ai/docs/pytorch/stable/reference/common/checkpointing_basic)。该框架的实践说明将模型 `state_dict` 与 optimizer、scheduler、step、precision scaler、数据模块等训练状态分别保存，以支持继续训练；具体清单随任务和框架策略变化，不应套作所有项目必须字段。它补充了“单纯模型权重”和“恢复训练”两个目标不同的工程视角。
- **参数组里的 weight decay 约定**：[PyTorch AdamW API](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 说明 `weight_decay` 是优化器参数组配置的一部分；PyTorch 不会按 `bias`、LayerNorm 等名字替用户自动分组。Hugging Face Transformers 当前 [Trainer 源码](https://github.com/huggingface/transformers/blob/main/src/transformers/trainer.py) 会基于归一化层类型和参数名筛出不衰减参数，这是一个常见框架配方的实证示例，不是所有项目都必须采用的规则。该源码链接指向可变的 `main` 分支；读者应核对自己安装版本的实现和实际生成的参数组。

## 证据边界

以上 API 结论限定于 PyTorch 2.15 版本化文档。编译兼容、冷启动/稳态成本、DDP/FSDP 包装、权重别名、checkpoint 可恢复程度和模型行为仍需按目标版本、实现与环境验证。线性层手算栈是教学构造，不代表 Transformer 内部的完整结构或真实生产 checkpoint。
