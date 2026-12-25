# 第十四册第三章：模块树与状态管理主线精修（2026-12-02）

## 目标与章节契约

- 核心目标仍是面向初学者，以平铺直叙和工程实践为主，让读者能追踪模型对象如何注册、训练、迁移、保存与恢复，并能据此排查参数未更新和 checkpoint 不匹配。
- 本轮按写作规范 02 选择主支架：一个可手算的两层 `ModuleList` 线性模型及其 buffer。从对象树追踪到 `parameters()`、optimizer、`to()` 和 `state_dict`；对 Dropout、DDP、compile 等无法由同一个数值算例包办的主题保留局部实践例子，并说明它们如何依赖模块边界。
- 范围以本册《目录.md》《简介.md》中的第三章承诺为准：说明注册树、参数和 buffer、状态字典与恢复、模式和设备管理，并帮助排查未注册参数、加载不匹配及分布式/编译边界。本轮未发现第三章专属 02a 章节契约；未读取旧 progress 以决定范围或取舍。

## 初步诊断与重写方向

- 现有章节已覆盖大部分必要机制和排障主题，问题主要在教学顺序和例子连续性：参数量、梯度和 state dict 公式出现在主例之前；一个能同时说明 ModuleList、参数、buffer、前向值和状态字典的 `HandCalcStack` 到 3.5 才出现；后续对象管理规则又分散在多个不同模型中。
- 保留有效知识分工和标题层级，先让读者沿一个小模型看清“定义对象—注册—参与 forward—进入 optimizer / device / checkpoint”的因果链，再以参数量公式提炼一般规律；后续有关容器、buffer、保存、加载、device 的段落回到同一模型。训练模式、LoRA、DDP 与 compile 使用各自更合适的局部例子，避免为了统一而制造不真实场景。

## 研究证据

- 本轮新检索的 API 语义、教学材料和工程实践记录在[Module 注册和状态语义核验](../../research/book-14-pytorch-deep-learning-engineering/book14-module-registration-practical-anchors-2026-12-02.md)。PyTorch 2.15 官方文档支持模块注册、持久 buffer、state dict 浅拷贝、`eval`/梯度边界、设备迁移、DDP 和 compile 约束；官方保存加载教程及 Lightning checkpoint 指南用于区分模型权重保存和训练状态恢复。
- 对 bias/LayerNorm 不衰减的表述补查了 PyTorch AdamW 参数组语义和 Transformers `Trainer` 当前源码：前者不按名称自动分组，后者体现一种框架配方。正文说明其非通用规则，并要求核对项目实际参数组；源码跟随可变 `main` 分支，读者需按安装版本确认。
- 所有数值及模型结构属于教学构造。compile 性能、checkpoint 恢复完整性和分布式行为不能由示例代替目标系统验证。

## 本轮修改与检查

- 第3.1.1节改成从 `HandCalcStack` 手算前向结果，再沿 `ModuleList`、参数、buffer、optimizer、设备迁移和 state dict 解释对象去向；参数量公式放在例子之后。3.5、3.8、3.10、3.11、3.14 回到这个例子；weight decay 配方和 checkpoint 恢复状态保留各自局部实践边界。章节标题层级保持不变。
- `git diff --check` 通过；三条章节内相对 Markdown 链接均存在；标题层级和围栏计数成对。公式源码已检查：两个块公式的变量和参数计数口径与手算示例一致。代码样例和测试未运行。此前已验证的 `HandCalcStack` 代码保留原有带版本/环境的历史验证说明，其余新增或重排的代码片段均按静态审阅标注。
- GitHub/PDF 的公式和图示渲染未检查，不记录为通过；需要在对应交付平台另行目视确认。
