# 第二十三章精修记录（2026-12-07）

## 本次目标

依照当前写作规范 02 和有效章节设计，帮助初学者把小模型、边缘执行和效率区分开，并能按任务、设备和证据讨论端侧模型选择。保留 23.1–23.5 五节职责，直接改写原章节文件。

## 已完成

- 重写 `book-21-transformer-architecture-evolution/chapters/23-小模型边缘模型与高效Transformer.md`：以离线手册助手为教学情境，解释小模型/边缘/高效三种问题；比较 MobileLLM、OpenELM、SmolLM2 的参数分配和训练数据路线；用项目症状定位权重、KV、attention、FFN、输入和执行栈等不同账本；用目标设备 profile 收束评估方法。
- 补充 MobileMoE 的 2026 年预印本端侧测量，并把速度、质量、权重内存、设备、backend、自定义算子和真实 prompt 条件一起限定；未把论文结果写成端侧 MoE 的通用性能保证。
- 新增[研究记录](../../research/book-21-transformer-architecture-evolution/small-models-edge-transformer-practical-evidence-2026-12-07.md)，记录原始论文、官方 Gemma 文档、边缘测量及其范围，区分论文事实和教学组织推断。

## 静态验收

- 23.1–23.5 标题完整，保留章节契约中的有限参数预算、改造影响、设备执行和证据比较职责。
- 章节无代码围栏、公式块或行尾空白，文件以换行结尾。
- 章节内所有本地链接均存在。
- `git diff --check` 通过。
- 未运行测试或构建。

## 后续

继续第二十四章，然后继续后续书册；以当前写作规范 02 和逐章有效章节设计为依据，不按旧 progress 记录跳章。
