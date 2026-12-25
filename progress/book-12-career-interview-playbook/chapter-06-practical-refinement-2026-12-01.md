# Book 12 第六章精修记录

## 目标与范围

- 直接修订 `book-12-career-interview-playbook/chapters/06-training面试.md`。
- 保留本章训练链路与章节标题结构，调整正文讲解顺序，让新手先看到训练系统中的实际问题、具体过程和可复算例子，再用公式归纳；补充面试追问与证据链。
- 围绕训练目标、数据混合、有效 token、显存和 FLOPs、batch 与优化、并行通信、数值稳定、loss spike、评估、checkpoint、成本和实验设计，检查锚点是否服务于读者理解和工程判断。
- 未使用既有 progress 记录判断章节是否“无需修改”。

## 本轮修改

- 将多个公式前的说明改成先有工作量、状态或数值例子，再给一般关系；包括采样比例、padding 与 loss 分母、训练显存与 FLOPs、batch、学习率进度、梯度裁剪、并行拓扑、通信重叠、softmax、loss 归一化、吞吐、MFU、置信区间、checkpoint、成本与 scaling。
- 把 Causal LM loss 的 label shift、prompt mask 和有效分母用小例子先讲清，再给参考代码。
- 增加 loss spike 面试追问路径、口头回答和练习，串起异常范围、现场证据、可证伪检查、临时缓解、根因修复与回归。
- 更正 ACL 2024 序列组成论文标题并收紧结论范围；细化 PyTorch DCP 的兼容性边界；更新 DeepSpeed 在线文档版本和访问日期。
- 新增的外部知识证据记录在 `research/book-12-career-interview-playbook/book12-chapter06-training-interview-evidence-2026-12-01.md`。

## 验收状态

- 第四至第六章静态检查通过：本地 Markdown 链接均有目标，代码围栏闭合，文件有结尾换行；公式环境行数分别为 19、41、29。
- `git diff --check` 通过。
- PDF dry-run：此前仓库环境因缺少 `pandoc` 未能运行；本轮不声称公式视觉渲染通过。
- 本轮没有执行正文中的代码片段。
- 后续继续精修第七章及之后内容；当前书系目标仍在进行中。
