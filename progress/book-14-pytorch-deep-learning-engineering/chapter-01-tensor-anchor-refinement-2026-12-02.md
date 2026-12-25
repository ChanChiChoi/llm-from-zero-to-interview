# 第十四册第一章：张量主线与初学者解释精修（2026-12-02）

## 目标与章节契约

- 核心目标仍是面向初学者，以平铺直叙和工程实践为主，让读者能解释机制、排查问题，并和资深项目工程师讨论取舍与证据。
- 本轮明确按写作规范 02 的锚点要求处理：以一批数据持续追踪张量的输入、形状变化、关键操作和输出，再把公式、表格、局部代码例子对应回这条主线；不为每个概念另编故事。
- 章节范围按本册《目录.md》和《简介.md》：建立 tensor 的 shape、dtype、device、broadcast、矩阵乘法、索引、reshape/view、stride、mask 和调试能力，并连接 Autograd、模块组织与 Transformer 实现。本轮未找到第一章专属的 02a 契约文件；未使用旧 progress 记录决定章节范围或跳章。

## 本次调整

- 将开篇改为合同助手的两条 tokenized 请求，并说明 padding、embedding、attention、logits 和 loss 在调试链路中的关系。
- 在 shape contract 中采用固定批次 `[[1,5,9,2,0],[1,7,8,0,0]]`，用一张表追踪 `[2,5]` 输入、embedding、分头、score、LM head、next-token shift 和展平 loss；明确本例的教学 token ID、padding/ignore-index 约定和有效目标数。
- 后续广播、matmul、einsum、mask、注意力头拆分和综合 demo 尽量沿用同一批次与维度，使公式、shape、局部代码和完整 demo 能互相对照。view/stride 等局部存储规则保留简短的专属小例子。
- 在 loss 和 dtype/device 等位置增加与主批次的承接；明确 `register_buffer(..., persistent=False)` 不会写入 `state_dict`，并补上对应官方 API 链接。
- 区分词表大小 `V` 与注意力的 value 矩阵，避免同一符号让初学者混淆。

## 研究证据

- 本轮检索记录见[PyTorch 张量语义核验](../../research/book-14-pytorch-deep-learning-engineering/book14-tensor-anchor-research-2026-12-02.md)，来源包括 PyTorch 2.15 官方 cross entropy、Linear、matmul/bmm、broadcast、views、device 和 buffer 文档。
- 官方文档支持 API 形状、设备、存储视图和状态字典的语义；吞吐、显存、混合精度和特定模型的行为仍需目标环境复测。章节中的 token ID 和维度为教学构造。

## 检查与边界

- 标题层级未改变；Markdown 围栏成对，正文逐行行内数学定界符成对；`git diff --check` 无输出。
- 本轮没有运行 Python 示例或测试。第 1.19 节的执行记录沿用原文日期与环境，没有当作本轮重新验证；改动过的短代码片段只做静态检查。
- 公式与 shape 语义已做静态复读；尚未在 GitHub 页面或 PDF 中检查实际数学公式渲染，本轮未重建 PDF。
