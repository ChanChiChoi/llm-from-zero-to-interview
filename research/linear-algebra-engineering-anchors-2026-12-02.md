# 线性代数工程锚点与张量接口核验

**检索日期：** 2026-12-02
**适用正文：** 第十三册第一章
**范围：** 用矩阵、向量、Attention 和 embedding 检索解释工程中的数据流与接口边界。

## 核验结果

| 发现 | 来源与证据范围 | 用于正文时的边界 |
| --- | --- | --- |
| 将矩阵乘法理解成输入到输出的变换，适合建立几何直觉 | MIT 18.06SC 课程把线性变换、投影、特征向量和 SVD 分成相互承接的课程主题。 | 课程用于教学组织参考；正文仍按大模型张量和检索流程重组，不把线代课程等同于模型实现。 |
| 多维张量乘法需分别核对矩阵维度和 batch 维 | PyTorch matmul 文档说明，运算行为随输入维数变化，高维输入会做 batch matrix multiplication，并按规则处理 batch 维。 | 文档说明 API 语义，不证明目标 shape 的业务含义正确；仍需按 batch、head、sequence、feature 解释每个轴。 |
| 多维转置 API 的行为不能只凭二维直觉推断 | PyTorch Tensor 文档说明 mT 交换最后两个维度；T 对多维 tensor 会反转整个维度顺序，并在非二维使用中标为弃用行为。 | 文档和弃用状态随版本变化；示例只提示读者核对其使用版本的 API。 |
| Attention 的布尔 mask 约定在不同 API 间可能相反 | PyTorch scaled_dot_product_attention 文档中，attn_mask 的 True 表示参与注意力；MultiheadAttention 的 key_padding_mask 中 True 表示屏蔽。 | 此为 PyTorch API 具体约定，不能推广成所有框架的规则。迁移前应查目标 API 并用已知输入核对。 |
| scaled dot-product attention 使用 head 维平方根缩放 | Transformer 原始论文给出 query-key 点积、除以 head 维平方根、softmax 和 value 加权的计算路径及其动机。 | 方差解释依赖独立、零均值等简化条件；正文将其作为缩放动机，不当作训练张量方差的精确预测。 |

## 来源

- MIT OpenCourseWare, 18.06SC Linear Algebra, lecture videos and notes: [课程资源](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/resources/lecture-videos/)
- PyTorch, torch.matmul: [API 文档](https://docs.pytorch.org/docs/stable/generated/torch.matmul.html)
- PyTorch, Tensor transpose and mT: [Tensor 文档](https://docs.pytorch.org/docs/stable/tensors.html)
- PyTorch, scaled_dot_product_attention: [API 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- Vaswani et al. (2017), *Attention Is All You Need*: [原始论文](https://arxiv.org/abs/1706.03762)

## 未验证范围

官方 API 文档不能代替具体 PyTorch 版本、设备、dtype 和 kernel 下的性能或可复现性验证。本轮没有运行本章代码示例，也没有评估任何检索模型或线上服务。
