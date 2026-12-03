# 第十四册第一章张量语义核验（2026-12-02）

本条只记录本轮检索到的 PyTorch API 事实和证据边界，不记录章节审阅状态或正文改写决定。

## 核验问题

- 同一批 decoder-only 语言模型数据经过 embedding、attention、LM head 和 cross entropy 时，各轴及类别维怎样对应？
- `matmul`、`bmm`、broadcast、view/reshape、expand 和 buffer 的边界如何准确表述？
- 哪些性质是框架 API 语义，哪些仍要按目标设备、版本和输入实测？

## 官方文档证据

- **PyTorch 2.15 `torch.nn.functional.cross_entropy`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html)。输入可为 `[C]`、`[N,C]` 或 `[N,C,d_1,...]`，类别轴位于第 1 维（未批处理时为第 0 维）；类别索引 target 省去类别轴。API 接收未归一化 logits，`ignore_index` 只适用于类别索引 target。它定义的是接口形状和 reduction 语义，不能证明调用方放入的轴和标签含义正确。
- **PyTorch 2.15 `torch.nn.Linear`**：[API 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html)。权重存为 `[out_features,in_features]`，输入最后一维按 `in_features` 计算，输出最后一维变为 `out_features`。它支持“数学记法和 PyTorch 参数存储方向要区分”的说明。
- **PyTorch 2.15 `torch.matmul` 与 `torch.bmm`**：[matmul](https://docs.pytorch.org/docs/2.15/generated/torch.matmul.html)、[bmm](https://docs.pytorch.org/docs/2.15/generated/torch.bmm.html)。`matmul` 将最后两维当矩阵维，前置 batch 维要求可广播；`bmm` 要求双方为三维张量且 batch 数相同，不做 batch 广播。
- **PyTorch 2.15 broadcast**：[广播语义](https://docs.pytorch.org/docs/2.15/notes/broadcasting.html)。维度从右向左对齐；对应维相等、其中之一为 1，或某边缺少该维时才兼容。接口可广播不代表轴的业务语义正确。
- **PyTorch 2.15 tensor views 与 `view`/`reshape`/`expand`**：[Tensor Views](https://docs.pytorch.org/docs/2.15/tensor_view.html)、[`Tensor.view`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html)、[`torch.reshape`](https://docs.pytorch.org/docs/2.15/generated/torch.reshape.html)、[`Tensor.expand`](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.expand.html)。`view` 要求目标 shape 与现有 size/stride 满足可合并条件；`reshape` 和 `flatten` 可返回 view 或复制，程序不应依赖具体选择；`expand` 通过零 stride 创建视图，不分配展开后大小的底层存储，但对重叠地址做原地写入有风险，后续 dtype 转换也可能分配。
- **PyTorch 2.15 tensor attributes**：[属性与设备规则](https://docs.pytorch.org/docs/2.15/tensor_attributes.html)。dtype、device 等参与算子兼容性和数值路径；设备文档对 CPU 零维标量参与运算的特殊迁移行为有范围限定，工程代码仍应明确管理参与计算的张量设备。
- **PyTorch 2.15 `nn.Module.register_buffer`**：[模块 API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html#torch.nn.Module.register_buffer)。buffer 不是可训练参数；默认 persistent buffer 会进入 `state_dict`，`persistent=False` 的 buffer 不进入该字典。该 API 说明模块状态管理，不决定项目是否应该把某个 mask 存盘。
- **PyTorch 2.15 Autograd mechanics**：[官方说明](https://docs.pytorch.org/docs/2.15/notes/autograd.html)。原地修改可能破坏计算图中被其他张量引用的存储；框架会对部分非法修改报错，但不应把“没有报错”当成语义未变的完整证明。

## 证据边界

以上为指定 PyTorch 文档版本的 API 语义，不构成具体模型实现的正确性证明。算子是否支持某个 dtype/device 组合、非连续输入是否触发复制、混合精度的数值行为、吞吐与显存都与具体后端、硬件和形状有关；需要在目标环境中验证。表中 token IDs 与 shape 轨迹是教学构造，不代表真实 tokenizer、模型表现或线上数据。
