# 第 3 章 nn.Module 与模型组织

nn.Module 是 PyTorch 组织模型的核心抽象。

## 3.0 本章范围与资料
本章以 PyTorch 2.15 官方 nn.Module、nn.Parameter、registerbuffer、statedict、loadstatedict、容器、训练/评估模式、模型保存加载和 torch.compile 文档为 API 语义依据。

## 3.1 nn.Module 解决什么问题
先看一个不用 nn.Module 的极简线性模型：

### 3.1.1 注册树、状态和参数更新
nn.Module 的规则可以从一个两层小模型看清楚。

## 3.2 最小 Module 写法
一个标准的 module 通常包含两部分：

## 3.3 forward 和 __call__ 的关系
使用模型时，我们通常写：

## 3.4 Parameter：什么会被 optimizer 更新
nn.Parameter 是一种特殊 tensor。

## 3.5 子模块注册：赋值不是普通赋值
当你把一个 nn.Module 赋值给另一个 module 的属性时，它会被自动注册为子模块。

## 3.6 Sequential、ModuleList、ModuleDict 怎么选
三者都能组织子模块，但语义不同。

## 3.7 ParameterList 和 ParameterDict
如果你存的是参数而不是子模块，可以用 nn.ParameterList 和 nn.ParameterDict。

## 3.8 buffer：不是参数，但属于模型状态
在主例 HandCalcStack 中，offset 不参与学习，但 forward 会读取它；

## 3.9 parameters、named_parameters 和参数分组
model.parameters() 返回模型中所有注册参数，通常直接传给 optimizer：

## 3.10 state_dict 保存什么
statedict() 是 PyTorch 保存模型参数和持久状态的标准入口。

## 3.11 保存和加载模型
推荐保存方式是保存 statedict，而不是直接保存整个模型对象。

## 3.12 strict=True 和 strict=False
loadstatedict 默认 strict=True，表示 checkpoint 中的 key 必须和当前模型完全匹配。

## 3.13 train() 和 eval() 到底改变什么
model.train() 和 model.eval() 用于切换模块的训练/推理模式。

## 3.14 Module.to、device 和 dtype 管理
model.to(device) 会递归移动注册参数和 buffer。

## 3.15 apply、children、modules 和递归遍历
nn.Module 提供了多种遍历方式。

## 3.16 自定义初始化
初始化对训练稳定性很重要。PyTorch 标准层自带默认初始化，但大模型项目经常会按论文或架构要求自定义初始化。

## 3.17 大模型中的 Module 组织方式
一个简化版 decoder-only Transformer 通常可以按下面层级组织：

## 3.18 forward 返回值怎么设计
小模型可以直接返回 tensor：

## 3.19 hooks：观察和修改中间过程
nn.Module 支持 hook，用于观察或修改 forward、backward 过程。

## 3.20 register_module、setattr 和动态添加层
有时模型结构需要根据配置动态构建。只要用 setattr 把 module 赋给 nn.Module 属性，也会注册。

## 3.21 常见 bug：参数没有注册
症状：loss 在变，但某些层参数不更新；或者 statedict 里没有预期权重。

## 3.22 常见 bug：eval 后结果仍然变化
如果 model.eval() 后同一个输入输出仍然变化，可能原因包括：

## 3.23 常见 bug：加载 checkpoint 报错
典型报错包括：

## 3.24 LoRA、Adapter 与可训练参数筛选
在参数高效微调中，经常冻结 base model，只训练 LoRA 或 adapter 参数。

## 3.25 DDP、FSDP 与 Module 边界
分布式训练工具依赖 nn.Module 的参数树。

## 3.26 torch.compile 对 Module 的影响
torch.compile 会尝试捕获并编译模型可支持的计算段，是否加速取决于代码、输入、后端和运行环境：

## 3.27 最小可运行 Module 审计 demo
前面的 HandCalcStack 用于手工追踪注册、参数和 buffer 的去向；

## 3.28 章末练习
练习 1：写一个 ResidualMLP，包含两层 Linear、GELU、Dropout 和 residual connection，要求所有层都在 init 中定义。

## 3.29 资料与证据边界
本章关于模块注册、参数、buffer、模式切换、状态字典和编译包装的 API 语义，以 PyTorch 2.15 官方资料为基准：

## 3.30 本章总结
nn.Module 是 PyTorch 工程化的中心。

## 本章面试题
8 道题，每题含问题与回答要点；覆盖 shape/状态/手算、代码与故障定位、实验设计与工程边界。
