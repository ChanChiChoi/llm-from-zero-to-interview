# Linear Attention 核分解与有限状态证据

- 核验日期：2026-12-07
- 用途：支撑第二十四章对成对 attention、有限核特征、因果前缀状态、复杂度范围和 softmax 近似边界的修订。
- 证据口径：代数重排、kernel 的定义、近似误差和任务表现分开说明。性能结论均限制在原论文实验设置；课程讲义只用于讲解顺序。

## 主要论文证据

| 来源 | 可支持的事实 | 适用范围与边界 |
| --- | --- | --- |
| [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention (ICML 2020)](https://proceedings.mlr.press/v119/katharopoulos20a.html)；[arXiv HTML](https://arxiv.org/html/2006.16236) | 将相似度写成 query/key 特征内积后，利用矩阵结合律把每 query 的历史成对求和改写为累计状态；给出分子和归一化量的递推、因果 mask 下的计算、反向计算、训练并行和推理递归。论文实验中的 ELU+1 feature map 定义了不同于标准 softmax 的 kernel | 对选定特征/kernel 的重排是代数等价；不能据此称结果等于 softmax。渐近复杂度只在 feature/value 维度等参数固定时关于序列长度线性；论文的速度结果属于其图像生成和语音识别实验 |
| [Rethinking Attention with Performers (ICLR 2021)](https://arxiv.org/html/2009.14794) | 提出 FAVOR+，以正值随机特征和正交随机特征估计 softmax kernel；研究无偏/近似无偏估计、误差、方差与收敛条件 | 有限特征近似的是 softmax kernel；误差依赖特征构造、维度、输入域和论文假设，不是对任意特征数量的精确保证 |

## 教学材料

- [David Chiang, Theory of Neural Networks, Chapter 9](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter9.pdf)：先写标准 attention，再将累计部分和替代 KV cache，展示当前 query 如何读取两项状态；适合用作从数据流到递推的教学顺序。

## 本章采用的数学说明与教学推断

1. 用维修记录问答说明 query、key、value 分别承担的角色；这是教学场景，不是论文实验。
2. 用两个正交的合成 key 特征和两个 value 计算出平均值，演示状态如何压缩历史。合成数值只检查推导，不是实际模型 trace。
3. 在固定 feature width、key/query 和 value 维度时，状态累计/读出随序列长度线性增长；总模型开销仍需计入投影、层数、head 数、运行实现和设备。
4. 指数函数的幂级数包含无固定上限的项。由这一数学性质可知，一般输入上的完整指数点积 kernel 不能用固定数量普通多项式特征项完全展开；若使用有限随机特征（如 FAVOR+）则是在做近似。这个解释是对幂级数展开的推断，FAVOR+ 的具体误差保证以论文定理和假设为准。
5. 正值特征可帮助保证归一化分母为正；添加 epsilon 防止数值除零会改变原函数定义，工程稳定化需与代数等价的核心推导分开。

这些教学说明用于把“精确重排”“不同 kernel”“softmax kernel 近似”分成三个可核查的问题，不扩展论文实验范围。
