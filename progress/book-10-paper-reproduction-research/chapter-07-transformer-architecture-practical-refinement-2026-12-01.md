# 第十册第七章精修记录（2026-12-01）

## 修改范围

- 正文：book-10-paper-reproduction-research/chapters/07-transformer与架构论文线.md
- 对照本册目录契约：说明架构论文中的瓶颈、机制和资源取舍，并形成架构主张、对照与资源边界记录。
- 逐段阅读原章节全文；不参考旧 progress 记录决定覆盖范围；在原章节路径直接替换正文。

## 精修处理

- 用企业代码助手处理长代码上下文、准确引用和并发预算的场景贯穿章节，把结构概念映射到用户任务与服务成本。
- 保留 Transformer 请求路径、RNN/CNN 差异、GPT/BERT/encoder-decoder、位置编码、prefill/decode、KV Cache、GQA/MLA、稀疏 attention、MoE、SSM/Mamba 和混合架构。
- 将“总参数 / 激活参数 / 通信”“状态缓存 / 历史压缩”“训练并行 / 推理成本”改为面向运行决策的解释和核对表。
- 将原有长公式推导、多个资源手算例子和未运行 Python demo 收敛为一个明示假设的缓存预算表，以及一套架构论文验证流程和面试回答。
- 对 DeepSeek-V2 的整体缓存降幅注明系统级对照边界；对 Mamba-3、Jamba 和稀疏 attention 等论文结果注明任务、实现和硬件限制。
- 保持章节中心和目录契约不变；主标题改为 1—14 连续。正文无公式围栏或代码围栏。

## 研究依据

- 新增证据记录：[Transformer 与架构论文的工作负载及资源证据](../../research/book-10-paper-reproduction-research/transformer-architecture-workload-tradeoffs-evidence-2026-12-01.md)。
- 重新核对 Transformer 原始论文与 FlashAttention 对 attention 计算和数据搬运的区别。
- 核对 RoPE、ALiBi、GQA 与 DeepSeek-V2 原文；分别限定位置外推、KV head 共享、MLA 和系统级比较的适用范围。
- 核对 Switch Transformers 对稀疏专家、路由与通信的说明。
- 核对 Mamba、Mamba-2、Mamba-3、Jamba 和 Native Sparse Attention 的结构主张与作者实验边界。

## 静态验收

- 主要章节从 1 到 14 连续。
- 26 个 Markdown 链接：23 个外部来源、3 个本地链接；本地链接解析无失效项。
- 正文无代码或公式围栏；git diff --check 通过。
- 未运行代码示例或自动化测试。
- PDF dry-run 因环境缺少 Pandoc 失败；未生成 PDF。

## 后续

按书内顺序继续精修第十册第八章《Scaling 与训练论文线》，按当前写作规范重新研究其事实主张和证据边界。
