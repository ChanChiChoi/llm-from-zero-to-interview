# 第 3 章：NLP 与 Tokenization

**正文对应：** [03-nlp与tokenization.md](../../../book-04-llm-encyclopedia/chapters/03-nlp与tokenization.md)

从字符串规范化、预切分和子词算法追踪到 token ID、特殊 token、对话模板、token 预算与评测口径，连接数据与预训练。

## 章内结构

- 阅读边界
- 3.1 Token 是模型与字符串之间的接口
  - token 不等于词
  - 从 token 到 id
  - token 是协议的一部分
  - token 数量与计算开销
  - token fertility
  - 一个不依赖 tokenizer 的成本估算
  - 初学者最容易犯的错
- 3.2 Vocabulary、Embedding 与词表大小
  - 词表是什么
  - 词表大小的两面
  - token id 的稳定性
  - Weight tying 的影响
  - 词表边界测试
- 3.3 BPE：从基础符号逐步合并
  - BPE 在完整 tokenizer 流程中的位置
  - BPE 的基本思想
  - 一个抽象算法
  - BPE 为什么能处理未见词
  - Byte-level BPE
  - BPE 的统计偏差
  - 一个教学版 BPE merge
- 3.4 WordPiece、Unigram LM 与 SentencePiece
  - WordPiece 的选择目标
  - Unigram LM 的概率视角
  - SentencePiece 是工具与方法集合
  - 算法名称不是复现条件
  - 训练时的随机切分
- 3.5 字节、字符、子词与多语言公平性
  - 三个层次
  - Character-level
  - Byte-level
  - Subword-level
  - 中文
  - 代码
  - 多语言公平的测量方式
- 3.6 Special token：边界、角色和控制信号
  - special token 的作用
  - BOS、EOS 和 PAD 不是可以随意互换的名字
  - EOS 是训练和生成之间的连接点
  - 新增 special token 的结构变化
  - special token 的字面冲突
  - 特殊符号的最小测试
- 3.7 Chat template：把消息变成训练和推理格式
  - 消息对象不是模型输入
  - 模板定义的内容
  - SFT 中的 prompt/completion 边界
  - Tool calling 和多模态占位符
  - 模板版本迁移
- 3.8 Prompt、Instruction、Completion 与上下文窗口
  - 四个概念的边界
  - 上下文预算
  - 截断策略
  - 长上下文不等于有效使用
- 3.9 Detokenization：从 id 回到可读文本
  - decode 不是简单字符串拼接
  - 流式输出的边界
  - encode/decode 的回环测试
- 3.10 Tokenizer 训练、领域扩展与迁移验证
  - tokenizer 训练用什么数据
  - 规范化规则
  - tokenizer 与 embedding 扩展
  - 何时不应扩展词表
  - Tokenizer mismatch
  - 一个可执行的 tokenizer 审计结构
- 3.11 Tokenization 对训练目标和评估的影响
  - next-token loss 的单位
  - Perplexity 的 tokenizer 依赖
  - 评估样本的污染
  - 以 token 为单位的公平预算
- 3.12 资料与证据边界
- 本章回顾

## 面试题要求

本章末尾附 8 道面试题，覆盖机制/定义、公式或 shape、易混点、场景取舍、失败诊断与证据边界，并给回答要点。
