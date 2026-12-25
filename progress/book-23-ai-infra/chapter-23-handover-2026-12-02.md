# 第23章交接：训练数据供给

- 日期：2026-12-02
- 章节：book-23-ai-infra/chapters/23-训练数据供给-流式读取-缓存-shuffle和数据局部性.md
- 状态：正文已修订，配套章节契约和研究记录已建立；静态 Markdown、链接、代码围栏与 git diff --check 核对通过。
- 本册顺序：第1–23章已推进；下一项是第24章“训练平台权限、安全和审计”。第23册共有63章，本记录不表示整册完成。

## 本章处理

- 将供给链路按数据身份、预处理、格式/shard、读取、缓存、shuffle、rank/worker 分片、DataLoader/H2D、观测和恢复重新组织。
- 移除旧稿中没有来源支撑的统一覆盖率审计公式、伪通用容量/命中/坏样本阈值及大段 toy audit demo。
- 补充 iterable 多进程数据重复、map-style DistributedSampler 的尾部语义、流式 shuffle 的近似性、reader 恢复的版本边界。
- 增加 manifest 结构示例、慢 step 证据链、面试回答框架和设计练习。
- 章节契约：写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/23-训练数据供给-流式读取-缓存-shuffle和数据局部性.md
- 研究记录：research/book-23-ai-infra/book23-training-data-supply-2026-12-02.md

## 来源

- PyTorch torch.utils.data、CUDA semantics 与 pin_memory/non_blocking 文档。
- Hugging Face Datasets 4.5.0 Stream 文档。
- NVIDIA DALI Pipeline 文档。
- 技术结论及未验证边界记录在本章研究记录中。

## 校验

- 章节内容已重写。
- 静态 Markdown/链接/代码围栏检查与 git diff --check 均通过。
- 未运行示例或测试；未读取或构建 PDF。
