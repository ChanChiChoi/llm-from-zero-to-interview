# 第 27 章 SGLang Runtime 总览：面向小白的实战精修

日期：2026-12-09  
目标文件：`book-24-llm-inference-engine/chapters/27-sglang-runtime总览.md`

## 本次修改

- 直接重写原章节正文，保留原有 27.0–27.29 共 30 个二级标题及顺序。
- 以合同助手的请求为贯穿场景，按入口、输入整理、排队与调度、KV cache、模型执行、采样、结构化输出和返回链路解释职责。
- 将偏源码/术语清单的讲法改为平铺直叙，补充入口选择、首 token 与后续 token 的排查思路、最小监控信号和面试回答模板；没有从公式或 kernel 原理开讲。
- 区分稳定的概念职责与随版本变化的 API 字段、指标名、参数和进程布局；纠正 Radix cache 与 attention backend、格式约束与事实校验的混淆。
- 新增技术事实和来源证据记录：`research/book-24-llm-inference-engine/book24-sglang-runtime-overview-evidence-2026-12-09.md`。

## 验收

- 与 `HEAD` 中原章节比对，30 个 H2 标题完全一致、顺序一致。
- Markdown 代码围栏成对；无公式分隔符、无行尾空白。
- 章节 10 个 Markdown 链接中，唯一的本地链接指向已存在的研究证据文件；其余为外部资料链接。
- `git diff --check -- book-24-llm-inference-engine/chapters/27-sglang-runtime总览.md` 通过。
- 未运行测试、推理、基准测试或 PDF 构建。

## 资料边界

在线官方文档于 2026-12-09 核对，属于滚动文档。章节明确要求读者以部署版本确认参数、指标定义和进程边界；未把论文中的性能结果泛化为线上保证。
