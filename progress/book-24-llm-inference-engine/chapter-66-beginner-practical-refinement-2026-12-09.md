# 第 66 章精修记录

## 本次处理

- 直接替换 `book-24-llm-inference-engine/chapters/66-model-protocol-fit与custom-encoding.md`，保留大纲 66.0–66.13 全部正文锚点。
- 以“服务返回 HTTP 200 仍可能协议错配”的请求场景开篇，按消息编码、tokenizer/template、custom encoding、多模态 processor、API event、tool policy、cache、回放、发布和回滚顺序讲解。
- 用 Transformers 模板调用代码、DeepSeek-V4 专用 encoding 实例、vLLM endpoint 支持边界和 Golden request 表组合讲解，移除仅停留在分类名词的说明。
- 新增 `research/book-24-llm-inference-engine/book24-model-protocol-fit-evidence-2026-12-09.md`，记录官方 Transformers、vLLM 与模型卡证据及适用范围。

## 静态核对

- 正文标题锚点与大纲逐项核对。
- 检查代码围栏、相对研究链接和空白格式。
- 未运行测试、PDF 构建、API 请求或推理服务。

## 后续

- 继续精修第 67 章及后续章节，保持初学者可跟着排查、工程实战和资深工程师面试目标。
