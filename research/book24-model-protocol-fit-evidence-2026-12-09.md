# 第 66 章 Model Protocol Fit 研究记录

检索日期：2026-12-09。内容依据 Transformers 文档、vLLM serving 文档及 DeepSeek-V4-Flash-DSpark 模型卡；当前文档会更新，接口判断应绑定模型和 runtime 版本。

## 主要发现

1. Transformers 的 `apply_chat_template` 根据模型模板把 role/content 消息渲染成 token 序列。模板本身通常会放入 BOS/EOS 等 special tokens；若先渲染字符串再单独 tokenize，需要避免重复加入这些 token。是否添加 assistant generation prompt 也取决于模型模板。
2. 多模态对话通常由 `Processor` 处理 typed content（如文本、图像、音频、视频），而不只是 tokenizer 将一个字符串转为 token。媒体解码、采样帧和模型支持范围均会影响处理结果与预算。
3. vLLM 的 “OpenAI-compatible” 是具体 API 的兼容范围，不等于所有 endpoint 和字段都相同。当前文档说明 `/v1/chat/completions` 需要 text-generation model 有 chat template；例如 `user` 字段被忽略，parallel tool call 行为还受模型能力影响。
4. DeepSeek-V4-Flash-DSpark 模型卡说明该发布没有 Jinja chat template，而是提供专用 `encoding` 文件夹及编码/解析示例。这是具体 artifact 依赖 custom encoding 的实例，不应推广到其他模型。
5. 输入编码、生成事件、usage、tool call 执行和缓存属于相互连接的边界。HTTP 200 或权重加载成功不验证这些语义；Golden request/conformance replay 需要记录模板、token ids、事件序列、usage、finish reason 和最终状态。

## 来源与边界

| 来源 | 检索内容 | 可支持的结论 | 边界 |
| --- | --- | --- | --- |
| [Transformers Chat Templating](https://huggingface.co/docs/transformers/en/chat_templating) | role/content、template render、generation prompt、special token 行为 | Transformers 的 tokenizer 模板机制 | 不代表所有 runtime 使用同一模板接口 |
| [Transformers Multimodal Chat Templates](https://huggingface.co/docs/transformers/main/chat_templating_multimodal) | Processor、多模态 typed content 和视频输入 | 多模态输入链路中 processor 的作用 | 具体图像/audio/video token 和预算依模型而异 |
| [vLLM OpenAI-Compatible Server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) | endpoint、chat template、tool 参数和兼容说明 | vLLM 当前 API 支持范围举例 | `latest` 文档会变化，不是 OpenAI API 的完整等价实现声明 |
| [DeepSeek-V4-Flash-DSpark 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark) | custom encoding 和输出解析目录 | 该 model-card artifact 的专用编码例子 | 仅适用于对应模型发布版本 |

## 未验证边界

- 未本机加载上述模型或 runtime；未发送 API 请求、检查实际 SSE event 或执行工具调用。
- 未验证任何 cache schema 跨版本兼容性；相关章节清单是发布验收建议。
- 未将 vLLM 当前 endpoint 行为外推至其他服务端或未来 release。
