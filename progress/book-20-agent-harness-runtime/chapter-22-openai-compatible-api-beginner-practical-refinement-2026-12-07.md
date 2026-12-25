# 第二十册第 22 章精修记录（2026-12-07）

## 本次处理

- 直接重写原章节：[22-openai-compatible-api边界.md](../../book-20-agent-harness-runtime/chapters/22-openai-compatible-api边界.md)，用从 OpenAI SDK 切换到 Anthropic 兼容层的具体任务贯穿正文。
- 把“兼容”拆成地址认证、请求/响应字段、应用实际行为三项；用官方当前合同说明角色消息重排、strict 和 reasoning_effort 被忽略、文件/音频报错，以及 DeepSeek Responses 无状态和流式结束约定。
- 依据写作规范 02 的锚点组合最小接入代码、字段差异表、工具往返、具体验证矩阵和面试回答；压低学术论文和多供应商功能目录的比重，保留迁移时要做的工程验证。
- 最新官方合同和适用边界记录在 [research/book-20-agent-harness-runtime/openai-compatible-api-evidence-2026-12-07.md](../../research/book-20-agent-harness-runtime/openai-compatible-api-evidence-2026-12-07.md)。

## 静态检查

- 核对 22.1—22.6 标题、Markdown 围栏、行内代码和本地链接。
- 执行 <code>git diff --check</code>，通过。
- 未运行 API/SDK 测试或项目构建；章节中示例仅用于解释配置项，未向供应商发送真实请求。

## 后续

继续第二十册第二十三章、第二十四章，之后继续按用户目标检查后续书册；不依据旧 progress 记录跳过正文。
