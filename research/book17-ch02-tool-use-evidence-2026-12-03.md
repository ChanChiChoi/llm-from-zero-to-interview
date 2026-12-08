# 第十七册第二章：工具调用与函数调用研究证据

日期：2026-12-03

## OpenAI 函数调用接口的严格结构约束

OpenAI 的 Function Calling 指南说明，Responses API 的函数工具设为 `strict: true` 时，对象需要设置 `additionalProperties: false`，并将 `properties` 中的字段列为必填；业务上可选的值可用允许 `null` 的类型表示。Responses API 未提供 `strict` 时，会尝试将兼容的 schema 规范化为严格模式；不兼容时可能按非严格方式处理。Chat Completions 的默认严格模式行为不同。以上是该 API 文档描述的接口行为，不能推广为所有厂商或所有版本的通用规则。

来源：[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[OpenAI Structured Outputs 指南](https://developers.openai.com/api/docs/guides/structured-outputs)。

## 工具结果与间接提示注入

OWASP LLM01:2026 将检索内容、工具输出、文件和多模态输入等列为可能承载提示注入的来源，并指出目前没有适用于所有场景的通用可靠防护办法。这是安全风险指南，不是攻击发生率或某种缓解措施效果的测量。对工程设计的直接启示是保留来源边界、把工具返回视为数据、在服务端独立实施权限与动作门禁，并用目标系统的攻击样本验证控制效果。

来源：[OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)。
