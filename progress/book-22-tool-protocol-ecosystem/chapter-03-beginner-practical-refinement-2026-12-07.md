# 第二十二册第三章精修记录：工具 Schema 与 JSON Schema 约束

日期：2026-12-07

范围：复读整章并重写 3.2–3.5 的教学支架和当前接口合同；保留 3.1–3.5 标题层级与 02a 中心思想。本轮没有读取旧 `progress/` 记录。

## 诊断与讲解决定

原稿对 schema 关键字和三家 API 的差异覆盖充分，但讲解主要以关键字表和供应商约束表推进，读者缺少一份可拿来判断“这个参数为什么有效/无效”的真实对象。3.3 说明了 `oneOf` 与 `anyOf` 的文字差异，却没有展示同一输入究竟匹配几个分支。3.4 的核验时间较早，Anthropic 当前 strict 子集若只写“限制”容易让读者看不出哪些关键字实际不可用。

采用主题思想不变重写：用一个订单查询 `find_order` 从工具定义贯穿对象结构、分支、API 限制和业务/权限边界；将 Draft 2020-12 的标准对象 schema 与供应商工具包装明确区分；把字段缺失、显式 `null`、多传字段及两个查询分支同时命中逐项走查。没有把本章改写成纯规范索引，也没有把结构符合推广为业务正确。

## 研究依据

本轮查阅 JSON Schema Draft 2020-12 和官方 Understanding JSON Schema 文档，并逐一核对 OpenAI Function Calling、Anthropic Strict tool use/Structured Outputs、Gemini Function Calling/Structured Outputs。当前字段限制、缓存与适用范围记录在 `research/book-22-tool-protocol-ecosystem/tool-schema-json-schema-provider-contracts-2026-12-07.md`。

核验的时效性变化包括：Anthropic 共享限制文档将 `oneOf` 列为不支持，并明确数值上下界、字符串长度等也不支持；Anthropic schema grammar 有首次编译与 24 小时缓存行为；OpenAI 文档把 schema 首次处理/缓存说明限定在微调模型；Gemini 将函数参数限制与结构化输出 schema 分开描述。社区搜索中出现未提供充分基线与复现条件的性能数字，本章不引用这些数字。

## 修改和验收

- 3.2 补入一个完整的 Draft 2020-12 `find_order` 参数 schema，并用有效、缺必填、`null`、额外字段实例解释校验结果；明确 `default` 不会自动填值。
- 3.3 以订单号/邮箱分支说明 `oneOf`、`anyOf` 的实际匹配数，并保留 `allOf` 的语义边界。
- 3.4 更新三家 provider 的 strict/子集与失败行为，拆开工具参数和 Gemini structured-output schema，补入 schema 编译、缓存和兼容性成本。
- 3.5 用同一个订单号贯穿结构、业务状态和授权三层，指出租户身份应从认证上下文取得。
- 静态验收通过：Draft 2020-12 schema 示例可解析；3.1–3.5 标题顺序、Markdown 围栏、空白和本地链接检查通过；`git diff --check` 通过。未构建 PDF，也未做目标平台渲染。

## 待维护

API schema 子集和 strict/缓存行为属于动态合同。后续版本变化时按端点重核；本章的 latency 测量建议不构成实测结果。
