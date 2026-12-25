# 第 24 册第 1 章精修记录（2026-12-08）

## 本轮目标

直接替换原章节，让初学者能沿着一次在线生成请求理解 Serving Engine 的职责，并能用请求时间线、组件边界和指标证据回答工程面试追问。

## 原稿理解断点

原稿准确区分了模型、HTTP API 与 engine，也覆盖了请求阶段、prefill/decode、KV cache 和 TTFT/TPOT/ITL。但解释较依赖抽象表格和术语，读者还要自己拼出一个请求从客户端进入、等待、执行、流式输出到取消/回收的因果链；指标有定义但缺少一组可手算的客户端时间点。原稿对 prefill/decode 的概念划分也需要与具体引擎当前的调度实现区分。

此次保留章节中心与 1.1–1.7 结构，用 req-731（长报告流式总结）和并发到达的短请求贯穿全章。代码实现仍留给第二章。

## 正文决定与研究

- 用请求状态表串起校验、排队、prefill、采样、decode、完成/取消；解释首 token 为什么要等到采样和输出，而不把 prefill 与首 token 混为一谈。
- 用职责表映射 API/input、scheduler、worker、KV、sampler、遥测，并区分 engine 与 gateway、跨副本路由和租户治理。
- 用长 prompt 与短请求竞争解释 continuous batching 和 chunked prefill 的动机；区分 prefill/decode 作为计算阶段与某个版本 scheduler 的实际实现。引用 TNG 工程观察时标明它是特定工作负载，不外推其性能数字。
- 以客户端时间点演示 TTFT 与 ITL，并说明 TPOT 是请求级平均；解释客户端 TTFT 还包含排队、前端和网络部分，以及重复提示词可能被 prefix cache 命中。
- 重新核对 vLLM 当前架构、V1 调度、Benchmark CLI/metrics，SGLang 当前文档与论文版本，PagedAttention 论文及 TNG 并发请求工程文章。来源和边界已补入 `research/book-24-llm-inference-engine/book24-serving-engine-overview-evidence-2026-12-01.md`。

## 验收状态

- 正文直接替换 `book-24-llm-inference-engine/chapters/01-推理框架总览.md`；未创建精修稿目录。
- 1.1–1.7 与本章小结共 8 个正文标题及层级与章节契约一致。
- 正文无代码围栏；行内反引号成对；包含 9 个 Markdown 外链；正文和研究记录无行尾空白；针对正文与研究记录的 `git diff --check` 通过。
- 未运行 vLLM/SGLang serving、GPU benchmark、测试或 PDF 构建。

## 后续

本记录只覆盖第二十四册第 1 章，不表示本册或第六册起的书系精修目标结束。继续审阅第二章及后续章节，不依据旧 progress 状态跳过正文。
