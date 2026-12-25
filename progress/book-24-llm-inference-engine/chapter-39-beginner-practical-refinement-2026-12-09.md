# Book24 第 39 章精修记录（2026-12-09）

## 目标与范围

按照本次精修核心，面向初学者以平铺直叙的工程场景解释 Chunked Prefill 和 Disaggregated Prefill，帮助读者能在资深项目工程师面试中讲清边界、取舍、排查和调参。直接替换原章节正文，未新增精修稿目录。

## 改动

- 重写 book-24-llm-inference-engine/chapters/39-chunked-prefill与disaggregated-prefill.md，保留大纲中的 39 个小节锚点。
- 从长请求与短请求并发场景引入；把 Chunked Prefill 定义为输入执行粒度，把 Disaggregated Prefill 定义为资源部署形态。
- 将 TTFT、TPOT/ITL 和吞吐的影响改写为依赖调度、token budget、负载和框架实现的条件判断。
- 增加统一引擎、分块统一引擎、PD 分离架构图；说明 KV 增量传输、传输重叠、Decode 完成条件的适用边界。
- 加强公平性、backpressure、metadata、取消与传输失败、Prefix Cache、Speculative Decoding、Pipeline Parallel、调参流程和面试回答。
- 将版本敏感的默认值、配置与论文收益数字留在来源边界说明中，不作为通用建议。

## 研究与验证

- 新建研究记录：research/book-24-llm-inference-engine/book24-chunked-prefill-disaggregated-prefill-evidence-2026-12-09.md。
- 参考 SARATHI、SARATHI-Serve、DistServe、Mooncake 论文，以及 vLLM stable/v0.15.1 和 SGLang 文档；具体来源、版本、证据等级和未验证边界见研究记录。
- 仅进行静态文档检查：大纲 H2 锚点、代码围栏、链接、空白与 diff 格式。未运行测试、服务或基准；本章没有要求 PDF 公式渲染的数学公式。
