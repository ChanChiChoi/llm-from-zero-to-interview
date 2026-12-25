# 第二十四册第三章精修记录（2026-12-08）

## 范围与目标

- 章节：第 3 章《推理请求的生命周期》
- 正文：`book-24-llm-inference-engine/chapters/03-推理请求的生命周期.md`
- 方式：主题思想不变重写，直接替换原章节正文；保留 02a 已确认的中心思想、知识范围和 3.0–3.18 小节标题。
- 读者目标：用一条真实请求贯穿生命周期，让初学者理解输入、队列、调度、执行、输出与收尾，并能解释工程边界、故障处理和观测证据。

## 本次改动

- 用长报告流式请求 `req-731` 建立主线，以阶段表、输入转换流程、Request 字段表、调度决策表和终态路径组合讲解。
- 将参数规范化与校验分开，说明部分限制要在最终 chat template 和 tokenizer 处理后才能准确检查；超限请求应有明确拒绝或截断策略。
- 区分 gateway、tokenizer、engine 队列和 GPU 执行等待；说明队列排序、准入和单轮 token budget 是不同问题。
- 重写 Prefill、Decode 和 streaming 的衔接，区分 engine 生成首 token、服务端发出首事件与客户端收到首事件。
- 将 finish reason 限定为 API/框架相关的输出，不把内部取消、超时、失败状态误说成通用 wire enum。
- 补充取消竞态、在途设备任务、可重复清理、前缀缓存引用保留以及 prompt 日志中的敏感信息边界。
- 增加一条带请求 ID 的观测时间线、故障定位路径、工程面试追问和可执行的设计练习。

## 研究依据与边界

- 本轮检索 Transformers `apply_chat_template`、vLLM EngineClient admission/abort、vLLM 生产指标、vLLM Automatic Prefix Caching 和 OpenTelemetry GenAI 属性文档。
- 事实、来源版本和未验证边界追加在 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md`。
- vLLM 的统一调度、准入检查、取消接口和前缀 cache 仅作为当前版本实现示例；状态机及超时语义保持为教学模型。
- 未运行模型请求、测试、构建或负载实验；没有把任何时间线或状态示例描述为真实性能结果。

## 验收与后续

- 正文标题与章节契约的 19 个小节标题一致。
- 静态格式检查：代码围栏成对；行内反引号成对；12 个外链；无尾随空格；`git diff --check` 通过。
- 本记录只标记第三章完成，不代表第二十四册或全书精修目标完成。
- 下一步：继续审阅第二十四册第四章正文与章节契约，按当前写作规范研究后直接改原章节文件。
