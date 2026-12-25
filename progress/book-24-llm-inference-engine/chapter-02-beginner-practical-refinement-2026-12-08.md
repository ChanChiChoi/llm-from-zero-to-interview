# 第二十四册第二章精修记录（2026-12-08）

## 范围与目标

- 章节：第 2 章《从 naive generate 到推理框架》
- 正文：`book-24-llm-inference-engine/chapters/02-从0实现最小推理框架.md`
- 方式：主题思想不变重写，直接替换原章节正文；保留 02a 已确认的中心思想、知识范围和 2.0–2.15 小节标题。
- 读者目标：先让零基础读者看懂生成请求的实际路径，再能面向企业资深项目工程师解释状态、缓存、调度、验证证据与工程取舍。

## 本次改动

- 以长报告请求 `req-731` 和后到的短请求 `req-732` 贯穿全章，先从真实请求需求讲起，再引入生成循环和在线调度。
- 重写单请求生成伪代码，首轮处理完整 prompt，后续轮次只处理尚未进入 KV cache 的新 token；明确标注它是教学伪代码，并说明真实接口还需维护 mask、位置和模型特定缓存对象。
- 用时间线解释 Prefill、Decode 与用户首段输出的关系；说明这是计算阶段划分，不意味着所有框架必须使用分离的调度器。
- 通过固定批次与连续批处理对照，解释等待、请求长度差异、结束请求移除和新请求准入，并限定 padding 浪费并非所有实现都相同。
- 将 KV cache manager、streamer、请求状态机和 engine 主循环落到资源归属、取消时机、在途计算、错误收尾和测量点上。
- 增加可复走的请求时间线、故障路径、排查指标和面试追问，避免把吞吐、利用率或 continuous batching 说成无需条件的结论。

## 研究依据与边界

- 本轮检索 Transformers Generation、Cache explanation、Streamer、vLLM V1 Architecture 和 Paged Attention 当前文档；主要事实及版本边界追加在 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md`。
- 章节明确 Transformers 当前主线中 continuous batching 的能力只适用于文档列出的受支持模型与调用路径；一次生成 API 的能力不等于完整在线服务的请求管理职责。
- vLLM 的 unified token-budget scheduler、按块 cache 管理和 cache 不足时重算只作为当前 V1 实例，不外推为跨框架标准。
- 未运行模型代码、测试、构建或 GPU benchmark；伪代码、教学请求和流程图均未冒充可执行结果或性能证据。

## 验收与后续

- 正文标题与章节契约的 16 个小节标题一致。
- 静态格式检查：代码围栏成对；行内反引号成对；6 个外链；无尾随空格；`git diff --check` 通过。
- 本记录仅标记第二章完成，不代表第二十四册或当前全书精修目标完成。
- 下一步：继续审阅第二十四册第三章正文与章节契约，按当前写作规范研究后直接改原章节文件。
