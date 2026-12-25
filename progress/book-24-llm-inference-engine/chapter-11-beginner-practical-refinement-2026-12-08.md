# 第二十四册第十一章：面向初学者的实战精修

## 本轮范围

- 直接重写 `book-24-llm-inference-engine/chapters/11-实现batched-decode.md` 原章节；不新建精修稿目录。
- 保留当前 02a 契约的 11.0–11.20 标题顺序和中心思想，不根据旧进度记录跳章。
- 本章目标是让读者手动追踪每轮 token、mask、position、cache 列和请求状态，并能解释固定 batch 与生产调度的差别。

## 重写决定

- 沿用上一章长度为 3、5、2 的 A/B/C 请求，给出 prefill 后 cache、下一轮 `[B,1]` token、mask 增长和 decode 输出的实际状态。
- 明确区分每请求的 `position_ids` 与 batch 共享的 `cache_position`；说明 finished 行使用 mask 为 0 的占位输入仍可能付出 forward 计算。
- 统一 Chapter 10/11 的 prefill 接口字段，使用 `first_token_ids`，并把 prefill 已生成的首 token 计入每请求 `max_new_tokens`。
- 提供单步 `decode_one`、请求状态、固定 batch loop 和 v4.57.1 `Cache.batch_select_indices` 的 compact 示例；限定模型参数、单设备、Cache 类型和未验证范围。
- 按行处理采样参数示例，并给 request state 增加独立 generator 字段；说明 Python 逐行处理的易读性与生产向量化取舍。
- 用状态映射日志、常见错因和面试问答把代码细节落到串台、position、mask、停止条件和 cache 对齐的排障路径。

## 研究证据与边界

- 新证据已追加至 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“固定 batch decode、cache 行选择与请求调度”部分。
- 核对 Transformers v4.57.1 cache mask/cache position 文档、Cache batch select API 与源码，以及 vLLM 当前 scheduler 架构。
- cache batch 行方法只绑定至 v4.57.1 Cache 接口；旧 tuple、static/sliding/hybrid cache 和第三方 runtime 需按实现复核。vLLM 文档仅作具体引擎示例。
- 未运行本章代码、模型推理或 cache 行选择；未比较 finished 行占位与 compact batch 的耗时、吞吐、显存或随机复现效果。

## 静态验收

- 正文 11.0–11.20 标题与当前 02a 契约逐项一致。
- Markdown 代码围栏共 11 对；sampler 输入形状、prefill 首 token 字段、cache/mask/position 更新和停止条件已静态复读。
- 章节与研究记录的 `git diff --check` 通过；未发现行尾空白或额外反斜杠。
- 未运行测试、示例代码、PDF 构建或 benchmark；GitHub/PDF 公式渲染尚未验证。

## 后续

- 按目录继续第二十四册第十二章“实现请求队列和简单 scheduler”，持续采用小白可跟踪的执行流程，并补足工程面试所需的状态与取舍判断。
