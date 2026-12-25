# 第二十四册第九章：面向初学者的实战精修

## 本轮范围

- 直接重写 `book-24-llm-inference-engine/chapters/09-实现kv-cache的最小版本.md` 原章节；不新建精修稿目录。
- 保留当前章节契约中的 9.0–9.16 标题顺序和中心思想；不根据旧进度记录跳过章节。
- 本轮目标是让初学者能手动追踪一轮 prefill/decode，再能解释 cache 状态、显存约束和最小实现的生产边界。

## 重写决定

- 用 prompt 为 4 个 token、输出 3 个 token 的具体过程，对照无 cache 与有 cache 的每轮输入。
- 把“减少重复计算”拆清楚：历史 token 的 K/V 与逐 token 投影/MLP 不再重算；新 query 仍会读取历史 K/V。对 token 位置数的公式明确标注为计算量的粗略代理，不等同 FLOPs 或端到端耗时。
- 用状态表解释 prefill、采样和 decode 的先后关系，明确采出的最后 token 不会自动进入 cache。
- 将 Hugging Face 示例限定到 Transformers v4.57.1 的单请求、无 padding `DynamicCache` 接口，并在代码旁说明 `attention_mask`、`cache_position`、logits shape、设备和采样器接口假设。
- 通过一个 cache 显存算例解释 KV heads、序列长度和并发请求的关系，同时区分张量估算与目标 runtime 的实际显存预算。
- 增补 cache 与非 cache 首步 logits 对照、状态日志和常见错因，服务于实战排障与面试说明。

## 研究证据与边界

- 新证据已追加到 `research/book-24-llm-inference-engine/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md` 的“KV Cache 的状态、接口与容量”部分。
- 核对 Transformers v4.57.1 cache、mask 与 cache position 文档；vLLM 当前 KV cache interface；PagedAttention 论文；Hugging Face nanoVLM 与教学型 inference-server 实现记录。
- 版本化 API 用于说明示例的调用假设；模型类、padding、batch、位置编码与 cache 布局仍需按实际版本复核。论文实验没有外推为通用性能收益。
- 未运行 Transformers 代码、模型推理、GPU 显存测量、吞吐或并发实验；代码块均为静态审阅，未执行。显存例子是按张量维度进行的教学算术。

## 静态验收

- 正文标题与当前 02a 章节契约的 9.0–9.16 标题逐项一致。
- 正文代码围栏共 8 对；公式、`DynamicCache` 状态流、mask/cache-position 递增和 sampler 输入 shape 已复读。
- `git diff --check` 对章节和研究记录通过；未发现多余反斜杠或行尾空白。
- 未运行测试、示例代码、PDF 构建或 benchmark。实际 GitHub/PDF 公式渲染尚未验证。

## 后续

- 按书内目录继续第二十四册第十章“实现 batched prefill”，不在第九章停止；继续遵守面向小白、直接讲执行过程、落到实战边界与工程面试的核心目标。
