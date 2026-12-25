# 第十八章面向小白的实战精修

## 目标与范围

- 继续遵循用户设定的核心 goal：面向初学者讲清工程执行路径，并让读者能和企业资深项目工程师讨论状态、容量、失败处理与成本边界；平铺直叙、偏实战，不以公式或术语清单代替理解。
- 直接替换 `book-24-llm-inference-engine/chapters/18-kv-cache-block-manager.md`，没有新建精修稿目录。
- 完整阅读第十八章 02a 大纲和旧正文，保留 18.0—18.18 标题；另核对第十七章 PagedAttention 承接及第十九章 Continuous Batching 交接。
- 旧稿将空闲池、请求表、可用容量和已写入 cache 长度分散在多个短代码片段中，且容易让读者把“申请成功”误当成“KV 已经写好”。本轮围绕一次请求的 allocate → worker write → commit → release 路径重组。

## 正文处理

- 先区分 Block Manager、scheduler 与 GPU worker/kernel 的职责；用物理块池、request block table、有效 cache 长度和引用计数作为主状态。
- 重写成一个单池教学版 `KVBlockManager`，包括整次容量预检查、失败不半分配、worker 成功后提交长度、完整前缀共享和引用归零后释放。
- 用 A/B 请求轨迹解释 prefill 分配、decode 扩展、请求失败/取消清理、block 内偏移以及 scheduler 与容量池的协作。
- 区分普通释放、prefix-cache eviction、CPU/远端 offload 与 preemption/recompute；vLLM `RECOMPUTE` 明确限定到检索时 v0.32.0 V1 文档。
- 增加 manager pool 与 GPU 总显存的指标边界、排查路径、block table 与 cache 生命周期安全检查；引用 2026 年 KVGuard 预印本时注明预印本证据等级。
- 本轮研究事实、检索词、版本和未外推项记录在 `research/book-24-llm-inference-engine/book24-kv-block-manager-evidence-2026-12-08.md`。

## 校验与遗留项

- 静态检查：正文 19 个小节标题与当前 02a 一致；代码围栏成对；相对链接可解析；正文没有 TeX 公式；相关文件没有行尾空格；`git diff --check` 通过。
- 教学代码仅做人工静态审阅，未运行、未编译、未加测试；未运行 vLLM、模型、CUDA、benchmark 或 PDF 构建。
- 代码假设单个 engine owner 串行修改、单物理 block 池、完整 block 边界共享；它不是线程安全、多 GPU、真实 KV tensor、eviction/offload 或生产级 prefix cache 的实现。
- 真实 vLLM 方法名、cache group、prefix hit、preemption 和 worker 同步需按部署 release 核对；本轮依据 v0.32.0 文档、论文和课程/工程讲解，没有 checkout 指定源码 tag。
- 本章完成后继续第十九章；整册工作仍在进行。
