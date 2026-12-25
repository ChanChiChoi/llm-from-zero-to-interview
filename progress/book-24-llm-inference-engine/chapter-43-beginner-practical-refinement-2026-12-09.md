# 第 43 章面向初学者的实战精修记录

日期：2026-12-09

## 修改范围

- 直接重写 `book-24-llm-inference-engine/chapters/43-如何把单机serving-engine升级成pd分离架构.md`。
- 保留大纲 43.0 至 43.30 共 31 个锚点。
- 将迁移路径组织为：盘点单机隐含状态、拆清模块职责、定义阶段状态机、管理 KV 所有权、引入 Router/worker role、验证 same-node，再逐步扩展并灰度。
- 修正易误导的实现说法：源 worker 的物理 KV block id 不能当成目标 worker 地址；KV 异步交接要按请求和传输 ID 对应，并协调资源 pin、释放、失败和取消。
- 将容量规划从固定公式改为分别观察输入工作量、输出并发、KV 容量与传输积压。
- 增加进程内原型、伪代码接口、失败矩阵、观测项、回滚条件、Prefix Cache/Chunked Prefill 关系和面试回答。
- 新建研究记录：`research/book-24-llm-inference-engine/book24-single-engine-pd-migration-evidence-2026-12-09.md`。

## 研究与结论边界

- 查阅 vLLM 官方 KV transfer 文档与 V1 connector 源码、SGLang 当前 PD 文档和 DistServe OSDI 2024 论文。
- 将 vLLM 内部接口标为版本相关且仍在演进；教学代码仅用于解释模块边界，不宣称是生产 API。
- 用户要求忽略旧 progress 记录；未使用旧 progress 记录决定本章范围或是否修改。

## 静态检查

- 大纲与正文的 31 个锚点文字完全一致。
- 21 组代码围栏成对，章节内本地研究链接有效。
- 正文无行尾空格；`git diff --check -- book-24-llm-inference-engine/chapters/43-如何把单机serving-engine升级成pd分离架构.md` 通过。

## 后续

继续精修下一章及后续章节，直接替换原章节文件，持续保持对初学者的平铺直叙、面向工程实战和资深项目工程师面试能力的要求。
