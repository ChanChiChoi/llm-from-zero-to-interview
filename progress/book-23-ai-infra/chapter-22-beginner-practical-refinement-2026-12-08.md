# 第 23 册第 22 章精修记录（2026-12-08）

## 本轮目标

直接替换原章节，面向了解训练和基础容器术语、但缺少多机故障排查经验的读者，解释怎样从故障证据走到恢复和重试决策，并能向资深工程师说明假设与边界。

## 原稿理解断点

原稿覆盖了故障类别和恢复层，但多个小节以分类和操作清单为主。初学者需要自行把 rank 首次退出、其他 worker 的通信超时、容器/Job/launcher/平台重启以及 checkpoint 恢复拼成一条因果链。OOM 分类虽已列出，缺少从实际信号判断其内存层级的连续过程。重写保留原中心思想和 22.0–22.13 结构，用同一个八 worker 训练故障贯穿判断，不把 timeout 当成首因，也不把进程启动当成状态恢复。

## 正文决定与研究

- 对照章节契约及模块 02 的复杂机制锚点，采用故障时间线、重试层级对照表和可追踪处理流程；没有新增编号标题，也没有用公式替代因果解释。
- 场景明确标为教学假设：step 12,000 checkpoint 已提交，step 12,300 的 rank 3 先出现 CUDA 分配异常，其他 rank 随后 collective timeout。沿证据保留、故障分类、恢复点、重试层、配置变化和恢复验证说明机制。
- 说明容器 restart、Kubernetes Job retry、torchrun worker-group restart 与平台 attempt 各自重建的对象和状态责任；要求跨层计数可追溯并限制总体重跑预算，不设置通用次数或阈值。
- 分开解释 CUDA allocator、容器/主机、共享/pinned memory 与框架外设备分配；说明 PyTorch allocated/reserved 与 snapshot 的范围，以及 `OOMKilled` 的证据意义。
- 明确 NCCL timeout 可能是先发故障的次生现象，诊断先于盲目 tuning；节点隔离必须有设备/系统及相关任务证据，不因一次应用 OOM 隔离硬件。
- 按模块 03 重新查证 PyTorch Elastic、NCCL 2.32.3、PyTorch stable CUDA memory、Kubernetes Pod/Job/OOM 文档；补入 AWS/NVIDIA EKS 上 LLaMA 3.1 8B FSDP、16 H100 的受控故障注入案例，并注明实验条件和外推边界。新增技术事实及边界已记入 `research/book-23-ai-infra/book23-training-fault-tolerance-2026-12-02.md`。

## 验收状态

- 直接替换 `book-23-ai-infra/chapters/22-训练容错-节点失败-通信失败-oom和自动重试.md`；未创建精修稿目录。
- 静态验收已完成：22.0–22.13 与章节契约标题一致；无代码围栏；行内反引号成对；正文 10 个外链；行尾空白检查及 `git diff --check` 通过。
- 未运行故障注入、训练、NCCL diagnostics、OOM、Kubernetes Job 或 checkpoint 恢复演练；未运行测试或 PDF 构建。

## 后续

本记录仅覆盖第 22 章，不代表第 23 册或第六册起的书系目标完成。继续按后续章节契约推进，不依据旧 progress 状态跳过正文审视。
