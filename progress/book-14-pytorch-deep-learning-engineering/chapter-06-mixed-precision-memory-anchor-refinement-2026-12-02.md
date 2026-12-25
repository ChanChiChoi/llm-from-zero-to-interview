# 第十四册第六章：混合精度与显存优化精修

## 目标与断点

围绕本章既有中心思想重写关键讲解段落：让初学者能从一次训练任务的资源变化理解精度、激活、优化器状态和 OOM，而不是先记“每参数多少字节”再猜原因。旧稿资料仅用于定位，本轮按最新 02 锚点以具体训练现象和显存账本组织讲解；没有改变章级职责和标题层级。

原稿已经覆盖 AMP、GradScaler、梯度累积、activation checkpointing、OOM 阶段、显存统计和 demo，但开头连续列估算公式，且低精度存储假设没有与 autocast 的实际参数 dtype 分开。读者可能因此把 autocast 当作参数自动减半，也可能把模型加载 OOM 与第一次 Adam 更新 OOM 当成同一种故障。

## 本轮正文调整

- 将 §6.1.1 起点改为 10 亿参数模型加载成功、训练阶段 OOM 的诊断场景，再用表拆解参数、梯度、optimizer state、激活、临时张量和输入缓存的出现时机；公式移到因果解释之后。
- §6.1.2 并列标清两种存储假设：FP32 参数/梯度/Adam 状态约 14.90 GiB；BF16 参数/梯度加 FP32 状态约 11.18 GiB。明确前者是常规 AMP 默认存储假设，后者不是 autocast 自动产生的节省。
- 区分 FP16/BF16 的等量张量存储字节与数值范围取舍；补充 Adam 状态首次更新时惰性创建，以及 CUDA AdamW `foreach` 路径可能带来的峰值内存，要求按版本和执行路径实测。
- OOM 表分开模型权重加载与恢复训练 checkpoint，并保留 forward、backward、optimizer step、validation 和持续增长的诊断路径；混合精度速度收益补上 workload/设备条件，不把位宽换算写成普遍加速率。
- 说明 §6.15 的估算器是 BF16 参数/梯度与 FP32 Adam 状态的合成算术；TinyMLP 则保留默认 FP32 参数、使用 SGD，不能把估算值当作 demo 的设备测量。

## 研究与验收

正文事实核验及证据边界见 `research/book-14-pytorch-deep-learning-engineering/book14-mixed-precision-memory-practical-anchors-2026-12-02.md`。主要依据 PyTorch 2.15 AMP、AMP examples、AdamW、Adam 固定版本源码、checkpoint 和 CUDA memory 文档，以及 FlashAttention 原论文；另参考 PyTorch 维护者的混合精度实践总结和 Hugging Face 训练管线调试课程作为讲法/工程排查入口。本轮没有运行代码或测试，demo 代码本身未改动；现有代码标注的验证环境和结果未重新执行。

静态门禁结果：

- `git diff --check` 通过。
- 标题层级与编号保持；仅 §6.1.1 标题措辞改为读者任务导向。
- 全章公式源码、数值单位、定界符、代码围栏与相邻说明已静态核对；新增计算均注明 dtype 假设和 GiB/GB 口径。
- 章节本地链接目标存在，研究和进度记录已建立。
- 未在 GitHub 页面或 PDF 中逐式查看实际渲染；公式视觉验收未完成。

## 范围状态

第六章本轮正文锚点重写已完成，实际渲染仍待验。继续推进本册后续章节及后续书册，不以此章作为全书精修结束点。
