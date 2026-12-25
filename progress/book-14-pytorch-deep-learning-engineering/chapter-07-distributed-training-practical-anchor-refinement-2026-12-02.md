# 第十四册第七章：分布式训练实践锚点精修

## 范围与诊断

本轮围绕第七章既定中心精修正文，目标仍是解释多个 rank 怎样分数据、同步梯度并保持步调一致。依据第十四册简介和目录中的本章职责，覆盖 rank/process group、DDP、sampler、global batch/token 分母、`no_sync()`、FSDP 边界、checkpoint 与 hang/performance 排查。写作规范的设计目录中没有找到第十四册专用 02a 章节契约文件；因此未改变章级职责、标题层级或顺序，只调整 §7.1.1 的小节标题与段落组织。

主要理解断点是原 §7.1.1 以速查关系开场，多个公式先于局部变量定义；两 rank 的小例子虽能说明梯度平均，但与后文 §7.4.1 有重复，且 DDP 梯度归约与 optimizer 更新的责任边界不够突出。第七章后续已有较完整的并发、sampler、token weighting、诊断和取舍内容，本轮保留这些主题，不因格式精修缩减其机制细节。

## 正文调整

- 将 §7.1.1 改为“两张卡上的一次更新”：用初始参数 $\theta_0=2$、输入 $x=1$、两 rank 各两个标签的合成例子，沿样本梯度、本地平均、DDP rank 平均和 SGD 更新走完一次状态变化；再说明不做同步会出现参数分叉。
- 加入 PyTorch DDP 入门系列与 2.15 DDP API 的近处引用，明确 DDP 同步模型副本梯度、数据分片由应用或 sampler 负责；公式汇总移到手算过程之后。
- 补齐 rank 映射、梯度平均、global batch、sampler 索引集合、有效 token 和每 rank 显存账本的变量含义、假设及适用边界。明确参数更新公式是普通 SGD 示例，不代表 DDP 限定 optimizer；显存账本限标准 DDP 加未分片 optimizer，且是逻辑近似，不代替设备测量。
- §7.4.1 保留“每 rank mean 不等于 token mean”的数值例子，并将本地 loss sum 的 $W/T_{\mathrm{global}}$ 缩放关系改为 MathJax；边界限定为默认 rank 平均，自定义 hook/trainer 缩放须另行推导。
- 将 all-reduce 梯度关系、sampler 补齐/丢尾索引、global batch、no_sync 尾窗口、通信字节/速度示例和 FSDP 状态预算中的数学内容改为 MathJax；不改已有代码块，且保留各处数值为教学设定。
- §7.9 保持例子先行：通过 $8$ rank、每 rank micro-batch $4$、累积 $2$ 的配置说明完整更新覆盖 $64$ 个样本；补充配置对照和有效 token 分母边界。
- 在 §7.11 与 §7.19.2 补充 PyTorch DDP design note、straggler mitigation 与 trace analysis 的实践入口。没有将博客观察扩展为性能承诺。

研究证据见 `research/book-14-pytorch-deep-learning-engineering/book14-distributed-training-practical-anchors-2026-12-02.md`。本轮没有运行章节中的代码、demo 或测试；demo 代码未改动，现存代码验证状态没有被本轮重新宣称。

## 静态验收

- `git diff --check -- book-14-pytorch-deep-learning-engineering/chapters/07-分布式训练入门.md` 通过。
- 标题层级与编号未变；只将 §7.1.1 改名为“先追踪两张卡上的一次更新”。本章目录无需同步。
- 全章公式源码逐块检查：12 个 `math` 围栏成对，块前后留空行；行内美元定界每行成对，未发现公式定界符紧贴中文全角标点。变量、rank/token 口径、教学假设和关键算术已人工核对。相对链接目标全部存在。
- `python3 scripts/build_pdfs.py --dry-run --book book-14-pytorch-deep-learning-engineering` 未通过：环境缺少 `pandoc`。因此没有构建或打开 PDF，GitHub 页面也未查看；公式源码检查通过，但实际 PDF/GitHub 渲染验收未完成。

## 交接

第七章正文锚点与公式源码静态检查完成；公式视觉门禁仍待有 `pandoc` 的构建环境及目标阅读平台复验。接续继续读第八章，不把这一章或第十四册作为全书精修终点。
