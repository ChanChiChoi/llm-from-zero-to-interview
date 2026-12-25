# 第十二册第4章实战化精修记录

## 精修目标

面向初学者，用平铺直叙的步骤、可手算的小例子和明确的工程边界讲清编码面试中的机制；让读者能够进一步说明任务定义、实现、验证方式、故障边界和成本取舍。按写作规范 02 的知识锚点调整正文内部讲解顺序，章节中心与既有章节契约不变。

## 本次调整

- 因果语言模型损失：先用 token 对齐表和两位置二分类例子说明 logits 与 labels 的错位，再归纳成损失公式。
- Causal mask：先用三个 token 的可见性表说明未来信息为什么必须屏蔽，再给矩阵表达和增量解码 offset 边界。
- Attention：先逐步计算一个 query 的点积、缩放、softmax 权重和加权输出，再概括矩阵形式，并说明 batch/head/query/key 的形状及归一化轴。
- GQA/MQA、RoPE、logits/temperature、序列 log probability、DPO、LayerNorm/RMSNorm、SwiGLU、softmax 稳定性、复杂度和 KV cache：把小数字例子或执行过程放到公式前，补充变量含义、适用边界和容易混淆的工程约定。
- 补充 GQA 与教学实现资料引用，更新 API 文档复核日期和代码状态说明；新增来源与证据边界见 `research/book-12-career-interview-playbook/book12-chapter04-coding-interview-evidence-2026-12-01.md`。

## 验收状态

- Markdown 静态检查：已检查代码围栏配对、本地链接目标和文件末尾换行；检查通过。共 19 个数学代码块、33 个 Markdown 链接。
- `git diff --check`：已通过。
- PDF 构建：`python3 scripts/build_pdfs.py --dry-run` 未通过，环境缺少 `pandoc`；因此未重建 PDF，也未完成公式的 PDF 视觉检查。现有 PDF 不能代表本次修改后的渲染结果。
- 代码块：本次未运行章节代码；代码是否已运行仍以各代码块原有状态标注为准。
- 后续：继续审阅本册第5章及后续章节，不以旧 progress 记录判断章节是否需要修改。
