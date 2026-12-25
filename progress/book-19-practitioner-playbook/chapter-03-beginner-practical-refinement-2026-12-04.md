# 第十九册第三章精修记录：Tokenizer、模板与训练格式（2026-12-04）

## 章节目标

保留本章原定中心：检查 tokenizer、特殊 token、模板、监督掩码、截断和 checkpoint 是否保持同一序列协议。按当前正文规范的目标读者和理解锚点，把讲解路线调整为小白能沿样本逐层检查、同时能与资深工程师讨论实现与故障边界的实战说明。

## 本轮改动

- 在 3.1 用“订单问答复述用户”故障引入序列链路，并用同一条样本串起消息、模板、token ID、labels 与线上停止配置。
- 重写 3.2 的 token 预算说明，按真实语言/领域/格式切片，补充截断和任务结果等可落地观察项；不再先给 token 长度公式。
- 重排 3.4 的 special token、PAD/EOS 共用 ID 与 causal shift 说明，保留六位置标签轨迹，先解释预测和目标如何对齐，删除平均损失公式。
- 重写 3.5–3.6 的模板与 assistant-only loss 讲解；加入 chat template 重复 special token 的注意点，并按 TRL v1.19.0 文档补上 generation span 标记的前提。
- 将 3.9 的 token/字符公式改为明确标注的教学假设例子，强调实际项目要用目标 tokenizer 测量。
- 将 3.10 多模态映射率公式改成从媒体请求、模板、索引、特征到截断的证据表。
- 把 3.13 的多个覆盖率公式合并成排障表，说明观察对象、适用条件和无样本/空分母处理。
- 将 3.14 四类故障改成“现象—证据—原因—验证”表，保留最小复现和回归路径。
- 更新 Transformers/TRL 固定版本文档和源码入口；具体版本行为的证据边界见 [`research/book-19-practitioner-playbook/book19-ch03-tokenizer-format-evidence-2026-12-04.md`](../../research/book-19-practitioner-playbook/book19-ch03-tokenizer-format-evidence-2026-12-04.md)。

## 静态验收

- 章节 18 个二级小节保持原编号和中心范围。
- Markdown 外链 29 个；相对本地链接 2 个，均可解析。
- 代码围栏标记 14 个，成对；删除了显示公式，保留代码示例中的比例计算作为实现演示。
- `git diff --check -- book-19-practitioner-playbook/chapters/03-tokenizer与格式坑.md` 通过。
- 未运行 toy Python 脚本，未运行测试，未构建 PDF；脚本原有“静态审阅，未运行”状态继续有效。

## 后续

第三章完成本轮正文精修。接下来继续审阅第四章训练不稳定排查，不以旧进度记录决定是否跳过；继续从具体现象、逐步证据、机制、修复验证和工程取舍组织讲解。
