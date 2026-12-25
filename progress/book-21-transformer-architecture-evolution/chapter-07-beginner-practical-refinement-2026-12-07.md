# 第 21 册第 7 章精修记录

## 本轮范围

- 直接精修 `book-21-transformer-architecture-evolution/chapters/07-position-encoding总览-sinusoidal-learned-relative-rope-alibi.md`。
- 未查阅既有 `progress/` 记录，也未根据旧进度决定是否跳过本章；依据现有正文、书册总纲与目录职责、本轮规范和新研究独立处理。
- 保留 7.1–7.10 小节范围，继续覆盖绝对位置、Shaw、T5、RoPE、ALiBi、因果 mask 隐式位置感知和长上下文证据边界。

## 教学改动

- 用“先扣款，再退款/先退款，再扣款”的顺序变化贯穿位置编码解释，并提醒实际 tokenizer 切分不一定等于示例词语。
- 将置换等变、绝对位置向量、sin/cos 频率和偏移变换、Shaw/T5、RoPE、ALiBi 公式放到直观过程之后。
- 加入可逐步复算的低维旋转示例，说明 RoPE 的 Q/K 位置操作与 QK 点积中的相对偏移，并给出 prefill、增量 decode、KV cache 的实现核对点。
- 将长上下文能力拆成位置可表示、远距离映射和任务有效能力，补充与实际任务一致的评估建议；论文结果均保留模型、任务和训练条件。
- 增加配置评审表与面试回答顺序，要求读者说明机制、工程检查和证据边界。

## 研究与来源

本轮正文证据及推理边界记录在 `research/book-21-transformer-architecture-evolution/position-encoding-beginner-practical-evidence-2026-12-07.md`。本轮在线核对了 Transformer 原论文、Shaw 相对位置、T5、RoFormer、ALiBi、Position Interpolation、YaRN 和 NoPE/casual-mask 研究。

## 验收状态

- 已检查原 7.1–7.10 标题保持完整。
- 本地链接检查通过：11 个链接目标均存在；math 围栏与代码围栏成对；`git diff --check` 通过；研究和进度记录无尾随空白。
- 公式实际渲染仍须在目标 GitHub/PDF 平台目视确认，源码检查不能替代视觉验收。
- 本章未新增或运行训练代码。
- 本记录只覆盖第 7 章；依照用户目标继续后续章节，不在本章结束整个精修目标。
