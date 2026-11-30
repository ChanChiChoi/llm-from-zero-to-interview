# 第十六章《Fallback Routing 与安全降级》精修记录（2026-11-30）

## 本轮审读范围

完整审读 `chapters/16-fallback-routing与安全降级.md`，重点复核新增的 Opus 5.5、Fable 5.2、Sonnet 5.5 路由案例和 Anthropic 当前拒绝/fallback API 合同。沿用用户指定的方向：先用具体请求、工程动作和状态变化讲清机制，再使用公式、字段和模型卡信息；目标读者是初学者，并能以工程判断和企业资深项目工程师讨论。

## 讲解评估与修改

- 本章主体已用支付状态未知、幂等重试、权限撤销、工具状态查询及外部副作用贯穿故障处理。第 16.12 节的指标先给算例再给公式；第 16.15 节的静态代码示例对应可追踪状态，不是从公式开篇的学术讲法。故保留主体顺序，不为形式统一重写清楚的内容。
- 原 16.20—16.22 供应商案例在结语之后连续堆叠多个版本、指标和接口细节，且有一处关于流式 fallback 部分输出的说法与当前官方 API 文档不符。本轮按“生产拒绝出现后先判断原因与入口，再确认获准目标，读取实际服务模型和尝试轨迹，最后检查工具回执与外部状态”的实战排查路径重写这三节；将 16.19 标为核心判断，避免供应商案例出现在章节结语之后。
- 说明 Opus 5.5、Fable 5.2 的发布方 safeguard 路径和 Claude API server-side fallback 是不同合同；补入当前 beta 参数、可用 surface、Sonnet 5.5 API 默认类别映射及 Fable 5.2 允许目标。
- 纠正流式响应说明：中途 fallback 时已发送文本不会被 API 作废；若 tool-use block 尚未结束时触发流式拒绝，则 server-side fallback 不启动。补充读取 `model`、`fallback` block、`usage.iterations` 的顺序，并说明成功 fallback 的最终 `stop_reason` 可能不是 `refusal`。
- 保留的边界：没有调用 API 或运行章节代码示例；模型卡和发布页结论仍是发布方披露，不代表本地或生产验证。

## 研究记录

已在 `research/model-update-2026-09/claude-sonnet-5.5-source-notes.md` 追加 2026-11-30 的官方来源核验：Anthropic Refusals and fallback、Sonnet 5.5 migration guide、Fable 5.2 API 行为、Fable/Mythos 5.2 发布页及 Opus 5.5 发布页。核对内容包括 beta 配置、允许目标、拒绝类别、响应轨迹字段、streaming/tool-use 行为和产品/API surface 边界。

## 交付范围

- 已修改：`chapters/16-fallback-routing与安全降级.md` 的 16.19 标题和 16.20—16.22 讲解。
- 已更新：`research/model-update-2026-09/claude-sonnet-5.5-source-notes.md`。
- 未修改其他章节；本条记录不代替其后续逐章审读。
- 继续按 Books 6 onward 的用户目标推进，不将本章完成视为全书精修完成。
