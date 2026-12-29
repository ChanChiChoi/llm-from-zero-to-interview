# 现有 Memory 框架调研

[五框架统一案例、实验复现与自研验收](comparison.md)

新样本按[研究模板](TEMPLATE.md)填写，缺失的证据标明待核，不用产品宣传补齐。

- [01 Mem0 综合报告](mem0/report.md)｜[地址案例与组件实验](mem0/README.md)｜[固定版本与源码导航](mem0/SOURCE.md)
- [02 MemOS 综合报告](memos/report.md)｜[提交与清理实验](memos/write-lifecycle.md)
- [03 Hindsight：共同来源、观察失效与重算](hindsight/report.md)
- [04 EverOS：从事件切分到个人画像](everos/report.md)
- [05 Cognee：会话与图的边界](cognee/report.md)

按框架分目录，第一份样本为 Mem0。每份研究使用同一结构，便于回到[统一问题清单](../../ideas/26-message-driven-memory-system/memory问题全量清单-工作稿.md)横向对照。

1. 范围与来源：区分论文、开源版本和托管产品，记录来源、版本、许可与配置。
2. 机制：用同一组消息追踪写入、更正、召回和删除，标注源码入口、状态变化及调用方责任。
3. 反例：关联问题编号，给出输入、预期、实际观察和未验证边界。
4. 复现：保留最小脚本、依赖、运行命令与结果。单列可用于书中的例子，不把设计推测写成实测结论。

优先记录上游版本和获取方式。需要保留第三方文件时，在对应目录的 `SOURCE.md` 中注明原始地址、版本、校验值与许可边界。
