# 第25册配套代码与外部资产目录

本目录存放第25册《从通用模型到垂域模型——客服流程后训练全流程实战》的配套工程项目和固定来源的外部资产。

## 目录结构

- customer-support-workflow/：第25册当前主线的客服流程后训练项目（数据审计、合同、脚本、报告等）。
- bank-support-ticket-routing/：旧 BANKING77 方案的历史项目，不是第25册主线。
- external/abcd/：从 ASAPP 官方 ABCD 仓库固定版本拷贝的只读参考资产及其来源说明。

## 外部资产来源

external/abcd/ 中每个文件的原始仓库、固定 commit、原始 URL、SHA-256 和本地放置位置记录在 [external/abcd/SOURCE.md](external/abcd/SOURCE.md)。该目录只保存当前正文引用所需的官方脚本、说明文件和辅助 JSON；完整压缩数据文件位于仓库根目录的 data/abcd_v1.1.json.gz。

外部资产的许可与使用边界见 SOURCE.md；本地放一份来源记录是为了便于读者核对和离线复现，不改变原始项目的许可范围。
