# Web-scale 采集快照与归档格式证据

记录日期：2026-11-27

## 本次核验

本记录用于修订第九册第二章中 Common Crawl 快照示例及 WARC/WAT/WET 的说明。仅记录可由官方目录、官方格式介绍和标准直接支持的事实；不据此推导训练许可或实际语料质量。

| 主张 | 来源与核验结果 | 证据边界 |
| --- | --- | --- |
| 2026-11-27 查询时，官方 collection index 列表首项为 `CC-MAIN-2026-47`，名称为 November 2026 Index，采集窗口为 2026-11-06T12:17:38 至 2026-11-19T07:53:09 | [Common Crawl collection index](https://index.commoncrawl.org/collinfo.json)，2026-11-27 检索，JSON 首项 | 这是检索当日的目录状态；索引会更新，不能当作永久的“最新版”标识。实际清单应锁定 crawl ID 和使用日期。 |
| WARC 对应原始抓取记录，包含 HTTP 响应以及请求、抓取元数据；WAT 是从 WARC 派生的元数据；WET 提供提取出的纯文本 | [Common Crawl Get Started](https://commoncrawl.org/get-started)，Data Types；[Common Crawl About](https://www.commoncrawl.org/about)，Data Formats | 具体字段、处理细节和可用文件以所用快照的清单及格式说明为准。WET 便于批量文本处理，但不保留完整 HTML 布局和全部结构；疑似抽取错误时要回看原始记录。 |
| Robots Exclusion Protocol 描述网站对自动客户端抓取的规则，但本身不是访问授权 | [RFC 9309](https://www.rfc-editor.org/rfc/rfc9309.html)，IETF Standards Track，2022-09 | 这里只确认协议文本的工程含义；版权、合同、隐私或训练用途是否合法，需要按实际来源和适用法域审查。 |

## 用于正文的处理

- 第二章快照例子更新为 `CC-MAIN-2026-47`，并写清查询日期和准确采集窗口。
- 以“同样是两个来源，文档数和训练 token 占比会不同”的合成例子引出来源权重，避免先抛符号。
- WARC/WAT/WET 解释保留为实用的追溯边界，不把公开可下载等同于许可训练。

