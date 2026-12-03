# Web 采集重试与 HTML 解析证据

记录日期：2026-11-30

## 已核验事实

| 主张 | 来源与核验位置 | 证据边界 |
| --- | --- | --- |
| 截至 2026-11-30 查询，Common Crawl 官方目录首项为 `CC-MAIN-2026-47`，采集窗口为 2026-11-06T12:17:38 至 2026-11-19T07:53:09 | [Common Crawl collection index](https://index.commoncrawl.org/collinfo.json)，JSON 首项 | 这是查询当日目录状态，目录后续可能更新；项目清单应固定 crawl ID 和查询/使用时间。 |
| HTTP 429 表示请求过多；服务器可以在响应中用 `Retry-After` 提示等待时长 | [RFC 6585](https://www.rfc-editor.org/rfc/rfc6585.html)，第 4 节 | RFC 使用 MAY，服务端不保证一定提供该字段；客户端仍需有限退避和请求策略。 |
| HTTP 503 表示服务暂时无法处理请求，可能是过载或计划维护；服务器可以发送 `Retry-After` | [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html)，第 10.2.3 节和第 15.6.4 节 | 不表示任意 5xx 都应重试；客户端还要判断请求是否可安全重放、失败是否暂时及来源状态。 |
| `Retry-After` 可以是 HTTP 日期或延迟秒数 | [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html)，第 10.2.3 节 | 这里只记录协议格式，不规定某个采集系统如何处理异常、超长等待或重试上限。 |
| Python 3.12 的 `HTMLParser.feed()` 会处理完整元素并缓冲不完整输入；调用 `close()` 会按输入结束处理缓冲内容 | [Python 3.12 `html.parser` 文档](https://docs.python.org/3.12/library/html.parser.html)，`feed()` 和 `close()` 方法说明 | 这是解析 API 行为，不代表完整 HTML 语义、DOM 修复或正文识别；文档明确说明它不会检查开始与结束标签是否匹配。 |

## 来源版本

- Common Crawl collection index：在线 JSON，检索日期 2026-11-30。
- RFC 6585：IETF Standards Track，2012-04。
- RFC 9110：IETF Standards Track，2022-06。
- Python 3.12 标准库 `html.parser` 文档：页面标注 Python 3.12.16。
