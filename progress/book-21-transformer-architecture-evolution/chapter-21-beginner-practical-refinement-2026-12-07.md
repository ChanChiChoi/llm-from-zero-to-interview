# 第二十一章精修记录（2026-12-07）

## 本次目标

围绕当前写作规范 02 的知识锚点，面向初学者把 MoE 路由讲成可跟踪、可检查的工程数据路径；保留资深项目工程师面试所需的结构比较、证据边界和成本/实现问题。按有效章节设计保留 21.1–21.6 六节中心，直接改写原章节文件。

## 已完成

- 重写 `book-21-transformer-architecture-evolution/chapters/21-MoE路线Switch-GShard-Mixtral-DeepSeek.md`：以一个明确标注为虚构的 token 路由示例说明 router 排序、top-k、按 expert 打包、执行、按 token 还原和输出合并；再比较 token-choice、expert-choice、GShard、Switch、Mixtral 和 DeepSeekMoE。
- 将 capacity overflow、gate 权重和 expert 专业化说明限定在具体论文/实现范围；把 router loss 与容量公式留给第五册第四章，把通信和 Dense/MoE 服务账本留给第二十二章。
- 新增[研究记录](../../research/book-21-transformer-architecture-evolution/moe-routing-practical-teaching-evidence-2026-12-07.md)，汇总原始论文与 CMU、Stanford 课程材料。论文证据和教学组织建议分开记录。

## 静态验收

- 21.1–21.6 标题完整，未删除章节契约指定的中心。
- 章节无代码围栏、公式块或行尾空白，文件以换行结尾。
- 章节内所有本地链接均存在。
- `git diff --check` 通过。
- 未运行测试或构建。

## 后续

继续精修第二十二章；仍逐章阅读当前正文与有效章节设计，以当前写作规范 02 的教学锚点推进，不按旧进度记录跳章。
