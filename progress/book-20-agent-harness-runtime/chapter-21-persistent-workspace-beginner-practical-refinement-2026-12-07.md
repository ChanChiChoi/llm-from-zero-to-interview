# 第二十册第 21 章精修记录（2026-12-07）

## 本次处理

- 直接改写原章节：[21-persistent-workspace与状态边界.md](../../book-20-agent-harness-runtime/chapters/21-persistent-workspace与状态边界.md)，保留本章八个主题段落，并把原来缺少的面试回答和场景练习补进正文。
- 用 task-42 的同一条主线贯穿：Agent 在 r17 上生成并测试补丁，用户随后把工作区改到 r18。讲清楚旧测试为何不能证明新版本、怎样比较 diff、怎样把补丁作为候选合并、怎样在 r19 上重验。
- 依据写作规范 02 的教学锚点组合具体事故、Git 命令、状态来源对照、恢复步骤、交接样例和面试回答。术语先对应到实际文件或操作，再说明名称；减少正文中的论文方法和 benchmark 数字。
- 复核 Git 官方手册、OpenAI Agent environment 与 Codex Cloud 当前文档，以及两篇涉及版本化工作区和用户中途编辑的预印本；复核证据写入 [research/book-20-agent-harness-runtime/persistent-workspaces-agent-state-evidence-2026-12-07.md](../../research/book-20-agent-harness-runtime/persistent-workspaces-agent-state-evidence-2026-12-07.md)。

## 静态检查

- 核对 21.1—21.8 标题、本地 Markdown 链接、代码围栏及行内代码标签。
- 执行 <code>git diff --check</code>，通过。
- 未运行测试或构建；本章没有公式，未做 PDF 渲染检查。

## 后续

第二十二册及之后、以及本册后续章节仍待按目标逐章检查。本记录不以旧 progress 记录作为跳章依据。
