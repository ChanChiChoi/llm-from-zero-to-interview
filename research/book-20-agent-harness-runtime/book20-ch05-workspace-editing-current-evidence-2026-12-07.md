# 第 20 册第 5 章：文件范围、并发写入与 Git 证据

核对日期：2026-12-07

本记录保存本章精修涉及的新资料事实和来源边界。以下 Git 和操作系统行为应按其各自文档理解，不直接当成某个 Agent 文件工具已经落实的保证。

## 工作区路径与符号链接

来源：[OWASP Path Traversal Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Path_Traversal_Prevention_Cheat_Sheet.html)、[Linux pathname lookup 文档](https://docs.kernel.org/filesystems/path-lookup.html)

- OWASP 建议将不可信路径完整解码、规范化后相对固定根目录解析，并验证解析结果仍位于根目录内；要使用通过检查的解析结果，不要只过滤 `../` 字符串。
- 符号链接可能让表面位于根目录下的路径最终打开根目录外的对象。若路径检查完成后、文件打开前目标还能被替换，就会出现 TOCTOU 竞态。
- OWASP 推荐在文件打开时使用能持续限制目录范围的 API；Linux 文档说明 `openat2()` 的路径解析限制可拦截越出起点的路径。它是 Linux 机制示例，不能视为跨平台 API 合同。
- 最小文件系统权限仍是额外防线；路径检查本身不能证明进程无法通过其他接口访问工作区外文件。

## Git 对差异和补丁的具体定义

来源：[git-apply](https://git-scm.com/docs/git-apply)、[git-diff](https://git-scm.com/docs/git-diff)、[gitignore](https://git-scm.com/docs/gitignore)

- `git apply --check` 检查补丁能否应用，不执行应用；默认应用遇到无法匹配的 hunk 时，整份补丁失败且不改工作树；`--reject` 会应用能匹配的部分并把被拒绝部分写到 `.rej` 文件；`--reverse` 反向应用补丁。
- 常见 `git diff` 比较工作树和 index（暂存区）；`git diff --cached` 比较暂存区和 HEAD；`git diff HEAD` 比较工作树和 HEAD。实际查看前应说明比较的两个状态。
- `gitignore` 控制 Git 要忽略的未跟踪文件。已被 Git 跟踪的文件不受 ignore 规则影响；这不是 Agent 文件访问权限。

## 适用边界

- Git 命令的补丁原子性、index 和 diff 视图属于 Git 自身语义，不保证其他编辑器具有同样行为。
- `--check` 通过只证明当前 Git 状态下补丁可应用，不证明路径授权、代码行为、任务正确性或并发情况下的实际写入安全。
- Git diff 通常不会列出未跟踪文件的内容；工作区基线还要结合状态查询和对 Agent 写入事件的记录。
- 符号链接、目录替换和并发写入需要在真正打开或替换资源的执行点处理；事先比较字符串、Git HEAD 或单独的文件修改时间都不足以证明当前对象未变化。
