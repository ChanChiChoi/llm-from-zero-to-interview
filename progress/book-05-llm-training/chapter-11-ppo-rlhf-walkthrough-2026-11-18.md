# 第五册第十一章：PPO-RLHF 贯穿算例补写

日期：2026-11-18

## 本次处理

- 仅修改 `book-05-llm-training/chapters/11-后训练与对齐训练.md` 的 §3「PPO-RLHF」讲解路径。
- 将原先的六步术语清单改成一条假设训练线：从“云舟-32B”已有预训练 checkpoint 出发，用 SFT 建立指令行为、用人工偏好训练 reward model、由当前 policy 采样、结合 reward 与 KL 形成 token 奖励、由 critic 估计 advantage，再由 PPO 更新并开始下一轮。
- 将后文 reward shaping、GAE 和 clipped ratio 算例接回同一条训练线；模型名、反馈和数值均标为教学假设。对三个生成位置注明实际 token 数由 tokenizer 决定。

## 范围与同步

- 本次用例只解释章节已有的 PPO-RLHF 机制，没有增加方法、时效事实或生产配方；因此未新增 research 记录。
- 未改动代码、章节结构、目录、链接或配套索引；不据此标记本章整体精修完成。

## 检查与遗留

- 手工复核 GAE 与 clipped ratio 的数值：末 token advantage 为 `1.07`，前缀 advantage `A_1≈1.1049`；ratio `0.25/0.20=1.25`，`min(1.25×1.07, 1.2×1.07)=1.284`。
- `git diff --check` 通过；静态检查确认本章 50 个 Markdown 链接的本地目标均存在、132 行围栏标记成对；目录和简介仍指向本章。
- 未运行测试或 PDF 构建。
- 偏好模型分数仍只是对偏好标签的代理，不构成数学正确性证明；本例已在正文注明这一边界。

## 本轮继续修订：补上训练脚本顺序

- 根据读者反馈，将 §3 开头改为 PyTorch 风格的端到端伪代码：从 Base/SFT 数据与 checkpoint 开始，分别展示 policy、冻结 reference、偏好对训练的 reward model、以 GAE return 为目标训练的 critic，再展示 rollout、token log probability、KL shaping、GAE、PPO minibatch 更新和评估循环。
- 同一算术题贯穿 SFT 示范、chosen/rejected 偏好对和 policy rollout。伪代码之后按其顺序拆开 reward、GAE/value target 与 clipped policy loss；明确 actor 和 critic 使用不同 loss 与 optimizer。
- 更正 token reward 的解释：三个位置的 KL 成本合计 `0.06`，末位置承担 `0.03`，所以加入 `1.50` 的回答分后该位置 reward 为 `1.47`。按教学用 `0.5 × token mean squared error`，critic loss 初值约 `0.5895`。
- 验收：`git diff --check` 通过；手工静态检查确认 Markdown fence 数为偶数、50 个本地 Markdown 链接均可解析且目标存在。约定伪代码不作为可运行代码执行，未运行测试或 PDF 构建。仓库临时目录中的 `check_ch11_review.py` 不存在，因此本地链接使用一次性只读检查复核。

## 本轮继续修订：压缩 PPO 伪代码

- 根据读者反馈，删去伪代码里的 dataloader、loss 展开、反向传播、优化器和梯度裁剪等实现步骤；SFT、reward model 训练、reward shaping、GAE 和 PPO 更新改用简短动作函数表示。
- 保留读者需要追踪的主线：从云舟-32B-SFT 复制 policy 与冻结 reference，用 chosen/rejected 偏好对训练并冻结 reward model，从 SFT 初始化 critic，再按“采样—打分与 KL—GAE—更新 policy/critic—评估”循环。
- 伪代码仍与后文同一条算术回答衔接；详细 reward、GAE、value target 和 clipped ratio 手算留在后文，不在伪代码重复推导。
- 伪代码为说明流程的非执行片段。完成 `git diff --check`、Markdown 围栏和链接的静态检查；本轮未改公式。未运行测试或 PDF 构建。

## 本轮补充 score/value head 结构

- 在不展开训练器细节的前提下补齐两个 head：`score_head = Linear(H, 1)`，将完整回答末尾的隐藏向量映射为一个回答分数；`value_head = Linear(H, 1)`，将每个生成位置的隐藏向量映射为该前缀的 `V(s_t)`。
- 伪代码其余主流程与后文算例保持不变。检查结果：`git diff --check` 通过，134 行 Markdown 围栏成对，50 个本地链接目标存在；未运行测试或 PDF 构建。

## 本轮重写 PPO 的 reward 与 GAE 说明

- 根据读者反馈，删去 §3 中为演算临时设定的 RM 分数、token log-ratio、value、returns、loss 和 PPO ratio 数值链；改用同一条回答说明“整条回答分数落在末 token、KL 项逐 token 计算、GAE 把终局信号传回前缀、returns 训练 critic”的关系。
- 补上对应的符号表达和终止/截断 mask 说明；clipped surrogate 的数值例子沿用前文 §1.3，避免在 §3 重复另设一组数字。将 `β` 的额外数值例子改为其对偏好分数与 reference 偏移的定性取舍。
- 此次改写覆盖此前记录中的 §3 教学手算；旧数值只代表较早版本的编辑记录，不再对应当前正文。
- 本轮未改变章节结论或研究事实。检查结果：`git diff --check` 通过，138 行 Markdown 围栏成对，50 个本地链接目标存在；公式围栏已静态检查。未运行测试或 PDF 构建。

## 本轮按伪代码调用顺序重写 PPO 说明

- 根据读者反馈，删去伪代码后脱离流程的通用目标、重复 KL 解释和分散的工程监控段，改为沿循环逐项解释 `sample_and_record`、`shape_rewards`、`critic_model.value`/`GAE`、policy 更新、critic 更新和评估。
- 补清各模型来源与训练方式：policy/reference 从 SFT 复制且只有 policy 更新；reward model 接 score head 后用 chosen/rejected 偏好对训练并冻结；critic 接 value head 后用 GAE returns 作为目标训练。用同一条算术回答连接 rollout、token reward、advantage 和后续更新。
- 保留必要公式和边界说明，包括逐 token reward shaping、GAE 递推、截断与终止的区别，以及 reference KL 与 PPO 新旧策略 ratio 各自约束什么；移除本节没有解释作用的任意数值演算。
- 本轮仍是 §3 的局部教学改写，不改变章节结构、研究结论或配套索引。目标正文和进度文件的 `git diff --check` 通过；本章 132 行代码围栏标记成对，50 个 Markdown 链接中的 5 个本地目标均存在；公式围栏已静态检查。未运行测试或 PDF 构建。

## 本轮补充 GAE 小例子

- 根据读者反馈，沿用 PPO 的算术回答，在 GAE 处加入三步手算：从末尾 reward 和三个前缀的 critic 预测出发，逐步计算 TD residual、向前递推 advantage，并得到 critic 的 returns target。
- 明确三步是便于讲解的生成位置简化，不代表 tokenizer 切分；暂时忽略逐 token KL，只展示终局分数怎样传回前面，避免把示例数值误当作真实 reward 标尺或训练配方。
- 目标正文和进度文件的 `git diff --check` 通过；本章 132 行代码围栏标记成对，50 个 Markdown 链接中的 5 个本地目标均存在；新增公式与推算已静态复核。未运行测试或 PDF 构建。

## 本轮修复 PPO 公式的 GitHub 渲染

- 排查 §3 的公式源码：两处块级 `math` 公式原先缩进在有序列表步骤中，改为顶层公式块；将六个有序列表项改成带步骤号的普通段落，避免公式继续嵌套在列表容器里。
- 检查 §3 行内 `$...$`：定界符成对、均在同一物理行内，公式内容两侧没有空格，因此没有改写这些行内公式。
- GitHub 文档支持 `$...$` 行内公式和 `math` 围栏块；本次保留仓库使用的 `math` 围栏格式，并确保公式块从顶格开始。
- 静态复核：全章代码围栏成对，其中 35 个 `math` 公式块均无缩进；行内公式扫描未发现缺失定界符、跨行或定界符内侧空格。`git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮处理全角标点旁的行内公式

- 继续排查 GAE 算例中的三个未渲染项，发现它们的开头 `$` 都紧跟中文顿号 `、`；公式本身均为单行、定界符成对，内部没有空格。将并列数值合并为同一个行内公式，避免新公式定界符直接跟在全角标点后。
- 在《写作规范》模块 04 补充边界排查规则：若公式源码无跨行、定界符成对且内部无空格，仍显示 `$`，检查开闭定界符旁的中英文标点；连续列举的量优先合并到同一个公式中，不要往公式内部加空格。
- 静态复核目标公式及 Markdown 空白；未运行测试或 PDF 构建。GitHub 线上页未能用于本轮预览，改动只在本地工作树。

## 本轮修复 MathJax 下标中的 `<t`

- 将本章 SFT loss 中的 `y_{i,<t}` 改为 `y_{i,1:t-1}`，并将 GSPO 公式里的两处 `y_{i,j,<t}` 改为 `y_{i,j,1:t-1}`，保留“当前位置之前的回答 token”这一条件。
- 在 SFT 和 GSPO 公式后说明显式范围的含义及首位置前缀为空，避免只为渲染而丢掉数学语义。GitHub 会先经过 Markdown/HTML 处理，`<t` 可能被识别为标签片段并导致 `Missing close brace`。
- 静态检查本章不再含以 `<t` 开头的下标写法，公式围栏配对且 `git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮沿同一回答补全 PPO-RLHF 六步算例（2026-11-19）

- 根据读者反馈，让 PPO-RLHF 整节围绕 prompt `$3/4+1/4=?$` 和回答“分母相同，分子相加，得到 `$4/4=1$`。”贯穿说明；同题偏好样本补出 chosen“答案是 `$1$`。”与 rejected“答案是 `$2$`。”的示例。
- 为手算假设 tokenizer 将回答切成六个教学片段，并在正文明确这不是某个真实 tokenizer 的切分。逐项连接 rollout 记录的旧 log probability、reference log probability、policy/reference 差、逐 token KL reward，以及 reward model 对整条回答输出 `$1.50$` 单一分数；教学用 `$\beta=0.5$` 时，六个 reward 合计 `$1.47$`。
- GAE 继续使用同六个位置，列出 critic 对每个生成前缀的 value、TD residual、advantage 和 returns。明确 critic 输出是每个前缀的价值预测，不是 token 偏好分；RM 输出的是整条回答的分数。PPO ratio 和 critic 平方误差也沿用第四个 token 的数值作说明。
- 本次只扩写 §3 教学解释，没有改变方法结论、章节结构、配套索引或新增研究事实。手工复核 reward 求和、GAE 倒推、returns 和 ratio 数值；完成 `git diff --check`；未运行测试或 PDF 构建。

## 本轮修复 GAE 新增行内公式渲染（2026-11-19）

- 根据读者反馈排查未渲染的公式，原因是若干行内公式的开头 `$` 紧跟中文冒号或逗号，触发 Markdown/MathJax 边界解析问题。
- 将 critic value 的引出句改为文字后接公式，把终止 mask 写成同一个公式组，并把六条 GAE 递推改成“token 的 advantage 为公式”的句式，避免 `$` 紧邻全角标点；计算内容和数值不变。
- `git diff --check` 通过；未运行测试或 PDF 构建。
- 复查时又发现 reward shaping 解释中的 `$\beta$` 紧跟中文分号/逗号；改写为“增大 `$\beta$` 会……”和“不能把某个模型上的 `$\beta$` 直接照搬”，公式内容不变。再次运行 `git diff --check` 通过。
- 另有总结句将 RM 分数 `$1.50$` 误放在反引号内，导致 GitHub 按代码显示；已去掉代码定界符。检查 PPO-RLHF 本段后，该处是唯一的行内数学表达式误用代码格式。

## 本轮补足 PPO-RLHF 的背景、目的、适用范围与取舍（2026-11-19）

- 在 §3 伪代码之前增加必要来由：区分 PPO 通用策略优化算法的提出背景，与语言模型为什么需要人类偏好信号；用本节算例中的 chosen/rejected 回答说明 RM 学到的偏好分数承担什么角色，再说明 PPO、clipping 和 reference KL 各自负责什么。
- 在六步讲解后补充适用条件和优缺点，继续沿用同一道分数题：说明 PPO-RLHF 适合能收集偏好、能在线采样并评分且资源可接受的任务；指出 RM 代理分数不能证明算术正确，rollout 与多模型协作成本高，RM/critic 和超参数会影响训练结果；固定偏好对且无需在线采样时，引向下一节 DPO。
- PPO 原论文、Ziegler 等人的语言偏好研究及 InstructGPT 技术报告的版本、支持内容和证据边界已补入 `research/跨册专题/训练与优化/rlhf-preference-and-policy-optimization-2026.md`。本轮不改伪代码、六步算例、章节结构或配套索引。
- 检查：`git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮显式标出适用场景与优缺点（2026-11-19）

- 按读者反馈，将 §3 末尾的连续说明拆成“适用场景”“优缺点”标签；优点和缺点用项目符号分列，保留同一道分数题、偏好分数不等于正确性验证、以及固定偏好对可看下一节 DPO 的说明。
- 未改动 PPO 算法解释、伪代码、数值算例或研究结论。`git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮显式标出背景、目的、问题与意义（2026-11-19）

- 按读者反馈，将 §3 伪代码之前的引入改成“背景”“目的”“解决的问题”“意义”四个标签；背景中分清 PPO 原始算法动机与语言模型偏好训练的来由，其他标签沿用算术偏好对说明各部分职责。
- 保留原有伪代码、六步 walkthrough 和已标出的适用场景及优缺点。`git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮将显式栏目规则纳入通用写作规范（2026-11-19）

- 根据 PPO-RLHF 的修改反馈，在《写作规范》总纲和模块 02 明确：当背景、目的、解决的问题、意义、适用场景或优缺点各自有具体内容，且标签能帮助初学者定位时，可以用固定标签、小标题或列表分区，不必融进连续叙述。
- 说明这些栏目不构成逐项配额：重复内容可以合并，不适用或没有实质内容的栏目可以省略；不得为填格式编造内容，涉及背景和效果主张仍按模块 03 核实证据。
- 验收：`git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮将 PPO-RLHF 讲解结构整理为可选模板（2026-11-19）

- 复读当前 §3 后确认，这套讲法由两层组成：先用简短伪代码显示 SFT 初始化、各模型职责和“采样—奖励—GAE—更新—评估”的全局路线；再沿同一数学题回答按函数顺序逐步解释，并在 KL reward、GAE、policy ratio 和 critic loss 等难点处加入对应的小表或手算。
- 将该结构补入《写作规范》总纲与模块 02，明确为方法/训练流程的一种可选模板；保留背景与目标说明、关键模型/数据角色对齐、伪代码顺序锚定、同一例子贯穿、简化假设标注和条件/边界回收等环节。
- 同步说明其适用条件和取舍：流程较长且局部计算难以理解时采用；不适用时无需硬套，伪代码不扩成工程实现，算例不替代推导或事实核验，也不要求每一步都配一组数值演算。
- 验收：`git diff --check` 通过；未运行测试或 PDF 构建。

## 本轮建立 PPO-RLHF 模板参考文档并加入规范索引（2026-11-19）

- 将第五册第十一章当前 §3「PPO-RLHF」单独摘录至 `写作规范/参考资料/示例/PPO-RLHF-伪代码锚点与贯穿算例.md`，并在文首标明它是教学参考、来源章节为权威正文，方便上下文压缩或新会话时重新读取。
- 在模块 02 的可选模板说明和总纲的模块索引中加入该参考文档链接，作为“简短伪代码搭全局路线、沿同一例子展开关键计算”的完整实例。
- 验收：`git diff --check` 通过；确认独立参考文档包含完整 PPO-RLHF 小节且索引目标存在；未运行测试或 PDF 构建。
