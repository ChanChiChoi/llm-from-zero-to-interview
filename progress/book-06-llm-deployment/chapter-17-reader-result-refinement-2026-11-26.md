# 第六册第 17 章读者结果精修交接（2026-11-26）

## 持续目标

继续精修第六册及后续书册：面向零基础读者，先用直白场景和实际操作链解释概念，最终能把机制、实施步骤、验证证据、故障边界、质量与成本取舍讲给企业资深项目工程师面试官。以当前写作规范 02 的教学锚点为准，按章节需要组合场景、过程、对照、示例、检查清单和公式；公式用于总结已讲清的关系，不作为默认开场。直接修改正文原文件，不以旧进度记录决定免改范围。

## 第 17 章改动

- 原位精修 book-06-llm-deployment/chapters/17-native-int4与原生量化部署.md，保留原有全部 73 个标题和章节中心。
- 将对称/非对称量化、group size、GPTQ、AWQ、W4A16、容量上限、单位成功成本和 speculative acceptance 等说明调整为先例子/执行过程、再给公式；减少 Hessian 更新细节和重复 pack/nibble 手算。
- 将 GPTQ、AWQ、MARLIN 分别讲成权重生成方法与执行 kernel 的不同职责；以实际任务校准、目标 kernel 和切片回归说明工程检查点。
- 将 17.15 代码助手案例收束为容量下界、质量门槛、请求路由、shadow/canary、会话 cache 版本、回滚和单位成功成本的一条发布决策链；示例数字明确为合成值。
- 依据 2026-11-26 查询，更新 TensorRT-LLM 1.2.0、vLLM stable/kernel backend、torchao 0.17 文档入口；补充 vLLM 当前 backend 选择与启动日志边界，以及 PyTorch Llama 3.1 8B/H100 的 batch 对照示例。
- 在 research/book-06-llm-deployment/book06-serving-deployment-evidence-2026-11-18.md 增加第 23 节，记录 runtime 文档版本、工程示例结果及适用边界。

## 静态核查

- git diff --check -- book-06-llm-deployment/chapters/17-native-int4与原生量化部署.md research/book-06-llm-deployment/book06-serving-deployment-evidence-2026-11-18.md：通过。
- 逐项比较正文标题：原有 73 个标题全部保留，无新增/删除/改名。
- 代码围栏闭合；22 个 Markdown 链接逐一做了本地目标检查；行内数学 $ 定界符数量成对。
- Python demo 仅静态审阅并手算预期输出，未运行；公式未做 PDF/LaTeX 渲染验证。

## 后续

继续完整阅读第六册第 18 章及之后正文，按同一核心目标逐章评估并直接精修；不要在第 17 章停下，也不要用旧 progress 记录决定是否跳过章节。
