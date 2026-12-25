# 第23册第38章交接：模型仓库与模型资产

本轮仅读取了第38章正文、相邻章节相关内容、书册总纲和写作规范；未读取既有 `progress/` 条目。已按新版章节规范重写正文，并新增本章大纲与研究记录。

## 交付

- 正文：`book-23-ai-infra/chapters/38-模型仓库-权重-tokenizer-配置-adapter和量化版本.md`
- 大纲：`写作规范/全套书不同册的章节大纲结构/book-23-ai-infra/38-模型仓库-权重-tokenizer-配置-adapter和量化版本.md`
- 研究：`research/book-23-ai-infra/book23-model-registry-artifact-compatibility-2026-12-02.md`

## 编辑判断

- 将模型身份拆为 Model、固定 ModelVersion、bundle、派生版本和部署引用；明确 alias 是可变指针，训练/部署记录要落到解析后的版本。
- 围绕权重、tokenizer、chat template、processor、config 的绑定关系组织内容；澄清 Safetensors 降低 pickle 权重反序列化风险但不能保证整包可信。
- 把 adapter、merge、量化解释为有明确来源和输出身份的资产/转换；强调 runtime 兼容矩阵随版本、硬件和实现变化。
- 删除旧稿中跨模型的固定准入公式、大型合成 Python 审计 demo、虚构性能/质量门槛；避免重复第34章发布回滚、第37章数据身份、第39章通用 artifact、第40章实验追踪和第41章评估方法。

## 核验与边界

- 正文 334 行；大纲和正文标题逐项匹配；围栏闭合、末尾换行、尾随空格和链接格式通过静态检查；`git diff --check` 通过。
- 正文无数学公式和可执行代码；包含一段纯文本血缘示意和一张 Mermaid 流程图。Mermaid 完成源码检查，未在 GitHub 页面实际渲染。按用户要求未构建/查看 PDF；未运行测试或代码。
- 本轮来源包括 MLflow Model Registry、Hugging Face Hub/Model Cards、Safetensors、Transformers、PEFT 和 vLLM 官方文档；具体依据及限制见研究记录。

## 顺序状态

第38章完成。下一步严格从第39章继续；第23册全部63章、六份 guide、简介、目录与必要导航同步完成之前，不开始第24册。
